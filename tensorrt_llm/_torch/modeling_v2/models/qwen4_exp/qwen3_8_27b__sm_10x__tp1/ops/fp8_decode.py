# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Race native floating-scale FP8 projections against the existing MXFP8 decode GEMM."""

import torch

from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)
from tensorrt_llm._torch.kernels.blackwell import fp8_block_scale_low_m_gemm as lowm
from tensorrt_llm._torch.utils import next_positive_power_of_2

from .fp8_fusions import swiglu_block_fp8


class BlockFP8DecodeRunner(TunableRunner):
    """Retain the original operands as a per-shape alternative to MXFP8 execution."""

    tuning_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                0, 0, tuple(2**i for i in range(lowm.MAX_M.bit_length())), next_positive_power_of_2
            ),
        ),
        use_cold_l2_cache=True,
    )

    def __init__(self, swiglu: bool = False, specialize_rows: bool = False) -> None:
        self.swiglu = swiglu
        self.specialize_rows = specialize_rows

    def unique_id(self) -> tuple[bool, bool, int]:
        return self.swiglu, self.specialize_rows, lowm.MAX_M

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile, **kwargs
    ) -> list[int]:
        rows = profile.get_opt_shapes()[0][0]
        return [0, 1] if 0 < rows <= lowm.MAX_M else [0]

    def forward(self, inputs: list[torch.Tensor], tactic: int = -1, **kwargs) -> torch.Tensor:
        x, weight, scale, decode_weight, decode_scale = inputs
        if tactic == 1:
            if self.swiglu:
                x = torch.ops.trtllm.flashinfer_silu_and_mul(x)
            output = torch.empty(
                (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
            )
            return lowm.run_low_m_gemm(x, decode_weight, decode_scale, output)
        data, scales = (
            swiglu_block_fp8(x, specialize_rows=self.specialize_rows)
            if self.swiglu
            else torch.ops.trtllm.fp8_quantize_1x128(x)
        )
        return torch.ops.trtllm.fp8_block_scaling_gemm_impl(data, weight, scales, scale)


def block_fp8_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    decode_weight: torch.Tensor,
    decode_scale: torch.Tensor,
    *,
    swiglu: bool = False,
    specialize_rows: bool = False,
) -> torch.Tensor:
    """Use the cold-weight measured winner, falling back to native FP8 on a cache miss."""
    runner = BlockFP8DecodeRunner(swiglu, specialize_rows)
    inputs = [x, weight, scale, decode_weight, decode_scale]
    _, tactic = AutoTuner.get().choose_one(
        "qwen27b::block_fp8_decode", [runner], runner.tuning_config, inputs
    )
    return runner(inputs, tactic=tactic)
