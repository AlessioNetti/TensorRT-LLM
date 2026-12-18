# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded autotuning of the dense NVFP4 MLP's existing fused kernels."""

import cutlass
import torch

from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    ConstraintSpec,
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)
from tensorrt_llm._torch.utils import fp4_scale_infer_shape, next_positive_power_of_2

from .nvfp4_split_down import _split_gemm, split_down_tactics


class Nvfp4GateUpRunner(TunableRunner):
    """Compare existing FP4-output SwiGLU kernels, including partial-row padding."""

    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(0, 0, (64, 128, 256), next_positive_power_of_2),),
        constraint_specs=(ConstraintSpec(2, 0, fp4_scale_infer_shape),),
        tune_max_num_tokens=256,
        use_cold_l2_cache=True,
        use_cuda_graph=True,
    )
    default_tactic = ((128, 256), (1, 1), False)
    tactics = (
        default_tactic,
        ((128, 128), (1, 1), False),
        ((128, 256), (1, 1), True),
        ((128, 128), (1, 1), True),
    )

    def unique_id(self) -> tuple:
        return self.tactics

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile, **kwargs
    ) -> list[tuple]:
        from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
            CuteDSLNVFP4SwigluFP4OutBlackwellRunner,
        )

        shapes = profile.get_opt_shapes()
        m, k, n = shapes[0][0], shapes[0][1] * 2, shapes[1][0]
        if not 32 < m <= 256:
            return []
        kernel = CuteDSLNVFP4SwigluFP4OutBlackwellRunner.kernel_class
        return [
            tactic
            for tactic in self.tactics
            if kernel.can_implement(
                ab_dtype=cutlass.Float4E2M1FN,
                sf_dtype=cutlass.Float8E4M3FN,
                sf_vec_size=16,
                c_dtype=cutlass.Float4E2M1FN,
                mma_tiler_mn=tactic[0],
                cluster_shape_mn=tactic[1],
                m=m,
                n=n,
                k=k,
                l=1,
                a_major="k",
                b_major="k",
                c_major="n",
            )
        ]

    def forward(
        self, inputs: list[torch.Tensor], tactic: tuple | int = -1, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
            CuteDSLNVFP4SwigluFP4OutBlackwellRunner,
        )

        return CuteDSLNVFP4SwigluFP4OutBlackwellRunner()(
            inputs, tactic=self.default_tactic if tactic == -1 else tactic
        )


def nvfp4_gate_up(
    inputs: list[torch.Tensor], *, tune_only: bool = False
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Seed decode buckets during prefill warmup without executing an unsupported shape."""
    runner = Nvfp4GateUpRunner()
    _, tactic = AutoTuner.get().choose_one(
        "qwen27b::nvfp4_gate_up", [runner], runner.tuning_config, inputs
    )
    return None if tune_only else runner(inputs, tactic=tactic)


class Nvfp4SplitDownRunner(TunableRunner):
    """Choose a split count while preserving FP32 accumulation and output."""

    tuning_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(0, 0, (1, 2, 4, 8, 16, 32, 64), next_positive_power_of_2),
        ),
        constraint_specs=(ConstraintSpec(2, 0, fp4_scale_infer_shape),),
        tune_max_num_tokens=64,
        use_cold_l2_cache=True,
        use_cuda_graph=True,
    )
    tactics = (2, 4)

    def unique_id(self) -> tuple[int, ...]:
        return self.tactics

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile, **kwargs
    ) -> list[int]:
        shapes = profile.get_opt_shapes()
        rows, khalf = shapes[0]
        n, weight_khalf = shapes[1]
        if not 0 < rows <= 64 or weight_khalf != khalf:
            return []
        return split_down_tactics(n, 2 * khalf)

    def forward(self, inputs: list[torch.Tensor], tactic: int = -1, **kwargs) -> torch.Tensor:
        return _split_gemm(*inputs, split=2 if tactic == -1 else tactic)


def nvfp4_down(inputs: list[torch.Tensor], *, tune_only: bool = False) -> torch.Tensor | None:
    """Retain split-K=2 as the cache-miss fallback, including CUDA graph capture."""
    runner = Nvfp4SplitDownRunner()
    _, tactic = AutoTuner.get().choose_one(
        "qwen27b::nvfp4_split_down", [runner], runner.tuning_config, inputs
    )
    return None if tune_only else runner(inputs, tactic=tactic)
