# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One existing warp-MMA launch for FP8 qkvz and BF16 a/b projection segments."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.low_m_mma_gemm import low_m_mma_gemm

from ...archs import SERVED_ARCHS


class Qwen27BMixedInProj(OpWrapper):
    """Return `[qkvz | a | b]` in BF16 without a packing kernel or stream join.

    Each segment retains its checkpoint arithmetic: static per-tensor E4M3
    quantization for qkvz, BF16 activations and weights for a/b. No new kernel
    is generated here beyond the existing warp-MMA kernel's ordinary JIT.
    """

    ARCHS = SERVED_ARCHS | frozenset({Arch.SM_100})
    CELLS = tuple(
        Cell(why="dense 27B FP8 qkvz and BF16 a/b segments", spec=dict(rows=rows))
        for rows in (1, 4, 32)
    )

    def __call__(
        self,
        x: torch.Tensor,
        w8: torch.Tensor,
        w16: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        tactic: tuple | None = None,
    ) -> torch.Tensor:
        return low_m_mma_gemm(
            x16=x,
            w_fp8=w8,
            w_bf16=w16,
            input_scale=input_scale,
            weight_scale=weight_scale,
            fp8_act="quant",
            out_dtype=torch.bfloat16,
            tactic=tactic,
            tactic_bf16=(tactic[0], 1, tactic[2] if len(tactic) > 2 else 1) if tactic else None,
        )

    def reference(
        self,
        x: torch.Tensor,
        w8: torch.Tensor,
        w16: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        tactic: tuple | None = None,
    ) -> torch.Tensor:
        qx = (x.float() / input_scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
        fp8 = (qx @ w8.float().t() * input_scale * weight_scale).to(torch.bfloat16)
        bf16 = (x.float() @ w16.float().t()).to(torch.bfloat16)
        return torch.cat((fp8, bf16), dim=-1)

    def is_valid(
        self,
        x: torch.Tensor,
        w8: torch.Tensor,
        w16: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        tactic: tuple | None = None,
    ) -> None:
        assert x.dtype == w16.dtype == torch.bfloat16
        assert w8.dtype == torch.float8_e4m3fn and 0 < x.shape[0] <= 32
        assert w8.shape[1] == w16.shape[1] == x.shape[1]
        assert w8.shape[0] % 8 == w16.shape[0] % 8 == 0
        assert input_scale.numel() == weight_scale.numel() == 1


qwen27b_mixed_in_proj = Qwen27BMixedInProj()
