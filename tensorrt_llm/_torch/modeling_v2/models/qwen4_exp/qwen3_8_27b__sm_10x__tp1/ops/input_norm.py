# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gemma input norm with BF16 and static FP8 outputs for mixed GDN projections."""

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber


@triton.jit
def _dual_norm(
    X,
    R,
    W,
    S,
    Y,
    Q,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    PDL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if PDL:
        gdc_wait_with_memory_clobber()
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    value = tl.load(X + offset, col < WIDTH, 0).to(tl.bfloat16).to(tl.float32)
    if HAS_RESIDUAL:
        value += tl.load(R + offset, col < WIDTH, 0).to(tl.float32)
        tl.store(R + offset, value, col < WIDTH)
    gamma = tl.load(W + col, col < WIDTH, 0).to(tl.float32) + 1.0
    variance = tl.sum(value * value, 0) / WIDTH
    normalized = ((value * tl.rsqrt(variance + EPS)) * gamma).to(tl.bfloat16)
    tl.store(Y + offset, normalized, col < WIDTH)
    inv_scale = tl.div_rn(1.0, tl.load(S))
    quantized = tl.minimum(tl.maximum(normalized.to(tl.float32) * inv_scale, -448.0), 448.0)
    tl.store(Q + offset, quantized.to(tl.float8e4nv), col < WIDTH)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _gemma_norm_dual(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize unrounded FP32 residual sums; preserve BF16 before FP8 rounding."""
    assert x.dtype in (torch.bfloat16, torch.float32) and weight.dtype == torch.bfloat16
    assert x.is_contiguous()
    assert x.ndim == 2 and weight.shape == (x.shape[1],)
    assert scale.dtype == torch.float32 and scale.numel() == 1
    assert residual is None or (residual.shape == x.shape and residual.is_contiguous())
    y = torch.empty_like(x, dtype=torch.bfloat16)
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    pdl = get_env_enable_pdl()
    _dual_norm[(x.shape[0],)](
        x,
        residual if residual is not None else x,
        weight,
        scale,
        y,
        q,
        x.shape[1],
        eps,
        residual is not None,
        pdl,
        triton.next_power_of_2(x.shape[1]),
        num_warps=8,
        enable_fp_fusion=False,
        launch_pdl=pdl,
    )
    return y, q


class GemmaNormDual(OpWrapper):
    """Gemma norm and optional residual add, with BF16 then static FP8 outputs."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = tuple(
        Cell(
            why="decode mixed BF16/FP8 input", spec=dict(rows=rows, residual=residual, dtype=dtype)
        )
        for rows in (1, 16, 64, 128, 256)
        for dtype in (torch.bfloat16, torch.float32)
        for residual in (False, True)
    )

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        scale: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _gemma_norm_dual(x, residual, weight, scale, eps)

    def reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        scale: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value = x.bfloat16().float()
        if residual is not None:
            value = value + residual.float()
            residual.copy_(value.to(residual.dtype))
        y = (
            value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps) * (weight.float() + 1)
        ).to(torch.bfloat16)
        q = (y.float() * scale.reciprocal()).clamp(-448, 448).to(torch.float8_e4m3fn)
        return y, q

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        scale: torch.Tensor,
        eps: float,
    ) -> None:
        assert x.ndim == 2 and x.shape[1] == 5120 and 0 < x.shape[0] <= 256
        assert x.dtype in (torch.bfloat16, torch.float32) and weight.dtype == torch.bfloat16
        assert x.is_contiguous()
        assert weight.shape == (5120,) and weight.is_contiguous()
        assert scale.dtype == torch.float32 and scale.numel() == 1
        assert residual is None or (
            residual.shape == x.shape
            and residual.dtype == torch.bfloat16
            and residual.is_contiguous()
        )


gemma_norm_dual = GemmaNormDual()
