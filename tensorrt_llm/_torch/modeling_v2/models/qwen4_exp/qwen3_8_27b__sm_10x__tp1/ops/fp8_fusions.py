# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 block-scale activation handoffs preserving BF16 intermediate rounding."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["ROWS"])
def _swiglu_quantize(X, Q, S, ROWS, WIDTH: tl.constexpr, STATIC_ROWS: tl.constexpr):
    if STATIC_ROWS is not None:
        ROWS = STATIC_ROWS
    row = tl.program_id(0)
    block = tl.program_id(1)
    col = block * 512 + tl.arange(0, 512)
    gate = tl.load(X + row * (2 * WIDTH) + col, col < WIDTH, 0).to(tl.float32)
    up = tl.load(X + row * (2 * WIDTH) + WIDTH + col, col < WIDTH, 0).to(tl.float32)
    value = (gate / (1.0 + tl.exp(-gate)) * up).to(tl.bfloat16).to(tl.float32)
    grouped = tl.reshape(value, (4, 128))
    amax = tl.maximum(tl.max(tl.abs(grouped), 1), 1.000444171950221e-10)
    multiplier = tl.div_rn(448.0, amax)
    quantized = tl.reshape(grouped * multiplier[:, None], (512,))
    tl.store(Q + row * WIDTH + col, quantized.to(tl.float8e4nv), col < WIDTH)
    group = block * 4 + tl.arange(0, 4)
    tl.store(S + group * ROWS + row, 1.0 / multiplier, group < WIDTH // 128)


def swiglu_block_fp8(
    x: torch.Tensor, *, specialize_rows: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse SwiGLU's BF16 result with dynamic 1x128 FP8 quantization."""
    rows, doubled = x.shape
    width = doubled // 2
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or doubled % 256:
        raise ValueError(
            "SwiGLU block FP8 requires contiguous BF16 gate/up rows of width 2*K, K%128=0"
        )
    q = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((width // 128, rows), dtype=torch.float32, device=x.device)
    _swiglu_quantize[(rows, triton.cdiv(width, 512))](
        x, q, scales, rows, width, rows if specialize_rows else None, num_warps=4
    )
    return q, scales


@triton.jit(do_not_specialize=["ROWS"])
def _norm_quantize(
    X,
    R,
    W,
    Y,
    Q,
    S,
    ROWS,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    STORE_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
    STATIC_ROWS: tl.constexpr,
):
    if STATIC_ROWS is not None:
        ROWS = STATIC_ROWS
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(X + row * WIDTH + col, col < WIDTH, 0).to(tl.bfloat16).to(tl.float32)
    if HAS_RESIDUAL:
        value += tl.load(R + row * WIDTH + col, col < WIDTH, 0).to(tl.float32)
        tl.store(R + row * WIDTH + col, value, col < WIDTH)
    variance = tl.sum(value * value, 0) / WIDTH
    gamma = tl.load(W + col, col < WIDTH, 0).to(tl.float32) + 1.0
    normalized = (value * tl.rsqrt(variance + EPS) * gamma).to(tl.bfloat16)
    if STORE_BF16:
        tl.store(Y + row * WIDTH + col, normalized, col < WIDTH)
    grouped = tl.reshape(normalized.to(tl.float32), (BLOCK // 128, 128))
    maxima = tl.maximum(tl.max(tl.abs(grouped), 1), 1.000444171950221e-10)
    multiplier = tl.div_rn(448.0, maxima)
    quantized = tl.reshape(grouped * multiplier[:, None], (BLOCK,))
    tl.store(Q + row * WIDTH + col, quantized.to(tl.float8e4nv), col < WIDTH)
    group = tl.arange(0, BLOCK // 128)
    tl.store(S + group * ROWS + row, 1.0 / multiplier, group < WIDTH // 128)


def norm_block_fp8(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    *,
    store_bf16: bool = True,
    specialize_rows: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Gemma norm with block FP8 output and optional BF16 output for mixed projections."""
    rows, width = x.shape
    if width % 128 or x.dtype not in (torch.bfloat16, torch.float32) or not x.is_contiguous():
        raise ValueError("Block FP8 norm requires contiguous BF16/FP32 input with K%128=0")
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device) if store_bf16 else x
    q = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((width // 128, rows), dtype=torch.float32, device=x.device)
    _norm_quantize[(rows,)](
        x,
        residual if residual is not None else x,
        weight,
        y,
        q,
        scales,
        rows,
        width,
        eps,
        residual is not None,
        store_bf16,
        triton.next_power_of_2(width),
        rows if specialize_rows else None,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return y, (q, scales)
