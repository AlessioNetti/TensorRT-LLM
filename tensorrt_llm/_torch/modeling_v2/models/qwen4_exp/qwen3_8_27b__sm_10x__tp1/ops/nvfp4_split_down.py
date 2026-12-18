# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 MLP down projection with FP32 split-K reduction."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch

from tensorrt_llm._torch.kernels.blackwell.dense_blockscaled_gemm_persistent import (
    Sm100BlockScaledPersistentDenseGemmKernel,
)
from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.utils import fp4_scale_infer_shape

_compiled = {}
_K_TILE = 256


def split_down_tactics(out_features: int, in_features: int) -> list[int]:
    """Return split counts that give each slice at least one full K tile."""
    if out_features <= 0 or out_features % 128 or in_features % _K_TILE:
        return []
    return [split for split in (2, 4) if split * _K_TILE <= in_features]


def _split_gemm(
    data: torch.Tensor,
    weight: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    alpha: torch.Tensor,
    split: int = 2,
) -> torch.Tensor:
    m, khalf = data.shape
    n = weight.shape[0]
    k = 2 * khalf
    out = torch.zeros((m, n), device="cuda", dtype=torch.float32)
    tile = (128, 16 if m <= 16 else 64)
    key = (data.device.index, tile, split)
    if key not in _compiled:
        gemm = Sm100BlockScaledPersistentDenseGemmKernel(16, tile, (1, 1), False, split_k=split)

        def pointer(t: torch.Tensor, dtype: type[cutlass.Numeric], align: int) -> cute.Pointer:
            return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)

        hardware = cutlass.utils.HardwareInfo()
        clusters = hardware.get_max_active_clusters(1)
        _compiled[key] = cute.compile(
            gemm.wrapper,
            n,
            m,
            k,
            n // 128,
            1,
            k // 64,
            1,
            pointer(weight, cutlass.Float4E2M1FN, 32),
            pointer(data, cutlass.Float4E2M1FN, 32),
            pointer(sb, cutlass.Float8E4M3FN, 16),
            pointer(sa, cutlass.Float8E4M3FN, 16),
            pointer(out, cutlass.Float32, 16),
            cute.runtime.from_dlpack(alpha),
            clusters,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            True,
            options="--opt-level 2 --enable-tvm-ffi",
        )
    _compiled[key](
        n,
        m,
        k,
        n // 128,
        1,
        k // 64,
        weight.data_ptr(),
        data.data_ptr(),
        sb.data_ptr(),
        sa.data_ptr(),
        out.data_ptr(),
        alpha,
    )
    return out


class Nvfp4SplitDown(OpWrapper):
    """Return FP32 partials reduced in FP32; the next input norm rounds to BF16."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = tuple(
        Cell(why="NVFP4 down projection decode", spec=dict(rows=rows)) for rows in (1, 16, 64)
    )

    def __call__(
        self,
        data: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        from .nvfp4_mlp import nvfp4_down

        return nvfp4_down([data, weight, scales, weight_scale, alpha])

    def reference(
        self,
        data: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

        a = nvfp4_gemm._dequantize(data, scales)
        b = nvfp4_gemm._dequantize(weight, weight_scale)
        return (a @ b.T) * alpha.float()

    def is_valid(
        self,
        data: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
    ) -> None:
        assert data.ndim == 2 and 0 < data.shape[0] <= 64
        assert weight.ndim == 2 and weight.shape[1] == data.shape[1]
        assert split_down_tactics(weight.shape[0], 2 * weight.shape[1])
        assert all(
            value.dtype == torch.uint8 and value.is_contiguous()
            for value in (data, weight, scales, weight_scale)
        )
        assert scales.numel() == fp4_scale_infer_shape([list(data.shape)])
        assert weight_scale.numel() == fp4_scale_infer_shape([list(weight.shape)])
        assert alpha.dtype == torch.float32 and alpha.numel() == 1


nvfp4_split_down = Nvfp4SplitDown()
