# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode-only native NVFP4 GEMMs with narrower swapped MMA tiles."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class Nvfp4SmallN(OpWrapper):
    """Use one swapped N tile; padded request columns never need a scale offset."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = tuple(
        Cell(why="NVFP4 MLP decode", spec=dict(rows=rows, down=down))
        for rows in (1, 16)
        for down in (False, True)
    )

    def __call__(
        self,
        data: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVFP4BlackwellRunner

        if weight.shape[0] == 5120:
            tile, cluster = (128, 16), (1, 1)
        elif data.shape[0] == 1:
            tile, cluster = (256, 16), (2, 1)
        else:
            tile, cluster = (128, 32), (1, 1)
        runner = CuteDSLNVFP4BlackwellRunner(torch.bfloat16)
        return runner(
            [data, weight, scales, weight_scale, alpha], tactic=(tile, cluster, True, False)
        )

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
        # The native CuTe epilogue narrows the accumulator before applying alpha.
        acc = (a @ b.T).to(torch.bfloat16)
        return (acc.float() * alpha.float()).to(torch.bfloat16)

    def is_valid(
        self,
        data: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
    ) -> None:
        assert data.ndim == weight.ndim == 2 and 0 < data.shape[0] <= 16
        assert tuple(weight.shape) in ((34816, 2560), (5120, 8704))
        assert data.shape[1] == weight.shape[1]
        assert data.dtype == weight.dtype == scales.dtype == weight_scale.dtype == torch.uint8
        assert all(value.is_contiguous() for value in (data, weight, scales, weight_scale))
        assert scales.numel() == 128 * data.shape[1] // 8
        assert weight_scale.numel() == weight.shape[0] * weight.shape[1] // 8
        assert alpha.dtype == torch.float32 and alpha.numel() == 1


nvfp4_small_n = Nvfp4SmallN()
