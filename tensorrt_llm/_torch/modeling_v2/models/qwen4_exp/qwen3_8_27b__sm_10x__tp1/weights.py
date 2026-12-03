# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP1 checkpoint operands, with explicit load-time projection concatenation.

FP8 operands retain calibrated activation scales. Concatenating FP8 projections
uses the same common-weight-scale requantization as the built-in Qwen mapper.
NVFP4 projections are concatenated only when their global scales agree.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from torch import nn

from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

from .ops.nvfp4_decode import nvfp4_small_n

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig

PREFIX = "model.language_model."


def projection_for(
    config: ModelConfig, names: tuple[str, ...], rows: tuple[int, ...], columns: int
) -> Projection:
    """Resolve checkpoint quantization, including exclusions, for every operand."""
    configs = dict(config.quant_config_dict or {})
    quant = config.quant_config
    default = quant.quant_algo if quant.quant_algo != QuantAlgo.MIXED_PRECISION else None
    for name in names:
        if quant.is_module_excluded_from_quantization(
            name
        ) or quant.is_module_excluded_from_quantization(name.replace(PREFIX, "model.")):
            configs[name] = QuantConfig()
    return Projection(names, rows, columns, configs, default)


def _tensor(value: torch.Tensor, device: torch.device) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        value = value[...]
    return value.to(device=device)


class Projection(nn.Module):
    """One projection, possibly concatenating several checkpoint row blocks."""

    def __init__(
        self,
        names: tuple[str, ...],
        rows: tuple[int, ...],
        columns: int,
        quant_configs: Mapping[str, object],
        default_algo: str | None = None,
    ) -> None:
        super().__init__()
        self.names, self.rows, self.columns = names, rows, columns
        self.fp8_dispatcher = None
        self.small_n_decode = False
        self.fp32_decode_output = False
        self.fp8_output_gemv = False
        algos = tuple(
            getattr(quant_configs.get(name), "quant_algo", default_algo) for name in names
        )
        if len(set(algos)) != 1:
            raise ValueError(f"Projection {names} has incompatible algorithms {algos}")
        self.algo = algos[0]
        if self.algo not in (None, QuantAlgo.FP8, QuantAlgo.NVFP4, QuantAlgo.FP8_BLOCK_SCALES):
            raise ValueError(f"Unsupported projection algorithm {self.algo} for {names}")
        self.out_features = sum(rows)
        self.in_features = columns
        self.num_embeddings = self.out_features
        self.embedding_dim = columns
        self.tp_size = 1
        self.gather_output = False
        self.vocab_size_padded = self.out_features
        packed = self.algo == QuantAlgo.NVFP4
        dtype = (
            torch.uint8
            if packed
            else (torch.float8_e4m3fn if self.algo is not None else torch.bfloat16)
        )
        self.weight = nn.Parameter(
            torch.empty(self.out_features, columns // 2 if packed else columns, dtype=dtype),
            requires_grad=False,
        )
        if self.algo is not None:
            shape = (
                (self.out_features, columns // 16)
                if packed
                else (
                    ((self.out_features + 127) // 128, (columns + 127) // 128)
                    if self.algo == QuantAlgo.FP8_BLOCK_SCALES
                    else (1,)
                )
            )
            self.weight_scale = nn.Parameter(
                torch.empty(shape, dtype=torch.float32), requires_grad=False
            )
        if self.algo in (QuantAlgo.FP8, QuantAlgo.NVFP4):
            self.input_scale = nn.Parameter(
                torch.empty(1, dtype=torch.float32), requires_grad=False
            )
        if packed:
            self.weight_scale_2 = nn.Parameter(
                torch.empty(1, dtype=torch.float32), requires_grad=False
            )
        self.register_buffer("swiglu_weight", None, persistent=False)
        self.register_buffer("swiglu_scale", None, persistent=False)
        self.register_buffer("alpha", None, persistent=False)
        self.register_buffer("quant_scale", None, persistent=False)

    def load(self, source: Mapping[str, torch.Tensor], consumed: set[str]) -> None:
        """Load every declared source, then form the kernel's weight layout once."""
        device = self.weight.device

        def read(name: str) -> torch.Tensor:
            consumed.add(name)
            if name not in source:
                raise ValueError(f"Missing checkpoint tensor {name}")
            return _tensor(source[name], device)

        codes = [read(name + ".weight") for name in self.names]
        for name, code, rows in zip(self.names, codes, self.rows):
            expected = (rows, self.columns // 2 if self.algo == QuantAlgo.NVFP4 else self.columns)
            if tuple(code.shape) != expected or code.dtype != self.weight.dtype:
                raise ValueError(
                    f"{name}: expected {expected}/{self.weight.dtype}, got {code.shape}/{code.dtype}"
                )
        if self.algo is None:
            self.weight.data.copy_(torch.cat(codes))
        elif self.algo == QuantAlgo.FP8:
            scales = [read(name + ".weight_scale").float().reshape(1) for name in self.names]
            inputs = [read(name + ".input_scale").float().reshape(1) for name in self.names]
            common = torch.stack(scales).amax().reshape(1)
            codes = [
                (code.float() * (scale / common)).to(code.dtype)
                for code, scale in zip(codes, scales)
            ]
            self.weight.data.copy_(torch.cat(codes))
            self.weight_scale.data.copy_(common)
            self.input_scale.data.copy_(torch.stack(inputs).amax().reshape(1))
            self.fp8_output_gemv = (self.out_features, self.columns) == (
                5120,
                6144,
            ) and torch.cuda.get_device_capability(device) == (10, 0)
        elif self.algo == QuantAlgo.NVFP4:
            inputs = [read(name + ".input_scale").float().reshape(1) for name in self.names]
            globals_ = [read(name + ".weight_scale_2").float().reshape(1) for name in self.names]
            if any(not torch.equal(inputs[0], value) for value in inputs[1:]) or any(
                not torch.equal(globals_[0], value) for value in globals_[1:]
            ):
                raise ValueError(f"Concatenating {self.names} would change NVFP4 global scales")
            scales = [read(name + ".weight_scale") for name in self.names]
            self.weight.data.copy_(torch.cat(codes))
            # The checkpoint holds unswizzled scales; the native GEMMs consume R128c4.
            swizzled = torch.ops.trtllm.block_scale_interleave(
                torch.cat(scales).to(torch.float8_e4m3fn).view(torch.uint8)
            )
            self.weight_scale = nn.Parameter(swizzled, requires_grad=False)
            if (self.out_features, self.columns) == (34816, 5120) and (
                torch.cuda.get_device_capability(device) == (10, 0)
            ):
                half = self.out_features // 2
                order = (
                    torch.cat(
                        (
                            torch.arange(half, 2 * half, device=device),
                            torch.arange(half, device=device),
                        )
                    )
                    .view(2, self.out_features // 128, 64)
                    .transpose(0, 1)
                    .contiguous()
                    .view(-1)
                )
                self.swiglu_weight = self.weight[order].contiguous()
                paired_scales = torch.cat(scales)[order].to(torch.float8_e4m3fn).view(torch.uint8)
                self.swiglu_scale = torch.ops.trtllm.block_scale_interleave(paired_scales)
            self.input_scale.data.copy_(inputs[0])
            self.weight_scale_2.data.copy_(globals_[0])
            self.quant_scale = inputs[0].reciprocal()
            self.alpha = inputs[0] * globals_[0]
            self.small_n_decode = (
                device.type == "cuda"
                and torch.cuda.get_device_capability(device) == (10, 0)
                and (self.out_features, self.columns) in ((34816, 5120), (5120, 17408))
            )
        else:
            self.weight.data.copy_(torch.cat(codes))
            self.weight_scale.data.copy_(
                torch.cat([read(name + ".weight_scale_inv").float() for name in self.names])
            )

    def forward(self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Execute using native operators; a tuple is prequantized NVFP4 data/scales."""
        if self.algo == QuantAlgo.NVFP4:
            data, scales = (
                x
                if isinstance(x, tuple)
                else torch.ops.trtllm.fp4_quantize(x, self.quant_scale, 16, False)
            )
            if self.fp32_decode_output and data.shape[0] <= 64:
                from .ops.nvfp4_split_down import nvfp4_split_down

                return nvfp4_split_down(
                    data.view(torch.uint8),
                    self.weight,
                    scales.view(torch.uint8),
                    self.weight_scale,
                    self.alpha,
                )
            if self.small_n_decode and data.shape[0] <= 16:
                return nvfp4_small_n(
                    data.view(torch.uint8),
                    self.weight,
                    scales.view(torch.uint8),
                    self.weight_scale,
                    self.alpha,
                )
            return torch.ops.trtllm.nvfp4_gemm(
                data.view(torch.uint8),
                self.weight,
                scales.view(torch.uint8),
                self.weight_scale,
                self.alpha,
                torch.bfloat16,
            )
        if isinstance(x, tuple):
            raise TypeError("Only an NVFP4 projection accepts packed input")
        if self.algo == QuantAlgo.FP8:
            if self.fp8_output_gemv and x.shape[0] == 1:
                if x.dtype != torch.float8_e4m3fn:
                    x, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                        x, self.input_scale
                    )
                return torch.ops.trtllm.cuda_scaled_mm(
                    x, self.weight.t(), self.input_scale, self.weight_scale, None, torch.bfloat16
                )
            if self.fp8_dispatcher is not None and x.shape[0] <= 32:
                result = self.fp8_dispatcher.apply_fp8(
                    x, self.weight, self.weight_scale, self.input_scale, torch.bfloat16
                )
                if result is not None:
                    return result
            if x.dtype != torch.float8_e4m3fn:
                x, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, self.input_scale)
            return torch.ops.trtllm.cublas_scaled_mm(
                x, self.weight.t(), self.input_scale, self.weight_scale, None, torch.bfloat16
            )
        if self.algo == QuantAlgo.FP8_BLOCK_SCALES:
            data, scales = torch.ops.trtllm.fp8_quantize_1x128(x)
            return torch.ops.trtllm.fp8_block_scaling_gemm(
                data, self.weight, scales, self.weight_scale
            )
        if self.fp8_dispatcher is not None and x.shape[0] <= 32:
            result = self.fp8_dispatcher.apply(self, x, self.weight, None)
            if result is not None:
                return result
        return torch.ops.trtllm.cublas_mm(x, self.weight.t(), None, torch.bfloat16)


def load_tensor(
    parameter: torch.Tensor,
    source: Mapping[str, torch.Tensor],
    name: str,
    consumed: set[str],
) -> None:
    """Load one dense checkpoint tensor without changing its norm convention."""
    if name not in source:
        raise ValueError(f"Missing checkpoint tensor {name}")
    value = _tensor(source[name], parameter.device)
    if value.shape != parameter.shape:
        raise ValueError(f"{name}: expected {parameter.shape}, got {value.shape}")
    parameter.data.copy_(value)
    consumed.add(name)
