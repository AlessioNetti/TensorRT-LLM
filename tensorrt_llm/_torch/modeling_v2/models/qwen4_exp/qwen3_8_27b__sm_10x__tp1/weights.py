# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint operands with explicit load-time projection concatenation.

FP8 operands retain calibrated activation scales. Concatenating FP8 projections
uses the same common-weight-scale requantization as the built-in Qwen mapper.
Mixed formats and incompatible NVFP4 scales execute as separate projections,
preserving the checkpoint's packed operands and calibration scales.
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
    config: ModelConfig,
    names: tuple[str, ...],
    rows: tuple[int, ...],
    columns: int,
    *,
    preserve_fp8_scales: bool = False,
) -> Projection:
    """Resolve checkpoint quantization, including exclusions, for every operand."""
    configs = dict(config.quant_config_dict or {})
    quant = config.quant_config
    default = quant.quant_algo if quant.quant_algo != QuantAlgo.MIXED_PRECISION else None
    for name in names:
        runtime_name = name.replace(PREFIX, "model.")
        aliases = {name, runtime_name, runtime_name.replace(".mlp.", ".mlp.mlp.")}
        # The Qwen wrapper normalizes exclusions before selecting this target.
        # Its fused A/B name applies to both checkpoint operands here. Packed
        # QKV/Z exclusions also encode a TP loading fallback; those operands
        # retain their checkpoint names so the loader can pack them.
        stem, _, projection = runtime_name.rpartition(".")
        if projection in ("in_proj_a", "in_proj_b"):
            aliases.add(stem + ".in_proj_ba")
        if any(quant.is_module_excluded_from_quantization(alias) for alias in aliases):
            configs[name] = QuantConfig()
    return Projection(
        names, rows, columns, configs, default, preserve_fp8_scales=preserve_fp8_scales
    )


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
        *,
        preserve_fp8_scales: bool = False,
    ) -> None:
        super().__init__()
        self.names, self.rows, self.columns = names, rows, columns
        self.fp8_dispatcher = None
        self.small_n_decode = False
        self.fp32_decode_output = False
        self.fp8_output_gemv = False
        self.use_fp8_block_decode = False
        self.register_buffer("fp8_decode_weight", None, persistent=False)
        self.register_buffer("fp8_decode_scale", None, persistent=False)
        algos = tuple(
            getattr(quant_configs.get(name), "quant_algo", default_algo) for name in names
        )
        if not names or len(names) != len(rows):
            raise ValueError("Projection names and row counts must be nonempty and aligned")
        for algo in algos:
            if algo not in (None, QuantAlgo.FP8, QuantAlgo.NVFP4, QuantAlgo.FP8_BLOCK_SCALES):
                raise ValueError(f"Unsupported projection algorithm {algo} for {names}")
        self.algos = algos
        self.preserve_fp8_scales = preserve_fp8_scales
        self.parts = nn.ModuleList()
        self.algo = algos[0] if len(set(algos)) == 1 else QuantAlgo.MIXED_PRECISION
        self.out_features = sum(rows)
        self.in_features = columns
        self.num_embeddings = self.out_features
        self.embedding_dim = columns
        self.tp_size = 1
        self.gather_output = False
        self.vocab_size_padded = self.out_features
        self.register_buffer("swiglu_weight", None, persistent=False)
        self.register_buffer("swiglu_scale", None, persistent=False)
        self.register_buffer("alpha", None, persistent=False)
        self.register_buffer("quant_scale", None, persistent=False)
        if self.algo == QuantAlgo.MIXED_PRECISION:
            self._split()
            return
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

    def _split(self, device: torch.device | None = None) -> None:
        """Keep independent operands when one GEMM cannot preserve their scales."""
        self.algo = QuantAlgo.MIXED_PRECISION
        for field in ("weight", "weight_scale", "input_scale", "weight_scale_2"):
            self.register_parameter(field, None)
        self.swiglu_weight = self.swiglu_scale = self.alpha = self.quant_scale = None
        self.fp8_output_gemv = self.small_n_decode = False
        for name, rows, algo in zip(self.names, self.rows, self.algos):
            part = Projection((name,), (rows,), self.columns, {}, algo)
            if device is not None:
                part.to(device=device)
            part.fp8_dispatcher = self.fp8_dispatcher
            self.parts.append(part)

    def load(self, source: Mapping[str, torch.Tensor], consumed: set[str]) -> None:
        """Load every declared source, then form the kernel's weight layout once."""
        if self.parts:
            for part in self.parts:
                part.load(source, consumed)
            return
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
            if self.preserve_fp8_scales and (
                any(not torch.equal(scales[0], value) for value in scales[1:])
                or any(not torch.equal(inputs[0], value) for value in inputs[1:])
            ):
                self._split(device)
                self.load(source, consumed)
                return
            common = torch.stack(scales).amax().reshape(1)
            codes = [
                (code.float() * (scale / common)).to(code.dtype)
                for code, scale in zip(codes, scales)
            ]
            self.weight.data.copy_(torch.cat(codes))
            self.weight_scale.data.copy_(common)
            self.input_scale.data.copy_(torch.stack(inputs).amax().reshape(1))
            self.fp8_output_gemv = (
                (self.out_features, self.columns)
                == (
                    5120,
                    6144,
                )
                and device.type == "cuda"
                and torch.cuda.get_device_capability(device) in ((10, 0), (10, 3), (10, 7))
            )
        elif self.algo == QuantAlgo.NVFP4:
            inputs = [read(name + ".input_scale").float().reshape(1) for name in self.names]
            globals_ = [read(name + ".weight_scale_2").float().reshape(1) for name in self.names]
            if any(not torch.equal(inputs[0], value) for value in inputs[1:]) or any(
                not torch.equal(globals_[0], value) for value in globals_[1:]
            ):
                self._split(device)
                self.load(source, consumed)
                return
            scales = [read(name + ".weight_scale") for name in self.names]
            self.weight.data.copy_(torch.cat(codes))
            # The checkpoint holds unswizzled scales; the native GEMMs consume R128c4.
            swizzled = torch.ops.trtllm.block_scale_interleave(
                torch.cat(scales).to(torch.float8_e4m3fn).view(torch.uint8)
            )
            self.weight_scale = nn.Parameter(swizzled, requires_grad=False)
            if (
                len(self.names) == 2
                and self.names[0].endswith("mlp.gate_proj")
                and self.names[1].endswith("mlp.up_proj")
                and self.rows[0] == self.rows[1]
                and self.rows[0] % 64 == 0
                and torch.cuda.get_device_capability(device) in ((10, 0), (10, 3), (10, 7))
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
                and torch.cuda.get_device_capability(device) in ((10, 0), (10, 3), (10, 7))
                and (self.out_features, self.columns) in ((34816, 5120), (5120, 17408))
            )
        else:
            self.weight.data.copy_(torch.cat(codes))
            self.weight_scale.data.copy_(
                torch.cat([read(name + ".weight_scale_inv").float() for name in self.names])
            )
        if self.use_fp8_block_decode and self.algo == QuantAlgo.FP8_BLOCK_SCALES:
            self._prepare_fp8_block_decode()

    def _prepare_fp8_block_decode(self) -> None:
        """Prepare the MXFP8 alternative while retaining the checkpoint's native operands."""
        from tensorrt_llm._torch.cute_dsl_utils import (
            IS_CUTLASS_DSL_AVAILABLE,
            IS_CUTLASS_DSL_RUBIN_AVAILABLE,
        )
        from tensorrt_llm._utils import get_sm_version, is_sm_100f
        from tensorrt_llm.quantization.utils.fp8_utils import (
            resmooth_to_fp8_e8m0,
            transform_sf_into_required_layout,
        )

        sm = get_sm_version()
        if not IS_CUTLASS_DSL_AVAILABLE or not is_sm_100f(sm):
            return
        if sm == 107 and not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
            return
        from tensorrt_llm._torch.kernels.blackwell import fp8_block_scale_low_m_gemm as lowm

        if self.out_features % lowm.N_ALIGN or self.columns % lowm.CTA_K:
            return
        weight, scale = resmooth_to_fp8_e8m0(self.weight.clone(), self.weight_scale.clone())
        self.fp8_decode_weight = weight
        self.fp8_decode_scale = transform_sf_into_required_layout(
            scale, mn=self.out_features, k=self.columns, recipe=(1, 128, 128)
        )

    def forward_swiglu(
        self, gate_up: torch.Tensor, *, specialize_rows: bool = False
    ) -> torch.Tensor:
        """Select the down-projection handoff with activation cost included in tuning."""
        from .ops.fp8_fusions import swiglu_block_fp8

        if self.fp8_decode_weight is not None:
            from .ops.fp8_decode import block_fp8_decode

            return block_fp8_decode(
                gate_up,
                self.weight,
                self.weight_scale,
                self.fp8_decode_weight,
                self.fp8_decode_scale,
                swiglu=True,
                specialize_rows=specialize_rows,
            )
        return self(swiglu_block_fp8(gate_up, specialize_rows=specialize_rows))

    def forward(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        *,
        mapping_lm_head_tp: object = None,
        is_spec_decoding_head: bool = False,
    ) -> torch.Tensor:
        """Run native GEMMs, including stock speculative LM-head calls at TP1.

        A tuple contains prequantized NVFP4 or block-FP8 data/scales. Speculative heads use
        the same local full-vocabulary projection as target logits at TP1.
        """
        if mapping_lm_head_tp is not None:
            raise ValueError("The dense TP1 projection does not support an LM-head TP mapping")
        if self.parts:
            if isinstance(x, tuple) or x.dtype == torch.float8_e4m3fn:
                raise TypeError("Independent projections require unquantized activations")
            return torch.cat([part(x) for part in self.parts], dim=-1)
        if self.algo == QuantAlgo.NVFP4:
            data, scales = (
                x
                if isinstance(x, tuple)
                else torch.ops.trtllm.fp4_quantize(x, self.quant_scale, 16, False)
            )
            if self.fp32_decode_output and data.shape[0] > 64:
                from tensorrt_llm._torch.autotuner import AutoTuner

                if AutoTuner.get().is_tuning_mode:
                    from .ops.nvfp4_mlp import nvfp4_down

                    nvfp4_down(
                        [
                            data.view(torch.uint8),
                            self.weight,
                            scales.view(torch.uint8),
                            self.weight_scale,
                            self.alpha,
                        ],
                        tune_only=True,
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
        if self.algo == QuantAlgo.FP8_BLOCK_SCALES:
            if not isinstance(x, tuple) and self.fp8_decode_weight is not None:
                from .ops.fp8_decode import block_fp8_decode

                return block_fp8_decode(
                    x,
                    self.weight,
                    self.weight_scale,
                    self.fp8_decode_weight,
                    self.fp8_decode_scale,
                )
            data, scales = x if isinstance(x, tuple) else torch.ops.trtllm.fp8_quantize_1x128(x)
            return torch.ops.trtllm.fp8_block_scaling_gemm(
                data, self.weight, scales, self.weight_scale
            )
        if isinstance(x, tuple):
            raise TypeError("Packed input requires NVFP4 or block-scaled FP8")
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


def load_kv_scale(
    parameter: torch.Tensor,
    source: Mapping[str, torch.Tensor],
    prefix: str,
    consumed: set[str],
) -> None:
    """Load legacy or separate K/V calibration into the shared FP8 cache scale."""
    legacy = prefix + "kv_cache_scaling_factor"
    keys = (prefix + "k_proj.k_scale", prefix + "v_proj.v_scale")
    present = tuple(key in source for key in keys)
    if any(present) and not all(present):
        raise ValueError(f"K and V cache scales must be loaded together: {prefix}")
    names = ([legacy] if legacy in source else []) + (list(keys) if all(present) else [])
    values = [_tensor(source[name], parameter.device).float().reshape(()) for name in names]
    if values:
        scales = torch.stack(values)
        if not bool((torch.isfinite(scales) & (scales > 0)).all()):
            raise ValueError(f"KV cache scales must be finite and positive: {prefix}")
        parameter.data.copy_(scales.amax().reshape_as(parameter))
        consumed.update(names)
    else:
        parameter.data.fill_(1)
