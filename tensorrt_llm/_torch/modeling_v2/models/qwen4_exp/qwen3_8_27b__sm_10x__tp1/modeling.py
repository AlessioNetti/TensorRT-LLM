# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in dense Qwen3.8-27B TP1 performance prototype using existing kernels.

Every layer's weights and the cache manager's state remain explicit. Prefill
uses fused convolution/preprocessing and an indexed FlashInfer scan; decode
uses FlashInfer for BF16 state and the family recurrence for FP32 state. SiLU gating is kept
separate: the family's fused decode norm implements a different, sigmoid gate.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from flashinfer.gdn_kernels.gdn_decode_bf16_state import gated_delta_rule as flashinfer_gdn_decode
from torch import nn

from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.attention.kernels.fused_qk_norm_rope_gate import (
    fused_qkv_gemma_rmsnorm_rope_gate,
    fused_sigmoid_mul_fp8,
)
from tensorrt_llm._torch.autotuner import AutoTuner, DynamicTensorSpec
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2 import disable_v2_by_default
from tensorrt_llm._torch.modeling_v2.catalog.attention.fused_qk_norm_rope import fused_qk_norm_rope
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import DecoderModel
from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNMambaMetadata
from tensorrt_llm._torch.modules.low_m_gemm import LowMGemmDispatcher
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel_deferred_join
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.recurrent_state_spec import recurrent_state_spec_from_mamba_params
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

from ..ops.activation.fused_sigmoid_mul_inplace import fused_sigmoid_mul_inplace
from ..ops.gemm.qwen27b_mixed_in_proj import qwen27b_mixed_in_proj
from ..ops.norm.rms_norm_gated_token_major import rms_norm_gated_token_major
from ..ops.ssm.causal_conv1d_update import causal_conv1d_update
from ..ops.ssm.flashinfer_chunk_gated_delta_rule import flashinfer_chunk_gated_delta_rule
from ..ops.ssm.gdn_decode_rows_gated_norm import gdn_decode_rows
from ..ops.ssm.gdn_prefill_conv_post import gdn_prefill_conv_post
from .ops.fp8_fusions import norm_block_fp8
from .ops.input_norm import gemma_norm_dual
from .speculative import Dense27BSpeculativeGDN
from .weights import PREFIX, Projection, load_kv_scale, load_tensor, projection_for


def _projection_bucket(rows: int) -> int:
    return 1 if rows == 1 else (16 if rows <= 16 else 32)


def _parameter(*shape: int, dtype: torch.dtype = torch.bfloat16) -> nn.Parameter:
    return nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)


class DenseBlock(nn.Module):
    """Rank-local weights and kernels for one dense hybrid layer."""

    def __init__(self, config: ModelConfig, index: int, *, tp_size: int = 1) -> None:
        super().__init__()
        text = config.pretrained_config
        h, inter = text.hidden_size, text.intermediate_size // tp_size
        self.index, self.eps = index, text.rms_norm_eps
        self.linear = text.layer_types[index] == "linear_attention"
        self.prefix = f"{PREFIX}layers.{index}."

        def projection(
            names: tuple[str, ...],
            rows: tuple[int, ...],
            cols: int,
            *,
            preserve_fp8_scales: bool = False,
        ) -> Projection:
            return projection_for(
                config,
                tuple(self.prefix + name for name in names),
                rows,
                cols,
                preserve_fp8_scales=preserve_fp8_scales,
            )

        self.input_norm = _parameter(h)
        self.post_norm = _parameter(h)
        self.register_buffer("post_multiplier", None, persistent=False)
        self.gate_up = projection(("mlp.gate_proj", "mlp.up_proj"), (inter, inter), h)
        self.down = projection(("mlp.down_proj",), (h,), inter)
        if self.linear:
            self.hk = text.linear_num_key_heads // tp_size
            self.hv = text.linear_num_value_heads // tp_size
            self.dk, self.dv = text.linear_key_head_dim, text.linear_value_head_dim
            self.conv_width = 2 * self.hk * self.dk + self.hv * self.dv
            self.qkvz = projection(
                ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
                (self.conv_width, self.hv * self.dv),
                h,
            )
            self.ab = projection(
                ("linear_attn.in_proj_a", "linear_attn.in_proj_b"),
                (self.hv, self.hv),
                h,
                preserve_fp8_scales=True,
            )
            self.output = projection(("linear_attn.out_proj",), (h,), self.hv * self.dv)
            self.conv_weight = _parameter(self.conv_width, 1, text.linear_conv_kernel_dim)
            self.a_log = _parameter(self.hv, dtype=torch.float32)
            self.dt_bias = _parameter(self.hv, dtype=torch.float32)
            self.gated_norm = _parameter(self.dv)
            self.speculative_core = (
                Dense27BSpeculativeGDN(config, self, tp_size=tp_size)
                if getattr(config, "spec_config", None) is not None
                else None
            )
        else:
            self.hq, self.hkv, self.dim = (
                text.num_attention_heads // tp_size,
                text.num_key_value_heads // tp_size,
                text.head_dim,
            )
            self.q_width = self.hq * self.dim
            self.backend = create_attention(
                "TRTLLM",
                index,
                self.hq,
                self.dim,
                self.hkv,
                quant_config=QuantConfig(
                    kv_cache_quant_algo=config.quant_config.kv_cache_quant_algo
                ),
                dtype=torch.bfloat16,
            )
            self.qkv = projection(
                ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
                (2 * self.q_width, self.hkv * self.dim, self.hkv * self.dim),
                h,
            )
            self.output = projection(("self_attn.o_proj",), (h,), self.q_width)
            self.q_norm, self.k_norm = _parameter(self.dim), _parameter(self.dim)
            self.kv_scale = _parameter(dtype=torch.float32)
            self.register_buffer("kv_orig_quant", None, persistent=False)
            self.register_buffer("kv_quant_orig", None, persistent=False)
        self.down.use_fp8_block_decode = self.down.algo == QuantAlgo.FP8_BLOCK_SCALES
        self.output.use_fp8_block_decode = self.output.algo == QuantAlgo.FP8_BLOCK_SCALES

    def load(self, source: Mapping[str, torch.Tensor], consumed: set[str]) -> None:
        for module in self.children():
            if isinstance(module, Projection):
                module.load(source, consumed)
        for field, key in (
            (self.input_norm, "input_layernorm.weight"),
            (self.post_norm, "post_attention_layernorm.weight"),
        ):
            load_tensor(field, source, self.prefix + key, consumed)
        self.post_multiplier = (self.post_norm.float() + 1).to(self.post_norm.dtype)
        if self.linear:
            for field, key in (
                (self.conv_weight, "conv1d.weight"),
                (self.a_log, "A_log"),
                (self.dt_bias, "dt_bias"),
                (self.gated_norm, "norm.weight"),
            ):
                load_tensor(field, source, self.prefix + "linear_attn." + key, consumed)
            if self.speculative_core is not None:
                self.speculative_core.bind_weights(self)
        else:
            load_tensor(self.q_norm, source, self.prefix + "self_attn.q_norm.weight", consumed)
            load_tensor(self.k_norm, source, self.prefix + "self_attn.k_norm.weight", consumed)
            load_kv_scale(self.kv_scale, source, self.prefix + "self_attn.", consumed)
            self.kv_quant_orig = self.kv_scale.reshape(1)
            self.kv_orig_quant = self.kv_quant_orig.reciprocal()

    def mlp(
        self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor], *, decode_only: bool = False
    ) -> torch.Tensor:
        if (
            isinstance(x, tuple)
            and self.gate_up.swiglu_weight is not None
            and self.down.algo == QuantAlgo.NVFP4
            and (32 < x[0].shape[0] <= 256 or AutoTuner.get().is_tuning_mode)
        ):
            from .ops.nvfp4_mlp import nvfp4_gate_up

            packed = nvfp4_gate_up(
                [
                    x[0].view(torch.uint8),
                    self.gate_up.swiglu_weight,
                    x[1].view(torch.uint8),
                    self.gate_up.swiglu_scale,
                    self.gate_up.alpha,
                    self.down.quant_scale,
                ],
                tune_only=not 32 < x[0].shape[0] <= 256,
            )
            if packed is not None:
                return self.down(packed)
        gate_up = self.gate_up(x)
        if self.down.algo == QuantAlgo.NVFP4:
            packed = torch.ops.trtllm.swiglu_nvfp4_quantize(gate_up, self.down.quant_scale)
            return self.down(packed)
        if self.down.algo == QuantAlgo.FP8_BLOCK_SCALES:
            return self.down.forward_swiglu(gate_up, specialize_rows=decode_only)
        return self.down(torch.ops.trtllm.flashinfer_silu_and_mul(gate_up))

    def decode_recurrent(self, projected, pool, slots, output, gates=None):
        if gates is None:
            gates = projected[:, -2 * self.hv :]
        if pool.dtype != torch.bfloat16:
            width = 2 * self.hk * self.dk + 2 * self.hv * self.dv
            if projected.shape[1] == width:
                projected = torch.cat((projected, gates), dim=-1)
            return gdn_decode_rows(
                projected, pool, slots, self.a_log, self.dt_bias, self.hk, self.dk, output
            )
        rows = projected.shape[0]
        key_width = self.hk * self.dk
        value_width = self.hv * self.dv
        assert slots.data_ptr() % 32 == 0
        flashinfer_gdn_decode(
            A_log=self.a_log,
            a=gates[:, : self.hv].view(rows, 1, self.hv),
            dt_bias=self.dt_bias,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=projected[:, :key_width].view(rows, 1, self.hk, self.dk),
            k=projected[:, key_width : 2 * key_width].view(rows, 1, self.hk, self.dk),
            v=projected[:, 2 * key_width : 2 * key_width + value_width].view(
                rows, 1, self.hv, self.dv
            ),
            b=gates[:, self.hv :].view(rows, 1, self.hv),
            initial_state_source=pool,
            initial_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
            scale=self.dk**-0.5,
            output=output.view(rows, 1, self.hv, self.dv),
        )
        return output

    def gdn(
        self,
        x: torch.Tensor,
        md: object,
        step: tuple,
        cache: object,
        quantized: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
        spec_metadata: SpecMetadata | None = None,
    ) -> torch.Tensor:
        nctx, npre, live, slots, initial, qsl, qsl_long = step
        projected = None
        projection_join = None
        if (
            quantized is None
            and x.shape[0] <= 32
            and self.qkvz.algo == QuantAlgo.FP8
            and self.ab.algo is None
        ):
            dispatcher = getattr(self, "fp8_dispatcher", None)
            tactic = None
            if dispatcher is not None:
                if AutoTuner.get().is_tuning_mode:
                    dispatcher.apply_fp8(
                        x,
                        self.qkvz.weight,
                        self.qkvz.weight_scale,
                        self.qkvz.input_scale,
                        torch.bfloat16,
                    )
                tactic = dispatcher.warp_mma_tactic(
                    x.shape[0],
                    self.qkvz.weight,
                    self.qkvz.weight_scale,
                    self.qkvz.input_scale,
                    quantize=True,
                )
            if tactic is not None:
                projected = qwen27b_mixed_in_proj(
                    x,
                    self.qkvz.weight,
                    self.ab.weight,
                    self.qkvz.input_scale,
                    self.qkvz.weight_scale,
                    tactic=tactic,
                )
        if projected is None:
            events = getattr(self, "projection_events", (None, None))
            projected, gates, projection_join = maybe_execute_in_parallel_deferred_join(
                lambda: self.qkvz(quantized if quantized is not None else x),
                lambda: self.ab(x),
                events[0],
                events[1],
                getattr(self, "projection_stream", None),
                disable_on_compile=True,
            )
        else:
            gates = projected[:, -2 * self.hv :]
        output = x.new_empty((x.shape[0], self.hv * self.dv))
        if self.speculative_core is not None:
            if projection_join is not None:
                projection_join.wait()
                projection_join = None
            self.speculative_core.forward_core(
                projected[:live, : self.conv_width],
                gates[:live, : self.hv],
                gates[:live, self.hv :],
                md,
                md.mamba_metadata,
                spec_metadata=spec_metadata,
                output=output[:live].view(1, live, self.hv, self.dv),
            )
        elif npre:
            if projection_join is not None:
                projection_join.wait()
                projection_join = None
            query, key, value, gate, beta = gdn_prefill_conv_post(
                projected[:npre, : self.conv_width],
                self.conv_weight.squeeze(1),
                cache.conv,
                qsl[: nctx + 1],
                slots[:nctx],
                initial[:nctx],
                gates[:npre, : self.hv],
                gates[:npre, self.hv :],
                self.a_log,
                self.dt_bias,
                self.hk,
                self.dk,
                self.hv,
                self.dv,
                linear_gate=True,
            )
            flashinfer_chunk_gated_delta_rule(
                query,
                key,
                value,
                gate,
                beta,
                initial_state=cache.temporal,
                initial_state_indices=slots[:nctx],
                inplace_indexed_state_update=True,
                cu_seqlens=qsl_long[: nctx + 1],
                head_first=False,
                use_qk_l2norm_in_kernel=False,
                output_final_state=False,
                output=output[:npre].view(1, npre, self.hv, self.dv),
                has_initial_state=initial[:nctx],
                linear_gate=True,
            )
        if self.speculative_core is None and live > npre:
            decode = projected[npre:live]
            causal_conv1d_update(
                x=decode[:, : self.conv_width],
                conv_state=cache.conv,
                weight=self.conv_weight.squeeze(1),
                bias=None,
                silu_activation=True,
                cache_seqlens=None,
                conv_state_indices=slots[nctx:],
                pad_slot_id=-1,
            )
        # Convolution consumes only qkv; join the a/b stream at its first reader.
        if projection_join is not None:
            projection_join.wait()
        if self.speculative_core is None and live > npre:
            decode_slots = (
                md.mamba_metadata.state_indices_decode[: live - npre]
                if nctx and md is not None
                else slots[nctx:]
            )
            self.decode_recurrent(
                decode, cache.temporal, decode_slots, output[npre:live], gates[npre:live]
            )
        if live < output.shape[0]:
            output[live:].zero_()
        z = projected[:, self.conv_width : self.conv_width + self.hv * self.dv].view(
            -1, self.hv, self.dv
        )
        normalized = rms_norm_gated_token_major(
            output.view(-1, self.dv),
            z,
            self.gated_norm,
            self.eps,
            fp8_scale=self.output.input_scale if self.output.algo == QuantAlgo.FP8 else None,
            gate_activation="silu",
        ).view(x.shape[0], -1)
        return self.output(normalized)

    def attention(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        md: object,
        cos_sin: torch.Tensor,
        quantized: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if md.num_tokens != x.shape[0]:
            return self.attention_padded(x, positions, md, quantized)
        qkv, gate = fused_qkv_gemma_rmsnorm_rope_gate(
            self.qkv(quantized if quantized is not None else x),
            self.q_norm,
            self.k_norm,
            cos_sin,
            positions,
            self.eps,
            self.hq,
            self.hkv,
            self.dim,
            64,
        )
        output = x.new_empty((x.shape[0], self.q_width))
        self.backend.forward(
            qkv,
            None,
            None,
            md,
            forward_args=AttentionForwardArgs(
                output=output,
                kv_scale_orig_quant=self.kv_orig_quant,
                kv_scale_quant_orig=self.kv_quant_orig,
            ),
        )
        if self.output.algo == QuantAlgo.FP8:
            return self.output(fused_sigmoid_mul_fp8(output, gate, self.output.input_scale))
        fused_sigmoid_mul_inplace(output, gate)
        return self.output(output)

    def attention_padded(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        md: object,
        quantized: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        combined = self.qkv(quantized if quantized is not None else x)
        q_gate, kv = combined[:, : 2 * self.q_width], combined[:, 2 * self.q_width :]
        # HF stores q and its gate interleaved by head.
        q_gate = q_gate.view(-1, self.hq, 2 * self.dim)
        q, gate = q_gate.split(self.dim, dim=-1)
        qkv = torch.cat((q.reshape(x.shape[0], -1), kv), dim=-1)
        fused_qk_norm_rope(
            qkv[: md.num_tokens],
            self.hq,
            self.hkv,
            self.hkv,
            self.dim,
            64,
            self.eps,
            self.q_norm,
            self.k_norm,
            10000000.0,
            True,
            positions,
            use_gemma=True,
        )
        output = x.new_empty((x.shape[0], self.q_width))
        self.backend.forward(
            qkv[: md.num_tokens],
            None,
            None,
            md,
            forward_args=AttentionForwardArgs(
                output=output[: md.num_tokens],
                kv_scale_orig_quant=self.kv_orig_quant,
                kv_scale_quant_orig=self.kv_quant_orig,
            ),
        )
        if md.num_tokens < output.shape[0]:
            output[md.num_tokens :].zero_()
        # The existing gate op fuses sigmoid and multiplication; the model's
        # full-attention output gate is sigmoid (GDN's separate gate is SiLU).
        fused_sigmoid_mul_inplace(output, gate)
        return self.output(output)


class Dense27BCore(DecoderModel):
    """The dense decoder and its state bindings."""

    mamba_metadata_cls = GDNMambaMetadata

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        text = model_config.pretrained_config
        self.embed_tokens = nn.Embedding(
            text.vocab_size,
            text.hidden_size,
            _weight=_parameter(text.vocab_size, text.hidden_size),
            _freeze=True,
        )
        self.final_norm = _parameter(text.hidden_size)
        self.layers = nn.ModuleList(
            self._make_block(model_config, i) for i in range(text.num_hidden_layers)
        )
        self.reduce_output = self._make_reduction(model_config)
        self.register_buffer("cos_sin", None, persistent=False)
        self.fp8_dispatcher = LowMGemmDispatcher()
        self.fp8_dispatcher.prepare(self, force=True)
        self.fp8_dispatcher._tuning_config.dynamic_tensor_specs = (
            DynamicTensorSpec(
                input_idx=0,
                dim_idx=0,
                gen_tuning_buckets=(1, 16, 32),
                map_to_tuning_buckets=_projection_bucket,
            ),
        )
        self.projection_stream = torch.cuda.Stream()
        if isinstance(model_config.spec_config, MTPDecodingConfig):
            self.aux_stream_dict = {
                AuxStreamType.Attention: self.projection_stream,
                AuxStreamType.MoeShared: self.projection_stream,
            }
        for layer in self.layers:
            if layer.linear:
                layer.projection_stream = self.projection_stream
                layer.projection_events = (torch.cuda.Event(), torch.cuda.Event())
            layer.fp8_dispatcher = self.fp8_dispatcher
            for module in layer.modules():
                if isinstance(module, Projection):
                    module.fp8_dispatcher = self.fp8_dispatcher
        self.dual_input_norm = torch.cuda.get_device_capability() in ((10, 0), (10, 3), (10, 7))
        if self.dual_input_norm:
            from .ops.nvfp4_split_down import split_down_tactics

            for layer, following in zip(self.layers, self.layers[1:]):
                projection = following.qkvz if following.linear else following.qkv
                layer.down.fp32_decode_output = (
                    layer.down.algo == QuantAlgo.NVFP4
                    and projection.algo == QuantAlgo.FP8
                    and bool(split_down_tactics(layer.down.out_features, layer.down.columns))
                )
        self._manager = None
        self._caches: dict[int, object] = {}

    def _make_block(self, config: ModelConfig, index: int) -> DenseBlock:
        return DenseBlock(config, index)

    def _make_reduction(self, config: ModelConfig) -> nn.Module | None:
        return None

    @property
    def embed(self) -> nn.Parameter:
        return self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: object,
        inputs_embeds: torch.Tensor | None = None,
        spec_metadata: SpecMetadata | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        md = attn_metadata
        if self._manager is not md.kv_cache_manager:
            self._manager = md.kv_cache_manager
            self._caches = {
                layer.index: self._manager.mamba_layer_cache(layer.index)
                for layer in self.layers
                if layer.linear
            }
        mamba = md.mamba_metadata
        batch = md.seq_lens.shape[0]
        step = (
            md.num_contexts,
            md.num_ctx_tokens,
            md.num_tokens,
            mamba.state_indices[:batch],
            mamba.has_initial_states,
            mamba.query_start_loc,
            mamba.query_start_loc_long,
        )
        positions = position_ids.reshape(-1)[: md.num_tokens].to(torch.int32).contiguous()
        x = (
            torch.nn.functional.embedding(input_ids, self.embed)
            if inputs_embeds is None
            else inputs_embeds
        )
        residual = None
        decode_only = md.num_contexts == 0
        reduce_output = self.reduce_output
        for layer in self.layers:
            input_projection = layer.qkvz if layer.linear else layer.qkv
            quantized = None
            if input_projection.algo == QuantAlgo.FP8_BLOCK_SCALES:
                original = x
                x, quantized = norm_block_fp8(
                    x, residual, layer.input_norm, layer.eps, specialize_rows=decode_only
                )
                if residual is None:
                    residual = original
            elif (
                self.dual_input_norm
                and x.shape[0] <= 256
                and input_projection.algo == QuantAlgo.FP8
            ):
                original = x
                x, quantized = gemma_norm_dual(
                    x, residual, layer.input_norm, input_projection.input_scale, layer.eps
                )
                if residual is None:
                    residual = original
            elif residual is None:
                residual = x
                x = torch.ops.trtllm.flashinfer_gemma_rmsnorm(x, layer.input_norm, layer.eps)
            else:
                torch.ops.trtllm.flashinfer_gemma_fused_add_rmsnorm(
                    x, residual, layer.input_norm, layer.eps
                )
            x = (
                layer.gdn(x, md, step, self._caches[layer.index], quantized, spec_metadata)
                if layer.linear
                else layer.attention(x, positions, md, self.cos_sin, quantized)
            )
            if reduce_output is not None:
                x = reduce_output(x)
            if layer.gate_up.algo == QuantAlgo.NVFP4:
                data, scales, residual = torch.ops.trtllm.fused_add_rmsnorm_fp4_quantize(
                    x, residual, layer.post_multiplier, layer.gate_up.quant_scale, layer.eps, False
                )
                x = layer.mlp((data, scales))
            elif layer.gate_up.algo == QuantAlgo.FP8_BLOCK_SCALES:
                _, packed = norm_block_fp8(
                    x,
                    residual,
                    layer.post_norm,
                    layer.eps,
                    store_bf16=False,
                    specialize_rows=decode_only,
                )
                x = layer.mlp(packed, decode_only=decode_only)
            else:
                torch.ops.trtllm.flashinfer_gemma_fused_add_rmsnorm(
                    x, residual, layer.post_norm, layer.eps
                )
                x = layer.mlp(x)
            if reduce_output is not None:
                x = reduce_output(x)
            if spec_metadata is not None and spec_metadata.is_layer_capture(layer.index):
                spec_metadata.maybe_capture_hidden_states(layer.index, x, residual)
        torch.ops.trtllm.flashinfer_gemma_fused_add_rmsnorm(
            x, residual, self.final_norm, self.model_config.pretrained_config.rms_norm_eps
        )
        return x


@disable_v2_by_default
class ModelingV2Qwen3827BSm10xTp1(SpecDecOneEngineForCausalLM):
    """Opt-in text-only 27B benchmark target with native checkpoint precision."""

    mamba_metadata_cls = GDNMambaMetadata
    resets_recurrent_state_in_context = True
    runtime_hooks = RuntimeHooks(loop_on_execution_stream=True)
    core_cls = Dense27BCore

    def __init__(self, model_config: ModelConfig) -> None:
        text = getattr(
            model_config.pretrained_config, "text_config", model_config.pretrained_config
        )
        model_config.pretrained_config = text
        core = self.core_cls(model_config)
        if isinstance(model_config.spec_config, MTPDecodingConfig):
            from .mtp import mtp_model_config

            text.num_nextn_predict_layers = 1
            shell_config = mtp_model_config(model_config)
        else:
            shell_config = model_config
        super().__init__(
            core,
            model_config=shell_config,
            hidden_size=text.hidden_size,
            vocab_size=text.vocab_size,
        )
        # The shell supplies the engine/logits interface; this target owns its
        # checkpoint operands, including the quantized LM head.
        self.lm_head = self._make_lm_head(model_config)
        self.epilogue[0] = self.lm_head
        if isinstance(self.spec_config, MTPDecodingConfig):
            self.draft_model.lm_head = self.lm_head
        logger.info(f"Modeling V2 dense Qwen3.8-27B TP{model_config.mapping.tp_size}")

    def _make_lm_head(self, config: ModelConfig) -> nn.Module:
        text = config.pretrained_config
        return projection_for(config, ("lm_head",), (text.vocab_size,), text.hidden_size)

    def __post_init__(self) -> None:
        """Initialize stock MTP layers without recreating native target operands."""
        if isinstance(self.spec_config, MTPDecodingConfig):
            self.draft_model.apply_quant_config()
            for module in self.draft_model.mtp_layers.modules():
                if callable(getattr(module, "create_weights", None)):
                    module.create_weights()

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: object = None) -> str:
        return "V2"

    @classmethod
    def get_recurrent_state_spec(
        cls, pretrained_config: object, *, quant_config: object = None
    ) -> object:
        from tensorrt_llm._torch.modules.fla.cache_manager import get_gdn_cache_params

        text = getattr(pretrained_config, "text_config", pretrained_config)
        return recurrent_state_spec_from_mamba_params(
            get_gdn_cache_params(text, quant_config=quant_config), conv_sections="q_k_v"
        )

    def load_weights(
        self, weights: Mapping[str, torch.Tensor], *args: object, **kwargs: object
    ) -> None:
        consumed: set[str] = set()
        load_tensor(self.model.embed, weights, PREFIX + "embed_tokens.weight", consumed)
        load_tensor(self.model.final_norm, weights, PREFIX + "norm.weight", consumed)
        for layer in self.model.layers:
            layer.load(weights, consumed)
        self.lm_head.load(weights, consumed)
        if isinstance(self.spec_config, MTPDecodingConfig):
            from .mtp import load_native_mtp

            mtp_weights = {key: value for key, value in weights.items() if key.startswith("mtp.")}
            load_native_mtp(self.draft_model, mtp_weights)
            consumed.update(mtp_weights)
        length = (
            self.model.model_config.max_seq_len
            or self.model.model_config.pretrained_config.max_position_embeddings
        )
        if self.spec_config is not None:
            from tensorrt_llm._torch.speculative.utils import get_num_extra_kv_tokens

            # Verification and overlap scheduling address padding positions
            # beyond the request's sequence limit, as in the engine's KV budget.
            length += 2 * (self.spec_config.tokens_per_gen_step - 1)
            length += get_num_extra_kv_tokens(self.spec_config)
        device = self.model.embed.device
        inv = 10000000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64)
        angles = torch.arange(length, dtype=torch.float32, device=device)[:, None] * inv[None, :]
        self.model.cos_sin = torch.stack((angles.cos(), angles.sin()), dim=1).contiguous()
        unexpected = [
            key
            for key in weights
            if key not in consumed and not key.startswith(("model.visual.", "mtp."))
        ]
        if unexpected:
            raise ValueError(f"Unconsumed Qwen checkpoint tensors: {unexpected[:12]}")

    def post_load_weights(self) -> None:
        """Loading already produces the native operators' final layouts."""
        if self.spec_worker is not None:
            super().post_load_weights()
