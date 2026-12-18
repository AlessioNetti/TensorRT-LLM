# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing for Qwen4Exp and the dense Qwen3.8-27B text decoder.

The dense model has its own opt-in TP1, TP2, and TP4 routes on SM100/103/107. Its exact
geometry and execution contract are checked independently of the MoE layouts.

On the GPUs in `archs.SERVED`, Qwen3.8-Flash-Next-NVFP4 lands on
`qwen3_8_flash_next_nvfp4__sm_10x__default` and Qwen3.8-Flash-Next-FP8 (FP8_BLOCK_SCALES) on
`qwen3_8_flash_next_fp8__sm_10x__default`, at one of the layouts in `_LAYOUTS` or, across nodes,
at dep8, each with one-model MTP-Eagle or no speculative
decoding. The target's `check_deployment` then declines the checkpoints and engine choices it
does not run, so `auto` falls back to the built-in implementation instead of failing in the build.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

from tensorrt_llm.llmapi.llm_args import (
    DFlashDecodingConfig,
    DSparkDecodingConfig,
    MTPDecodingConfig,
)
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, routes
from . import archs

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.mapping import Mapping

# (world size, attention DP, MoE TP, MoE EP) -> the target's layout in one node. tp1 holds
# everything on one rank; tp2 and tp4 split the routed experts by intermediate, tep2, tep4 and
# dep4 by expert; dep2 is attention DP with two 256-expert windows.
_LAYOUTS = {
    (1, False, 1, 1): "tp1",
    (2, False, 2, 1): "tp2",
    (2, False, 1, 2): "tep2",
    (2, True, 1, 2): "dep2",
    (4, False, 4, 1): "tp4",
    (4, False, 1, 4): "tep4",
    (4, True, 1, 4): "dep4",
}


@routes("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM")
def route_dense_27b(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Select the opt-in text-only implementation for the dense 27B checkpoint."""
    cfg = model_config.pretrained_config
    text = getattr(cfg, "text_config", cfg)
    mapping = model_config.mapping
    expected = dict(
        num_hidden_layers=64,
        hidden_size=5120,
        intermediate_size=17408,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        vocab_size=248320,
    )
    mismatch = {
        key: getattr(text, key, None)
        for key, value in expected.items()
        if getattr(text, key, None) != value
    }
    if mismatch or getattr(text, "num_experts", 0) not in (None, 0):
        raise NoTarget(f"dense 27B shape required; mismatched fields {mismatch}")
    if compute_capability not in ((10, 0), (10, 3), (10, 7)):
        raise NoTarget("dense 27B prototype requires SM100/103/107")
    if (
        mapping.world_size != mapping.tp_size
        or mapping.pp_size != 1
        or mapping.cp_size != 1
        or mapping.enable_attention_dp
        or mapping.attn_tp_size != mapping.tp_size
    ):
        raise NoTarget("dense 27B requires pure tensor parallelism for all decoder layers")
    if text.num_key_value_heads % mapping.tp_size:
        raise NoTarget("dense 27B requires whole KV heads on every TP rank")
    if model_config.lora_config is not None:
        raise NoTarget("dense 27B prototype has no LoRA forward")
    spec = model_config.spec_config
    if spec is not None:
        if isinstance(spec, MTPDecodingConfig):
            if spec.acceptance_rate_window_size:
                raise NoTarget(
                    "dense 27B MTP supports batch-dependent schedules, not acceptance-rate cutoffs"
                )
            if spec.draft_len_schedule is not None and (
                spec.max_draft_len > 7
                or getattr(model_config.quant_config, "mamba_ssm_cache_dtype", None)
                not in (None, "bfloat16")
            ):
                raise NoTarget(
                    "dense 27B MTP schedules require BF16 recurrent state and at most 7 drafts"
                )
            if (
                spec.use_mtp_vanilla
                or spec.use_dynamic_tree
                or spec.needs_separate_draft_weights
                or spec.draft_lm_head_dtype != "auto"
            ):
                raise NoTarget(
                    "dense 27B MTP requires embedded linear MTP-Eagle with the target LM head"
                )
            if getattr(text, "mtp_num_hidden_layers", 1) != 1:
                raise NoTarget("dense 27B MTP requires one native prediction head")
        elif isinstance(spec, DSparkDecodingConfig):
            if not spec.speculative_model or spec.draft_is_embedded_in_target:
                raise NoTarget("dense 27B DSpark requires a standalone drafter checkpoint")
            if spec.enable_confidence_scheduling or spec.acceptance_rate_window_size:
                raise NoTarget(
                    "dense 27B DSpark supports batch-dependent schedules, not confidence "
                    "scheduling or acceptance-rate cutoffs"
                )
            if spec.max_draft_len > 7 or getattr(
                model_config.quant_config, "mamba_ssm_cache_dtype", None
            ) not in (None, "bfloat16"):
                raise NoTarget(
                    "dense 27B DSpark requires BF16 recurrent state and at most 7 drafts"
                )
            if not spec.target_layer_ids or any(
                index < 0 or index >= text.num_hidden_layers for index in spec.target_layer_ids
            ):
                raise NoTarget(
                    "dense 27B DSpark requires resolved capture layers in the target decoder"
                )
        elif not isinstance(spec, DFlashDecodingConfig):
            raise NoTarget(
                "dense 27B prototype supports native MTP-Eagle, DFlash2, standalone DSpark "
                "or no speculative decoding"
            )
        elif spec.spec_dec_variant != 2 or not spec.target_layer_ids:
            raise NoTarget(
                "dense 27B DFlash2 requires a resolved drafter config with capture layers"
            )
        elif any(index < 0 or index >= text.num_hidden_layers for index in spec.target_layer_ids):
            raise NoTarget("dense 27B DFlash2 capture layers must belong to the target decoder")
    if not llm_args.disable_mm_encoder:
        raise NoTarget("dense 27B prototype is text-only; set disable_mm_encoder=true")
    if llm_args.attn_backend != "TRTLLM" or llm_args.torch_compile_config is not None:
        raise NoTarget("dense 27B prototype uses eager native TRTLLM attention and CUDA graphs")
    if (
        getattr(llm_args, "dtype", "auto") not in ("auto", "bfloat16")
        or getattr(model_config, "lm_head_output_dtype", None) is not None
    ):
        raise NoTarget("dense 27B prototype uses BF16 activations and logits")
    if llm_args.kv_cache_config.enable_block_reuse:
        raise NoTarget("dense 27B prototype does not implement prefix-state snapshots")
    expected_layers = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)]
    if list(getattr(text, "layer_types", ())) != expected_layers or getattr(
        text, "tie_word_embeddings", False
    ):
        raise NoTarget(
            "dense 27B prototype requires the published hybrid layout and untied embeddings"
        )
    rope = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None) or {}
    theta = rope.get("rope_theta", getattr(text, "rope_theta", None))
    partial = rope.get("partial_rotary_factor", getattr(text, "partial_rotary_factor", None))
    if (
        theta != 10000000.0
        or partial != 0.25
        or rope.get("rope_type", "default") != "default"
        or getattr(text, "output_gate_type", "swish") != "swish"
        or getattr(text, "hidden_act", None) != "silu"
        or not getattr(text, "attn_output_gate", True)
    ):
        raise NoTarget(
            "dense 27B prototype requires default partial RoPE, SiLU GDN and gated full attention"
        )
    if model_config.quant_config.kv_cache_quant_algo not in (None, QuantAlgo.FP8):
        raise NoTarget("dense 27B prototype supports BF16 or FP8 KV cache")
    supported = (None, QuantAlgo.FP8, QuantAlgo.NVFP4, QuantAlgo.FP8_BLOCK_SCALES)
    global_algo = model_config.quant_config.quant_algo
    if global_algo not in supported + (QuantAlgo.MIXED_PRECISION,):
        raise NoTarget(f"dense 27B prototype does not implement {global_algo}")
    if global_algo == QuantAlgo.NVFP4 and model_config.quant_config.group_size != 16:
        raise NoTarget("dense 27B prototype requires NVFP4 groups of 16")
    for entry in (model_config.quant_config_dict or {}).values():
        if entry.quant_algo not in supported:
            raise NoTarget(f"dense 27B prototype does not implement {entry.quant_algo}")
        if entry.quant_algo == QuantAlgo.NVFP4 and entry.group_size != 16:
            raise NoTarget("dense 27B prototype requires NVFP4 groups of 16")
    if mapping.tp_size == 1:
        from .qwen3_8_27b__sm_10x__tp1.modeling import ModelingV2Qwen3827BSm10xTp1

        return ModelingV2Qwen3827BSm10xTp1
    from .qwen3_8_27b_tp import ModelingV2Qwen3827BSm10xTp

    return ModelingV2Qwen3827BSm10xTp


def layout(mapping: Mapping) -> Optional[str]:
    """The layout ``mapping`` describes, or None.

    Attention runs TP over the whole world, or DP with the LM head whole. Across nodes only
    attention DP with the routed experts split by expert over the whole world is served
    over eight ranks (dep8), the width that was run. Pipeline and context parallelism and MoE
    clusters are other forwards.
    """
    if mapping.enable_attention_dp:
        attention_as_built = not mapping.enable_lm_head_tp_in_adp
    else:
        attention_as_built = mapping.attn_tp_size == mapping.tp_size
    if (
        not attention_as_built
        or mapping.tp_size != mapping.world_size
        or (mapping.pp_size, mapping.cp_size, mapping.moe_cluster_size) != (1, 1, 1)
    ):
        return None
    if mapping.is_multi_node():
        expert_split = mapping.moe_tp_size == 1 and mapping.moe_ep_size == mapping.world_size
        dep8 = mapping.world_size == 8 and mapping.enable_attention_dp and expert_split
        return "dep8" if dep8 else None
    return _LAYOUTS.get(
        (mapping.world_size, mapping.enable_attention_dp, mapping.moe_tp_size, mapping.moe_ep_size)
    )


# Qwen3.8-Flash-Next publishes ``Qwen4ExpForConditionalGeneration``, and the
# config loader's composite branch writes the same name back.
@routes("Qwen4ExpForConditionalGeneration")
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits."""
    mapping, spec = model_config.mapping, model_config.spec_config
    fp8 = getattr(model_config.quant_config, "quant_algo", None) == QuantAlgo.FP8_BLOCK_SCALES
    member = layout(mapping)
    if not archs.served(compute_capability) or member is None:
        raise NoTarget(
            f"compute capability {compute_capability}, world_size={mapping.world_size} "
            f"(tp={mapping.tp_size}, pp={mapping.pp_size}, cp={mapping.cp_size}, "
            f"attention_dp={mapping.enable_attention_dp}, moe_tp={mapping.moe_tp_size}, "
            f"moe_ep={mapping.moe_ep_size}); the qwen4_exp targets serve {archs.served_names()} "
            f"at {', '.join(_LAYOUTS.values())} in one node, or dep8 across nodes"
        )
    if spec is not None and not (
        isinstance(spec, MTPDecodingConfig) and spec.spec_dec_mode.is_mtp_eagle_one_model()
    ):
        raise NoTarget(
            f"speculative decoding {spec.spec_dec_mode.name}; the target runs one-model "
            "MTP-Eagle or no speculative decoding"
        )
    if fp8:
        from .qwen3_8_flash_next_fp8__sm_10x__default.modeling import (
            ModelingV2Qwen38FlashNextFp8Sm10xDefault,
        )

        ModelingV2Qwen38FlashNextFp8Sm10xDefault.check_deployment(model_config, llm_args, member)
        return ModelingV2Qwen38FlashNextFp8Sm10xDefault
    from .qwen3_8_flash_next_nvfp4__sm_10x__default.modeling import (
        ModelingV2Qwen38FlashNextNvfp4Sm10xDefault,
    )

    ModelingV2Qwen38FlashNextNvfp4Sm10xDefault.check_deployment(model_config, llm_args, member)
    return ModelingV2Qwen38FlashNextNvfp4Sm10xDefault
