# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native Qwen MTP heads with an independent stock-layer quantization scope."""

from copy import deepcopy
from dataclasses import replace

import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.hf.qwen3_5_weight_mapper import Qwen3_5MoeHfWeightMapper
from tensorrt_llm._torch.models.modeling_qwen3_5 import (
    _normalize_qwen35_exclude_modules,
    _normalize_qwen35_quant_config_dict,
)
from tensorrt_llm._torch.models.modeling_utils import _load_weights_impl_v2
from tensorrt_llm._torch.speculative.utils import remap_preprocessed_mtp_weights_for_draft_model


def mtp_model_config(config: ModelConfig) -> ModelConfig:
    """Normalize only the stock MTP layers, preserving native target operands."""
    scoped = replace(
        config,
        quant_config=deepcopy(config.quant_config),
        quant_config_dict=deepcopy(config.quant_config_dict),
        skip_create_weights_in_init=True,
    )
    _normalize_qwen35_exclude_modules(scoped, keep_lm_head_quant=True)
    _normalize_qwen35_quant_config_dict(scoped, keep_lm_head_quant=True)
    return scoped


def load_native_mtp(draft: torch.nn.Module, weights: dict[str, torch.Tensor]) -> None:
    """Load the complete embedded head without preprocessing target weights."""
    required = {
        "mtp.fc.weight",
        "mtp.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        *(
            f"mtp.layers.0.{name}.weight"
            for name in (
                "input_layernorm",
                "post_attention_layernorm",
                "mlp.down_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "self_attn.q_norm",
                "self_attn.k_norm",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
            )
        ),
    }
    missing = sorted(required - weights.keys())
    if missing:
        raise ValueError(f"Native Qwen MTP checkpoint is missing tensors: {missing}")
    mapper = Qwen3_5MoeHfWeightMapper()
    mapper.init_model_and_config(draft, draft.model_config)
    try:
        mapped = mapper.preprocess_weights(weights)
        mapped = remap_preprocessed_mtp_weights_for_draft_model(
            mapped, draft.start_layer_idx, len(draft.mtp_layers)
        )
        # Embeddings and the quantized target LM head are shared, already loaded.
        _load_weights_impl_v2(draft, mapped, mapper, skip_modules=["embed_tokens", "lm_head"])
    finally:
        mapper.cleanup()
