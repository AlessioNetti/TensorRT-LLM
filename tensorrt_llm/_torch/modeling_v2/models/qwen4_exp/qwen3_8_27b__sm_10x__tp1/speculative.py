# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDN verification over the dense ModelCore's native checkpoint operands."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn

from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig

    from .modeling import DenseBlock


class Dense27BSpeculativeGDN(Qwen3NextGatedDeltaNet):
    """Reuse the family's scan, verification and replay, without owning projections.

    Only ``forward_core`` and its state-update helpers are used. Input/output
    projections and SiLU gated normalization belong to ``DenseBlock``, so their
    FP8/NVFP4 operands and calibration remain independent of the drafter.
    """

    def __init__(self, config: ModelConfig, block: DenseBlock, *, tp_size: int = 1) -> None:
        nn.Module.__init__(self)
        self.model_config = config
        self.layer_idx = block.index
        self.attn_tp_size = tp_size
        self.num_k_heads = config.pretrained_config.linear_num_key_heads
        self.num_v_heads = config.pretrained_config.linear_num_value_heads
        self.num_k_heads_per_tp = block.hk
        self.num_v_heads_per_tp = block.hv
        self.head_k_dim, self.head_v_dim = block.dk, block.dv
        self.key_dim = self.num_k_heads * block.dk
        self.value_dim = self.num_v_heads * block.dv
        self.key_dim_per_tp = block.hk * block.dk
        self.value_dim_per_tp = block.hv * block.dv
        self.conv_dim_per_tp = block.conv_width
        self.activation = config.pretrained_config.hidden_act
        self.fused_verify = False
        self.A_log = block.a_log
        self.dt_bias = block.dt_bias
        self.conv1d = nn.Module()
        self.conv1d.register_buffer("weight", None, persistent=False)
        self.conv1d.register_buffer("bias", None, persistent=False)

    def bind_weights(self, block: DenseBlock) -> None:
        """Bind the convolution view after device materialization and loading."""
        self.A_log = block.a_log
        self.dt_bias = block.dt_bias
        self.conv1d.weight = block.conv_weight.squeeze(1)

    def setup_aliases(self) -> None:
        """The owning block binds its operands after checkpoint loading."""

    def cache_derived_state(self) -> None:
        """Projection and norm derived state belongs to the owning block."""
