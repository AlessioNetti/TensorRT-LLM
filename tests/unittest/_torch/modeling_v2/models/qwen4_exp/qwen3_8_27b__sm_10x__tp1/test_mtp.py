# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for native MTP checkpoint isolation and strict loading."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.mtp import (
    load_native_mtp,
    mtp_model_config,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("algo", [QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.MIXED_PRECISION])
def test_mtp_quantization_scope(monkeypatch: pytest.MonkeyPatch, algo: QuantAlgo) -> None:
    """Normalize stock head names without mutating native target quantization."""
    monkeypatch.setattr("tensorrt_llm._torch.models.modeling_qwen3_5.get_sm_version", lambda: 100)
    config = ModelConfig(
        quant_config=QuantConfig(
            quant_algo=algo, exclude_modules=["mtp.fc", "mtp.layers.0.self_attn*"]
        ),
        quant_config_dict={
            "mtp.layers.0.mlp.down_proj": QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES)
        },
    )
    config.pretrained_config = SimpleNamespace(num_hidden_layers=64)
    scoped = mtp_model_config(config)
    assert "model.layers.64.fc" in scoped.quant_config.exclude_modules
    assert (
        scoped.quant_config_dict["model.layers.64.mlp.mlp.down_proj"].quant_algo
        == QuantAlgo.FP8_BLOCK_SCALES
    )
    assert config.quant_config.exclude_modules == ["mtp.fc", "mtp.layers.0.self_attn*"]
    assert list(config.quant_config_dict) == ["mtp.layers.0.mlp.down_proj"]
    assert scoped.quant_config is not config.quant_config
    assert scoped.skip_create_weights_in_init


def test_missing_native_mtp_weights_fail() -> None:
    """A target-only export must fail instead of running random MTP weights."""
    with pytest.raises(ValueError, match="mtp.fc.weight"):
        load_native_mtp(None, {})
