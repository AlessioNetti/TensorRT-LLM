# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU admission checks prevent the benchmark prototype claiming other models."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2 import NoTarget
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.weights import (
    load_kv_scale,
    projection_for,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.routing import route_dense_27b
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only


def _deployment() -> tuple[SimpleNamespace, SimpleNamespace]:
    text = SimpleNamespace(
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
        hidden_act="silu",
        layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)],
        rope_parameters={"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
    )
    config = SimpleNamespace(
        pretrained_config=SimpleNamespace(text_config=text),
        mapping=SimpleNamespace(world_size=1, pp_size=1, cp_size=1, enable_attention_dp=False),
        spec_config=None,
        lora_config=None,
        quant_config_dict={},
        quant_config=SimpleNamespace(
            quant_algo=QuantAlgo.MIXED_PRECISION, kv_cache_quant_algo=QuantAlgo.FP8
        ),
    )
    args = SimpleNamespace(
        disable_mm_encoder=True,
        attn_backend="TRTLLM",
        torch_compile_config=None,
        kv_cache_config=SimpleNamespace(enable_block_reuse=False),
    )
    return config, args


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7)])
def test_dense_route(capability: tuple[int, int]) -> None:
    config, args = _deployment()
    target = route_dense_27b(config, args, capability)
    assert target.__name__ == "ModelingV2Qwen3827BSm10xTp1"


@pytest.mark.parametrize(
    "change", ["shape", "parallel", "speculation", "vision", "rope", "gate", "kv", "dtype", "group"]
)
def test_dense_refuses_incompatible_contract(change: str) -> None:
    config, args = _deployment()
    if change == "shape":
        config.pretrained_config.text_config.hidden_size = 2560
    elif change == "parallel":
        config.mapping.world_size = 2
    elif change == "speculation":
        config.spec_config = object()
    elif change == "vision":
        args.disable_mm_encoder = False
    elif change == "rope":
        config.pretrained_config.text_config.rope_parameters["rope_theta"] = 10000
    elif change == "gate":
        config.pretrained_config.text_config.output_gate_type = "sigmoid"
    elif change == "kv":
        config.quant_config.kv_cache_quant_algo = QuantAlgo.NVFP4
    elif change == "dtype":
        args.dtype = "float16"
    elif change == "group":
        config.quant_config_dict["lm_head"] = SimpleNamespace(
            quant_algo=QuantAlgo.NVFP4, group_size=32
        )
    with pytest.raises(NoTarget):
        route_dense_27b(config, args, (10, 0))


@pytest.mark.parametrize("excluded", [False, True])
def test_projection_global_quantization_and_exclusion(excluded: bool) -> None:
    """The LM head inherits global FP8 unless the checkpoint excludes it."""
    config = SimpleNamespace(
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.FP8, exclude_modules=["lm_head"] if excluded else []
        ),
        quant_config_dict={},
    )
    head = projection_for(config, ("lm_head",), (128,), 128)
    assert head.algo == (None if excluded else QuantAlgo.FP8)


@pytest.mark.parametrize("layout", ["absent", "legacy", "separate", "both"])
def test_kv_scale_checkpoint_layout(layout: str) -> None:
    """Consume ModelOpt's separate K/V metadata and preserve the legacy format."""
    source = {}
    if layout in ("legacy", "both"):
        source["attn.kv_cache_scaling_factor"] = torch.tensor(0.25)
    if layout in ("separate", "both"):
        source["attn.k_proj.k_scale"] = torch.tensor(0.125)
        source["attn.v_proj.v_scale"] = torch.tensor(0.5)
    scale = torch.empty(())
    consumed = set()
    load_kv_scale(scale, source, "attn.", consumed)
    assert consumed == set(source)
    assert scale.item() == {"absent": 1, "legacy": 0.25, "separate": 0.5, "both": 0.5}[layout]


@pytest.mark.parametrize("bad_scale", [None, 0.0, float("nan")])
def test_kv_scale_rejects_invalid_metadata(bad_scale: float | None) -> None:
    source = {"attn.k_proj.k_scale": torch.tensor(0.125)}
    if bad_scale is not None:
        source["attn.v_proj.v_scale"] = torch.tensor(bad_scale)
    with pytest.raises(ValueError, match="scales"):
        load_kv_scale(torch.empty(()), source, "attn.", set())
