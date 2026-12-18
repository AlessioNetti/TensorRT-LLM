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
from tensorrt_llm.llmapi import DFlashDecodingConfig, DSparkDecodingConfig, MTPDecodingConfig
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
        mapping=SimpleNamespace(
            world_size=1, tp_size=1, attn_tp_size=1, pp_size=1, cp_size=1, enable_attention_dp=False
        ),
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


@pytest.mark.parametrize("algo", [QuantAlgo.FP8, QuantAlgo.NVFP4])
def test_dense_dflash2_route(algo: QuantAlgo) -> None:
    config, args = _deployment()
    config.quant_config.quant_algo = algo
    config.quant_config.group_size = 16
    config.spec_config = DFlashDecodingConfig(
        max_draft_len=7, target_layer_ids=[5, 19, 33, 47, 61], spec_dec_variant=2
    )
    assert route_dense_27b(config, args, (10, 0)).__name__ == "ModelingV2Qwen3827BSm10xTp1"


def _dspark(schedule: bool = False) -> DSparkDecodingConfig:
    return DSparkDecodingConfig(
        speculative_model="standalone-dspark",
        max_draft_len=7,
        block_size=7,
        target_layer_ids=[4, 16, 28, 40, 52],
        draft_len_schedule={1: 7, 2: 3, 3: 0} if schedule else None,
    )


@pytest.mark.parametrize("algo", [QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.NVFP4])
@pytest.mark.parametrize("capability", [(10, 0), (10, 7)])
@pytest.mark.parametrize("schedule", [False, True])
def test_dense_dspark_route(algo: QuantAlgo, capability: tuple[int, int], schedule: bool) -> None:
    config, args = _deployment()
    config.quant_config.quant_algo = algo
    config.quant_config.group_size = 16
    config.spec_config = _dspark(schedule)
    assert route_dense_27b(config, args, capability).__name__ == "ModelingV2Qwen3827BSm10xTp1"


@pytest.mark.parametrize(
    "change,message",
    [
        ("drafter", "standalone drafter"),
        ("embedded", "standalone drafter"),
        ("confidence", "confidence scheduling"),
        ("acceptance", "acceptance-rate cutoffs"),
        ("state", "BF16 recurrent state"),
        ("width", "at most 7 drafts"),
        ("missing_taps", "resolved capture layers"),
        ("negative_tap", "resolved capture layers"),
        ("large_tap", "resolved capture layers"),
    ],
)
def test_dense_refuses_unsupported_dspark(change: str, message: str) -> None:
    config, args = _deployment()
    config.spec_config = spec = _dspark(True)
    if change == "drafter":
        spec.speculative_model = None
    elif change == "embedded":
        spec.__dict__["draft_is_embedded_in_target"] = True
    elif change == "confidence":
        spec.enable_confidence_scheduling = True
    elif change == "acceptance":
        spec.acceptance_rate_window_size = 10
        spec.acceptance_rate_threshold = 0.2
    elif change == "state":
        config.quant_config.mamba_ssm_cache_dtype = "float32"
    elif change == "width":
        spec.max_draft_len = spec.block_size = 8
    else:
        spec.target_layer_ids = {"missing_taps": None, "negative_tap": [-1], "large_tap": [64]}[
            change
        ]
    with pytest.raises(NoTarget, match=message):
        route_dense_27b(config, args, (10, 7))


@pytest.mark.parametrize("draft_len", [1, 3, 7])
def test_dense_native_mtp_route(draft_len: int) -> None:
    config, args = _deployment()
    config.spec_config = MTPDecodingConfig(max_draft_len=draft_len)
    assert route_dense_27b(config, args, (10, 0)).__name__ == "ModelingV2Qwen3827BSm10xTp1"


@pytest.mark.parametrize("option", ["use_mtp_vanilla", "use_dynamic_tree"])
def test_dense_refuses_other_mtp_modes(option: str) -> None:
    config, args = _deployment()
    config.spec_config = MTPDecodingConfig(max_draft_len=3)
    setattr(config.spec_config, option, True)
    with pytest.raises(NoTarget, match="embedded linear MTP-Eagle"):
        route_dense_27b(config, args, (10, 0))


@pytest.mark.parametrize(
    "options",
    [
        {"draft_len_schedule": {1: 3, 2: 1, 3: 0}},
        {"max_concurrency": 2},
    ],
)
@pytest.mark.parametrize("capability", [(10, 0), (10, 7)])
def test_dense_batch_dependent_mtp_route(options: dict, capability: tuple[int, int]) -> None:
    config, args = _deployment()
    config.spec_config = MTPDecodingConfig(max_draft_len=3, **options)
    assert route_dense_27b(config, args, capability).__name__ == "ModelingV2Qwen3827BSm10xTp1"


def test_dense_refuses_acceptance_rate_cutoff() -> None:
    config, args = _deployment()
    config.spec_config = MTPDecodingConfig(
        max_draft_len=3, acceptance_rate_window_size=10, acceptance_rate_threshold=0.2
    )
    with pytest.raises(NoTarget, match="acceptance-rate cutoffs"):
        route_dense_27b(config, args, (10, 0))


@pytest.mark.parametrize("change", ["state", "width"])
def test_dense_refuses_unsupported_mtp_schedule_backend(change: str) -> None:
    config, args = _deployment()
    width = 8 if change == "width" else 3
    if change == "state":
        config.quant_config.mamba_ssm_cache_dtype = "float32"
    config.spec_config = MTPDecodingConfig(max_draft_len=width, draft_len_schedule={1: width})
    with pytest.raises(NoTarget, match="BF16 recurrent state and at most 7 drafts"):
        route_dense_27b(config, args, (10, 0))


@pytest.mark.parametrize("variant,layers", [(1, [5]), (2, None), (2, [-1]), (2, [64])])
def test_dense_refuses_invalid_dflash2_taps(variant: int, layers: list[int] | None) -> None:
    config, args = _deployment()
    config.spec_config = DFlashDecodingConfig(
        max_draft_len=7, target_layer_ids=layers, spec_dec_variant=variant
    )
    with pytest.raises(NoTarget, match="DFlash2"):
        route_dense_27b(config, args, (10, 0))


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


@pytest.mark.parametrize(
    "checkpoint_name,exclusion",
    [
        ("linear_attn.in_proj_a", "model.layers.0.linear_attn.in_proj_ba*"),
        ("linear_attn.in_proj_b", "model.layers.0.linear_attn.in_proj_ba*"),
        ("mlp.gate_proj", "model.layers.0.mlp.mlp.gate_proj"),
    ],
)
def test_projection_normalized_exclusions(checkpoint_name: str, exclusion: str) -> None:
    """Global block FP8 must preserve the wrapper's fused BF16 exclusions."""
    config = SimpleNamespace(
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.FP8_BLOCK_SCALES, exclude_modules=[exclusion]
        ),
        quant_config_dict={},
    )
    projection = projection_for(
        config, ("model.language_model.layers.0." + checkpoint_name,), (128,), 128
    )
    assert projection.algo is None
    assert projection.weight.dtype == torch.bfloat16
    control = projection_for(
        config, ("model.language_model.layers.1." + checkpoint_name,), (128,), 128
    )
    assert control.algo == QuantAlgo.FP8_BLOCK_SCALES


@pytest.mark.parametrize("projection_name", ["in_proj_qkv", "in_proj_z"])
def test_projection_retains_native_block_fp8_qkv(projection_name: str) -> None:
    """The family's packed-TP fallback does not dequantize native TP1 operands."""
    config = SimpleNamespace(
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.FP8_BLOCK_SCALES,
            exclude_modules=["model.layers.0.linear_attn.in_proj_qkvz"],
        ),
        quant_config_dict={},
    )
    projection = projection_for(
        config, ("model.language_model.layers.0.linear_attn." + projection_name,), (128,), 128
    )
    assert projection.algo == QuantAlgo.FP8_BLOCK_SCALES
    assert projection.weight.dtype == torch.float8_e4m3fn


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
