# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDN block verification and rejection recovery against single-token decoding."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.modeling import (
    DenseBlock,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.weights import PREFIX
from tensorrt_llm._torch.modules.fla.cache_manager import GDNIntermediateState
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import MambaAcceptanceBatch
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


@pytest.mark.parametrize(
    "output_algo", [QuantAlgo.FP8, QuantAlgo.NVFP4, QuantAlgo.FP8_BLOCK_SCALES]
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_verify_rejection_and_next_step(output_algo: QuantAlgo, state_dtype: torch.dtype) -> None:
    """Recover different accepted prefixes, then verify again under a CUDA graph.

    Quantized projections participate on both sides; the sequential reference
    uses the existing one-token ModelCore path rather than the verify kernel.
    """
    torch.manual_seed(113)
    batch, width, tokens, slots_count = 2, 128, 8, 5
    text = SimpleNamespace(
        hidden_size=512,
        intermediate_size=256,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        layer_types=["linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=width,
        linear_value_head_dim=width,
        linear_conv_kernel_dim=4,
    )
    prefix = PREFIX + "layers.0.linear_attn."
    config = SimpleNamespace(
        pretrained_config=text,
        extra_attrs={},
        spec_config=SimpleNamespace(tokens_per_gen_step=tokens),
        quant_config=QuantConfig(),
        quant_config_dict={
            prefix + name: QuantConfig(quant_algo=algo, group_size=16)
            for name, algo in (
                ("in_proj_qkv", QuantAlgo.FP8),
                ("in_proj_z", QuantAlgo.FP8),
                ("out_proj", output_algo),
            )
        },
    )
    block = DenseBlock(config, 0).cuda()
    block.conv_weight.normal_(0, 0.1)
    block.a_log.fill_(-1)
    block.dt_bias.zero_()
    block.gated_norm.fill_(1)
    for projection in (block.qkvz, block.ab, block.output):
        source = {}
        for name, count, algo in zip(projection.names, projection.rows, projection.algos):
            if algo == QuantAlgo.NVFP4:
                source[name + ".weight"] = torch.randint(
                    0, 256, (count, projection.columns // 2), device="cuda", dtype=torch.uint8
                )
                source[name + ".weight_scale"] = torch.ones(
                    count, projection.columns // 16, device="cuda", dtype=torch.float8_e4m3fn
                )
                source[name + ".weight_scale_2"] = torch.tensor([0.005], device="cuda")
            else:
                weight = torch.randn(count, projection.columns, device="cuda")
                source[name + ".weight"] = (
                    weight.to(torch.float8_e4m3fn)
                    if algo in (QuantAlgo.FP8, QuantAlgo.FP8_BLOCK_SCALES)
                    else (weight * 0.01).to(torch.bfloat16)
                )
                if algo == QuantAlgo.FP8:
                    source[name + ".weight_scale"] = torch.tensor([0.01], device="cuda")
                elif algo == QuantAlgo.FP8_BLOCK_SCALES:
                    source[name + ".weight_scale_inv"] = torch.full(
                        ((count + 127) // 128, (projection.columns + 127) // 128),
                        0.01,
                        device="cuda",
                    )
            if algo in (QuantAlgo.FP8, QuantAlgo.NVFP4):
                source[name + ".input_scale"] = torch.tensor([0.001], device="cuda")
        projection.load(source, set())
    core = block.speculative_core
    core.bind_weights(block)
    slots = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    temporal = torch.randn(slots_count, 4, width, width, device="cuda", dtype=state_dtype) * 0.01
    conv = torch.randn(slots_count, block.conv_width, 3, device="cuda", dtype=torch.bfloat16) * 0.01
    reference = SimpleNamespace(temporal=temporal.clone(), conv=conv.clone())
    state = GDNIntermediateState()
    state.bind(
        SimpleNamespace(
            mamba_pp_layers=(0,),
            spec_config=config.spec_config,
            max_batch_size=batch,
            ssm_state_shape=tuple(temporal.shape[1:]),
            ssm_state_dtype=state_dtype,
            conv_state_shape=tuple(conv.shape[1:]),
            conv_state_dtype=conv.dtype,
        ),
        [temporal],
        [conv],
    )
    cache = state.make_layer_cache(0, conv, temporal)
    manager = SimpleNamespace(
        is_speculative=lambda: True,
        mamba_layer_cache=lambda _: cache,
        intermediate_state_indices=state.intermediate_indices,
        get_replay_state_update_metadata=lambda: None,
    )
    mamba = SimpleNamespace(
        state_indices=slots,
        state_indices_decode=slots,
        has_initial_states=torch.ones(batch, device="cuda", dtype=torch.bool),
        query_start_loc=None,
        query_start_loc_long=None,
        gdn_iteration_context=None,
        arange_long=lambda n: torch.arange(n + 1, device="cuda", dtype=torch.int64),
    )
    md = SimpleNamespace(
        num_contexts=0,
        num_ctx_tokens=0,
        num_tokens=batch * tokens,
        seq_lens=torch.full((batch,), tokens),
        kv_cache_manager=manager,
        mamba_metadata=mamba,
    )
    step = (0, 0, batch * tokens, slots, None, None, None)
    for iteration, accepted in enumerate(((2, 6), (8, 1))):
        x = torch.randn(batch, tokens, text.hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1
        if iteration == 0:
            actual = block.gdn(
                x.flatten(0, 1), md, step, cache, spec_metadata=SimpleNamespace(runtime_draft_len=7)
            )
        else:
            before_temporal, before_conv = temporal.clone(), conv.clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = block.gdn(
                    x.flatten(0, 1),
                    md,
                    step,
                    cache,
                    spec_metadata=SimpleNamespace(runtime_draft_len=7),
                )
            temporal.copy_(before_temporal)
            conv.copy_(before_conv)
            graph.replay()
        block.speculative_core = None
        expected = []
        expected_temporal, expected_conv = temporal.clone(), conv.clone()
        one_step = (0, 0, batch, slots, None, None, None)
        for position in range(tokens):
            expected.append(block.gdn(x[:, position].contiguous(), None, one_step, reference))
            for row, count in enumerate(accepted):
                if position == count - 1:
                    expected_temporal[slots[row]] = reference.temporal[slots[row]]
                    expected_conv[slots[row]] = reference.conv[slots[row]]
        block.speculative_core = core
        expected = torch.stack(expected, dim=1).flatten(0, 1)
        torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.06)
        accepted_tensor = torch.tensor(accepted, device="cuda", dtype=torch.int32)
        state.update(
            MambaAcceptanceBatch(
                attention_metadata=md,
                num_contexts=0,
                num_generations=batch,
                num_accepted_tokens=accepted_tensor,
                accepted_positions=accepted_tensor - 1,
                source_state_indices=state.intermediate_indices,
                destination_state_indices=slots,
                is_dummy_request=None,
            )
        )
        torch.testing.assert_close(temporal, expected_temporal, atol=0.002, rtol=0.04)
        torch.testing.assert_close(conv, expected_conv, atol=0.002, rtol=0.04)
        reference.temporal.copy_(expected_temporal)
        reference.conv.copy_(expected_conv)
