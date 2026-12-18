# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-input coverage of NVFP4 tuning, prefill seeding and graph replay."""

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner, OptimizationProfile, StaticDim, autotune
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.ops.nvfp4_mlp import (
    Nvfp4GateUpRunner,
    Nvfp4SplitDownRunner,
    nvfp4_gate_up,
)


def _profile(rows: int, n: int, k: int) -> OptimizationProfile:
    return OptimizationProfile(
        [[StaticDim(rows), StaticDim(k // 2)], [StaticDim(n), StaticDim(k // 2)]]
    )


def test_nvfp4_tuning_profile_eligibility() -> None:
    """Large prefill inputs cannot hide the smaller generated profiles' tactics."""
    inputs = [torch.empty(2048, 2560, device="meta")]
    gate = Nvfp4GateUpRunner()
    assert set(gate.get_valid_tactics(inputs, _profile(64, 34816, 5120))) == set(gate.tactics)
    assert gate.get_valid_tactics(inputs, _profile(32, 34816, 5120)) == []
    assert gate.get_valid_tactics(inputs, _profile(512, 34816, 5120)) == []
    down = Nvfp4SplitDownRunner()
    for local_k in (17408, 8704, 4352):
        assert down.get_valid_tactics(inputs, _profile(16, 5120, local_k)) == [2, 4]
    assert down.get_valid_tactics(inputs, _profile(16, 5120, 4352 + 64)) == []
    assert down.get_valid_tactics(inputs, _profile(128, 5120, 17408)) == []


@torch.inference_mode()
def test_nvfp4_gate_up_prefill_seeds_decode() -> None:
    """Prefill warmup seeds every supported bucket and never executes a large FC1."""
    torch.manual_seed(219)
    device = "cuda"
    scale = torch.ones(1, device=device)
    x = torch.randn(512, 256, device=device, dtype=torch.bfloat16) * 0.1
    w = torch.randn(512, 256, device=device, dtype=torch.bfloat16) * 0.1
    weight, weight_scale = torch.ops.trtllm.fp4_quantize(w, scale, 16, False)

    def inputs(rows):
        data, sf = torch.ops.trtllm.fp4_quantize(x[:rows], scale, 16, False)
        return [
            data.view(torch.uint8),
            weight.view(torch.uint8),
            sf.view(torch.uint8),
            weight_scale.view(torch.uint8),
            scale,
            scale,
        ]

    with autotune():
        assert nvfp4_gate_up(inputs(512), tune_only=True) is None
    runner = Nvfp4GateUpRunner()
    for rows in (64, 128, 256):
        operands = inputs(rows)
        hit, _, tactic, _ = AutoTuner.get().profiling_cache.search_cache(
            "qwen27b::nvfp4_gate_up",
            [runner],
            tuple(tuple(t.shape) for t in operands),
            runner.tuning_config,
            apply_map_to_tuning_buckets=True,
        )
        assert hit and tactic in runner.tactics
        actual = nvfp4_gate_up(operands)
        expected = runner(operands, tactic=-1)
        a = nvfp4_gemm._dequantize(actual[0].view(torch.uint8), actual[1].view(torch.uint8))
        b = nvfp4_gemm._dequantize(expected[0].view(torch.uint8), expected[1].view(torch.uint8))
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-3)


@pytest.mark.parametrize("rows", [33, 256])
@torch.inference_mode()
def test_nvfp4_gate_up_tactics_replay(rows: int) -> None:
    """Every candidate preserves the original packed handoff for partial and full tiles."""
    torch.manual_seed(220)
    scale = torch.ones(1, device="cuda")
    x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    data, sa = torch.ops.trtllm.fp4_quantize(x, scale, 16, False)
    weight, sb = torch.ops.trtllm.fp4_quantize(w, scale, 16, False)
    operands = [
        data.view(torch.uint8),
        weight.view(torch.uint8),
        sa.view(torch.uint8),
        sb.view(torch.uint8),
        scale,
        scale,
    ]
    runner = Nvfp4GateUpRunner()
    for tactic in runner.tactics:
        runner(operands, tactic=tactic)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = runner(operands, tactic=tactic)
        for _ in range(2):
            q, sf = torch.ops.trtllm.fp4_quantize(torch.randn_like(x) * 0.1, scale, 16, False)
            data.copy_(q)
            sa.copy_(sf)
            graph.replay()
            expected = runner(operands, tactic=-1)
            a = nvfp4_gemm._dequantize(
                actual[0][:rows].view(torch.uint8), actual[1].view(torch.uint8)
            )
            b = nvfp4_gemm._dequantize(
                expected[0][:rows].view(torch.uint8), expected[1].view(torch.uint8)
            )
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-3)
