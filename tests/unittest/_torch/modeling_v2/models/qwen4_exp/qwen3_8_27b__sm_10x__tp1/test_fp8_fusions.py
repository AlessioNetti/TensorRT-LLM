# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small graph-replay checks for block-FP8 activation handoffs."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.ops.fp8_fusions import (
    norm_block_fp8,
    swiglu_block_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.weights import (
    Projection,
)
from tensorrt_llm.quantization.mode import QuantAlgo


@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("specialize_rows", [False, True])
@torch.inference_mode()
def test_block_fp8_norm_replay(
    has_residual: bool, dtype: torch.dtype, specialize_rows: bool
) -> None:
    """Partial row tiles preserve BF16 rounding, scale layout and residual updates."""
    torch.manual_seed(214)
    x = torch.randn(3, 640, device="cuda", dtype=dtype)
    weight = (torch.randn(640, device="cuda") * 0.1).bfloat16()
    residual = torch.randn_like(x, dtype=torch.bfloat16) if has_residual else None
    initial = residual.clone() if residual is not None else None
    norm_block_fp8(x, residual, weight, 1e-6, specialize_rows=specialize_rows)
    if residual is not None:
        residual.copy_(initial)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y, (q, scales) = norm_block_fp8(x, residual, weight, 1e-6, specialize_rows=specialize_rows)
    for _ in range(2):
        x.normal_()
        reference = x.bfloat16().clone()
        reference_residual = residual.clone() if residual is not None else None
        if reference_residual is None:
            reference = torch.ops.trtllm.flashinfer_gemma_rmsnorm(reference, weight, 1e-6)
        else:
            torch.ops.trtllm.flashinfer_gemma_fused_add_rmsnorm(
                reference, reference_residual, weight, 1e-6
            )
        expected_q, expected_scales = torch.ops.trtllm.fp8_quantize_1x128(reference)
        graph.replay()
        torch.testing.assert_close(y, reference, atol=0, rtol=0.008)
        torch.testing.assert_close(q.float(), expected_q.float(), atol=0, rtol=0.125)
        torch.testing.assert_close(scales, expected_scales, atol=1e-10, rtol=0.008)
        if residual is not None:
            torch.testing.assert_close(residual, reference_residual, atol=0, rtol=0)
        varied = x[:2]
        _, packed = norm_block_fp8(
            varied, None, weight, 1e-6, store_bf16=False, specialize_rows=specialize_rows
        )
        expected = torch.ops.trtllm.fp8_quantize_1x128(
            torch.ops.trtllm.flashinfer_gemma_rmsnorm(varied.bfloat16(), weight, 1e-6)
        )
        torch.testing.assert_close(packed[0].float(), expected[0].float(), atol=0, rtol=0.125)
        torch.testing.assert_close(packed[1], expected[1], atol=1e-10, rtol=0.008)


@pytest.mark.parametrize("specialize_rows", [False, True])
@torch.inference_mode()
def test_block_fp8_swiglu_projection_replay(specialize_rows: bool) -> None:
    """A partial four-group tile feeds the actual packed-input projection under graphs."""
    torch.manual_seed(215)
    x = torch.randn(3, 1280, device="cuda", dtype=torch.bfloat16)
    projection = Projection(("w",), (256,), 640, {}, QuantAlgo.FP8_BLOCK_SCALES).cuda()
    projection.weight.copy_(torch.randn(256, 640, device="cuda").to(torch.float8_e4m3fn))
    projection.weight_scale.fill_(0.01)
    projection(swiglu_block_fp8(x, specialize_rows=specialize_rows))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        packed = swiglu_block_fp8(x, specialize_rows=specialize_rows)
        output = projection(packed)
    for _ in range(2):
        x.normal_()
        gate_up = torch.ops.trtllm.flashinfer_silu_and_mul(x)
        expected_q, expected_scales = torch.ops.trtllm.fp8_quantize_1x128(gate_up)
        expected = projection(gate_up)
        graph.replay()
        torch.testing.assert_close(packed[0].float(), expected_q.float(), atol=0, rtol=0.125)
        torch.testing.assert_close(packed[1], expected_scales, atol=1e-10, rtol=1e-5)
        torch.testing.assert_close(output, expected, atol=0.005, rtol=0.01)


@torch.inference_mode()
def test_block_fp8_decode_preserves_native_operands() -> None:
    """Decode copies retain native fallback operands and match the MXFP8 matrix product."""
    from tensorrt_llm._torch.kernels.blackwell import fp8_block_scale_low_m_gemm as lowm
    from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.ops.fp8_decode import (
        BlockFP8DecodeRunner,
    )
    from tensorrt_llm.quantization.utils.fp8_utils import unpack_col_major_tma_aligned_packed_tensor

    torch.manual_seed(216)
    weight = torch.randn(256, 256, device="cuda").to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.01, 0.03], [0.02, 0.05]], device="cuda")
    original_weight, original_scale = weight.clone(), scale.clone()
    projection = Projection(("w",), (256,), 256, {}, QuantAlgo.FP8_BLOCK_SCALES).cuda()
    projection.use_fp8_block_decode = True
    projection.load({"w.weight": weight, "w.weight_scale_inv": scale}, set())
    if projection.fp8_decode_weight is None:
        pytest.skip("The MXFP8 alternative requires a supported CuTe DSL device")
    torch.testing.assert_close(weight.view(torch.uint8), original_weight.view(torch.uint8))
    torch.testing.assert_close(
        projection.weight.view(torch.uint8), original_weight.view(torch.uint8)
    )
    torch.testing.assert_close(scale, original_scale, atol=0, rtol=0)
    torch.testing.assert_close(projection.weight_scale, original_scale, atol=0, rtol=0)
    unpacked = unpack_col_major_tma_aligned_packed_tensor(projection.fp8_decode_scale, 256, 2)
    dequant_weight = projection.fp8_decode_weight.float() * unpacked.repeat_interleave(128, dim=1)
    x = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)
    runner = BlockFP8DecodeRunner()
    inputs = [
        x,
        projection.weight,
        projection.weight_scale,
        projection.fp8_decode_weight,
        projection.fp8_decode_scale,
    ]
    runner(inputs, tactic=1)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = runner(inputs, tactic=1)
    for _ in range(2):
        x.normal_()
        q, exponent = lowm.mxfp8_quantize_reference(x)
        dequant_x = q.float() * torch.pow(2.0, exponent.float() - 127).repeat_interleave(32, dim=1)
        with true_fp32_matmul():
            expected = dequant_x @ dequant_weight.t()
        graph.replay()
        torch.testing.assert_close(output.float(), expected, atol=0.005, rtol=0.01)


def test_block_fp8_decode_uses_profile_width() -> None:
    """A prefill warmup must expose decode tactics for its smaller generated profiles."""
    from tensorrt_llm._torch.autotuner import OptimizationProfile, StaticDim
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.ops.fp8_decode import (
        BlockFP8DecodeRunner,
    )

    runner = BlockFP8DecodeRunner()
    inputs = [torch.empty(2048, 256, device="meta")]
    decode = OptimizationProfile([[StaticDim(16), StaticDim(256)]])
    prefill = OptimizationProfile([[StaticDim(2048), StaticDim(256)]])
    assert runner.get_valid_tactics(inputs, decode) == [0, 1]
    assert runner.get_valid_tactics(inputs, prefill) == [0]
