# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local qualification of the dense TP1 prototype's changed fusion boundaries."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.qwen27b_mixed_in_proj import (
    qwen27b_mixed_in_proj,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.norm.rms_norm_gated_token_major import (
    rms_norm_gated_token_major,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.gdn_decode_rows_gated_norm import (
    gdn_decode_rows,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.weights import (
    Projection,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


@pytest.mark.parametrize("prefill", [0, 3])
@torch.inference_mode()
def test_gdn_block_and_fresh_slot(prefill: int) -> None:
    """Exercise the actual prefill/decode composition and fresh-slot masking."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.modeling import (
        DenseBlock,
    )

    torch.manual_seed(106)
    text = SimpleNamespace(
        hidden_size=512,
        intermediate_size=256,
        rms_norm_eps=1e-6,
        layer_types=["linear_attention"],
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    cfg = SimpleNamespace(
        pretrained_config=text,
        quant_config_dict={},
        quant_config=QuantConfig(),
    )
    block = DenseBlock(cfg, 0).cuda()
    for parameter in block.parameters():
        parameter.uniform_(-0.02, 0.02)
    block.gated_norm.fill_(1)
    rows = prefill + 2
    slots = torch.tensor([2, 1, 3] if prefill else [1, 3], dtype=torch.int32, device="cuda")
    offsets = [0, 3, 4, 5] if prefill else [0, 1, 2]
    qsl = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    initial = torch.tensor([False, True, True] if prefill else [True, True], device="cuda")
    step = (int(prefill > 0), prefill, rows, slots, initial, qsl, qsl.long())
    cache = SimpleNamespace(
        conv=torch.randn(4, 10240, 3, dtype=torch.bfloat16, device="cuda"),
        temporal=torch.randn(4, 48, 128, 128, dtype=torch.bfloat16, device="cuda") * 0.01,
    )
    second = SimpleNamespace(conv=cache.conv.clone(), temporal=cache.temporal.clone())
    if prefill:
        second.conv[2].zero_()
        second.temporal[2].zero_()
    sequential = SimpleNamespace(conv=second.conv.clone(), temporal=second.temporal.clone())
    x = torch.randn(rows, 512, dtype=torch.bfloat16, device="cuda")
    md = SimpleNamespace(
        mamba_metadata=SimpleNamespace(state_indices_decode=slots[int(prefill > 0) :].clone())
    )
    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream

    block.projection_stream = torch.cuda.Stream()
    block.projection_events = (torch.cuda.Event(), torch.cuda.Event())
    with with_multi_stream(True):
        actual = block.gdn(x, md, step, cache)
    block.projection_stream = None
    expected = block.gdn(x, md, step, second)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(cache.temporal, second.temporal, rtol=0, atol=0)
    torch.testing.assert_close(cache.conv, second.conv, rtol=0, atol=0)
    if prefill:
        # The context path and single-token path must implement the same
        # recurrence and state orientation, including their convolution.
        one_offsets = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        one_step = (0, 0, 1, slots[:1], None, one_offsets, one_offsets.long())
        decoded = torch.cat(
            [block.gdn(x[i : i + 1], None, one_step, sequential) for i in range(prefill)]
        )
        torch.testing.assert_close(actual[:prefill], decoded, rtol=0.04, atol=2e-5)
        torch.testing.assert_close(cache.temporal[2], sequential.temporal[2], rtol=0.03, atol=2e-5)
        torch.testing.assert_close(cache.conv[2], sequential.conv[2], rtol=0.02, atol=1e-4)


@pytest.mark.parametrize("rows", [1, 4, 32])
@torch.inference_mode()
def test_mixed_projection(rows: int) -> None:
    """The packed launch preserves BF16 a/b and calibrated FP8 qkvz arithmetic."""
    torch.manual_seed(100)
    x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16) * 0.1
    w8 = (torch.randn(16384, 5120, device="cuda") * 10).to(torch.float8_e4m3fn)
    w16 = torch.randn(96, 5120, device="cuda", dtype=torch.bfloat16) * 0.01
    xs, ws = torch.tensor([0.005], device="cuda"), torch.tensor([0.001], device="cuda")
    actual = qwen27b_mixed_in_proj(x, w8, w16, xs, ws)
    expected = qwen27b_mixed_in_proj.reference(x, w8, w16, xs, ws)
    torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.02)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_recurrent_steps_and_silu_gate(dtype: torch.dtype) -> None:
    """Check carried state, slot indirection, padding, and SiLU rather than sigmoid."""
    torch.manual_seed(102)
    rows, hk, hv, width = 4, 16, 48, 128
    pool = torch.randn(6, hv, width, width, device="cuda", dtype=dtype) * 0.02
    reference = pool.clone()
    slots = torch.tensor([4, 1, -1, 2], device="cuda", dtype=torch.int32)
    alog = torch.randn(hv, device="cuda")
    dt = torch.randn(hv, device="cuda")
    weight = torch.randn(width, device="cuda", dtype=torch.bfloat16)
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.modeling import (
        DenseBlock,
    )

    layer = SimpleNamespace(hk=hk, hv=hv, dk=width, dv=width, a_log=alog, dt_bias=dt)
    for _ in range(8):
        proj = (
            torch.randn(
                rows, (2 * hk + 2 * hv) * width + 2 * hv, device="cuda", dtype=torch.bfloat16
            )
            * 0.3
        )
        out = torch.zeros(rows, hv * width, device="cuda", dtype=torch.bfloat16)
        expected, reference = gdn_decode_rows.reference(
            proj, reference, slots, alog, dt, hk, width, out
        )
        DenseBlock.decode_recurrent(layer, proj, pool, slots, out)
        # FlashInfer leaves inactive rows unspecified; only live outputs and
        # the complete persistent state are part of the runtime contract.
        active = slots >= 0
        torch.testing.assert_close(out[active], expected[active], atol=0.002, rtol=0.02)
        # Slot zero is the runtime's writable null buffer. Negative FI
        # indices redirect there; persistent request slots start at one.
        torch.testing.assert_close(pool[1:], reference[1:], atol=0.002, rtol=0.02)
        z = proj[:, (2 * hk + hv) * width : (2 * hk + 2 * hv) * width].view(rows, hv, width)
        actual = rms_norm_gated_token_major(
            out.view(-1, width), z, weight, 1e-6, gate_activation="silu"
        )
        ref = out.float().view(rows, hv, width)
        ref = ref * torch.rsqrt(ref.square().mean(-1, keepdim=True) + 1e-6)
        ref = ref * weight.float() * torch.nn.functional.silu(z.float())
        torch.testing.assert_close(actual.view_as(z), ref.to(torch.bfloat16), atol=0.008, rtol=0.02)


@torch.inference_mode()
@pytest.mark.parametrize("scale_mismatch", [None, "input_scale", "weight_scale_2"])
def test_native_nvfp4_fused_projection(scale_mismatch: str | None) -> None:
    """Concatenated packed weights/scales equal two independent native GEMMs."""
    torch.manual_seed(104)
    names = ("gate", "up")
    configs = {name: SimpleNamespace(quant_algo=QuantAlgo.NVFP4) for name in names}
    source = {}
    for name in names:
        source[name + ".weight"] = torch.randint(
            0, 256, (128, 256), dtype=torch.uint8, device="cuda"
        )
        source[name + ".weight_scale"] = torch.ones(
            128, 32, dtype=torch.float8_e4m3fn, device="cuda"
        )
        source[name + ".weight_scale_2"] = torch.tensor(0.01, device="cuda")
        source[name + ".input_scale"] = torch.tensor(0.001, device="cuda")
    if scale_mismatch is not None:
        source["up." + scale_mismatch] *= 2
    fused = Projection(names, (128, 128), 512, configs).cuda()
    fused.load(source, set())
    separate = [Projection((name,), (128,), 512, configs).cuda() for name in names]
    for linear in separate:
        linear.load(source, set())
    x = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
    expected = torch.cat([linear(x) for linear in separate], dim=-1)
    if scale_mismatch is None:
        assert not fused.parts
        torch.testing.assert_close(fused(x), expected, atol=0.008, rtol=0.02)
    else:
        assert fused.algo == QuantAlgo.MIXED_PRECISION
        torch.testing.assert_close(fused(x), expected, atol=0, rtol=0)
        for part, name in zip(fused.parts, names):
            torch.testing.assert_close(part.weight, source[name + ".weight"], atol=0, rtol=0)
    # Feed an existing fused SwiGLU/quantization operator directly to the
    # projection, including its typed FP4/FP8 outputs.
    configs["down"] = SimpleNamespace(quant_algo=QuantAlgo.NVFP4)
    for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
        value = source["gate." + suffix]
        source["down." + suffix] = (
            value[:, : value.shape[1] // 4].contiguous() if value.ndim == 2 else value.clone()
        )
    down = Projection(("down",), (128,), 128, configs).cuda()
    down.load(source, set())
    projected = fused(x)
    packed = torch.ops.trtllm.swiglu_nvfp4_quantize(projected, down.quant_scale)
    ordinary = torch.ops.trtllm.flashinfer_silu_and_mul(projected)
    torch.testing.assert_close(down(packed), down(ordinary), atol=0.008, rtol=0.04)


@torch.inference_mode()
def test_mixed_format_projection_and_fp8_controls() -> None:
    """Mixed QKV/Z and narrow FP8 A/B preserve each calibrated operand."""
    torch.manual_seed(109)
    names = ("qkv", "z", "a", "b")
    rows = (128, 128, 48, 48)
    configs = {
        name: SimpleNamespace(quant_algo=QuantAlgo.NVFP4 if name == "z" else QuantAlgo.FP8)
        for name in names
    }
    source = {}
    for index, (name, count) in enumerate(zip(names, rows)):
        if name == "z":
            source[name + ".weight"] = torch.randint(
                0, 256, (count, 256), dtype=torch.uint8, device="cuda"
            )
            source[name + ".weight_scale"] = torch.ones(
                count, 32, dtype=torch.float8_e4m3fn, device="cuda"
            )
            source[name + ".weight_scale_2"] = torch.tensor([0.01], device="cuda")
        else:
            source[name + ".weight"] = torch.randn(count, 512, device="cuda").to(
                torch.float8_e4m3fn
            )
            source[name + ".weight_scale"] = torch.tensor([0.01 * (index + 1)], device="cuda")
        source[name + ".input_scale"] = torch.tensor([0.01 * (index + 1)], device="cuda")
    qkvz = Projection(names[:2], rows[:2], 512, configs).cuda()
    ab = Projection(names[2:], rows[2:], 512, configs, preserve_fp8_scales=True).cuda()
    consumed = set()
    for projection in (qkvz, ab):
        projection.load(source, consumed)
        assert projection.algo == QuantAlgo.MIXED_PRECISION
        assert projection.weight is None
    assert consumed == set(source)
    independent = [
        Projection((name,), (count,), 512, configs).cuda() for name, count in zip(names, rows)
    ]
    for projection in independent:
        projection.load(source, set())
    x = torch.randn(4, 512, dtype=torch.bfloat16, device="cuda")

    def check() -> None:
        values = [projection(x) for projection in independent]
        torch.testing.assert_close(qkvz(x), torch.cat(values[:2], dim=-1), atol=0, rtol=0)
        torch.testing.assert_close(ab(x), torch.cat(values[2:], dim=-1), atol=0, rtol=0)

    check()
    for part in ab.parts:
        name = part.names[0]
        assert torch.equal(
            part.weight.view(torch.uint8), source[name + ".weight"].view(torch.uint8)
        )
        torch.testing.assert_close(
            part.weight_scale, source[name + ".weight_scale"], atol=0, rtol=0
        )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_qkvz, captured_ab = qkvz(x), ab(x)
    x.mul_(0.5)
    graph.replay()
    torch.testing.assert_close(captured_qkvz, qkvz(x), atol=0, rtol=0)
    torch.testing.assert_close(captured_ab, ab(x), atol=0, rtol=0)
    with pytest.raises(TypeError, match="unquantized"):
        qkvz(x.to(torch.float8_e4m3fn))


@torch.inference_mode()
def test_full_attention_fused_boundaries() -> None:
    """Check Q/G layout, Gemma norm, partial RoPE, and bit-exact FP8 gating."""
    from tensorrt_llm._torch.attention.kernels.fused_qk_norm_rope_gate import (
        fused_qkv_gemma_rmsnorm_rope_gate,
        fused_sigmoid_mul_fp8,
        fused_sigmoid_mul_inplace,
    )

    torch.manual_seed(108)
    rows, hq, hkv, width = 4, 24, 4, 256
    qdim, kvdim = hq * width, hkv * width
    combined = torch.randn(rows, 2 * qdim + 2 * kvdim, dtype=torch.bfloat16, device="cuda")
    qw = torch.randn(width, dtype=torch.bfloat16, device="cuda") * 0.1
    kw = torch.randn_like(qw) * 0.1
    pos = torch.tensor([0, 100, 599, 1023], dtype=torch.int32, device="cuda")
    inv = 10000000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32, device="cuda") / 64)
    angles = torch.arange(1024, dtype=torch.float32, device="cuda")[:, None] * inv[None, :]
    table = torch.stack((angles.cos(), angles.sin()), dim=1).contiguous()
    actual, gate = fused_qkv_gemma_rmsnorm_rope_gate(
        combined, qw, kw, table, pos, 1e-6, hq, hkv, width, 64
    )
    qg = combined[:, : 2 * qdim].reshape(rows, hq, 2 * width)
    query = qg[:, :, :width]
    key = combined[:, 2 * qdim : 2 * qdim + kvdim].reshape(rows, hkv, width)
    expected = []
    for operand, weight in ((query, qw), (key, kw)):
        norm = operand.float() * torch.rsqrt(operand.float().square().mean(-1, keepdim=True) + 1e-6)
        norm = (norm * (1 + weight.float())).to(torch.bfloat16)
        rotated = norm.clone()
        first, second = norm[:, :, :32].float(), norm[:, :, 32:64].float()
        cosine, sine = table[pos.long(), 0][:, None, :], table[pos.long(), 1][:, None, :]
        rotated[:, :, :32] = (first * cosine - second * sine).to(torch.bfloat16)
        rotated[:, :, 32:64] = (second * cosine + first * sine).to(torch.bfloat16)
        expected.append(rotated.reshape(rows, -1))
    expected.append(combined[:, -kvdim:])
    torch.testing.assert_close(actual, torch.cat(expected, dim=-1), rtol=0.01, atol=0.008)
    torch.testing.assert_close(gate, qg[:, :, width:], rtol=0, atol=0)
    output = torch.randn(rows, qdim, dtype=torch.bfloat16, device="cuda")
    scale = torch.tensor([0.01], device="cuda")
    quantized = fused_sigmoid_mul_fp8(output, gate, scale)
    unfused = output.clone()
    fused_sigmoid_mul_inplace(unfused, gate)
    reference, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(unfused, scale)
    torch.testing.assert_close(
        quantized.view(torch.uint8), reference.view(torch.uint8), rtol=0, atol=0
    )


@pytest.mark.parametrize("rows", [1, 16, 64, 128, 256])
@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_input_norm_dual(rows: int, has_residual: bool, dtype: torch.dtype) -> None:
    """Preserve unrounded residual sums, Gemma bias, BF16 rounding and graph replay."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.ops.input_norm import (
        gemma_norm_dual,
    )

    torch.manual_seed(112)
    x = torch.randn(rows, 5120, device="cuda", dtype=dtype)
    weight = (torch.randn(5120, device="cuda") * 0.1).bfloat16()
    scale = torch.full((1,), 0.017, device="cuda", dtype=torch.float32)
    residual = torch.randn_like(x, dtype=torch.bfloat16) if has_residual else None
    saved = residual.clone() if residual is not None else None
    reference_residual = saved.clone() if saved is not None else None
    gemma_norm_dual.is_valid(x, residual, weight, scale, 1e-6)
    gemma_norm_dual(x, residual, weight, scale, 1e-6)
    if residual is not None:
        residual.copy_(saved)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y, q = gemma_norm_dual(x, residual, weight, scale, 1e-6)
    for _ in range(2):
        graph.replay()
        expected = x.bfloat16().clone()
        if reference_residual is None:
            expected = torch.ops.trtllm.flashinfer_gemma_rmsnorm(expected, weight, 1e-6)
        else:
            torch.ops.trtllm.flashinfer_gemma_fused_add_rmsnorm(
                expected, reference_residual, weight, 1e-6
            )
            torch.testing.assert_close(residual, reference_residual, atol=0, rtol=0)
        expected_q, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(expected, scale)
        # Different FP32 reduction orders can cross a BF16 rounding boundary.
        torch.testing.assert_close(y, expected, atol=0, rtol=0.008)
        torch.testing.assert_close(q.float(), expected_q.float(), atol=0, rtol=0.125)
        assert (q.view(torch.uint8) != expected_q.view(torch.uint8)).float().mean().item() < 0.001


@pytest.mark.parametrize("rows", [1, 16])
@pytest.mark.parametrize("down", [False, True])
@torch.inference_mode()
def test_nvfp4_decode_small_n(rows: int, down: bool) -> None:
    """Check each narrow MMA branch with nonuniform block scales and real MLP shapes."""
    from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.ops.nvfp4_decode import (
        nvfp4_small_n,
    )

    torch.manual_seed(117)
    n, k = (5120, 17408) if down else (34816, 5120)
    data = torch.randint(0, 256, (rows, k // 2), device="cuda", dtype=torch.uint8)
    weight = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)

    def scales(count: int) -> torch.Tensor:
        raw = (torch.rand(count, k // 16, device="cuda") * 1.75 + 0.25).to(torch.float8_e4m3fn)
        return torch.ops.trtllm.block_scale_interleave(raw.view(torch.uint8))

    act_scale, weight_scale = scales(128), scales(n)
    alpha = torch.full((1,), 0.0001, device="cuda", dtype=torch.float32)
    args = (data, weight, act_scale, weight_scale, alpha)
    nvfp4_small_n.is_valid(*args)
    actual = nvfp4_small_n(*args)
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVFP4BlackwellRunner

    stock = CuteDSLNVFP4BlackwellRunner(torch.bfloat16)(
        list(args), tactic=((256, 64), (2, 1), True, False)
    )
    torch.testing.assert_close(actual, stock, atol=0, rtol=0)
    with true_fp32_matmul():
        expected = nvfp4_small_n.reference(*args)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0.008)


@pytest.mark.parametrize("rows", [1, 16, 64])
@pytest.mark.parametrize("split", [2, 4])
@torch.inference_mode()
def test_nvfp4_decode_split_down(rows: int, split: int) -> None:
    """Split-K sums and scales in FP32, including CUDA graph replay initialization."""
    from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.ops.nvfp4_mlp import (
        Nvfp4SplitDownRunner,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.ops.nvfp4_split_down import (
        nvfp4_split_down,
    )

    torch.manual_seed(119)
    n, k = 5120, 17408
    data = torch.randint(0, 256, (rows, k // 2), device="cuda", dtype=torch.uint8)
    weight = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)

    def scales(count: int) -> torch.Tensor:
        raw = (torch.rand(count, k // 16, device="cuda") * 1.75 + 0.25).to(torch.float8_e4m3fn)
        return torch.ops.trtllm.block_scale_interleave(raw.view(torch.uint8))

    act_scale, weight_scale = scales(128), scales(n)
    alpha = torch.full((1,), 0.0001, device="cuda", dtype=torch.float32)
    args = (data, weight, act_scale, weight_scale, alpha)
    nvfp4_split_down.is_valid(*args)
    with true_fp32_matmul():
        expected = nvfp4_split_down.reference(*args)
    runner = Nvfp4SplitDownRunner()
    runner(list(args), tactic=split)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = runner(list(args), tactic=split)
    assert actual.dtype == torch.float32
    for _ in range(2):
        graph.replay()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize("rows", [33, 64])
@pytest.mark.parametrize("load_capability", [(10, 0), (10, 3), (10, 7)])
@torch.inference_mode()
def test_nvfp4_fused_decode_mlp(rows: int, load_capability, monkeypatch) -> None:
    """The native FC1 fusion handles paired scales, partial rows and graph replay."""
    from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
    from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_27b__sm_10x__tp1.modeling import (
        DenseBlock,
    )

    class PackedDown(torch.nn.Module):
        algo = QuantAlgo.NVFP4

        def __init__(self) -> None:
            super().__init__()
            self.quant_scale = torch.tensor([100.0], device="cuda")

        def forward(self, value):
            return value

    torch.manual_seed(129)
    n, k = 34816, 5120
    names = ("mlp.gate_proj", "mlp.up_proj")
    projection = Projection(names, (n // 2, n // 2), k, {}, QuantAlgo.NVFP4).cuda()
    weight = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
    scale = (torch.rand(n, k // 16, device="cuda") * 1.75 + 0.25).to(torch.float8_e4m3fn)
    source = {}
    for index, name in enumerate(names):
        source[name + ".weight"] = weight[index * n // 2 : (index + 1) * n // 2]
        source[name + ".weight_scale"] = scale[index * n // 2 : (index + 1) * n // 2]
        source[name + ".input_scale"] = torch.tensor([0.1], device="cuda")
        source[name + ".weight_scale_2"] = torch.tensor([0.01], device="cuda")
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_capability", lambda *args: load_capability)
        projection.load(source, set())
    block = DenseBlock.__new__(DenseBlock)
    torch.nn.Module.__init__(block)
    block.gate_up, block.down = projection, PackedDown()
    assert projection.swiglu_weight is not None
    assert projection.small_n_decode
    data = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8, device="cuda")
    raw_scale = (torch.rand(128, k // 16, device="cuda") * 1.75 + 0.25).to(torch.float8_e4m3fn)
    packed_scale = torch.ops.trtllm.block_scale_interleave(raw_scale.view(torch.uint8))
    block.mlp((data, packed_scale))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = block.mlp((data, packed_scale))
    b = nvfp4_gemm._dequantize(projection.weight, projection.weight_scale)
    for _ in range(2):
        data.random_(0, 256)
        graph.replay()
        unfused = torch.ops.trtllm.swiglu_nvfp4_quantize(
            projection((data, packed_scale)), block.down.quant_scale
        )
        with true_fp32_matmul():
            projected = nvfp4_gemm._dequantize(data, packed_scale) @ b.T * projection.alpha
        reference = torch.nn.functional.silu(projected[:, : n // 2]) * projected[:, n // 2 :]

        def relative_error(pair):
            decoded = nvfp4_gemm._dequantize(pair[0].view(torch.uint8), pair[1].view(torch.uint8))
            decoded = decoded / block.down.quant_scale
            return (decoded - reference).square().mean().sqrt() / reference.square().mean().sqrt()

        fused_error, unfused_error = relative_error(actual), relative_error(unfused)
        assert fused_error < 0.12
        assert fused_error <= unfused_error * 1.02


@pytest.mark.parametrize("load_capability", [(10, 0), (10, 3), (10, 7)])
@torch.inference_mode()
def test_fp8_decode_output_gemv(load_capability, monkeypatch) -> None:
    """The CUDA-core GEMV preserves FP8 projection scales across graph replays."""
    from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul

    torch.manual_seed(130)
    name = "linear_attn.out_proj"
    projection = Projection((name,), (5120,), 6144, {}, QuantAlgo.FP8).cuda()
    source = {
        name + ".weight": (torch.randn(5120, 6144, device="cuda") * 0.2).to(torch.float8_e4m3fn),
        name + ".weight_scale": torch.tensor([0.05], device="cuda"),
        name + ".input_scale": torch.tensor([0.1], device="cuda"),
    }
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_capability", lambda *args: load_capability)
        projection.load(source, set())
    assert projection.fp8_output_gemv
    x = torch.randn(1, 6144, device="cuda", dtype=torch.bfloat16) * 0.2
    q = (x.float() / projection.input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    actual_bf16 = projection(x)
    projection(q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = projection(q)
    for iteration in range(2):
        if iteration:
            q.copy_((torch.randn_like(x).float() * 2).to(torch.float8_e4m3fn))
        graph.replay()
        with true_fp32_matmul():
            expected = (
                (q.float() @ projection.weight.float().T)
                * projection.input_scale
                * projection.weight_scale
            ).bfloat16()
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.0001)
        if not iteration:
            torch.testing.assert_close(actual_bf16, expected, rtol=0.01, atol=0.0001)


@torch.inference_mode()
def test_native_quantized_head_call_interface() -> None:
    """The stock MTP shared head passes LMHead kwargs to the native projection."""
    projection = Projection(("lm_head",), (8,), 4, {}).cuda()
    projection.weight.data.fill_(0.5)
    x = torch.ones(2, 4, dtype=torch.bfloat16, device="cuda")
    expected = projection(x)
    torch.testing.assert_close(
        projection(x, mapping_lm_head_tp=None, is_spec_decoding_head=True), expected
    )
    with pytest.raises(ValueError, match="TP mapping"):
        projection(x, mapping_lm_head_tp=object(), is_spec_decoding_head=True)
