<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Dense Qwen3.8-27B TP1 prototype

This opt-in ModelCore owns the text decoder's weights and forward, and reuses
native operators and a Triton input-normalization fusion. It targets the published 64-layer, 5120-hidden dense model
on SM100, SM103 and SM107 with TP1/PP1/CP1. The current experimental
decode fusions and NVFP4 tile changes are enabled on SM100; other admitted
architectures retain the existing-operator path.

The forward combines qkv/z and a/b projections at load time. At up to 32 rows,
per-tensor FP8 projections are autotuned against existing small-batch kernels.
The mixed FP8/BF16 projection runs in one warp-MMA launch when that tactic wins;
otherwise qkv/z and a/b run separately, retaining the BF16 a/b operands without
an output concatenation. GDN prefill uses the family's fused convolution and
preprocessing followed by an indexed FlashInfer scan. BF16-state decode uses
FlashInfer's public GDN implementation; FP32 state uses the family recurrence.
GDN retains the checkpoint's SiLU gate. The existing gated norm produces FP8
directly for the output projection.

The dense MLP concatenates gate/up projections. Native NVFP4 execution fuses
post-attention residual addition, norm and input quantization, then fuses
SwiGLU and down-projection input quantization. The quantized LM head is retained.
Full attention fuses interleaved Q/gate unpacking, Gemma QK norm and partial
RoPE. A second fusion combines sigmoid gating and FP8 output quantization.
Padded forwards retain the original path. Both use the existing runtime
attention backend. Backend selection, including
FlashInfer TRTLLM-gen, follows the normal runtime capabilities.

Only BF16-activation text inference is admitted, without speculative decoding,
LoRA or prefix block reuse. The checkpoint must have the exact admitted geometry, RoPE and
gating. Projection operands support BF16, per-tensor FP8, block FP8 and NVFP4;
NVFP4 concatenation requires identical global scales and preserves the packed
codes and block scales. FP8 concatenation uses the built-in mapper's common
weight scale convention. End-to-end qualification must be repeated for each
checkpoint/precision and GPU architecture being benchmarked.

## Running

Use the existing runtime options; there are no new configuration fields:

```yaml
modeling_v2: require
disable_mm_encoder: true
tensor_parallel_size: 1
kv_cache_config:
  enable_block_reuse: false
  mamba_ssm_cache_dtype: bfloat16
```

Add this to the benchmark/serve configuration normally used for the checkpoint.
Use `modeling_v2: "off"` for the built-in baseline with otherwise identical options.
The prototype is decorated with `disable_v2_by_default`; `require` also prevents
an unnoticed fallback. No wheel rebuild is needed when this source checkout is
the installed package. Existing CuTe/FlashInfer operators may JIT on first use.

For a bounded greedy generation check with warmup and CUDA graphs:

```bash
python tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_27b__sm_10x__tp1/validate.py \
  --model "$LLM_MODELS_ROOT/Qwen3.8-27B-NVFP4" \
  --implementation require --tokens 32 --batch 2 --output /tmp/qwen-v2.json
```

Repeat with `--implementation off --output /tmp/qwen-v1.json` and compare the
token sequences as well as text. The elapsed time in these files is a small
generation smoke measurement, not a throughput benchmark. Use the normal
benchmark harness for latency/concurrency sweeps after correctness qualification.

Unit tests under the matching `tests/unittest/_torch/modeling_v2/models/` path
cover projection packing, native FP4 handoffs, multi-step recurrent state,
slot indirection, padding, fresh-slot prefill masking and routing refusals.
The matching integration accuracy test runs the existing GSM8K reference.

## Qualification and retained results

The retained implementation is `04_runtime_overlap`. It keeps FlashInfer GDN,
the projection and attention fusions, and the SM100 NVFP4 changes described
above. BF16 gating projections use the existing small-batch GEMM dispatcher.
Convolution runs before waiting for a/b, and the executor loop uses its
execution stream to avoid two cross-stream waits per forward.

On the B200, using the supplied NVFP4 checkpoint and ISL 100 / OSL 600 dataset:

| Concurrency | Reference median | Retained median | Reduction |
|---|---:|---:|---:|
| 1 | 3042.08 ms | 2893.49 ms | 4.88% |
| 16 | 3570.11 ms | 3353.68 ms | 6.06% |
| 64 | 4703.62 ms | 4552.37 ms | 3.22% |

The checkpoint's attention projections remain FP8, its small a/b projections
BF16, and its MLP and LM head NVFP4. No checkpoint quantization was changed.
Focused validation covers 42 cases, including state updates, serial/parallel
agreement, CUDA graph replay, projection packing, and routing. Full GSM8K has
not been rerun for the retained optimizations; none reached the requested 10%
latency threshold. Other GPU architectures require separate qualification.

The separate z-projection scheduling trial regressed C1 to 2950.54 ms and was
reverted. The optimization session is stopped. Local reports, source snapshots
and exact benchmark commands are under `tmp/qwen27b-loop/04_runtime_overlap/`;
`tmp/qwen27b-loop/FINAL.json` records the retained result.

Run the existing accuracy test with the evaluation dependencies installed:

```bash
LLM_MODELS_ROOT=/path/to/models python -m pytest -s -q \
  tests/integration/defs/accuracy/modeling_v2/qwen4_exp/qwen3_8_27b__sm_10x__tp1/test_accuracy.py
```

That test evaluates all 1,319 GSM8K examples and requires the score to remain
within 0.5 percentage points of the existing model reference.
