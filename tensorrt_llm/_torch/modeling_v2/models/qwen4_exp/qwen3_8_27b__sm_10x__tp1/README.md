<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Dense Qwen3.8-27B TP1 prototype

This opt-in ModelCore owns the text decoder's weights and forward, and reuses
native operators and a Triton input-normalization fusion. It targets the published 64-layer, 5120-hidden dense model
on SM100, SM103 and SM107 with TP1/PP1/CP1. Decode fusions and NVFP4
tile specializations admit all three architectures, including the fused input
normalization, FP32 split-K down projection, fused NVFP4 gate/up and narrow
NVFP4 GEMMs. SM103 admission and prepared-weight loading are covered by
simulated-capability checks on B200; B300 hardware qualification remains pending.

The forward combines qkv/z and a/b projections at load time. At up to 32 rows,
per-tensor FP8 projections are autotuned against existing small-batch kernels.
The mixed FP8/BF16 projection runs in one warp-MMA launch when that tactic wins;
otherwise qkv/z and a/b run separately, retaining the BF16 a/b operands without
an output concatenation. GDN prefill uses the family's fused convolution and
preprocessing followed by an indexed FlashInfer scan. BF16-state decode uses
FlashInfer's public GDN implementation, which JITs its own CuTe-DSL kernel;
FP32 state uses the family recurrence.
GDN retains the checkpoint's SiLU gate. The existing gated norm produces FP8
directly for the output projection.

The dense MLP concatenates gate/up projections. Native NVFP4 execution fuses
post-attention residual addition, norm and input quantization, then fuses
SwiGLU and down-projection input quantization. For 33–256 rows on
SM100/SM103/SM107, the native FC1 + SwiGLU + FP4-output fusion bypasses the
intermediate BF16 gate/up tensor and separate activation launch. Its
interleaved up/gate weights and scales are prepared at load time; the original
operands remain available for other row counts. The partial-row specialization
calls the native runner with a bounded single-CTA tactic search, described
under NVFP4 MLP autotuning below. Those additional buffers total
about 6 GiB for this model. The native epilogue changes intermediate rounding,
so accuracy qualification uses batch 64 to exercise the fused path.
The 65–256-row extension was checked with a B200 microbenchmark at 65, 96,
128, 129, 192 and 256 rows using synthetic operands at the model's native
dimensions. With cold L2 and CUDA graphs, the full MLP was 11–23% faster than
the unfused FC1 path, using the same generic down projection for both paths.
Numerical smoke checks passed; these measurements do not establish full-model
accuracy or Rubin performance. Local artifacts are under
`tmp/qwen27b-mlp-threshold-20261210/`. The FP32-output down-projection
specialization retains its separate 64-row limit.
Fused input normalization with BF16 and static FP8 outputs also runs through
256 rows on SM100/SM103/SM107 when the attention input projection uses per-tensor
FP8. B200 CUDA-graph microbenchmarks at 128 and 256 rows reduced normalization
and quantization latency by 23% and 14%, respectively, for BF16 input with
residual addition. Numerical smoke checks covered both input precisions and
residual modes; artifacts are under `tmp/qwen27b-norm-threshold-20261210/`.
These isolated measurements do not establish full-model or Rubin speedups.
The quantized LM head is retained.
Full attention fuses interleaved Q/gate unpacking, Gemma QK norm and partial
RoPE. A second fusion combines sigmoid gating and FP8 output quantization.
Single-row FP8 output projections of shape 5120 x 6144 use the existing
CUDA-core GEMV on SM100/SM103/SM107. Padded forwards retain the original path.
Both use the existing runtime attention backend. Backend selection, including
FlashInfer TRTLLM-gen, follows the normal runtime capabilities.

Only BF16-activation text inference is admitted, with ordinary decoding, native
linear MTP-Eagle or one-engine DFlash2/DSpark using a standalone drafter checkpoint, without LoRA or prefix
block reuse. The checkpoint must have the exact admitted geometry, RoPE and
gating. Projection operands support BF16, per-tensor FP8, block FP8 and NVFP4;
NVFP4 concatenation uses identical global scales and preserves the packed
codes and block scales. When NVFP4 input/global weight scales differ, the
operands execute independently and their BF16 outputs are concatenated. Mixed
formats use this independent path too, including FP8 GDN QKV with NVFP4 Z.
Each operand retains its own activation quantization and weight scales.
FP8 concatenation uses the built-in mapper's common weight scale convention,
except for GDN A/B: differing scales keep those sensitive controls independent
to avoid additional weight rounding. BF16 A/B retain the original fused path.
Global block-FP8 checkpoints honor the family's normalized A/B exclusions and
load TP1 QKV/Z in their checkpoint block-FP8 format.
FP8 KV-cache calibration accepts both the legacy shared scale and ModelOpt's
`k_proj.k_scale` / `v_proj.v_scale` pair. The shared-scale attention backend
uses their maximum for both K and V; missing pairs or invalid scales are rejected.
End-to-end qualification must be repeated for each
checkpoint/precision and GPU architecture being benchmarked.

### Standalone DFlash2 and DSpark

The target retains its own FP8 or NVFP4 projection operands. The drafter loads
its own config and weights and shares the target's embedding and quantized LM
head through the existing one-engine DFlash worker. Target capture taps fold
the post-MLP residual before the next layer's normalization. GDN uses the
family's multi-token verification, convolution history and accepted-prefix
state recovery, including its selected replay implementation. Ordinary decoding
continues to use this target's specialized one-token GDN path.

Add the existing speculative configuration to the serving/benchmark YAML:

```yaml
speculative_config:
  decoding_type: DFlash
  speculative_model: /path/to/Qwen3.8-27B-DFlash2
  max_draft_len: 7
  attention_backend: VANILLA
```

The example drafter has block size 8; use the checkpoint's block size minus one
for `max_draft_len`. Capture layers and DFlash2 identification come from its
config. Reserve at least `max_batch_size * (max_draft_len + 1)` target tokens
in `max_num_tokens`. Bundled DFlash drafter tensors and separate-engine drafting are
not implemented by this target. Keep the drafter's config/quantization intact;
it does not inherit the target's NVFP4/FP8 weight recipe.

DSpark uses the same target hidden-state capture and GDN replay adapter,
alongside the existing standalone DSpark worker and its Markov head. The
drafter retains its physical backbone block while the target verifies the
batch-dependent prefix. For a seven-token DSpark checkpoint:

```yaml
speculative_config:
  decoding_type: DSpark
  speculative_model: /path/to/Qwen3.8-27B-DSpark
  max_draft_len: 7
  draft_len_schedule:
    1: 7
    2: 3
    3: 0
```

This verifies seven drafts at batch one, three at batch two, and none at
batch three or above. The standalone DSpark path requires BF16 recurrent
state and at most seven drafts, using the CuTe GDN replay backend. Confidence
scheduling, acceptance-rate cutoffs and embedded DSpark drafters are declined.
Its checkpoint block size must match `max_draft_len`; schedule values need not
match the proposal block size. Reserve verification capacity as for DFlash2.
While verification is disabled, scheduled DSpark still appends captured target
features to its context K/V cache so drafting can resume with the complete
context. It skips the drafter backbone in those steps; context projection and
cache maintenance still run.

For a bounded check, add `--drafter /path/to/Qwen3.8-27B-DFlash2` or
`--dspark /path/to/Qwen3.8-27B-DSpark` to `validate.py`
below. Repeat with `--implementation off` for the V1 DFlash2 target and without
either drafter option for ordinary decoding. For DFlash2, `--ssm-dtype float32`
selects the other supported recurrent-state precision. `--chat-template` applies the chat format
with thinking disabled; use the same flag on comparisons. The JSON includes
speculative iteration statistics and mean acceptance length.
The component tests cover block verification,
different rejection boundaries, slot indirection and subsequent CUDA-graph
execution with per-tensor FP8, block FP8 and NVFP4 output projections and
BF16/FP32 recurrent state. These small state tests run under the existing B200
unit-test directory entry. Full-model acceptance and accuracy must be qualified
for each target/drafter checkpoint pair.

B200 qualification: 72 routing/component tests passed. With four raw prompts,
32 generated tokens and batch size 2, block-FP8 DFlash2 matched ordinary V2
decoding token for token. NVFP4 DFlash2 matched V1 DFlash2 on all four prompts;
it matched ordinary V2 on two of four. An additional NVFP4 run with FP32
recurrent state reached the configured 64-token sequence limit successfully.
DFlash2 has not yet been qualified on full GSM8K or benchmark latency sweeps.

DSpark B200 smoke qualification: 403 unit/component tests passed, and both FP8
and NVFP4 targets ran with V2 required, natural acceptance and CUDA graphs.
Executor statistics confirmed seven, three and zero verified drafts at batch
sizes one, two and three, respectively. A surviving 256-token request crossed
from drafting into zero drafting and back while companion requests arrived and
finished. The drafter backbone block remained seven positions wide. Against
ordinary greedy decoding, 6/9 FP8 and 2/9 NVFP4 short-request outputs matched
token for token; the longer outputs also differed. These smoke checks establish
execution and schedule coverage, not accuracy parity or a performance gain.
DSpark has not been qualified on full GSM8K or on Rubin hardware. Local logs,
outputs and the qualification summary are in `tmp/qwen27b-dspark-20261209/`.
The ordinary-decoding and native-MTP results below do not qualify DSpark.

## Native MTP

The embedded Qwen prediction head uses the existing one-engine MTP-Eagle worker,
Qwen MTP layer, attention implementation and recurrent-state recovery. The single
trained head is reused for each draft position. Enable it with:

```yaml
speculative_config:
  decoding_type: MTP
  max_draft_len: 3
```

`max_draft_len` is tunable between runs. Batch-dependent draft lengths use the
existing `draft_len_schedule` option, for example:

```yaml
speculative_config:
  decoding_type: MTP
  max_draft_len: 3
  draft_len_schedule:
    1: 3
    8: 1
    64: 0
```

Keys are inclusive batch-size upper bounds: this example drafts three tokens
at batch 1, one at batches 2–8, and none above 8. Each batch uses one common
draft length. Storage remains allocated for the maximum width and CUDA graphs
specialize the active width; live recurrent histories survive bucket changes.
`max_concurrency` is also supported through its translation to a batch-size
schedule. Acceptance-rate cutoffs remain declined.

Scheduling currently requires SM100/103/107, BF16 recurrent state, at most seven
drafts, and the GDN MTP replay backend. Cached Triton replay and FlashInfer ring
replay retain their fixed-width restrictions and reject schedules explicitly.
Reserve at least `max_batch_size * (max_draft_len + 1)`
verification tokens in `max_num_tokens`. The native `mtp.*` tensors must be
present in the target checkpoint. Their own quantization is preserved: the
reference NVFP4 target has a BF16 MTP head, while the FP8 target includes block
FP8 head projections. The embedding and native quantized LM head are shared.
Target layers remain separate from the draft layer, so draft computation never
runs as part of target verification.

This route accepts embedded linear MTP-Eagle only; vanilla MTP, dynamic trees,
replacement heads and alternate draft LM-head dtypes are declined explicitly.
For a bounded check, pass `--mtp --draft-len 3 --chat-template` to `validate.py`.
Native MTP and standalone DFlash2 share the target's speculative GDN adapter;
ordinary decoding retains its existing update path.

### Rubin CuTe replay enablement

The shared `is_sm_100f()` predicate includes SM107, so the existing BF16 CuTe
GDN MTP replay eligibility already admits Rubin. This prototype also admits
batch-dependent schedules on SM107. The shared cache manager and memory-budget
selection remain unchanged; no model-specific architecture override or extra
YAML flag is required. Existing geometry, dtype and maximum-width requirements
still apply. Ordinary decoding keeps its FlashInfer update path.

SM107 uses the same PDL grid-size policy as SM100/103. The default additional
shared-memory padding remains 80 KiB. Residency is a performance choice:
correctness does not require one CTA per SM. To increase padding for a
one-CTA-per-SM experiment on Rubin, set this before starting the process:

```bash
export TRTLLM_GDN_MTP_PDL_SMEM_PAD_KB=128
```

The value is a nonnegative integer in KiB, read once on the first PDL replay.
It applies to the shared TRT-LLM CuTe GDN replay kernel, including other models
that select it; it does not configure FlashInfer. Padding is part of the JIT
cache key and is unused for non-PDL launches. Oversized values remain subject
to the GPU's per-CTA shared-memory limit. Kernel arithmetic and replay-buffer
layouts are unchanged.

This V2 target also enables fused BF16/FP8 input normalization, the FP32 NVFP4
down-projection chain, small-row NVFP4 MLP tactics, the 33–256-row NVFP4 FC1
fusion, and the single-row FP8 GDN output GEMV on SM107. The shared per-tensor
FP8 warp-MMA dispatcher's SM100/103 restriction is unchanged. SM107 execution
and performance qualification still require a Rubin allocation; compile-only
coverage and B200 tests do not establish numerical correctness on Rubin.
The catalog's `ARCHS` sets continue to record numerical qualification on B200.

SM107 compilation covers replay widths 1–8 with padding values 0, 80 and
128 KiB, the 48-layer commit kernel, and the FC1 fusion at 33 and 64 rows.
All 27 generated binaries are verified as SM107 using `cuobjdump`; the
compile-only probes never execute them on B200. This establishes compiler
coverage, not Rubin numerical correctness or performance.

On B200, 305 focused tests pass. Coverage includes scheduled replay and commit
with all three padding values and weight loading under simulated SM107
capability followed by numerical and graph-replay checks of the FP8 GEMV and
NVFP4 FC1 fusion on B200. Static checks match all 108 registered mock interfaces
and report no Pyrefly diagnostics. Local qualification artifacts are under
`tmp/qwen27b-rubin-enablement-20261209/`.

### Batch-dependent schedule qualification

On B200, the focused V2 and shared GDN suites pass 281 tests. The scheduled
replay test covers active verification widths 1–4 in maximum-width-eight storage,
the model's 3:1 value/key-head ratio, history rollover, partial rejection,
separate replay/state slots, both state-addressing layouts and CUDA-graph replay.
The cache-manager regression also checks that zero-draft steps commit their
single target token through the shared worker's existing hook.

Both NVFP4 and block-FP8 checkpoints passed batch waves `1, 2, 3, 2, 1` with
`draft_len_schedule: {1: 3, 2: 1, 3: 0}`. A separate 256-token streamed request
remained alive while companion requests entered and left twice. Runtime stats
confirmed exactly three, one and zero draft tokens for batches one, two and three.
Zero-draft and resumed-speculation outputs were checked after adding the state
commit hook. Fixed-length NVFP4 MTP retained exact token equality on all four
48-token qualification prompts from the committed implementation.

Drivers, runtime statistics, generated text and the source hashes are saved in
`tmp/qwen27b-mtp-schedule-20261209/summary.json` and neighboring artifacts. For
example, `generate.py --schedule --model <checkpoint> --output <json>` runs the
batch waves and long-lived-request check. These are local QA artifacts; no new
GSM8K accuracy or performance sweep was run for scheduling. The measurements
below qualify fixed draft length three.

### MTP qualification

On B200, all 84 focused routing/component tests pass. Bounded generation passed
with the reference NVFP4 checkpoint at draft length 3 and the block-FP8 checkpoint
at draft length 7, including CUDA graphs. FP8 full-task accuracy remains unqualified.

The reference NVFP4 checkpoint was evaluated on all 1,319 GSM8K questions at C1,
with greedy decoding, five-shot chat prompts, thinking disabled and natural
stopping. The matched ordinary-decoding control used identical prompt arguments.
Both used maximum batch 1, maximum sequence length 8192, maximum token batch 1024,
chunked prefill, BF16 recurrent state, no prefix reuse, default CUDA graphs and
autotuning. Startup and two warmup requests were excluded from generation timing.

| Metric | Ordinary decoding | MTP, `max_draft_len: 3` |
|---|---:|---:|
| Median request latency | 721.30 ms | 288.79 ms (2.50x faster) |
| Median decode time per token | 4.777 ms | 1.540 ms (3.10x faster) |
| Output throughput | 186.31 tokens/s | 467.39 tokens/s (2.51x) |
| GSM8K flexible exact match | 1187/1319 (89.9924%) | 1185/1319 (89.8408%) |
| GSM8K strict exact match | 1172/1319 (88.8552%) | 1174/1319 (89.0068%) |
| Mean of strict/flexible accuracy | 89.4238% | 89.4238% |

MTP averaged 3.5358 decoded tokens per verification step (including the target
token), accepting 87.7632% of drafted tokens. Flexible accuracy differs by
-0.1516 percentage points from the paired control; the aggregate is unchanged.
These C1 accuracy results should be compared with the paired control, not treated
as a repeat of the earlier batch-64 accuracy qualification. The latency figures
are for natural-length GSM8K answers, not the ISL100/OSL600 benchmark.

Reproduction drivers, exact source hashes, commands, per-request metrics and
lm-eval samples are saved in `tmp/qwen27b-mtp-20261209/`. For example, in the
selected container with this checkout installed:

```bash
export TRTLLM_CACHE_DIR=/tmp/qwen27b-mtp-cache
export LLM_MODELS_ROOT=/home/scratch.trt_llm_data_ci/llm-models
python tmp/qwen27b-mtp-20261209/evaluate_pair.py \
  --mtp --draft-len 3 --output tmp/qwen27b-mtp-20261209/mtp-k3
python tmp/qwen27b-mtp-20261209/evaluate_pair.py \
  --output tmp/qwen27b-mtp-20261209/base
```

Those drivers and generated results are local artifacts, not versioned test
fixtures. Override model paths and measurement settings for other deployments.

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

The retained latency iteration is `11_fp8_output_gemv`, based on the earlier
`04_runtime_overlap` version. It adds the native NVFP4 FC1 fusion for 33–64 rows
and the single-row FP8 output GEMV. Auxiliary projections still overlap qkv/z;
convolution runs before their join, and the executor loop uses its execution
stream. Other admitted GPU architectures require separate qualification.

On the B200, using the supplied checkpoint and ISL 100 / OSL 600 dataset:

| Concurrency | Original reference | Previous V2 | Retained V2 | Reduction vs reference |
|---|---:|---:|---:|---:|
| 1 | 3042.08 ms | 2893.49 ms | 2872.68 ms | 5.57% |
| 16 | 3570.11 ms | 3353.68 ms | 3348.96 ms | 6.19% |
| 64 | 4703.62 ms | 4552.37 ms | 4495.00 ms | 4.44% |

A fresh unchanged V2 control on this allocation measured 2889.98, 3356.38 and
4576.71 ms respectively. The retained version improves those medians by 0.60%,
0.22% and 1.79%. These are individual controlled sweeps; the smallest changes
should be interpreted in the context of run-to-run variation.

All 45 focused routing/component checks passed on the retained source.
Full GSM8K at maximum batch 64 scored **89.8787%** mean accuracy
(strict 89.4617%, flexible 90.2957%) over all 1,319 examples, versus
90.068% reference. The 0.1893-percentage-point difference passes
the 0.5-point bound. The accuracy test passed on the exact benchmarked product
source. The evaluation-only reporting dependency failure from the first
attempt was fixed before this successful run; both logs are preserved.

The checkpoint is unchanged: attention/GDN projections remain FP8, small a/b
projections BF16, and MLP/LM head NVFP4. The 10% latency stopping threshold was
not reached. Optimization and GPU validation have stopped at the user's request
for review. The user will provide the next checkpoint.

Fresh C1/C64 Nsight Systems captures each cover less than four seconds. Both
confirm batched FlashInfer BF16-state GDN decode and actual auxiliary-projection
overlap. Middle-window kernel busy time is about 96% and 95%; H2D copies are
negligible. C64 uses FlashInfer's wider GDN kernel, averaging about 30.7 us
versus 2.9 us at C1. This is not a per-request launch loop.

The narrow BF16 projection trial, prepared-weight FlashInfer FP8 backend and
alternative FP8 backend race were rejected. The PR #21207 prefill helper passed
correctness checks but regressed C16 (3357.98 vs 3348.96 ms), so V2 keeps its
existing CuTe prefill helper. PR #21209's decode fusion is already provided by
`gemma_norm_dual`; larger prefill batches still use separate normalization and
FP8 quantization. PR #22596 changes Mamba2, while this GDN path already passes
strided decode views directly. The separate z-projection trial from the prior
session also remains reverted.

Local artifacts are under `tmp/qwen27b-loop/`: `06_fresh_profile/` contains both
traces and analysis, `11_fp8_output_gemv/` contains the retained source hashes,
commands and performance reports, and `qualification/` contains the focused
checks, GSM8K logs and `review.json`. The root `FINAL.json` records the latest
handoff. Generated artifacts are not required to import the model.

Run the accuracy test with the evaluation dependencies installed:

```bash
LLM_MODELS_ROOT=/path/to/models python -m pytest -s -q \
  tests/integration/defs/accuracy/modeling_v2/qwen4_exp/qwen3_8_27b__sm_10x__tp1/test_accuracy.py
```

That test evaluates all 1,319 GSM8K examples at maximum batch 64 and requires
the mean score to remain within 0.5 percentage points of the existing reference.
The opt-in model requires NVFP4 groups of 16. Matching global scales retain
the fused path; incompatible scales select independent projections. Fusions
that require one common activation quantization are disabled for independent
groups, including the packed-input gate/up fusion. Other groups retain their
existing dispatch. A different checkpoint needs fresh loading, accuracy and
performance qualification; the results above apply to the original checkpoint.

## Mixed-precision loader validation

The loader passes 55 focused routing/component checks. The
`Qwen3.8-27B-NVFP4-more` checkpoint passes a full-model generation smoke check
on B200 with V2 required, FP8
KV cache, CUDA graphs, maximum batch two and 32 generated tokens per prompt.
The four plain-text prompts produce sensible continuations. Artifacts are in
`tmp/qwen27b-mixed-loader/`, including `components.xml`, `generation.json` and
`generation-kv-scales.log`. This validates checkpoint loading and basic
execution; full GSM8K accuracy for the experimental checkpoints remains unqualified.

Its MLP gate/up and full-attention Q/K/V global scales match, retaining their
fused execution. GDN QKV/Z use independent FP8/NVFP4 projections. A/B scales
differ in 47 of 48 layers, selecting independent FP8 projections there.

The additional NVFP4 projections did not improve C1 latency. A controlled B200
comparison measured 2899.2 ms for the original reference checkpoint and
2978.2 ms for `Qwen3.8-27B-NVFP4-more-2`. A single-row NVFP4 output-projection
dispatch trial measured 2957.1 ms and was reverted. The original checkpoint
remains the benchmark baseline; these changes provide checkpoint compatibility.
Artifacts and the rejected patch are in `tmp/qwen27b-more2-one-iteration/`.
The reference checkpoint's C1 result is consistent with the earlier 2896.2 ms
control. C16/C64 were not requalified specifically for the compatibility changes.

## Block-scaled FP8 handoffs and decode GEMMs

Block-scaled FP8 projections can consume prequantized `(data, scales)` tuples.
Two local Triton fusions emit the native floating-point 1x128 activation scales:
Gemma residual-add/normalization with optional BF16 output, and SwiGLU followed
by FP8 quantization. Both preserve the BF16 intermediate rounding boundary.
The input-normalization fusion retains BF16 operands for the separate GDN A/B
projection; the MLP norm can omit its unused BF16 output. These fusions do not
requantize checkpoint weights or change the target's GDN state update.

Attention output and MLP down projections also prepare optional MXFP8 decode
operands using the stock resmoothing and scale-packing helpers. The original
FP8 codes and floating-point block scales remain available. This alternative
uses the shared low-M GEMM with 1x32 activation groups, so its quantization and
rounding differ from the native 1x128 path. For the MLP down projection, tuning
includes either the fused SwiGLU/quantization handoff or BF16 SwiGLU followed
by the low-M kernel's internal activation quantization.

The fusions specialize their scale row stride only for decode-only batches
(`num_contexts == 0`). Prefill and mixed batches use a runtime stride, including
small mixed batches. This bounds JIT variants as prompt lengths vary.

The autotuner compares the complete alternatives, profiles decode buckets
through the shared kernel's maximum supported row count, and uses the native
path on a cache miss or when it wins. Generated profiles use their own active
row count for tactic eligibility. Decode operands are enabled on the SM100
family when CuTe DSL is available; SM107 additionally needs the Rubin-capable
CuTe DSL. There is no Blackwell-only performance gate. The extra operand copies
cost approximately 7.2 GiB for this model and are not serialized into the
checkpoint. The reference NVFP4 path does not prepare them.

B200 measurements and full matched FP8 GSM8K qualification are recorded under
`tmp/qwen27b-fp8-loop-20261214/`; see its `summary.json` for exact commands,
source identities, latency comparisons and accuracy scores. The short benchmark
uses ISL 100/OSL 600, C1/C16/C64, `max(4, C)` measured requests, C warmup requests,
normal MPI workers and persistent `TRTLLM_CACHE_DIR`. These are short-run
measurements, not a production throughput qualification. Rubin runtime and
speculative-decoding accuracy/performance require separate qualification.

### B200 FP8 qualification, 2026-12-14

The matched short benchmark uses the block-scaled
`/home/anetti/scratch/models/Qwen3.8-27B-FP8` checkpoint with ordinary decoding.
Request p50s exclude startup and use warmed caches:

| Concurrency | Original V2 | Fusion-only iteration | Retained candidate | Reduction vs original |
|---|---:|---:|---:|---:|
| 1 | 5402.99 ms | 5181.84 ms | 3887.84 ms | 28.04% |
| 16 | 5859.66 ms | 5687.18 ms | 4492.97 ms | 23.32% |
| 64 | 7617.47 ms | 7356.04 ms | 6306.19 ms (prior row-specialization revision) | 17.21% |

Full matched GSM8K scored 1180/1319 (89.4617%) versus the original V2's
1185/1319 (89.8408%). The absolute difference is 0.3791 percentage points,
within the agreed 0.5-point gate. Both runs use greedy generation, thinking
disabled, the same five-shot chat protocol and a 256-token output limit.

This is a warm fixed-length latency improvement. C64 was measured before the
requested restriction of row specialization to decode-only batches; its rerun
was skipped at the user's request. The first C16 verification after that change
measured 4493.635 ms; a controlled repeat measured 4492.966 ms, versus 4493.379 ms
before the change. Both measurements are retained in the artifacts.

The initial all-row-specialized candidate's GSM8K evaluation took 608.87 seconds
versus 142.87 seconds for the control. During that candidate run, the cache
acquired 1,720 fusion specializations as prefill row counts varied. The current
revision uses a runtime row stride for prefill and mixed batches. The revised full evaluation retained 1180/1319 correct answers and took
174.92 seconds. It added 168 norm variants; inspecting their compiled IR
confirmed that all use static row strides for decode. Prefill/mixed runtime-stride
variants were already cached and no new ones appeared during the evaluation.
The uncontrolled prefill-shape specialization growth is resolved; this run still
includes bounded decode compilation, and warm variable-prompt throughput has
not been measured. Rubin hardware execution and performance remain unqualified.

The current revision passes 119 focused checks in 19.59 seconds on one B200.
Before the row-stride change, both Triton fusions and the shared decode GEMM
compiled for SM107 at the tested shapes. The runtime-stride revision was not
cross-compiled again because the user requested stopping after GSM8K.

The installed newer native binding needed a small Python attention-metadata
compatibility backport before either the baseline or candidate could execute.
Both measurements include it; it is separate from the optimization changes.

## NVFP4 MLP autotuning

The fused NVFP4 gate/up + SwiGLU + FP4-output path uses the existing TRT-LLM
autotuner for 33 through 256 token rows. Its bounded search compares 128x128
and 128x256 MMA tiles, each with prefetch enabled or disabled, using a 1x1
cluster. The previous 128x256, prefetch-disabled tactic remains the cache-miss
fallback. Candidate validity uses the kernel's shape/layout checks, including
the runner's supported padding for partial row tiles. There is no additional
Blackwell-only architecture restriction.

The existing FP32-output split-K down path also tunes its split factor over
2 and 4 for at most 64 token rows. It retains split-K=2 as the fallback and
preserves FP32 output and per-replay output initialization. Other down-projection
paths retain their existing selection.

Both searches use cold-weight CUDA-graph timing and explicit row buckets.
Large-prefill warmup seeds those buckets without executing the fused decode
paths at unsupported row counts. Activation-scale buffer sizes follow the
R128c4 layout as generated profiles change row count. Candidate sets are part
of tuning identities; compatible results use the existing persistent cache
under `TRTLLM_CACHE_DIR`. Disabling startup autotuning leaves unmeasured shapes
on their existing fallback. Kernel dimensions remain runtime values, so
variable prefill lengths do not introduce an exact-row kernel cache.

On B200, the current revision passes 126 focused checks in 21.09 seconds.
A short screen with real layer-0 checkpoint weights selected the 128x128,
prefetch-disabled gate/up tactic at 64/128/256 rows and retained split-K=2 for
down at 1/16/64 rows. All gate/up candidates produced identical dequantized
outputs in that screen; split-K=4 changed down output by about 6e-8 relative
RMS while retaining FP32. These isolated measurements do not establish an
end-to-end latency improvement. Local commands, logs and real-weight timings
are under `tmp/qwen27b-nvfp4-tuning-20261214/`.

All four new gate/up candidates and both down split counts at both existing
row tiles compile for SM107 (eight offline configurations). No SM107 kernel
was executed on B200. A four-prompt full-model smoke test with normal MPI
workers and startup autotuning enabled produces sensible results. Its saved
worker cache contains all three gate/up and seven down tuning buckets.
Full GSM8K and an end-to-end latency comparison have not been rerun for this
NVFP4 tuning change.
