# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded generation qualification and timing for the opt-in TP1 prototype.

Run as a file so an MPI worker can import the guarded main module. Compare
JSON token sequences from --implementation off and --implementation require.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    from tensorrt_llm import LLM, SamplingParams

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--implementation", choices=("off", "require"), default="require")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--kv-dtype", choices=("auto", "fp8"), default="auto")
    args = parser.parse_args()
    prompts = [
        "The capital of France is",
        "What is 2 + 2?",
        "Write a Python function that adds two numbers.",
        "Explain why the sky appears blue.",
    ]
    with LLM(
        args.model,
        modeling_v2=args.implementation,
        disable_mm_encoder=True,
        max_batch_size=args.batch,
        max_seq_len=1024,
        max_num_tokens=256,
        kv_cache_config={
            "dtype": args.kv_dtype,
            "free_gpu_memory_fraction": 0.2,
            "enable_block_reuse": False,
            "mamba_ssm_cache_dtype": "bfloat16",
        },
        enable_autotuner=False,
    ) as model:
        sampling = SamplingParams(max_tokens=args.tokens, temperature=0)
        model.generate(prompts[: args.batch], sampling)
        start = time.perf_counter()
        results = model.generate(prompts, sampling)
        elapsed = time.perf_counter() - start
        data = dict(
            implementation=args.implementation,
            seconds=elapsed,
            results=[
                dict(
                    prompt=prompt,
                    tokens=list(result.outputs[0].token_ids),
                    text=result.outputs[0].text,
                )
                for prompt, result in zip(prompts, results)
            ],
        )
        args.output.write_text(json.dumps(data, indent=2) + "\n")
        print(json.dumps(data, indent=2), flush=True)


if __name__ == "__main__":
    main()
