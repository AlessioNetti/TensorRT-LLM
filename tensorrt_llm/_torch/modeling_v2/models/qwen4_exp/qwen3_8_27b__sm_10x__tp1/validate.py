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
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--kv-dtype", choices=("auto", "fp8"), default="auto")
    drafting = parser.add_mutually_exclusive_group()
    drafting.add_argument("--drafter", help="Standalone DFlash2 checkpoint")
    drafting.add_argument("--dspark", help="Standalone DSpark checkpoint")
    drafting.add_argument("--mtp", action="store_true", help="Embedded native MTP head")
    parser.add_argument("--draft-len", type=int, default=7)
    parser.add_argument(
        "--draft-schedule",
        type=json.loads,
        help="MTP/DSpark batch-size thresholds to verification draft lengths",
    )
    parser.add_argument("--ssm-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--chat-template", action="store_true")
    args = parser.parse_args()
    speculative_config = None
    if args.dspark:
        from tensorrt_llm.llmapi import DSparkDecodingConfig

        speculative_config = DSparkDecodingConfig(
            speculative_model=args.dspark,
            max_draft_len=args.draft_len,
            draft_len_schedule=args.draft_schedule,
        )
    elif args.drafter:
        from tensorrt_llm.llmapi import DFlashDecodingConfig

        if args.draft_schedule is not None:
            parser.error("--draft-schedule requires --mtp or --dspark")
        speculative_config = DFlashDecodingConfig(
            speculative_model=args.drafter,
            max_draft_len=args.draft_len,
        )
    elif args.mtp:
        from tensorrt_llm.llmapi import MTPDecodingConfig

        speculative_config = MTPDecodingConfig(
            max_draft_len=args.draft_len, draft_len_schedule=args.draft_schedule
        )
    elif args.draft_schedule is not None:
        parser.error("--draft-schedule requires --mtp or --dspark")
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
        max_seq_len=args.max_seq_len,
        max_num_tokens=256,
        speculative_config=speculative_config,
        kv_cache_config={
            "dtype": args.kv_dtype,
            "free_gpu_memory_fraction": 0.2,
            "enable_block_reuse": False,
            "mamba_ssm_cache_dtype": args.ssm_dtype,
        },
        enable_autotuner=False,
        enable_iter_perf_stats=speculative_config is not None,
        max_stats_len=1000,
    ) as model:
        if args.chat_template:
            prompts = [
                model.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for prompt in prompts
            ]
        sampling = SamplingParams(max_tokens=args.tokens, temperature=0)
        model.generate(prompts[: args.batch], sampling)
        start = time.perf_counter()
        results = model.generate(prompts, sampling)
        elapsed = time.perf_counter() - start
        data = dict(
            implementation=args.implementation,
            drafter=args.drafter,
            dspark=args.dspark,
            mtp=args.mtp,
            draft_len_schedule=args.draft_schedule,
            max_draft_len=args.draft_len if speculative_config else None,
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
        if speculative_config is not None:
            stats = model.get_stats(timeout=2)
            data["speculative_stats"] = [
                item["specDecodingStats"] for item in stats if item.get("specDecodingStats")
            ]
            iterations = [item for item in data["speculative_stats"] if item["numDraftTokens"] > 0]
            requests = sum(item["numRequestsWithDraftTokens"] for item in iterations)
            data["acceptance_length"] = (
                1 + sum(item["numAcceptedTokens"] for item in iterations) / requests
                if requests
                else None
            )
        args.output.write_text(json.dumps(data, indent=2) + "\n")
        print(json.dumps(data, indent=2), flush=True)


if __name__ == "__main__":
    main()
