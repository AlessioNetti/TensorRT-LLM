# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole-model QA qualification of the opt-in dense TP1 prototype."""

import pytest

from tensorrt_llm import LLM
from tensorrt_llm.llmapi import KvCacheConfig

from .....conftest import llm_models_root
from ....accuracy_core import GSM8K, LlmapiAccuracyTestHarness


@pytest.mark.skip_less_device_memory(80000)
class TestQwen3827BTp1(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen/Qwen3.8-27B"
    MODEL_PATH = f"{llm_models_root()}/Qwen3.8-27B-NVFP4"

    def test_nvfp4_gsm8k(self) -> None:
        """Exercise the 64-row decode fusion against the existing accuracy reference."""
        with LLM(
            self.MODEL_PATH,
            modeling_v2="require",
            disable_mm_encoder=True,
            max_batch_size=64,
            max_seq_len=8192,
            max_num_tokens=1024,
            enable_chunked_prefill=True,
            kv_cache_config=KvCacheConfig(
                free_gpu_memory_fraction=0.5,
                enable_block_reuse=False,
                mamba_ssm_cache_dtype="bfloat16",
            ),
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            score = task.evaluate(
                llm,
                extra_evaluator_kwargs=dict(
                    apply_chat_template=True,
                    fewshot_as_multiturn=True,
                    chat_template_kwargs=dict(enable_thinking=False),
                ),
            )
            reference = task.get_hypothesis_testing_params(
                dtype=llm.args.dtype,
                quant_algo=llm.args.quant_config.quant_algo,
                kv_cache_quant_algo=llm.args.quant_config.kv_cache_quant_algo,
                spec_dec_algo=None,
            ).ref_accuracy
            assert abs(score - reference) <= 0.5, (
                f"GSM8K {score:.4f}% differs from {reference:.4f}% by more than 0.5 percentage points"
            )
