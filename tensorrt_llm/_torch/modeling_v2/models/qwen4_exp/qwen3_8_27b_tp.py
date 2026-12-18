# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Head and intermediate sharding for the dense Qwen3.8-27B decoder."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import cast

import torch
from torch import nn

from tensorrt_llm._torch.distributed.ops import AllReduce, allgather
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2 import disable_v2_by_default
from tensorrt_llm.mapping import Mapping as ParallelMapping
from tensorrt_llm.quantization.mode import QuantAlgo

from .qwen3_8_27b__sm_10x__tp1.modeling import Dense27BCore, DenseBlock, ModelingV2Qwen3827BSm10xTp1
from .qwen3_8_27b__sm_10x__tp1.weights import Projection, projection_for


class _CheckpointShards(Mapping[str, torch.Tensor]):
    """Overlay rank-local tensors on the source before the projection loader packs them."""

    def __init__(self, source: Mapping[str, torch.Tensor], mapping: ParallelMapping) -> None:
        self.source = source
        self.local: dict[str, torch.Tensor] = {}
        self.rank = mapping.tp_rank
        self.size = mapping.tp_size

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.local[key] if key in self.local else self.source[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.source)

    def __len__(self) -> int:
        return len(self.source)

    def slice(
        self, key: str, local_sections: tuple[int, ...], *, axis: int = 0, unit: int = 1
    ) -> None:
        if key not in self.source:
            return  # The original loader reports missing operands.
        tensor = self.source[key]
        indices = []
        offset = 0
        for local_section in local_sections:
            width, remainder = divmod(local_section, unit)
            if remainder:
                raise ValueError(f"{key}: rank extent {local_section} splits a group of {unit}")
            start = offset + self.rank * width
            indices.append(slice(start, start + width))
            offset += self.size * width
        shape = tensor.shape if isinstance(tensor, torch.Tensor) else tensor.get_shape()
        if shape[axis] != offset:
            raise ValueError(
                f"{key}: expected checkpoint axis {axis} of length {offset}, got {shape}"
            )
        pieces = [tensor[index] if axis == 0 else tensor[:, index] for index in indices]
        if len(pieces) == 1:
            self.local[key] = pieces[0].contiguous()
            return
        # Concatenate FP8 storage bytes so this also works with CPU checkpoint slices.
        dtype = pieces[0].dtype
        if dtype == torch.float8_e4m3fn:
            self.local[key] = torch.cat([piece.view(torch.uint8) for piece in pieces]).view(dtype)
        else:
            self.local[key] = torch.cat(pieces)

    def projection(
        self,
        projection: Projection,
        *,
        row_parallel: bool = False,
        first_sections: tuple[int, ...] | None = None,
    ) -> None:
        for index, (name, rows, algo) in enumerate(
            zip(projection.names, projection.rows, projection.algos)
        ):
            if row_parallel:
                sections = (projection.columns,)
                axis = 1
            else:
                sections = first_sections if index == 0 and first_sections else (rows,)
                axis = 0
            nvfp4 = algo == QuantAlgo.NVFP4
            weight_unit = 2 if row_parallel and nvfp4 else 1
            self.slice(name + ".weight", sections, axis=axis, unit=weight_unit)
            if nvfp4:
                self.slice(
                    name + ".weight_scale", sections, axis=axis, unit=16 if row_parallel else 1
                )
            elif algo == QuantAlgo.FP8_BLOCK_SCALES:
                self.slice(name + ".weight_scale_inv", sections, axis=axis, unit=128)
            # The scalar activation and weight scales are shared across ranks.


class _DenseTPBlock(DenseBlock):
    def __init__(self, config: ModelConfig, index: int) -> None:
        super().__init__(config, index, tp_size=config.mapping.tp_size)
        self.mapping = config.mapping

    def load(self, source: Mapping[str, torch.Tensor], consumed: set[str]) -> None:
        shards = _CheckpointShards(source, self.mapping)
        shards.projection(self.gate_up)
        shards.projection(self.down, row_parallel=True)
        shards.projection(self.output, row_parallel=True)
        if self.linear:
            key_width = self.hk * self.dk
            sections = (key_width, key_width, self.hv * self.dv)
            shards.projection(self.qkvz, first_sections=sections)
            shards.projection(self.ab)
            shards.slice(self.prefix + "linear_attn.conv1d.weight", sections)
            shards.slice(self.prefix + "linear_attn.A_log", (self.hv,))
            shards.slice(self.prefix + "linear_attn.dt_bias", (self.hv,))
        else:
            # The local Q width includes both members of each interleaved Q/gate pair.
            shards.projection(self.qkv)
        super().load(shards, consumed)


class _DenseTPCore(Dense27BCore):
    def _make_block(self, config: ModelConfig, index: int) -> DenseBlock:
        return _DenseTPBlock(config, index)

    def _make_reduction(self, config: ModelConfig) -> nn.Module:
        return AllReduce(config.mapping, dtype=torch.bfloat16)


class _DenseTPLMHead(nn.Module):
    """Project the local vocabulary shard and return full logits to the workers."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        text = config.pretrained_config
        self.mapping = config.mapping
        self.tp_size = self.mapping.tp_size
        self.num_embeddings = self.vocab_size_padded = text.vocab_size
        self.gather_output = True
        self.projection = projection_for(
            config, ("lm_head",), (text.vocab_size // self.tp_size,), text.hidden_size
        )

    def load(self, source: Mapping[str, torch.Tensor], consumed: set[str]) -> None:
        shards = _CheckpointShards(source, self.mapping)
        shards.projection(self.projection)
        self.projection.load(shards, consumed)

    def forward(
        self,
        x: torch.Tensor,
        *,
        mapping_lm_head_tp: ParallelMapping | None = None,
        is_spec_decoding_head: bool = False,
    ) -> torch.Tensor:
        logits = self.projection(
            x,
            mapping_lm_head_tp=mapping_lm_head_tp,
            is_spec_decoding_head=is_spec_decoding_head,
        )
        return cast(torch.Tensor, allgather(logits, self.mapping))


@disable_v2_by_default
class ModelingV2Qwen3827BSm10xTp(ModelingV2Qwen3827BSm10xTp1):
    """Dense Qwen3.8-27B on a pure tensor-parallel group."""

    core_cls = _DenseTPCore

    def _make_lm_head(self, config: ModelConfig) -> nn.Module:
        return _DenseTPLMHead(config)
