# Copyright 2026 HyperInfer Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Packed dense Qwen3 forward with paged KV storage and per-sequence SDPA."""

from dataclasses import dataclass

import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers import Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .cache import KVCacheManager
from .scheduler import SequenceStep


@dataclass(frozen=True)
class AttentionSpan:
    """Query rows for one sequence and their causal view of physical KV slots."""

    rows: slice
    slots: torch.Tensor
    mask: torch.Tensor | None


@dataclass(frozen=True)
class InferenceContext:
    """Immutable device metadata reused across every decoder layer."""

    tokens: torch.Tensor
    positions: torch.Tensor
    writes: torch.Tensor
    samples: torch.Tensor
    spans: list[AttentionSpan]


class Qwen3Executor:
    """Run the dense layers on all active tokens and isolate attention by request."""

    def __init__(self, model: Qwen3ForCausalLM, cache: KVCacheManager) -> None:
        self.model = model
        self.cache = cache
        self.device = cache.storage.device
        self.groups = model.config.num_attention_heads // model.config.num_key_value_heads

    def _context(self, plan: list[SequenceStep]) -> InferenceContext:
        tokens, positions, writes, samples, spans = [], [], [], [], []
        size = self.cache.size
        for step in plan:
            start = step.request.computed
            pages = step.request.table.pages
            slots = [pages[pos // size] * size + pos % size for pos in range(step.end)]
            rows = slice(len(tokens), len(tokens) + len(step.tokens))
            mask = None
            if start and len(step.tokens) > 1:
                # A partial prefill attends to the full past and the lower triangle of the new chunk.
                keys = torch.arange(step.end, device=self.device)
                mask = keys[None, :] <= keys[start:, None]
            spans.append(AttentionSpan(rows, torch.tensor(slots, device=self.device), mask))
            positions.extend(range(start, step.end))
            writes.extend(slots[start:])
            tokens.extend(step.tokens)
            if step.needs_logits:
                samples.append(len(tokens) - 1)
        return InferenceContext(
            torch.tensor(tokens, device=self.device),
            torch.tensor(positions, device=self.device),
            torch.tensor(writes, device=self.device),
            torch.tensor(samples, device=self.device, dtype=torch.long),
            spans,
        )

    def _attention(self, queries: torch.Tensor, kv: torch.Tensor, span: AttentionSpan) -> torch.Tensor:
        query = queries[span.rows].transpose(0, 1)
        keys, values = kv.index_select(1, span.slots).transpose(1, 2)
        out = scaled_dot_product_attention(
            query.unsqueeze(0),
            keys.repeat_interleave(self.groups, dim=0).unsqueeze(0),
            values.repeat_interleave(self.groups, dim=0).unsqueeze(0),
            attn_mask=span.mask,
            is_causal=query.size(1) == span.slots.numel(),
        )
        return out.squeeze(0).transpose(0, 1).flatten(1)

    @torch.inference_mode()
    def forward(self, plan: list[SequenceStep]) -> torch.Tensor:
        """Write the new KV range and return one logits row per sampling position."""
        ctx = self._context(plan)
        decoder = self.model.model
        hidden = decoder.embed_tokens(ctx.tokens)
        cos, sin = decoder.rotary_emb(hidden, ctx.positions[None, :])
        shape = (hidden.size(0), -1, self.model.config.head_dim)
        for layer, kv in zip(decoder.layers, self.cache.storage, strict=True):
            x = layer.input_layernorm(hidden)
            attn = layer.self_attn
            q = attn.q_norm(attn.q_proj(x).view(shape))
            k = attn.k_norm(attn.k_proj(x).view(shape))
            v = attn.v_proj(x).view(shape)
            q, k = apply_rotary_pos_emb(q, k, cos[0], sin[0], unsqueeze_dim=1)
            kv[0].index_copy_(0, ctx.writes, k)
            kv[1].index_copy_(0, ctx.writes, v)
            output = torch.cat([self._attention(q, kv, span) for span in ctx.spans])
            hidden = hidden + attn.o_proj(output)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        selected = hidden.index_select(0, ctx.samples)
        return self.model.lm_head(decoder.norm(selected)).float()
