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
"""Per-request sampling without a shared generator or batch-dependent draws."""

from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class SamplingParams:
    """Generation limits and distribution. Temperature zero selects greedy decoding."""

    max_new_tokens: int = 32
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int = 0
    return_logprobs: bool = False
    stop_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for field in ("max_new_tokens", "top_k", "seed"):
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        if self.seed >= 2**63:
            raise ValueError("seed must fit in a signed 64-bit integer")
        if not isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if any(type(i) is not int or i < 0 for i in self.stop_token_ids):
            raise ValueError("stop_token_ids must contain non-negative integers")


def sample(logits: torch.Tensor, params: SamplingParams, generator: torch.Generator) -> torch.Tensor:
    """Select one token. Filter in descending order, keeping the first token crossing top_p."""
    if params.temperature == 0:
        return logits.argmax(dim=-1)
    scores = (logits - logits.max()) / params.temperature
    if params.top_k:
        scores, indices = scores.topk(min(params.top_k, scores.numel()))
    elif params.top_p < 1:
        scores, indices = scores.sort(descending=True)
    else:
        indices = None
    probs = scores.softmax(dim=-1)
    if params.top_p < 1:
        probs.masked_fill_(probs.cumsum(-1) - probs >= params.top_p, 0)
    choice = torch.multinomial(probs, 1, generator=generator)
    if indices is not None:
        choice = indices.gather(0, choice)
    return choice.squeeze(0)
