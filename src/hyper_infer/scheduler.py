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
"""Request admission, page reservations and decode-first token budgets."""

from collections import deque
from dataclasses import dataclass, field

import torch

from .cache import KVCacheManager, PageTable
from .sampling import SamplingParams


@dataclass
class Request:
    """Mutable generation state owned by one scheduler."""

    request_id: int
    prompt: tuple[int, ...]
    params: SamplingParams
    namespace: str
    generator: torch.Generator
    reservation: int
    table: PageTable = field(default_factory=PageTable)
    generated: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    computed: int = 0
    cached_tokens: int = 0
    cancelled: bool = False


@dataclass(frozen=True)
class SequenceStep:
    """The contiguous input range [computed, end) of one sequence."""

    request: Request
    tokens: tuple[int, ...]

    @property
    def end(self) -> int:
        """Exclusive end position of the KV writes."""
        return self.request.computed + len(self.tokens)

    @property
    def needs_logits(self) -> bool:
        """Only sample after the final prefill chunk or a decode."""
        return self.end >= len(self.request.prompt)


class Scheduler:
    """FIFO admission with conservative reservations and on-demand allocation."""

    def __init__(self, cache: KVCacheManager, max_batch_size: int, max_batch_tokens: int) -> None:
        self.cache = cache
        self.max_batch_size = max_batch_size
        self.max_batch_tokens = max_batch_tokens
        self.waiting: deque[Request] = deque()
        self.running: dict[int, Request] = {}

    def plan(self) -> list[SequenceStep]:
        """Admit requests, pin prefix hits and allocate inputs for the next forward."""
        available = self.cache.capacity - sum(req.reservation for req in self.running.values())
        while self.waiting and len(self.running) < self.max_batch_size:
            if self.waiting[0].reservation > available:
                break
            req = self.waiting.popleft()
            self.running[req.request_id] = req
            available -= req.reservation
            req.cached_tokens = self.cache.acquire(req.table, req.prompt, req.namespace)
            req.computed = req.cached_tokens

        ordered = sorted(self.running.values(), key=lambda req: req.computed < len(req.prompt))
        budget = self.max_batch_tokens
        plan = []
        for index, req in enumerate(ordered):
            # Every remaining sequence must be able to advance at least once.
            quota = budget - (len(ordered) - index - 1)
            if req.computed < len(req.prompt):
                tokens = req.prompt[req.computed : req.computed + quota]
            else:
                tokens = (req.generated[-1],)
            step = SequenceStep(req, tokens)
            self.cache.extend(req.table, step.end)
            plan.append(step)
            budget -= len(tokens)
        return plan

    def remove(self, req: Request) -> None:
        """Release all page references or drop a request still in the queue."""
        if self.running.pop(req.request_id, None) is not None:
            self.cache.release(req.table)
        else:
            self.waiting.remove(req)
