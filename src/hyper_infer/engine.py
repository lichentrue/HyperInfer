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
"""Single-driver generation API and request lifecycle."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase, Qwen3ForCausalLM

from .cache import KVCacheManager
from .executor import Qwen3Executor
from .sampling import SamplingParams, sample
from .scheduler import Request, Scheduler, SequenceStep

Prompt = str | Sequence[int]


@dataclass(frozen=True)
class GenerationOutput:
    """One terminal result. Log probabilities refer to the unfiltered model distribution."""

    request_id: int
    token_ids: tuple[int, ...]
    text: str | None
    logprobs: tuple[float, ...] | None
    finish_reason: str
    cached_tokens: int
    weight_version: str


@dataclass(frozen=True)
class StepOutput:
    """A new token, a terminal result, or both on the last generated token."""

    request_id: int
    token_id: int | None
    logprob: float | None
    result: GenerationOutput | None


class HyperInfer:
    """Local single-device engine. Drive submit, step and cancel from one owner."""

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        tokenizer: PreTrainedTokenizerBase | None = None,
        *,
        page_size: int = 16,
        num_pages: int = 128,
        max_batch_size: int = 8,
        max_batch_tokens: int = 256,
        prefix_caching: bool = True,
        weight_version: str = "initial",
    ) -> None:
        if not isinstance(model, Qwen3ForCausalLM):
            raise TypeError("only dense Qwen3ForCausalLM is supported")
        if any(type(n) is not int or n <= 0 for n in (page_size, num_pages, max_batch_size, max_batch_tokens)):
            raise ValueError("cache and batch sizes must be positive integers")
        if max_batch_tokens < max_batch_size:
            raise ValueError("max_batch_tokens must allow at least one token per batch slot")
        cfg = model.config
        if cfg.sliding_window or cfg.rope_scaling or getattr(model, "is_quantized", False):
            raise ValueError("requires full attention, default RoPE and unquantized weights")
        self.device = model.model.embed_tokens.weight.device
        if self.device.type == "meta" or any(p.device != self.device for p in model.parameters()):
            raise ValueError("all weights must be materialized on one device")
        self.model = model
        self.tokenizer = tokenizer
        self.weight_version = weight_version
        eos = model.generation_config.eos_token_id
        self._eos = set(eos if isinstance(eos, list) else [eos])
        self.cache = KVCacheManager(num_pages, page_size, model, prefix_caching)
        self.scheduler = Scheduler(self.cache, max_batch_size, max_batch_tokens)
        self.executor = Qwen3Executor(model, self.cache)
        self._requests: dict[int, Request] = {}
        self._next_id = 0
        self._stepping = False
        self.last_step_tokens = 0

    @classmethod
    def from_model(
        cls, model: Qwen3ForCausalLM, tokenizer: PreTrainedTokenizerBase | None = None, **options: Any
    ) -> "HyperInfer":
        """Borrow existing weights. The caller must keep them fixed while requests are active."""
        return cls(model, tokenizer, **options)

    @classmethod
    def from_pretrained(
        cls, model_path: str, *, device: str = "cpu", dtype: torch.dtype = torch.float32, **options: Any
    ) -> "HyperInfer":
        """Load a local or Hugging Face model and tokenizer with standard Transformers classes."""
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, attn_implementation="eager")
        return cls(model.to(device), tokenizer, **options)

    @property
    def pending(self) -> int:
        """Number of unfinished requests, including those awaiting cancellation."""
        return len(self._requests)

    def clear_cache(self, *, weight_version: str | None = None) -> None:
        """Invalidate cached prefixes after in-place weight updates while idle."""
        if self.pending or self._stepping:
            raise RuntimeError("drain all requests before clearing the cache")
        self.cache.clear()
        if weight_version is not None:
            self.weight_version = weight_version

    def _prepare(self, prompt: Prompt, params: SamplingParams, namespace: str) -> Request:
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("string prompts require a tokenizer")
            prompt = self.tokenizer.encode(prompt)
        ids = tuple(prompt)
        if not ids or any(type(i) is not int or not 0 <= i < self.model.config.vocab_size for i in ids):
            raise ValueError("provide a non-empty prompt with valid token IDs")
        if not isinstance(namespace, str):
            raise TypeError("namespace must be a string")
        limit = len(ids) + params.max_new_tokens
        if limit > self.model.config.max_position_embeddings:
            raise ValueError("prompt and generation exceed model context length")
        pages = (limit + self.cache.size - 1) // self.cache.size
        if pages > self.cache.capacity and params.max_new_tokens:
            raise ValueError("prompt and generation exceed KV capacity")
        generator = torch.Generator(device=self.device).manual_seed(params.seed)
        self._next_id += 1
        return Request(self._next_id, ids, params, namespace, generator, pages)

    def _enqueue(self, req: Request) -> int:
        self._requests[req.request_id] = req
        self.scheduler.waiting.append(req)
        return req.request_id

    def submit(self, prompt: Prompt, params: SamplingParams = SamplingParams(), *, namespace: str = "") -> int:
        """Queue one text or token prompt and return its engine-local ID."""
        return self._enqueue(self._prepare(prompt, params, namespace))

    def cancel(self, request_id: int) -> bool:
        """Mark a live request for cancellation. The driver emits its terminal event in step()."""
        req = self._requests.get(request_id)
        if req is None or req.cancelled:
            return False
        req.cancelled = True
        return True

    def _finish(self, req: Request, reason: str) -> GenerationOutput:
        tokens = tuple(req.generated)
        text = self.tokenizer.decode(list(tokens), skip_special_tokens=True) if self.tokenizer is not None else None
        self.scheduler.remove(req)
        del self._requests[req.request_id]
        return GenerationOutput(
            req.request_id,
            tokens,
            text,
            tuple(req.logprobs) if req.params.return_logprobs else None,
            reason,
            req.cached_tokens,
            self.weight_version,
        )

    def _commit(self, plan: list[SequenceStep], logits: torch.Tensor) -> list[StepOutput]:
        events = []
        rows = iter(logits)
        for step in plan:
            req = step.request
            row = next(rows) if step.needs_logits else None
            if req.cancelled:
                events.append(StepOutput(req.request_id, None, None, self._finish(req, "cancelled")))
                continue
            req.computed = step.end
            self.cache.publish(req.table, req.prompt, req.computed)
            if row is None:
                continue
            token = int(sample(row, req.params, req.generator).item())
            req.generated.append(token)
            logprob = None
            if req.params.return_logprobs:
                logprob = row.log_softmax(-1)[token].item()
                req.logprobs.append(logprob)
            result = None
            if token in self._eos or token in req.params.stop_token_ids:
                result = self._finish(req, "stop")
            elif len(req.generated) == req.params.max_new_tokens:
                result = self._finish(req, "length")
            events.append(StepOutput(req.request_id, token, logprob, result))
        return events

    @torch.inference_mode()
    def step(self) -> list[StepOutput]:
        """Execute one batch. Intermediate prefill chunks produce no events.

        A driver exception aborts the pending batch and queue, releases all pages and propagates.
        """
        if self._stepping:
            raise RuntimeError("step is not reentrant")
        self._stepping = True
        self.last_step_tokens = 0
        try:
            events = []
            for req in list(self._requests.values()):
                if req.cancelled or not req.params.max_new_tokens:
                    reason = "cancelled" if req.cancelled else "length"
                    events.append(StepOutput(req.request_id, None, None, self._finish(req, reason)))
            plan = self.scheduler.plan()
            if plan:
                self.last_step_tokens = sum(len(step.tokens) for step in plan)
                logits = self.executor.forward(plan)
                events.extend(self._commit(plan, logits))
            return events
        except BaseException:
            for req in list(self._requests.values()):
                self.scheduler.remove(req)
            self._requests.clear()
            self.cache.clear()
            raise
        finally:
            self._stepping = False

    def drain(self) -> list[GenerationOutput]:
        """Run all outstanding work and return terminal results in submission order."""
        results = []
        while self.pending:
            results.extend(event.result for event in self.step() if event.result is not None)
        return sorted(results, key=lambda result: result.request_id)

    def generate(
        self, prompts: Sequence[Prompt] | str, *, namespace: str = "", **sampling_options: Any
    ) -> list[GenerationOutput]:
        """Generate a batch synchronously. Use submit and step for live arrivals."""
        if self.pending or self._stepping:
            raise RuntimeError("drain outstanding requests before generate")
        if isinstance(prompts, str):
            prompts = [prompts]
        params = SamplingParams(**sampling_options)
        requests = [self._prepare(prompt, params, namespace) for prompt in prompts]
        for req in requests:
            self._enqueue(req)
        return self.drain()
