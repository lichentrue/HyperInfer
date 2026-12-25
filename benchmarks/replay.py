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
"""Replay a fixed mixed-length workload and emit per-run JSON metrics."""

import argparse
import json
from statistics import mean
from time import perf_counter

import torch

from hyper_infer import HyperInfer, SamplingParams

PROMPTS = (
    "The capital of France is",
    "Explain why a long context needs memory. " * 6,
    "def add(a, b):",
)


def replay(engine: HyperInfer, tokens: int) -> dict:
    """Measure end-to-end times including tokenization and host delivery."""
    params = SamplingParams(max_new_tokens=tokens)
    accelerator = getattr(torch, engine.device.type) if engine.device.type != "cpu" else None
    if accelerator:
        accelerator.synchronize(engine.device)
        accelerator.reset_peak_memory_stats(engine.device)
    start = perf_counter()
    arrivals = {engine.submit(prompt, params): [] for prompt in PROMPTS}
    cached, work = 0, 0
    while engine.pending:
        events = engine.step()
        work += engine.last_step_tokens
        now = perf_counter() - start
        for event in events:
            if event.token_id is not None:
                arrivals[event.request_id].append(now)
            if event.result:
                cached += event.result.cached_tokens
    if accelerator:
        accelerator.synchronize(engine.device)
    elapsed = perf_counter() - start
    times = list(arrivals.values())
    intervals = [b - a for sequence in times for a, b in zip(sequence, sequence[1:])]
    count = sum(len(seq) for seq in times)
    return dict(
        output_tokens=count,
        input_tokens_processed=work,
        prefix_tokens_reused=cached,
        tokens_per_second=count / elapsed,
        batch_ms=elapsed * 1000,
        ttft_ms=[seq[0] * 1000 for seq in times],
        completion_ms=[seq[-1] * 1000 for seq in times],
        mean_inter_token_ms=mean(intervals) * 1000 if intervals else None,
        peak_device_bytes=accelerator.max_memory_allocated(engine.device) if accelerator else None,
    )


def main() -> None:
    """Warm up once and report separate cold and warm KV cache trials."""
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if min(args.tokens, args.runs) < 1:
        parser.error("tokens and runs must be positive")
    engine = HyperInfer.from_pretrained(
        args.model, device=args.device, page_size=8, num_pages=64, max_batch_size=2, max_batch_tokens=16
    )
    replay(engine, args.tokens)
    for run in range(args.runs):
        engine.clear_cache()
        for mode in ("cold", "warm"):
            metrics = replay(engine, args.tokens)
            print(json.dumps(dict(run=run + 1, mode=mode, device=args.device, **metrics)), flush=True)


if __name__ == "__main__":
    main()
