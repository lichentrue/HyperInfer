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
"""Generate raw completions from one or more prompts."""

import argparse
import json
from dataclasses import asdict

import torch

from .engine import HyperInfer


def main() -> None:
    """Print a JSON object per prompt in input order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local directory or Hugging Face Qwen3 checkpoint")
    parser.add_argument("prompts", nargs="+")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--return-logprobs", action="store_true")
    parser.add_argument("--num-pages", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--max-batch-tokens", type=int, default=256)
    parser.add_argument("--max-batch-size", type=int, default=8)
    args = parser.parse_args()
    engine = HyperInfer.from_pretrained(
        args.model,
        device=args.device,
        dtype=getattr(torch, args.dtype),
        num_pages=args.num_pages,
        page_size=args.page_size,
        max_batch_size=args.max_batch_size,
        max_batch_tokens=args.max_batch_tokens,
    )
    outputs = engine.generate(
        args.prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        return_logprobs=args.return_logprobs,
    )
    for output in outputs:
        print(json.dumps(asdict(output), ensure_ascii=False))
