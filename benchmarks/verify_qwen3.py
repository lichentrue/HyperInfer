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
"""Compare greedy cached generation against independent full-context Qwen3 forwards."""

import argparse
import json

import torch

from hyper_infer import HyperInfer

PROMPTS = ("The capital of France is", "Once upon a time, in a world of talking trees, there lived")


@torch.inference_mode()
def verify(engine: HyperInfer, steps: int, tolerance: float) -> None:
    """Check cold and warm runs. Report the first differing prompt and generation step."""
    references = []
    eos = engine.model.generation_config.eos_token_id
    stops = eos if isinstance(eos, list) else [eos]
    for prompt in PROMPTS:
        ids = engine.tokenizer.encode(prompt)
        expected = []
        for _ in range(steps):
            inputs = torch.tensor([ids], device=engine.device)
            logits = engine.model(inputs, use_cache=False).logits[0, -1].float()
            token = logits.argmax().item()
            expected.append((token, logits.log_softmax(-1)[token].item()))
            ids.append(token)
            if token in stops:
                break
        references.append(expected)

    for mode in ("cold", "warm"):
        outputs = engine.generate(PROMPTS, max_new_tokens=steps, return_logprobs=True)
        max_error = 0.0
        for i, (output, expected) in enumerate(zip(outputs, references, strict=True)):
            actual = zip(output.token_ids, output.logprobs, strict=True)
            for j, ((token, lp), (ref_token, ref_lp)) in enumerate(zip(actual, expected, strict=True)):
                error = abs(lp - ref_lp)
                if token != ref_token or not error <= tolerance:
                    raise AssertionError(
                        f"{mode} prompt={i} step={j} got {(token, lp)}, expected {(ref_token, ref_lp)}"
                    )
                max_error = max(max_error, error)
        hits = sum(out.cached_tokens for out in outputs)
        if mode == "warm" and not hits:
            raise AssertionError("expected warm prefix hits")
        print(
            json.dumps(
                dict(
                    mode=mode,
                    tokens=sum(len(out.token_ids) for out in outputs),
                    cached_tokens=hits,
                    max_logprob_error=max_error,
                )
            )
        )


def main() -> None:
    """Run a deterministic FP32 reference check."""
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    engine = HyperInfer.from_pretrained(
        args.model, device=args.device, page_size=4, num_pages=64, max_batch_size=2, max_batch_tokens=6
    )
    verify(engine, args.steps, args.atol)


if __name__ == "__main__":
    main()
