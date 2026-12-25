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
"""Offline, CPU-only tests using randomly initialized dense Qwen3 weights."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hyper_infer import HyperInfer, SamplingParams
from hyper_infer.sampling import sample


@pytest.fixture
def model() -> Qwen3ForCausalLM:
    """Create a small grouped-query model without downloading a checkpoint."""
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        eos_token_id=None,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return Qwen3ForCausalLM(cfg).eval()


def test_dynamic_schedule(model):
    engine = HyperInfer.from_model(model, max_batch_size=2, max_batch_tokens=6)
    a = engine.submit([1, 2, 3, 4], SamplingParams(4))
    b = engine.submit([5, 6], SamplingParams(2))
    batches, sizes = [], []
    for index in range(4):
        if index == 1:
            c = engine.submit([7, 8, 9, 10, 11], SamplingParams(2))
        events = engine.step()
        batches.append([event.request_id for event in events if event.token_id is not None])
        sizes.append(engine.last_step_tokens)
    assert sizes == [6, 2, 6, 2]
    assert batches == [[a, b], [a, b], [a, c], [a, c]]
    assert engine.pending == engine.cache.in_use == 0
    assert engine.step() == []


@pytest.mark.parametrize("length", [3, 4, 5, 8, 9, 17])
@torch.no_grad()
def test_full_recompute(model, length):
    engine = HyperInfer.from_model(model, page_size=4, max_batch_size=2, max_batch_tokens=5)
    prompts = [list(range(length)), [13, 4, 5]]
    for warm in [False, True]:
        outputs = engine.generate(prompts, max_new_tokens=5, return_logprobs=True)
        assert outputs[0].cached_tokens == ((length - 1) // 4 * 4 if warm else 0)
        for prompt, output in zip(prompts, outputs, strict=True):
            assert output.finish_reason == "length"
            assert len(output.token_ids) == 5
            ids = prompt.copy()
            for token, lp in zip(output.token_ids, output.logprobs, strict=True):
                logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
                assert token == logits.argmax().item()
                assert lp == pytest.approx(logits.log_softmax(-1)[token].item(), abs=2e-6)
                ids.append(token)
        assert engine.cache.in_use == 0


def test_forked_prefix_and_versions(model):
    engine = HyperInfer.from_model(model, page_size=2, num_pages=10)
    engine.generate([[1, 2, 3, 4, 5]], max_new_tokens=1)
    prompts = [[1, 2, 3, 4, 8], [1, 2, 3, 4, 9]]
    for ids in prompts:
        engine.submit(ids, SamplingParams(3))
    engine.step()
    assert engine.cache.in_use == 4  # two shared pages and two private tails
    with pytest.raises(RuntimeError):
        engine.clear_cache()
    outputs = engine.drain()
    independent = HyperInfer.from_model(model, prefix_caching=False).generate(prompts, max_new_tokens=3)
    assert [out.token_ids for out in outputs] == [out.token_ids for out in independent]
    assert [out.cached_tokens for out in outputs] == [4, 4]
    assert engine.generate(prompts, namespace="other", max_new_tokens=1)[0].cached_tokens == 0
    engine.clear_cache(weight_version="v2")
    assert engine.cache.in_use == engine.cache.cached == 0
    fresh = engine.generate(prompts, max_new_tokens=1)[0]
    assert (fresh.cached_tokens, fresh.weight_version) == (0, "v2")


def test_capacity_eviction_and_queue(model):
    engine = HyperInfer.from_model(model, page_size=2, num_pages=3)
    params = SamplingParams(3)
    first = engine.submit([1, 2, 3], params)
    second = engine.submit([4, 5, 6], params)
    assert [e.request_id for e in engine.step()] == [first]
    assert [out.request_id for out in engine.drain()] == [first, second]
    assert engine.generate([[1, 2, 3]], max_new_tokens=3)[0].cached_tokens == 0
    assert engine.cache.in_use == 0
    with pytest.raises(ValueError, match="KV capacity"):
        engine.submit([1, 2, 3, 4], params)


def test_zero_eos_and_custom_stop(model):
    token = model(torch.tensor([[1, 2]])).logits[0, -1].argmax().item()
    model.generation_config.eos_token_id = [token]
    engine = HyperInfer(model)
    zero = engine.generate([[1]], max_new_tokens=0)[0]
    assert zero.token_ids == () and zero.finish_reason == "length" and engine.last_step_tokens == 0
    out = engine.generate([[1, 2]])[0]
    assert out.token_ids == (token,) and out.finish_reason == "stop"
    model.generation_config.eos_token_id = None
    assert HyperInfer(model).generate([[1, 2]], stop_token_ids=(token,))[0].finish_reason == "stop"


def test_cancel_during_forward_and_waiting(model, monkeypatch):
    engine = HyperInfer(model, page_size=2, max_batch_size=2)
    a, b, c = [engine.submit([i, 1, 2], SamplingParams(2)) for i in range(3)]
    assert engine.cancel(c) and not engine.cancel(c)
    forward = engine.executor.forward

    def cancel(plan):
        logits = forward(plan)
        assert engine.cancel(a)
        assert engine.cache.in_use == 4
        return logits

    monkeypatch.setattr(engine.executor, "forward", cancel)
    events = engine.step()
    assert {e.request_id for e in events if e.result and e.result.finish_reason == "cancelled"} == {a, c}
    assert [e.request_id for e in events if e.token_id is not None] == [b]
    monkeypatch.setattr(engine.executor, "forward", forward)
    assert not engine.cancel(a)
    assert [out.request_id for out in engine.drain()] == [b]
    assert engine.cache.in_use == 0


def test_forward_failure_recovery(model, monkeypatch):
    engine = HyperInfer(model, max_batch_size=1, page_size=2)
    with monkeypatch.context() as patch:

        def fail(plan):
            raise RuntimeError("executor failure")

        patch.setattr(engine.executor, "forward", fail)
        with pytest.raises(RuntimeError, match="executor failure"):
            engine.generate([[1, 2], [3, 4]])
    assert engine.pending == engine.cache.in_use == engine.cache.cached == 0
    assert len(engine.generate([[1, 2]], max_new_tokens=1)) == 1


def test_seed_and_training_state(model):
    model.train()
    rng = torch.get_rng_state()
    engine = HyperInfer(model, max_batch_size=2, max_batch_tokens=3)
    params = dict(temperature=0.8, top_p=0.8, top_k=12, seed=42, max_new_tokens=7)
    alone = engine.generate([[1, 2]], **params)[0]
    mixed = engine.generate([[3, 4, 5, 6, 7], [1, 2]], **params)[1]
    assert alone.token_ids == mixed.token_ids
    assert torch.equal(rng, torch.get_rng_state())
    assert model.training and all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("options", [dict(top_k=1), dict(top_p=0.1)])
def test_sampling_filters(options):
    params = SamplingParams(temperature=1, **options)
    rng = torch.Generator().manual_seed(1)
    assert all(sample(torch.tensor([0.0, 1.0, 0.0]), params, rng).item() == 1 for _ in range(10))


def test_validation_is_atomic(model):
    engine = HyperInfer(model)
    for invalid in [[], [-1], [64], [1] * 128, "text"]:
        with pytest.raises(ValueError):
            engine.generate([[1], invalid])
        assert not engine.pending
    for invalid in [dict(top_k=-1), dict(temperature=float("nan")), dict(max_new_tokens=-1), dict(top_p=0)]:
        with pytest.raises(ValueError):
            SamplingParams(**invalid)
    with pytest.raises(ValueError):
        HyperInfer(model, max_batch_size=2, max_batch_tokens=1)
