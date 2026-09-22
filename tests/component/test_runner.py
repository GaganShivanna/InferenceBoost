"""Forward passes over our KV cache, checked against HF's own cache.

These tests pin down the seam the whole engine rests on: the model must read
and write *our* buffers, at the right positions, and produce the same logits
it would produce with HuggingFace managing the cache.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from inferboost.engine.kv_cache import ContiguousKVCache
from inferboost.engine.runner import ModelRunner

PROMPTS = ["Hello world", "The quick brown fox jumps over the lazy dog", "a"]


@pytest.fixture
def runner(tiny_config: Any, tiny_model: Any) -> ModelRunner:
    cache = ContiguousKVCache.from_config(
        tiny_config, tiny_model.architecture, tiny_model.dtype, tiny_model.caps, 64
    )
    return ModelRunner(tiny_model, cache)


def hf_logits(model: Any, ids: list[int]) -> torch.Tensor:
    """Next-token logits for every prefix length, from a plain full forward."""
    with torch.inference_mode():
        return model.model(input_ids=torch.tensor([ids])).logits[0].float()


class TestPrefill:
    def test_matches_a_plain_forward(self, runner: ModelRunner, tiny_model: Any) -> None:
        ids = tiny_model.encode(PROMPTS[1])
        slot = runner.kv_cache.allocate()
        ours = runner.prefill(slot, ids)
        torch.testing.assert_close(ours.float(), hf_logits(tiny_model, ids)[-1])

    def test_writes_the_prompt_into_the_slot(self, runner: ModelRunner, tiny_model: Any) -> None:
        ids = tiny_model.encode(PROMPTS[1])
        slot = runner.kv_cache.allocate()
        runner.prefill(slot, ids)
        cache = runner.kv_cache
        assert cache.lengths[slot] == len(ids)
        for layer in range(cache.geometry.num_layers):
            assert torch.count_nonzero(cache.keys[layer][slot, :, : len(ids)]) > 0
            assert torch.count_nonzero(cache.keys[layer][slot, :, len(ids) :]) == 0

    def test_other_slots_are_untouched(self, runner: ModelRunner, tiny_model: Any) -> None:
        a, b = runner.kv_cache.allocate(), runner.kv_cache.allocate()
        runner.prefill(a, tiny_model.encode(PROMPTS[0]))
        assert torch.count_nonzero(runner.kv_cache.keys[0][b]) == 0

    def test_rejects_prompts_longer_than_a_slot(self, runner: ModelRunner) -> None:
        slot = runner.kv_cache.allocate()
        with pytest.raises(ValueError, match="max_model_len"):
            runner.prefill(slot, [1] * 65)


class TestDecode:
    def test_each_step_matches_a_full_forward(self, runner: ModelRunner, tiny_model: Any) -> None:
        # Decoding token by token from our cache must agree with recomputing
        # the whole sequence from scratch at every step.
        ids = tiny_model.encode(PROMPTS[0])
        slot = runner.kv_cache.allocate()
        logits = runner.prefill(slot, ids)
        for _ in range(6):
            ids.append(int(logits.argmax()))
            logits = runner.decode([slot], [ids[-1]])[0]
            torch.testing.assert_close(logits.float(), hf_logits(tiny_model, ids)[-1])

    def test_lengths_advance_by_one_per_step(self, runner: ModelRunner, tiny_model: Any) -> None:
        slots = [runner.kv_cache.allocate() for _ in PROMPTS]
        lengths = []
        for slot, prompt in zip(slots, PROMPTS, strict=True):
            ids = tiny_model.encode(prompt)
            runner.prefill(slot, ids)
            lengths.append(len(ids))
        for step in range(1, 4):
            out = runner.decode(slots, [5] * len(slots))
            assert out.shape == (len(slots), tiny_model.architecture.vocab_size)
            assert [runner.kv_cache.lengths[s] for s in slots] == [n + step for n in lengths]

    def test_batched_rows_match_solo_decoding(self, runner: ModelRunner, tiny_model: Any) -> None:
        # Sequences of different lengths share one forward; each must see
        # only its own history at its own positions.
        prompts = [tiny_model.encode(p) for p in PROMPTS]
        solo = []
        for ids in prompts:
            slot = runner.kv_cache.allocate()
            runner.prefill(slot, ids)
            solo.append(runner.decode([slot], [7])[0])
            runner.kv_cache.free(slot)

        slots = [runner.kv_cache.allocate() for _ in prompts]
        for slot, ids in zip(slots, prompts, strict=True):
            runner.prefill(slot, ids)
        batched = runner.decode(slots, [7] * len(slots))
        for i, expected in enumerate(solo):
            torch.testing.assert_close(batched[i], expected)

    def test_slot_order_does_not_matter(self, runner: ModelRunner, tiny_model: Any) -> None:
        a, b = runner.kv_cache.allocate(), runner.kv_cache.allocate()
        runner.prefill(a, tiny_model.encode(PROMPTS[0]))
        runner.prefill(b, tiny_model.encode(PROMPTS[1]))
        forward = runner.decode([a, b], [3, 4])
        for s in (a, b):
            runner.kv_cache.lengths[s] -= 1
        backward = runner.decode([b, a], [4, 3])
        torch.testing.assert_close(forward, backward.flip(0))

    def test_refuses_to_grow_past_the_slot(self, runner: ModelRunner) -> None:
        slot = runner.kv_cache.allocate()
        runner.kv_cache.lengths[slot] = runner.kv_cache.max_model_len
        with pytest.raises(ValueError, match="max_model_len"):
            runner.decode([slot], [1])


def test_flash_attention_is_rejected_up_front(runner: ModelRunner, monkeypatch: Any) -> None:
    config = runner.model.model.config
    monkeypatch.setattr(config, "_attn_implementation", "flash_attention_2", raising=False)
    with pytest.raises(ValueError, match="4-D masks"):
        ModelRunner(runner.model, runner.kv_cache)


def test_eager_attention_uses_an_additive_mask(runner: ModelRunner, tiny_model: Any) -> None:
    # Eager adds the mask to the scores, so a boolean mask would be wrong
    # there; check the eager path produces the same logits as SDPA.
    ids = [tiny_model.encode(p) for p in PROMPTS[:2]]
    slots = [runner.kv_cache.allocate() for _ in ids]
    for slot, seq in zip(slots, ids, strict=True):
        runner.prefill(slot, seq)
    sdpa = runner.decode(slots, [9, 9])
    for s in slots:
        runner.kv_cache.lengths[s] -= 1

    config = tiny_model.model.config
    original = config._attn_implementation
    config._attn_implementation = "eager"
    try:
        eager = ModelRunner(tiny_model, runner.kv_cache).decode(slots, [9, 9])
    finally:
        config._attn_implementation = original
    torch.testing.assert_close(eager, sdpa, rtol=1e-4, atol=1e-5)
