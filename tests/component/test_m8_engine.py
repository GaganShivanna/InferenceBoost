"""Paged cache and batched prefill, judged by greedy parity with the contiguous engine."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from inferboost.engine.engine import LLMEngine
from inferboost.engine.kv_cache import ContiguousKVCache
from inferboost.engine.paged_cache import PagedKVCache
from inferboost.engine.runner import ModelRunner
from inferboost.types import GenerationRequest, SamplingParams

PROMPTS = ["Hello world", "The quick brown fox jumps over the lazy dog", "a"]


def paged_config(tiny_config: Any) -> Any:
    return tiny_config.model_copy(
        update={"cache": tiny_config.cache.model_copy(update={"kind": "paged"})}
    )


def batched_config(tiny_config: Any) -> Any:
    return tiny_config.model_copy(
        update={"optim": tiny_config.optim.model_copy(update={"batched_prefill": True})}
    )


@pytest.fixture
def paged_runner(tiny_config: Any, tiny_model: Any) -> ModelRunner:
    cache = PagedKVCache.from_config(
        paged_config(tiny_config), tiny_model.architecture, tiny_model.dtype, tiny_model.caps, 64
    )
    return ModelRunner(tiny_model, cache)


def hf_logits(model: Any, ids: list[int]) -> torch.Tensor:
    with torch.inference_mode():
        return model.model(input_ids=torch.tensor([ids])).logits[0].float()


class TestPagedRunner:
    def test_prefill_matches_a_plain_forward(
        self, paged_runner: ModelRunner, tiny_model: Any
    ) -> None:
        ids = tiny_model.encode(PROMPTS[1])
        slot = paged_runner.kv_cache.allocate(len(ids))
        ours = paged_runner.prefill(slot, ids)
        torch.testing.assert_close(ours.float(), hf_logits(tiny_model, ids)[-1])

    def test_each_step_matches_a_full_forward(
        self, paged_runner: ModelRunner, tiny_model: Any
    ) -> None:
        ids = tiny_model.encode(PROMPTS[0])
        slot = paged_runner.kv_cache.allocate(len(ids) + 8)
        logits = paged_runner.prefill(slot, ids)
        for _ in range(6):
            ids.append(int(logits.argmax()))
            logits = paged_runner.decode([slot], [ids[-1]])[0]
            torch.testing.assert_close(logits.float(), hf_logits(tiny_model, ids)[-1])

    def test_batched_rows_match_solo_decoding(
        self, paged_runner: ModelRunner, tiny_model: Any
    ) -> None:
        prompts = [tiny_model.encode(p) for p in PROMPTS]
        solo = []
        for ids in prompts:
            slot = paged_runner.kv_cache.allocate(len(ids) + 1)
            paged_runner.prefill(slot, ids)
            solo.append(paged_runner.decode([slot], [7])[0])
            paged_runner.kv_cache.free(slot)

        slots = [paged_runner.kv_cache.allocate(len(ids) + 1) for ids in prompts]
        for slot, ids in zip(slots, prompts, strict=True):
            paged_runner.prefill(slot, ids)
        batched = paged_runner.decode(slots, [7] * len(slots))
        for i, expected in enumerate(solo):
            torch.testing.assert_close(batched[i], expected)


class TestPagedEngineParity:
    def test_greedy_matches_the_contiguous_engine(self, tiny_config: Any, tiny_model: Any) -> None:
        contiguous = LLMEngine(tiny_config, tiny_model)
        paged = LLMEngine(paged_config(tiny_config), tiny_model)
        assert isinstance(contiguous.kv_cache, ContiguousKVCache)
        assert isinstance(paged.kv_cache, PagedKVCache)
        reqs = [GenerationRequest(prompt=p, sampling=SamplingParams(max_tokens=8)) for p in PROMPTS]
        left = contiguous.generate_sync(reqs)
        right = paged.generate_sync(
            [
                GenerationRequest(
                    prompt=p, request_id=r.request_id, sampling=SamplingParams(max_tokens=8)
                )
                for p, r in zip(PROMPTS, reqs, strict=True)
            ]
        )
        for req in reqs:
            assert [e.token_id for e in left[req.request_id]] == [
                e.token_id for e in right[req.request_id]
            ]


class TestBatchedPrefill:
    def test_batch_matches_one_at_a_time(self, tiny_config: Any, tiny_model: Any) -> None:
        runner_one = ModelRunner(
            tiny_model,
            ContiguousKVCache.from_config(
                tiny_config, tiny_model.architecture, tiny_model.dtype, tiny_model.caps, 64
            ),
        )
        runner_batch = ModelRunner(
            tiny_model,
            ContiguousKVCache.from_config(
                tiny_config, tiny_model.architecture, tiny_model.dtype, tiny_model.caps, 64
            ),
        )
        ids = [tiny_model.encode(p) for p in PROMPTS]
        solo = []
        for seq in ids:
            slot = runner_one.kv_cache.allocate()
            solo.append(runner_one.prefill(slot, seq))

        slots = [runner_batch.kv_cache.allocate() for _ in ids]
        batched = runner_batch.prefill_batch(slots, ids)
        for i, expected in enumerate(solo):
            torch.testing.assert_close(batched[i], expected, rtol=1e-4, atol=1e-5)

    def test_engine_greedy_matches_serial_prefill(self, tiny_config: Any, tiny_model: Any) -> None:
        serial = LLMEngine(tiny_config, tiny_model)
        batched = LLMEngine(batched_config(tiny_config), tiny_model)
        reqs = [GenerationRequest(prompt=p, sampling=SamplingParams(max_tokens=6)) for p in PROMPTS]
        left = serial.generate_sync(reqs)
        right = batched.generate_sync(
            [
                GenerationRequest(
                    prompt=p, request_id=r.request_id, sampling=SamplingParams(max_tokens=6)
                )
                for p, r in zip(PROMPTS, reqs, strict=True)
            ]
        )
        for req in reqs:
            assert [e.token_id for e in left[req.request_id]] == [
                e.token_id for e in right[req.request_id]
            ]


class TestInt8Engine:
    def test_still_emits_tokens(self, tiny_config: Any, tiny_model: Any) -> None:
        import copy

        from inferboost.models.quantize import apply_quantization

        cloned = copy.deepcopy(tiny_model)
        apply_quantization(cloned.model, "int8")
        cfg = tiny_config.model_copy(
            update={"optim": tiny_config.optim.model_copy(update={"quantization": "int8"})}
        )
        engine = LLMEngine(cfg, cloned)
        streams = engine.generate_sync(
            [GenerationRequest(prompt="Hello", sampling=SamplingParams(max_tokens=4))]
        )
        events = next(iter(streams.values()))
        assert len(events) == 4
        assert events[-1].finish_reason == "length"


def test_batched_prefill_never_fully_masks_a_row(
    tiny_config: Any, tiny_model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CUDA attention kernels return NaN for a row with nothing to attend to. The
    # CPU kernel hides that, so check the mask itself, and that only the needed
    # logits are computed.
    seen: dict[str, torch.Tensor] = {}
    real = ModelRunner._forward

    def spy(self: ModelRunner, **kwargs: Any) -> torch.Tensor:
        logits = real(self, **kwargs)
        seen.update(mask=kwargs["attention_mask"], logits=logits)
        return logits

    monkeypatch.setattr(ModelRunner, "_forward", spy)
    cache = ContiguousKVCache.from_config(
        tiny_config, tiny_model.architecture, tiny_model.dtype, tiny_model.caps, 64
    )
    runner = ModelRunner(tiny_model, cache)
    prompts = [[5, 6, 7, 8, 9, 10], [5, 6], [11, 12]]
    slots = [cache.allocate(8) for _ in prompts]
    batched = runner.prefill_batch(slots, prompts)
    assert seen["mask"].dtype == torch.bool and seen["mask"].any(dim=-1).all()
    assert seen["logits"].shape[1] == 2  # two distinct prompt lengths
    for row, ids in zip(batched, prompts, strict=True):
        torch.testing.assert_close(row.float(), hf_logits(tiny_model, ids)[-1])


@pytest.mark.gpu
def test_batched_prefill_matches_serial_on_cuda(tiny_config: Any) -> None:
    from inferboost.device import detect
    from inferboost.models.loader import load_model

    config = tiny_config.model_copy(update={"device": "cuda"})
    model = load_model(config, detect("cuda"))

    def tokens(engine: LLMEngine) -> list[list[int]]:
        requests = [
            GenerationRequest(
                prompt="Hello world " * (3 * i + 1),
                sampling=SamplingParams(max_tokens=12, ignore_eos=True),
            )
            for i in range(4)
        ]
        streams = engine.generate_sync(requests)
        return [[e.token_id for e in streams[r.request_id]] for r in requests]

    assert tokens(LLMEngine(batched_config(config), model)) == tokens(LLMEngine(config, model))
