"""Our engine behind the backend protocol, checked against the HF reference.

Parity is the M4 acceptance criterion: with greedy decoding the engine must
emit the *identical* token stream as stock ``generate()``, including where it
stops and why. Everything later (batching, paging, quantisation) is judged by
whether it preserves this, so a failure here invalidates every benchmark
built on the engine.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from inferboost.backends import create_backend
from inferboost.backends.hf_baseline import HFBaselineBackend
from inferboost.backends.torch_backend import TorchEngineBackend
from inferboost.types import GenerationRequest, SamplingParams
from tests.component.helpers import REPEAT_PRONE_PROMPTS, repeat_prone_ids

pytestmark = pytest.mark.parity

PROMPTS = [
    "Hello world",
    "The quick brown fox jumps over the lazy dog",
    "a",
    "In a distant galaxy, far far away, there lived a small robot who",
    "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15",
]


@pytest.fixture(scope="module")
async def hf(tiny_config: Any) -> Any:
    be = HFBaselineBackend(tiny_config.model_copy(update={"backend": "hf"}))
    await be.start()
    yield be
    await be.stop()


@pytest.fixture(scope="module")
async def engine(tiny_config: Any) -> Any:
    be = TorchEngineBackend(tiny_config)
    await be.start()
    yield be
    await be.stop()


def request(prompt: str = "Hello world", **sampling: Any) -> GenerationRequest:
    sampling.setdefault("max_tokens", 8)
    return GenerationRequest(prompt=prompt, sampling=SamplingParams(**sampling))


async def both(hf: Any, engine: Any, req: GenerationRequest) -> tuple[Any, Any]:
    return await hf.generate(req), await engine.generate(req)


class TestRegistration:
    def test_resolves_by_name_from_config(self, tiny_config: Any) -> None:
        assert tiny_config.backend == "torch"
        assert isinstance(create_backend(tiny_config), TorchEngineBackend)


class TestGreedyParity:
    @pytest.mark.parametrize("prompt", PROMPTS)
    @pytest.mark.parametrize("max_tokens", [1, 7, 32])
    async def test_prompt_text(self, hf: Any, engine: Any, prompt: str, max_tokens: int) -> None:
        ref, ours = await both(hf, engine, request(prompt, max_tokens=max_tokens))
        assert ours.token_ids == ref.token_ids
        assert ours.text == ref.text
        assert ours.finish_reason == ref.finish_reason

    @pytest.mark.parametrize("prompt", PROMPTS[:3])
    async def test_prompt_token_ids(self, hf: Any, engine: Any, prompt: str) -> None:
        ids = tuple(engine.engine.model.encode(prompt))
        req = GenerationRequest(
            prompt="", prompt_token_ids=ids, sampling=SamplingParams(max_tokens=16)
        )
        ref, ours = await both(hf, engine, req)
        assert ours.token_ids == ref.token_ids

    async def test_token_ids_take_precedence_over_text(self, hf: Any, engine: Any) -> None:
        # Benchmarks pin prompt length via ids; the text is only a label.
        ids = tuple(engine.engine.model.encode(PROMPTS[1]))
        req = GenerationRequest(
            prompt="ignored", prompt_token_ids=ids, sampling=SamplingParams(max_tokens=8)
        )
        from_text = await engine.generate(request(PROMPTS[1], max_tokens=8))
        assert (await engine.generate(req)).token_ids == from_text.token_ids

    @pytest.mark.parametrize("prompt", PROMPTS[1:3])
    async def test_ignore_eos_runs_to_max_tokens(self, hf: Any, engine: Any, prompt: str) -> None:
        req = request(prompt, max_tokens=64, ignore_eos=True)
        ref, ours = await both(hf, engine, req)
        assert len(ours.token_ids) == 64
        assert ours.token_ids == ref.token_ids
        assert ours.finish_reason == ref.finish_reason == "length"


class TestRepetitionPenaltyParity:
    """The engine's penalty must reproduce HF's, alone and inside a decode batch."""

    PENALTY = 1.3

    def requests(self, engine: Any, **sampling: Any) -> list[GenerationRequest]:
        sampling.setdefault("max_tokens", 24)
        return [
            GenerationRequest(
                prompt="",
                prompt_token_ids=repeat_prone_ids(engine.engine.model, p),
                sampling=SamplingParams(ignore_eos=True, **sampling),
            )
            for p in REPEAT_PRONE_PROMPTS
        ]

    async def test_the_penalty_changes_the_output(self, engine: Any) -> None:
        # Without this the parity tests below could pass with the penalty
        # silently ignored on both sides.
        plain = self.requests(engine)
        penalised = self.requests(engine, repetition_penalty=self.PENALTY)
        for a, b in zip(plain, penalised, strict=True):
            assert (await engine.generate(a)).token_ids != (await engine.generate(b)).token_ids

    async def test_greedy_alone(self, hf: Any, engine: Any) -> None:
        for req in self.requests(engine, repetition_penalty=self.PENALTY):
            ref, ours = await both(hf, engine, req)
            assert ours.token_ids == ref.token_ids

    async def test_greedy_batched(self, hf: Any, engine: Any, monkeypatch: Any) -> None:
        reqs = self.requests(engine, repetition_penalty=self.PENALTY)
        # Mix in unpenalised rows so a penalty leaking across rows would show.
        reqs += self.requests(engine)
        decode_batch_sizes: list[int] = []
        original = engine.engine.step

        def step() -> Any:
            out = original()
            decode_batch_sizes.append(out.num_decode_seqs)
            return out

        monkeypatch.setattr(engine.engine, "step", step)
        ours = await asyncio.gather(*(engine.generate(r) for r in reqs))
        assert max(decode_batch_sizes) > 1
        for req, result in zip(reqs, ours, strict=True):
            assert result.token_ids == (await hf.generate(req)).token_ids


class TestFinishReasons:
    async def test_length(self, engine: Any) -> None:
        result = await engine.generate(request(max_tokens=4))
        assert result.finish_reason == "length"
        assert len(result.token_ids) == 4

    async def test_stop_string_matches_the_reference(self, hf: Any, engine: Any) -> None:
        baseline = await engine.generate(request(PROMPTS[1], max_tokens=12))
        stop_text = engine.engine.model.decode([baseline.token_ids[3]]).strip()
        if not stop_text:
            pytest.skip("tiny model emitted no usable stop text")
        ref, ours = await both(hf, engine, request(PROMPTS[1], max_tokens=12, stop=(stop_text,)))
        assert ours.finish_reason == ref.finish_reason == "stop"
        assert ours.token_ids == ref.token_ids
        assert ours.text == ref.text

    async def test_eos_matches_the_reference(self, hf: Any, engine: Any, monkeypatch: Any) -> None:
        # The random-weight model never predicts its real EOS, so declare a
        # token it does produce to be EOS, identically on both backends.
        baseline = await engine.generate(request(PROMPTS[0], max_tokens=12))
        eos = baseline.token_ids[4]
        gen_config = hf.model.model.generation_config
        monkeypatch.setattr(gen_config, "eos_token_id", [*hf.model.eos_token_ids, eos])
        monkeypatch.setattr(engine.engine, "eos_token_ids", frozenset(hf.model.eos_token_ids))

        ref, ours = await both(hf, engine, request(PROMPTS[0], max_tokens=12))
        assert ours.finish_reason == ref.finish_reason == "eos"
        assert ours.token_ids == ref.token_ids
        # The EOS token itself is emitted, as the reference does.
        assert ours.token_ids[-1] == eos

    async def test_ignore_eos_overrides_a_produced_eos(self, engine: Any, monkeypatch: Any) -> None:
        baseline = await engine.generate(request(PROMPTS[0], max_tokens=12))
        monkeypatch.setattr(engine.engine, "eos_token_ids", frozenset({baseline.token_ids[2]}))
        result = await engine.generate(request(PROMPTS[0], max_tokens=12, ignore_eos=True))
        assert result.token_ids == baseline.token_ids
        assert result.finish_reason == "length"

    async def test_max_model_len_ends_with_length(self, engine: Any) -> None:
        # The contiguous slot cannot grow past max_model_len, whatever
        # max_tokens says.
        limit = engine.engine.kv_cache.max_model_len
        ids = tuple(range(3, limit - 3))
        req = GenerationRequest(
            prompt="", prompt_token_ids=ids, sampling=SamplingParams(max_tokens=20)
        )
        result = await engine.generate(req)
        assert result.finish_reason == "length"
        assert len(ids) + len(result.token_ids) == limit

    async def test_overlong_prompt_is_rejected(self, engine: Any) -> None:
        limit = engine.engine.kv_cache.max_model_len
        req = GenerationRequest(prompt="", prompt_token_ids=tuple([5] * limit))
        result = await engine.generate(req)
        assert result.finish_reason == "error"
        assert "max_model_len" in (result.error or "")


class TestStreaming:
    async def test_indices_are_contiguous_from_zero(self, engine: Any) -> None:
        events = [e async for e in engine.generate_stream(request())]
        assert [e.index for e in events] == list(range(len(events)))

    async def test_timestamps_are_monotonic(self, engine: Any) -> None:
        stamps = [e.timestamp async for e in engine.generate_stream(request())]
        assert stamps == sorted(stamps)

    async def test_only_the_final_event_carries_a_finish_reason(self, engine: Any) -> None:
        events = [e async for e in engine.generate_stream(request())]
        assert all(e.finish_reason is None for e in events[:-1])
        assert events[-1].finish_reason is not None

    async def test_concatenated_deltas_equal_the_full_text(self, engine: Any) -> None:
        events = [e async for e in engine.generate_stream(request(max_tokens=20))]
        decoded = engine.engine.model.decode([e.token_id for e in events])
        assert "".join(e.text for e in events) == decoded

    async def test_metrics_are_populated(self, engine: Any) -> None:
        m = (await engine.generate(request())).metrics
        assert m.ttft_s is not None and m.ttft_s > 0
        assert m.tpot_s is not None and m.tpot_s > 0
        assert len(m.token_timestamps) == m.output_tokens


class TestSampling:
    async def test_seeded_sampling_repeats_exactly(self, engine: Any) -> None:
        req = lambda: request(max_tokens=16, temperature=0.8, top_p=0.95, seed=1234)  # noqa: E731
        assert (await engine.generate(req())).token_ids == (await engine.generate(req())).token_ids

    async def test_different_seeds_diverge(self, engine: Any) -> None:
        a = await engine.generate(request(max_tokens=16, temperature=1.0, seed=1))
        b = await engine.generate(request(max_tokens=16, temperature=1.0, seed=2))
        assert a.token_ids != b.token_ids

    async def test_top_k_one_is_greedy(self, engine: Any) -> None:
        greedy = await engine.generate(request(max_tokens=12))
        sampled = await engine.generate(request(max_tokens=12, temperature=1.5, top_k=1, seed=3))
        assert sampled.token_ids == greedy.token_ids


class TestLifecycle:
    async def test_start_is_idempotent(self, tiny_config: Any) -> None:
        be = TorchEngineBackend(tiny_config)
        await be.start()
        first = be.engine
        await be.start()
        assert be.engine is first
        await be.stop()

    async def test_stop_is_idempotent(self, tiny_config: Any) -> None:
        be = TorchEngineBackend(tiny_config)
        await be.start()
        await be.stop()
        await be.stop()

    async def test_using_before_start_is_a_clear_error(self, tiny_config: Any) -> None:
        with pytest.raises(RuntimeError, match="before start"):
            _ = TorchEngineBackend(tiny_config).engine

    async def test_concurrent_starts_load_once(self, tiny_config: Any) -> None:
        be = TorchEngineBackend(tiny_config)
        await asyncio.gather(be.start(), be.start(), be.start())
        assert be.engine is not None
        await be.stop()

    async def test_context_manager_starts_and_stops(self, tiny_config: Any) -> None:
        async with create_backend(tiny_config) as be:
            assert (await be.generate(request())).succeeded
        with pytest.raises(RuntimeError, match="before start"):
            _ = be.engine


class TestCancellation:
    async def test_abandoning_a_stream_releases_its_slot(self, engine: Any) -> None:
        cache = engine.engine.kv_cache
        stream = engine.generate_stream(request(max_tokens=64, ignore_eos=True))
        await anext(stream)
        assert cache.num_free_slots == cache.num_slots - 1
        await stream.aclose()
        await wait_for(lambda: cache.num_free_slots == cache.num_slots)

    async def test_cancelling_the_consumer_task_releases_its_slot(self, engine: Any) -> None:
        cache = engine.engine.kv_cache
        started = asyncio.Event()

        async def consume() -> None:
            async for _ in engine.generate_stream(request(max_tokens=200, ignore_eos=True)):
                started.set()

        task = asyncio.create_task(consume())
        await started.wait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await wait_for(lambda: cache.num_free_slots == cache.num_slots)

    async def test_engine_still_works_after_an_abandoned_stream(self, engine: Any) -> None:
        stream = engine.generate_stream(request(max_tokens=32))
        await anext(stream)
        await stream.aclose()
        result = await asyncio.wait_for(engine.generate(request()), timeout=30)
        assert result.succeeded


class TestFailureHandling:
    async def test_step_errors_surface_on_the_result(self, engine: Any, monkeypatch: Any) -> None:
        def boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("simulated CUDA failure")

        monkeypatch.setattr(engine.engine.runner, "prefill", boom)
        result = await engine.generate(request())
        assert result.finish_reason == "error"
        assert "simulated CUDA failure" in (result.error or "")

    async def test_engine_recovers_after_a_failure(self, engine: Any) -> None:
        cache = engine.engine.kv_cache
        assert cache.num_free_slots == cache.num_slots
        assert (await engine.generate(request())).succeeded


async def wait_for(condition: Any, timeout: float = 10.0) -> None:
    """Poll a condition that becomes true once the engine loop catches up."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met before timeout")
        await asyncio.sleep(0.01)
