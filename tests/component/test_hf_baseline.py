"""The HuggingFace reference backend.

Two properties matter and nothing else does. It must be *reproducible*,
because M4 asserts our engine emits an identical token sequence. And it must
be *honestly serial*, because its whole purpose is to show what serving looks
like without a scheduler; if it quietly batched, the M5 speedup would be
measured against the wrong thing.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import torch

from inferboost.backends import create_backend
from inferboost.backends.hf_baseline import HFBaselineBackend
from inferboost.types import GenerationRequest, SamplingParams
from tests.component.helpers import REPEAT_PRONE_PROMPTS, repeat_prone_ids


@pytest.fixture(scope="module")
def hf_config(tiny_config: Any) -> Any:
    return tiny_config.model_copy(update={"backend": "hf"})


@pytest.fixture(scope="module")
async def backend(hf_config: Any) -> Any:
    be = HFBaselineBackend(hf_config)
    await be.start()
    yield be
    await be.stop()


def request(prompt: str = "Hello world", **sampling: Any) -> GenerationRequest:
    sampling.setdefault("max_tokens", 8)
    return GenerationRequest(prompt=prompt, sampling=SamplingParams(**sampling))


class TestRegistration:
    def test_resolves_by_name_from_config(self, hf_config: Any) -> None:
        assert isinstance(create_backend(hf_config), HFBaselineBackend)

    def test_unknown_backend_names_what_is_available(self, hf_config: Any) -> None:
        with pytest.raises(KeyError, match="unknown backend"):
            create_backend(hf_config, name="nonexistent")


class TestLifecycle:
    async def test_start_is_idempotent(self, hf_config: Any) -> None:
        be = HFBaselineBackend(hf_config)
        await be.start()
        first = be.model.model
        await be.start()
        assert be.model.model is first
        await be.stop()

    async def test_stop_is_idempotent(self, hf_config: Any) -> None:
        be = HFBaselineBackend(hf_config)
        await be.start()
        await be.stop()
        await be.stop()

    async def test_using_before_start_is_a_clear_error(self, hf_config: Any) -> None:
        with pytest.raises(RuntimeError, match="before start"):
            _ = HFBaselineBackend(hf_config).model

    async def test_context_manager_starts_and_stops(self, hf_config: Any) -> None:
        async with create_backend(hf_config) as be:
            assert (await be.generate(request())).metrics.output_tokens > 0


class TestStreaming:
    async def test_yields_the_requested_number_of_tokens(self, backend: Any) -> None:
        events = [e async for e in backend.generate_stream(request(max_tokens=6))]
        assert len(events) == 6

    async def test_indices_are_contiguous_from_zero(self, backend: Any) -> None:
        events = [e async for e in backend.generate_stream(request())]
        assert [e.index for e in events] == list(range(len(events)))

    async def test_timestamps_are_monotonic(self, backend: Any) -> None:
        events = [e async for e in backend.generate_stream(request())]
        stamps = [e.timestamp for e in events]
        assert stamps == sorted(stamps)

    async def test_only_the_final_event_carries_a_finish_reason(self, backend: Any) -> None:
        events = [e async for e in backend.generate_stream(request())]
        assert all(e.finish_reason is None for e in events[:-1])
        assert events[-1].finish_reason is not None

    async def test_concatenated_deltas_equal_the_full_text(self, backend: Any) -> None:
        events = [e async for e in backend.generate_stream(request())]
        streamed = "".join(e.text for e in events)
        decoded = backend.model.decode([e.token_id for e in events])
        assert streamed == decoded

    async def test_pretokenised_prompt_is_accepted(self, backend: Any) -> None:
        ids = tuple(backend.model.encode("Hello world"))
        req = GenerationRequest(
            prompt="", prompt_token_ids=ids, sampling=SamplingParams(max_tokens=4)
        )
        assert len([e async for e in backend.generate_stream(req)]) == 4


class TestDeterminism:
    async def test_greedy_generation_repeats_exactly(self, backend: Any) -> None:
        # This is the property M4's parity test depends on. If it ever fails,
        # the parity test is meaningless rather than merely failing.
        first = await backend.generate(request())
        second = await backend.generate(request())
        assert first.token_ids == second.token_ids

    async def test_seeded_sampling_repeats_exactly(self, backend: Any) -> None:
        req = lambda: request(temperature=0.8, top_p=0.95, seed=1234)  # noqa: E731
        assert (await backend.generate(req())).token_ids == (
            await backend.generate(req())
        ).token_ids

    async def test_different_seeds_diverge(self, backend: Any) -> None:
        a = await backend.generate(request(max_tokens=16, temperature=1.0, seed=1))
        b = await backend.generate(request(max_tokens=16, temperature=1.0, seed=2))
        assert a.token_ids != b.token_ids


class TestGenerationConfigIsIgnored:
    """Decoding is decided by SamplingParams alone, never by the checkpoint.

    Qwen2.5-Instruct's generation_config carries repetition_penalty 1.1 and
    sampling filters; ``generate()`` applies them unless told otherwise, which
    broke greedy parity with the engine on the real model.
    """

    HOSTILE = {
        "repetition_penalty": 1.3,
        "no_repeat_ngram_size": 2,
        "do_sample": True,
        "temperature": 0.1,
        "top_k": 1,
        "top_p": 0.5,
    }

    def penalised_prompts(self, backend: Any) -> list[tuple[int, ...]]:
        return [repeat_prone_ids(backend.model, p) for p in REPEAT_PRONE_PROMPTS]

    def hostile(self, backend: Any, monkeypatch: Any) -> None:
        gen_config = backend.model.model.generation_config
        for key, value in self.HOSTILE.items():
            monkeypatch.setattr(gen_config, key, value)

    async def test_greedy_ignores_the_checkpoint_defaults(
        self, backend: Any, monkeypatch: Any
    ) -> None:
        reqs = [
            GenerationRequest(
                prompt="", prompt_token_ids=ids, sampling=SamplingParams(max_tokens=16)
            )
            for ids in self.penalised_prompts(backend)
        ]
        clean = [(await backend.generate(r)).token_ids for r in reqs]

        self.hostile(backend, monkeypatch)
        # Unneutralised generate() really would be affected by the patch.
        raw = []
        for r in reqs:
            ids = torch.tensor([r.prompt_token_ids])
            out = backend.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=16,
                pad_token_id=backend.tokenizer.pad_token_id,
            )
            raw.append(out[0, ids.shape[1] :].tolist())
        assert raw != clean

        assert [(await backend.generate(r)).token_ids for r in reqs] == clean

    async def test_sampling_ignores_the_checkpoint_filters(
        self, backend: Any, monkeypatch: Any
    ) -> None:
        req = lambda: request(max_tokens=16, temperature=1.0, seed=7)  # noqa: E731
        clean = (await backend.generate(req())).token_ids
        self.hostile(backend, monkeypatch)
        assert (await backend.generate(req())).token_ids == clean

    def test_generate_kwargs_come_from_sampling_params(
        self, backend: Any, monkeypatch: Any
    ) -> None:
        self.hostile(backend, monkeypatch)
        greedy = backend._generation_kwargs(request())
        assert greedy["repetition_penalty"] == 1.0
        assert greedy["do_sample"] is False
        assert greedy["no_repeat_ngram_size"] == 0

        sampled = backend._generation_kwargs(
            request(temperature=0.7, top_p=0.9, repetition_penalty=1.2)
        )
        assert sampled["do_sample"] is True
        assert sampled["top_k"] == 0  # generate() would otherwise default to 50
        assert (sampled["temperature"], sampled["top_p"]) == (0.7, 0.9)
        assert sampled["repetition_penalty"] == 1.2


class TestFinishReasons:
    async def test_hitting_the_token_limit_reports_length(self, backend: Any) -> None:
        result = await backend.generate(request(max_tokens=4))
        assert result.finish_reason == "length"
        assert result.metrics.output_tokens == 4

    async def test_stop_string_truncates_the_stream(self, backend: Any) -> None:
        # Take a token the model is about to produce and use its text as a
        # stop string, so the stop path is exercised without depending on
        # what a random-weight model happens to say.
        baseline = await backend.generate(request(max_tokens=8))
        stop_text = backend.model.decode([baseline.token_ids[2]]).strip()
        if not stop_text:
            pytest.skip("tiny model emitted no usable stop text")

        result = await backend.generate(request(max_tokens=8, stop=(stop_text,)))
        assert result.finish_reason == "stop"
        assert len(result.token_ids) <= len(baseline.token_ids)

    async def test_ignore_eos_runs_to_the_limit(self, backend: Any) -> None:
        result = await backend.generate(request(max_tokens=8, ignore_eos=True))
        assert result.metrics.output_tokens == 8


class TestMetrics:
    async def test_all_primary_metrics_are_populated(self, backend: Any) -> None:
        result = await backend.generate(request())
        m = result.metrics
        assert m.ttft_s is not None and m.ttft_s > 0
        assert m.tpot_s is not None and m.tpot_s > 0
        assert m.e2e_s is not None and m.e2e_s >= m.ttft_s

    async def test_one_timestamp_per_token(self, backend: Any) -> None:
        result = await backend.generate(request())
        assert len(result.metrics.token_timestamps) == result.metrics.output_tokens

    async def test_result_is_marked_successful(self, backend: Any) -> None:
        result = await backend.generate(request())
        assert result.succeeded and result.error is None


class TestSerialisation:
    async def test_concurrent_requests_do_not_interleave(self, backend: Any) -> None:
        # The baseline has no scheduler. Proving requests run strictly one
        # after another is what makes the M5 comparison meaningful.
        order: list[str] = []

        async def run(tag: str) -> None:
            async for _ in backend.generate_stream(request(max_tokens=6)):
                order.append(tag)

        await asyncio.gather(run("a"), run("b"), run("c"))

        # Each tag must appear as one contiguous block.
        blocks = [tag for i, tag in enumerate(order) if i == 0 or order[i - 1] != tag]
        assert len(blocks) == len(set(blocks)) == 3

    async def test_concurrency_shows_up_as_queueing_delay(self, backend: Any) -> None:
        # Without batching, waiting requests pay for the ones ahead of them.
        solo = await backend.generate(request(max_tokens=8))
        results = await asyncio.gather(*(backend.generate(request(max_tokens=8)) for _ in range(3)))
        worst_ttft = max(r.metrics.ttft_s for r in results)
        assert worst_ttft > solo.metrics.ttft_s


class TestFailureHandling:
    async def test_generation_errors_surface_on_the_result(
        self, backend: Any, monkeypatch: Any
    ) -> None:
        def boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("simulated CUDA failure")

        monkeypatch.setattr(backend.model.model, "generate", boom)
        result = await backend.generate(request())
        assert result.finish_reason == "error"
        assert "simulated CUDA failure" in (result.error or "")
        assert not result.succeeded

    async def test_backend_still_works_after_a_failure(self, backend: Any) -> None:
        # The producer thread must not be left holding the lock or the device.
        assert (await backend.generate(request())).succeeded

    async def test_abandoning_a_stream_does_not_leak_the_worker(self, backend: Any) -> None:
        # A client disconnecting mid-stream must not leave a generation thread
        # holding the device for the rest of the benchmark. Count threads by
        # name rather than in total, since asyncio's executor pool grows and
        # shrinks on its own schedule.
        import threading

        def generation_threads() -> int:
            return sum(1 for t in threading.enumerate() if t.name.startswith("hf-gen-"))

        stream = backend.generate_stream(request(max_tokens=8))
        await anext(stream)
        await stream.aclose()
        await asyncio.sleep(0.2)
        assert generation_threads() == 0

    async def test_the_lock_is_released_after_abandoning_a_stream(self, backend: Any) -> None:
        stream = backend.generate_stream(request(max_tokens=8))
        await anext(stream)
        await stream.aclose()
        # A lock left held would deadlock every subsequent request.
        assert (await asyncio.wait_for(backend.generate(request()), timeout=30)).succeeded
