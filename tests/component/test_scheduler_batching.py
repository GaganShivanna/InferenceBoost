"""Continuous batching, end to end on the tiny model.

The key property is *batch invariance*: a request's greedy output must not
depend on which other requests happen to share its decode batch. If it did,
every throughput number from M5 on would come with a silent quality cost, and
the benchmark could not tell. Everything runs in float32 on CPU so that
"identical" can mean token for token.
"""

from __future__ import annotations

import asyncio
import random
from typing import Any

import pytest

from inferboost.backends.hf_baseline import HFBaselineBackend
from inferboost.backends.torch_backend import TorchEngineBackend
from inferboost.engine.scheduler import QueueFullError
from inferboost.types import GenerationRequest, GenerationResult, SamplingParams

pytestmark = pytest.mark.parity


@pytest.fixture(scope="module")
async def engine(tiny_config: Any) -> Any:
    assert tiny_config.model.dtype == "float32"
    be = TorchEngineBackend(tiny_config)
    await be.start()
    yield be
    await be.stop()


@pytest.fixture(scope="module")
async def hf(tiny_config: Any) -> Any:
    be = HFBaselineBackend(tiny_config.model_copy(update={"backend": "hf"}))
    await be.start()
    yield be
    await be.stop()


def scheduler_config(tiny_config: Any, **scheduler: Any) -> Any:
    return tiny_config.model_copy(
        update={"scheduler": tiny_config.scheduler.model_copy(update=scheduler)}
    )


def workload(n: int = 9, seed: int = 0, **sampling: Any) -> list[GenerationRequest]:
    """``n`` requests with distinct prompt lengths and output lengths."""
    rng = random.Random(seed)
    requests = []
    for i in range(n):
        prompt_len = 1 + (i * 7) % 40
        ids = tuple(rng.randrange(3, 32000) for _ in range(prompt_len))
        params = SamplingParams(max_tokens=10 + 5 * i, ignore_eos=True, **sampling)
        requests.append(GenerationRequest(prompt="", prompt_token_ids=ids, sampling=params))
    return requests


async def run_solo(backend: Any, requests: list[GenerationRequest]) -> list[GenerationResult]:
    return [await backend.generate(r) for r in requests]


async def run_concurrent(backend: Any, requests: list[GenerationRequest]) -> list[GenerationResult]:
    return list(await asyncio.gather(*(backend.generate(r) for r in requests)))


def record_steps(backend: Any, monkeypatch: Any) -> list[Any]:
    """Capture every StepOutput along with the running count after the step."""
    core = backend.engine
    original = core.step
    log: list[Any] = []

    def step() -> Any:
        out = original()
        log.append((out, core.scheduler.num_running))
        return out

    monkeypatch.setattr(core, "step", step)
    return log


async def wait_for(condition: Any, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met before timeout")
        await asyncio.sleep(0.005)


class TestBatchInvariance:
    async def test_greedy_output_does_not_depend_on_the_batch(
        self, engine: Any, monkeypatch: Any
    ) -> None:
        requests = workload(9)
        solo = await run_solo(engine, requests)
        steps = record_steps(engine, monkeypatch)
        together = await run_concurrent(engine, requests)

        # Guard against a vacuous pass: the requests really did share batches.
        assert max(out.num_decode_seqs for out, _ in steps) >= 8
        for alone, batched in zip(solo, together, strict=True):
            assert batched.token_ids == alone.token_ids
            assert batched.finish_reason == alone.finish_reason == "length"

    async def test_seeded_sampling_does_not_depend_on_the_batch(self, engine: Any) -> None:
        requests = [
            GenerationRequest(
                prompt=r.prompt,
                prompt_token_ids=r.prompt_token_ids,
                sampling=SamplingParams(
                    max_tokens=r.sampling.max_tokens, temperature=0.9, top_p=0.9, seed=100 + i
                ),
            )
            for i, r in enumerate(workload(6, seed=1))
        ]
        solo = await run_solo(engine, requests)
        together = await run_concurrent(engine, requests)
        assert [r.token_ids for r in together] == [r.token_ids for r in solo]

    async def test_parity_with_hf_under_concurrency(self, engine: Any, hf: Any) -> None:
        requests = workload(9, seed=2)
        reference = await run_solo(hf, requests)
        ours = await run_concurrent(engine, requests)
        for ref, got in zip(reference, ours, strict=True):
            assert got.token_ids == ref.token_ids
            assert got.text == ref.text

    async def test_parity_with_hf_for_text_prompts_under_concurrency(
        self, engine: Any, hf: Any
    ) -> None:
        prompts = ["Hi", "The quick brown fox", "Once upon a time in a land far away", "x y z"]
        requests = [
            GenerationRequest(prompt=p, sampling=SamplingParams(max_tokens=12 + 4 * i))
            for i, p in enumerate(prompts)
        ]
        reference = await run_solo(hf, requests)
        ours = await run_concurrent(engine, requests)
        assert [r.token_ids for r in ours] == [r.token_ids for r in reference]
        assert [r.finish_reason for r in ours] == [r.finish_reason for r in reference]


class TestContinuousBatching:
    async def test_new_requests_join_without_waiting_for_the_batch_to_drain(
        self, engine: Any
    ) -> None:
        long_req = workload(1)[0]
        long_req = GenerationRequest(
            prompt="",
            prompt_token_ids=long_req.prompt_token_ids,
            sampling=SamplingParams(max_tokens=120, ignore_eos=True),
        )
        stream = engine.generate_stream(long_req)
        long_times = [(await anext(stream)).timestamp for _ in range(3)]

        short_task = asyncio.create_task(
            engine.generate(GenerationRequest(prompt="hi", sampling=SamplingParams(max_tokens=4)))
        )
        async for event in stream:
            long_times.append(event.timestamp)
        short = await short_task

        assert short.succeeded
        # The short request started and finished while the long one was
        # still generating, rather than queueing behind it.
        assert short.metrics.first_token_time is not None
        assert long_times[2] < short.metrics.first_token_time
        assert short.metrics.token_timestamps[-1] < long_times[-1]

    async def test_admission_blocks_instead_of_overcommitting(
        self, engine: Any, monkeypatch: Any
    ) -> None:
        slots = engine.engine.kv_cache.num_slots
        steps = record_steps(engine, monkeypatch)
        results = await run_concurrent(engine, workload(3 * slots, seed=3))

        assert all(r.succeeded for r in results)
        peak = max(running for _, running in steps)
        assert peak == slots
        assert engine.engine.kv_cache.num_free_slots == slots

    async def test_fcfs_first_tokens_under_a_burst(self, engine: Any) -> None:
        requests = workload(20, seed=4)
        tasks = []
        for r in requests:
            tasks.append(asyncio.create_task(engine.generate(r)))
            await asyncio.sleep(0)  # fix submission order
        results = await asyncio.gather(*tasks)
        firsts = [r.metrics.first_token_time for r in results]
        assert firsts == sorted(firsts)

    async def test_no_starvation_under_sustained_load(self, engine: Any) -> None:
        # Arrivals keep coming while earlier requests run; under FCFS every
        # request is served, in arrival order, however long the others are.
        requests = workload(30, seed=5)
        tasks = []
        for r in requests:
            tasks.append(asyncio.create_task(engine.generate(r)))
            await asyncio.sleep(0.002)
        results = await asyncio.gather(*tasks)
        assert all(r.succeeded for r in results)
        firsts = [r.metrics.first_token_time for r in results]
        assert firsts == sorted(firsts)


class TestQueueLimit:
    async def test_full_queue_is_rejected_with_a_clear_error(self, tiny_config: Any) -> None:
        be = TorchEngineBackend(scheduler_config(tiny_config, max_num_seqs=1, max_queue_size=2))
        await be.start()
        try:
            hold = GenerationRequest(
                prompt="hold", sampling=SamplingParams(max_tokens=200, ignore_eos=True)
            )
            holder = be.generate_stream(hold)
            await anext(holder)
            queued = [
                asyncio.create_task(be.generate(GenerationRequest(prompt=f"q{i}")))
                for i in range(2)
            ]
            await wait_for(lambda: be.engine.num_waiting == 2)

            with pytest.raises(QueueFullError, match="full"):
                await anext(be.generate_stream(GenerationRequest(prompt="overflow")))
            rejected = await be.generate(GenerationRequest(prompt="overflow"))
            assert rejected.finish_reason == "error"
            assert "QueueFullError" in (rejected.error or "")

            await holder.aclose()
            assert all(r.succeeded for r in await asyncio.gather(*queued))
        finally:
            await be.stop()


class TestCancellation:
    async def test_cancel_mid_stream_frees_the_slot_and_spares_the_rest(self, engine: Any) -> None:
        requests = workload(4, seed=6)
        solo = await run_solo(engine, requests)
        cache = engine.engine.kv_cache

        async def abandon(req: GenerationRequest) -> None:
            stream = engine.generate_stream(req)
            for _ in range(3):
                await anext(stream)
            await stream.aclose()

        victim, *others = requests
        survivors = [asyncio.create_task(engine.generate(r)) for r in others]
        await abandon(victim)
        results = await asyncio.gather(*survivors)

        assert [r.token_ids for r in results] == [r.token_ids for r in solo[1:]]
        await wait_for(lambda: cache.num_free_slots == cache.num_slots)


class TestRecomputePreemption:
    async def test_preempted_requests_resume_with_identical_output(
        self, engine: Any, monkeypatch: Any
    ) -> None:
        # The contiguous cache never runs out of room mid-sequence, so fake
        # a moment of memory pressure. Recompute must regenerate the evicted
        # KV entries exactly: the output cannot change.
        requests = workload(5, seed=7)
        solo = await run_solo(engine, requests)

        cache = engine.engine.kv_cache
        original = cache.can_append
        calls = {"n": 0}

        def flaky(slot: int) -> bool:
            calls["n"] += 1
            return False if calls["n"] in {20, 45} else original(slot)

        monkeypatch.setattr(cache, "can_append", flaky)
        steps = record_steps(engine, monkeypatch)
        together = await run_concurrent(engine, requests)

        assert sum(out.num_preempted for out, _ in steps) >= 2
        assert [r.token_ids for r in together] == [r.token_ids for r in solo]
        assert cache.num_free_slots == cache.num_slots
