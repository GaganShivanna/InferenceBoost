"""Load generation.

The property that matters most is the coordinated-omission guard: under
open-loop load a request's recorded arrival must be its *scheduled* time, so
that a stalled server shows up as latency rather than as fewer requests.
There is a test for that specifically, because it is the difference between a
harness that can detect overload and one that cannot.
"""

from __future__ import annotations

import asyncio
import math

import pytest
from bench.loadgen import (
    LoadTestOutcome,
    poisson_arrivals,
    run_closed_loop,
    run_open_loop,
    warmup,
)

from inferboost.types import (
    GenerationRequest,
    GenerationResult,
    RequestMetrics,
    SamplingParams,
    now,
)


class FakeClient:
    """Records what it was asked to run and how long it took."""

    def __init__(self, latency_s: float = 0.0) -> None:
        self.latency_s = latency_s
        self.seen: list[GenerationRequest] = []
        self.in_flight = 0
        self.peak_in_flight = 0

    async def run(self, request: GenerationRequest) -> GenerationResult:
        self.seen.append(request)
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            if self.latency_s:
                await asyncio.sleep(self.latency_s)
        finally:
            self.in_flight -= 1

        metrics = RequestMetrics(
            arrival_time=request.arrival_time,
            output_tokens=4,
            first_token_time=now(),
            finish_time=now(),
        )
        return GenerationResult(
            request_id=request.request_id,
            prompt=request.prompt,
            text="",
            token_ids=[1, 2, 3, 4],
            finish_reason="length",
            metrics=metrics,
        )


def requests(count: int) -> list[GenerationRequest]:
    return [
        GenerationRequest(prompt=f"p{i}", sampling=SamplingParams(max_tokens=4))
        for i in range(count)
    ]


class TestPoissonArrivals:
    def test_first_request_goes_out_immediately(self) -> None:
        assert poisson_arrivals(5, 10.0)[0] == 0.0

    def test_offsets_increase_monotonically(self) -> None:
        offsets = poisson_arrivals(50, 10.0)
        assert offsets == sorted(offsets)

    def test_mean_rate_matches_the_target(self) -> None:
        # 20000 samples at 10/s: the empirical rate should land within a few
        # percent, which is what makes a configured rate meaningful.
        offsets = poisson_arrivals(20_000, 10.0, seed=1)
        empirical = (len(offsets) - 1) / offsets[-1]
        assert empirical == pytest.approx(10.0, rel=0.05)

    def test_inter_arrival_gaps_are_exponential(self) -> None:
        # The variance test distinguishes a Poisson process from a uniform
        # one at the same mean rate.
        import numpy as np

        offsets = np.array(poisson_arrivals(20_000, 5.0, seed=2))
        gaps = np.diff(offsets)
        assert gaps.mean() == pytest.approx(0.2, rel=0.05)
        assert gaps.std() == pytest.approx(0.2, rel=0.1)

    def test_infinite_rate_is_a_burst(self) -> None:
        assert poisson_arrivals(10, math.inf) == [0.0] * 10

    def test_different_seeds_differ(self) -> None:
        assert poisson_arrivals(20, 5.0, seed=1) != poisson_arrivals(20, 5.0, seed=2)

    def test_same_seed_reproduces(self) -> None:
        assert poisson_arrivals(20, 5.0, seed=7) == poisson_arrivals(20, 5.0, seed=7)

    def test_zero_count(self) -> None:
        assert poisson_arrivals(0, 5.0) == []

    def test_non_positive_rate_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            poisson_arrivals(5, 0.0)


class TestOpenLoop:
    async def test_every_request_is_issued(self) -> None:
        client = FakeClient()
        outcome = await run_open_loop(client, requests(10), request_rate=math.inf)
        assert len(outcome.results) == 10

    async def test_burst_mode_overlaps_requests(self) -> None:
        client = FakeClient(latency_s=0.05)
        await run_open_loop(client, requests(8), request_rate=math.inf)
        assert client.peak_in_flight == 8

    async def test_recorded_arrival_is_the_scheduled_time(self) -> None:
        # The coordinated-omission guard. Even though the server is slow, the
        # arrival stamp must follow the Poisson schedule, so the queueing the
        # requests would experience is attributed to them.
        client = FakeClient(latency_s=0.2)
        outcome = await run_open_loop(client, requests(6), request_rate=20.0, seed=3)

        arrivals = [r.metrics.arrival_time for r in outcome.results]
        expected = [outcome.started_at + o for o in poisson_arrivals(6, 20.0, 3)]
        assert arrivals == pytest.approx(expected, abs=1e-6)

    async def test_a_slow_server_does_not_reduce_the_request_count(self) -> None:
        # Closed-loop harnesses issue fewer requests when the server stalls.
        # Open-loop must not.
        slow = FakeClient(latency_s=0.15)
        outcome = await run_open_loop(slow, requests(12), request_rate=50.0)
        assert len(outcome.results) == 12

    async def test_rate_limiting_spaces_requests_out(self) -> None:
        client = FakeClient()
        outcome = await run_open_loop(client, requests(6), request_rate=30.0, seed=0)
        # Six requests at 30/s cannot complete instantaneously.
        assert outcome.duration_s > 0.05

    async def test_max_in_flight_caps_concurrency(self) -> None:
        client = FakeClient(latency_s=0.05)
        await run_open_loop(client, requests(10), request_rate=math.inf, max_in_flight=3)
        assert client.peak_in_flight <= 3

    async def test_keeping_up_is_reported(self) -> None:
        outcome = await run_open_loop(FakeClient(), requests(5), request_rate=20.0)
        assert outcome.harness_kept_up

    async def test_mode_and_rate_are_recorded(self) -> None:
        outcome = await run_open_loop(FakeClient(), requests(3), request_rate=5.0)
        assert outcome.mode == "open_loop" and outcome.request_rate == 5.0


class TestClosedLoop:
    async def test_every_request_is_issued(self) -> None:
        outcome = await run_closed_loop(FakeClient(), requests(10), concurrency=3)
        assert len(outcome.results) == 10

    async def test_concurrency_is_respected(self) -> None:
        client = FakeClient(latency_s=0.05)
        await run_closed_loop(client, requests(12), concurrency=4)
        assert client.peak_in_flight == 4

    async def test_concurrency_above_the_request_count_is_harmless(self) -> None:
        outcome = await run_closed_loop(FakeClient(), requests(2), concurrency=8)
        assert len(outcome.results) == 2

    async def test_arrival_is_stamped_when_the_worker_picks_it_up(self) -> None:
        # This is the coordinated omission that makes closed-loop a secondary
        # metric: a request cannot queue because it does not exist until a
        # worker is free.
        client = FakeClient(latency_s=0.05)
        outcome = await run_closed_loop(client, requests(6), concurrency=2)
        arrivals = sorted(r.metrics.arrival_time for r in outcome.results)
        assert arrivals[-1] > arrivals[0]

    async def test_zero_concurrency_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            await run_closed_loop(FakeClient(), requests(1), concurrency=0)

    async def test_mode_is_recorded(self) -> None:
        outcome = await run_closed_loop(FakeClient(), requests(2), concurrency=1)
        assert outcome.mode == "closed_loop" and outcome.concurrency == 1


class TestWarmup:
    async def test_runs_every_request_serially(self) -> None:
        client = FakeClient(latency_s=0.01)
        await warmup(client, requests(4))
        assert len(client.seen) == 4
        assert client.peak_in_flight == 1


class TestOutcome:
    def test_duration_spans_the_run(self) -> None:
        outcome = LoadTestOutcome(results=[], started_at=10.0, finished_at=12.5, mode="open_loop")
        assert outcome.duration_s == pytest.approx(2.5)

    def test_falling_behind_schedule_is_flagged(self) -> None:
        outcome = LoadTestOutcome(
            results=[], started_at=0.0, finished_at=1.0, mode="open_loop", schedule_lag_s=0.5
        )
        assert not outcome.harness_kept_up
