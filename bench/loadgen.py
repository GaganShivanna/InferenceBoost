"""Load generation.

Open-loop is the primary mode. Arrival times are drawn from a Poisson process
and fixed *before* the run starts; a request's recorded arrival is the instant
it was scheduled to be sent, not the instant it was actually sent. That is the
whole point. In closed-loop generation a slow server produces fewer requests,
so the requests that would have queued during a stall are never issued and
their latency is never recorded -- coordinated omission. The result is a
harness that reports healthy percentiles for a server that is falling over.

Closed-loop is still implemented, because "N concurrent users" is the
intuitive picture and it is the right model for a fixed client pool. It is
reported as a secondary number.

The generator also watches itself: if it cannot keep up with the schedule it
says so, because at that point the measurement is of the harness.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from inferboost.backends.base import InferenceBackend
from inferboost.types import GenerationRequest, GenerationResult, now

logger = logging.getLogger(__name__)

#: Falling this far behind schedule means the harness, not the server, is the
#: bottleneck and the run should not be trusted.
_LATE_ARRIVAL_WARN_S = 0.1


class BenchClient(Protocol):
    """Whatever the load generator sends requests through."""

    async def run(self, request: GenerationRequest) -> GenerationResult: ...


class InProcessClient:
    """Calls a backend directly, with no transport in between.

    Used before the HTTP API exists, and afterwards to separate engine cost
    from serving overhead: the gap between this client and the HTTP client is
    exactly what the API layer costs.
    """

    def __init__(self, backend: InferenceBackend) -> None:
        self.backend = backend

    async def run(self, request: GenerationRequest) -> GenerationResult:
        return await self.backend.generate(request)


@dataclass
class LoadTestOutcome:
    """Raw results plus enough context to interpret them."""

    results: list[GenerationResult]
    started_at: float
    finished_at: float
    mode: str
    request_rate: float | None = None
    concurrency: int | None = None
    schedule_lag_s: float = 0.0
    labels: dict[str, object] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.finished_at - self.started_at

    @property
    def harness_kept_up(self) -> bool:
        """False when the generator fell behind its own schedule."""
        return self.schedule_lag_s <= _LATE_ARRIVAL_WARN_S


def poisson_arrivals(count: int, request_rate: float, seed: int = 0) -> list[float]:
    """Arrival offsets in seconds for a Poisson process of the given rate.

    An infinite rate means "send everything at once", which is the burst case
    used to find the saturation point.
    """
    if count <= 0:
        return []
    if math.isinf(request_rate):
        return [0.0] * count
    if request_rate <= 0:
        raise ValueError(f"request_rate must be positive or inf, got {request_rate}")

    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / request_rate, size=count)
    # The first request goes out immediately; gaps separate the rest.
    offsets = np.concatenate([[0.0], np.cumsum(gaps[:-1])])
    return [float(o) for o in offsets]


async def run_open_loop(
    client: BenchClient,
    requests: Sequence[GenerationRequest],
    *,
    request_rate: float = math.inf,
    seed: int = 0,
    max_in_flight: int | None = None,
) -> LoadTestOutcome:
    """Issue requests on a fixed schedule, regardless of server progress."""
    offsets = poisson_arrivals(len(requests), request_rate, seed)
    limiter = asyncio.Semaphore(max_in_flight) if max_in_flight else None

    started = now()
    tasks: list[asyncio.Task[GenerationResult]] = []
    worst_lag = 0.0

    async def issue(request: GenerationRequest) -> GenerationResult:
        if limiter is None:
            return await client.run(request)
        async with limiter:
            return await client.run(request)

    for request, offset in zip(requests, offsets, strict=True):
        target = started + offset
        delay = target - now()
        if delay > 0:
            await asyncio.sleep(delay)
        else:
            worst_lag = max(worst_lag, -delay)

        # Record the *scheduled* arrival. If the harness woke late, that
        # lateness must still count against the measured latency; hiding it
        # is exactly the omission this mode exists to avoid.
        scheduled = dataclasses.replace(request, arrival_time=target)
        tasks.append(asyncio.create_task(issue(scheduled)))

    results = await asyncio.gather(*tasks)
    finished = now()

    if worst_lag > _LATE_ARRIVAL_WARN_S:
        logger.warning(
            "load generator fell %.0f ms behind schedule; the measurement may "
            "reflect harness overhead rather than server latency",
            worst_lag * 1000,
        )

    return LoadTestOutcome(
        results=list(results),
        started_at=started,
        finished_at=finished,
        mode="open_loop",
        request_rate=request_rate,
        schedule_lag_s=worst_lag,
    )


async def run_closed_loop(
    client: BenchClient,
    requests: Sequence[GenerationRequest],
    *,
    concurrency: int,
) -> LoadTestOutcome:
    """Keep ``concurrency`` requests in flight, each worker sending the next
    only after its previous one completes.

    Reported as a secondary metric: by construction a request never waits in
    the client, so queueing delay under overload is invisible here.
    """
    if concurrency <= 0:
        raise ValueError(f"concurrency must be positive, got {concurrency}")

    pending: asyncio.Queue[GenerationRequest] = asyncio.Queue()
    for request in requests:
        pending.put_nowait(request)

    results: list[GenerationResult] = []
    started = now()

    async def worker() -> None:
        while True:
            try:
                request = pending.get_nowait()
            except asyncio.QueueEmpty:
                return
            # Arrival is when this worker picked the request up, since it did
            # not exist before that moment.
            results.append(await client.run(dataclasses.replace(request, arrival_time=now())))

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    finished = now()

    return LoadTestOutcome(
        results=results,
        started_at=started,
        finished_at=finished,
        mode="closed_loop",
        concurrency=concurrency,
    )


async def warmup(client: BenchClient, requests: Sequence[GenerationRequest]) -> None:
    """Run requests whose results are discarded.

    Serially, so warmup also settles the server into a steady state rather
    than immediately hitting it with a burst.
    """
    for request in requests:
        await client.run(dataclasses.replace(request, arrival_time=now()))
