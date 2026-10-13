"""Aggregation of per-request measurements into a benchmark summary.

Every number in every report comes from this module, so the definitions are
spelled out rather than left implicit:

* **TTFT** - arrival to first token. Arrival means when the request was
  *supposed* to be sent, so queueing delay under overload is included.
* **TPOT** - mean seconds per output token after the first, per request, then
  aggregated across requests. Averaging per-request rates rather than pooling
  all inter-token gaps keeps one very long response from dominating.
* **ITL** - raw inter-token gaps pooled across requests. This is the
  distribution that exposes decode stalls; TPOT smooths them away.
* **Output throughput** - total output tokens over wall-clock duration of the
  whole run, not the sum of per-request rates. Overlapping requests would
  otherwise be counted more than once.

Failed requests are counted and excluded from latency statistics. Including
them would let a configuration look fast by crashing quickly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from inferboost.types import GenerationResult

#: Percentiles reported for every latency distribution.
PERCENTILES = (50, 90, 95, 99)


@dataclass(frozen=True)
class Distribution:
    """Summary statistics for one latency metric, in milliseconds."""

    count: int
    mean: float
    std: float
    min: float
    p50: float
    p90: float
    p95: float
    p99: float
    max: float

    @classmethod
    def from_values(cls, values: Sequence[float], scale: float = 1000.0) -> Distribution | None:
        """Build from seconds; ``scale`` converts to the reported unit.

        Returns ``None`` for an empty sample rather than a row of zeros, so a
        report can distinguish "no data" from "instantaneous".
        """
        clean = [v * scale for v in values if v is not None and np.isfinite(v)]
        if not clean:
            return None

        array = np.asarray(clean, dtype=np.float64)
        p50, p90, p95, p99 = (float(np.percentile(array, p, method="linear")) for p in PERCENTILES)
        return cls(
            count=len(array),
            mean=float(array.mean()),
            std=float(array.std(ddof=1)) if len(array) > 1 else 0.0,
            min=float(array.min()),
            p50=p50,
            p90=p90,
            p95=p95,
            p99=p99,
            max=float(array.max()),
        )

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class ServiceLevel:
    """Latency targets used to compute goodput."""

    ttft_ms: float = 1000.0
    tpot_ms: float = 100.0

    def met_by(self, result: GenerationResult) -> bool:
        ttft = result.metrics.ttft_s
        tpot = result.metrics.tpot_s
        if ttft is None or ttft * 1000 > self.ttft_ms:
            return False
        # A single-token response has no TPOT to violate.
        return not (tpot is not None and tpot * 1000 > self.tpot_ms)


@dataclass
class BenchmarkSummary:
    """Everything a report needs about one benchmark cell."""

    num_requests: int
    num_succeeded: int
    num_failed: int
    duration_s: float
    total_prompt_tokens: int
    total_output_tokens: int

    request_throughput: float
    output_throughput: float
    total_token_throughput: float

    ttft_ms: Distribution | None = None
    tpot_ms: Distribution | None = None
    itl_ms: Distribution | None = None
    e2e_ms: Distribution | None = None
    queue_ms: Distribution | None = None

    goodput_ratio: float | None = None
    service_level: ServiceLevel | None = None
    max_concurrent_requests: int = 0
    drift_ratio: float | None = None
    labels: dict[str, Any] = field(default_factory=dict)
    errors: dict[str, int] = field(default_factory=dict)
    gpu_memory: dict[str, int] | None = None

    @property
    def success_rate(self) -> float:
        return self.num_succeeded / self.num_requests if self.num_requests else 0.0

    @classmethod
    def from_results(
        cls,
        results: Sequence[GenerationResult],
        *,
        duration_s: float,
        service_level: ServiceLevel | None = None,
        labels: dict[str, Any] | None = None,
        gpu_memory: dict[str, int] | None = None,
    ) -> BenchmarkSummary:
        succeeded = [r for r in results if r.succeeded and r.metrics.output_tokens > 0]
        failed = [r for r in results if r not in succeeded]

        errors: dict[str, int] = {}
        for result in failed:
            key = (result.error or result.finish_reason or "unknown").split(":")[0]
            errors[key] = errors.get(key, 0) + 1

        output_tokens = sum(r.metrics.output_tokens for r in succeeded)
        prompt_tokens = sum(r.metrics.prompt_tokens for r in succeeded)

        itl_values = [gap for r in succeeded for gap in r.metrics.inter_token_latencies]

        goodput = None
        if service_level is not None and results:
            goodput = sum(1 for r in succeeded if service_level.met_by(r)) / len(results)

        return cls(
            num_requests=len(results),
            num_succeeded=len(succeeded),
            num_failed=len(failed),
            duration_s=duration_s,
            total_prompt_tokens=prompt_tokens,
            total_output_tokens=output_tokens,
            request_throughput=len(succeeded) / duration_s if duration_s > 0 else 0.0,
            output_throughput=output_tokens / duration_s if duration_s > 0 else 0.0,
            total_token_throughput=(
                (prompt_tokens + output_tokens) / duration_s if duration_s > 0 else 0.0
            ),
            ttft_ms=Distribution.from_values([r.metrics.ttft_s for r in succeeded]),  # type: ignore[misc]
            tpot_ms=Distribution.from_values([r.metrics.tpot_s for r in succeeded]),  # type: ignore[misc]
            itl_ms=Distribution.from_values(itl_values),
            e2e_ms=Distribution.from_values([r.metrics.e2e_s for r in succeeded]),  # type: ignore[misc]
            queue_ms=Distribution.from_values([r.metrics.queue_s for r in succeeded]),  # type: ignore[misc]
            goodput_ratio=goodput,
            service_level=service_level,
            max_concurrent_requests=peak_concurrency(succeeded),
            drift_ratio=service_time_drift(succeeded),
            labels=labels or {},
            errors=errors,
            gpu_memory=gpu_memory,
        )

    def to_dict(self) -> dict[str, Any]:
        def dist(d: Distribution | None) -> dict[str, float | int] | None:
            return d.to_dict() if d else None

        return {
            "num_requests": self.num_requests,
            "num_succeeded": self.num_succeeded,
            "num_failed": self.num_failed,
            "success_rate": self.success_rate,
            "duration_s": self.duration_s,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_output_tokens": self.total_output_tokens,
            "request_throughput": self.request_throughput,
            "output_throughput": self.output_throughput,
            "total_token_throughput": self.total_token_throughput,
            "ttft_ms": dist(self.ttft_ms),
            "tpot_ms": dist(self.tpot_ms),
            "itl_ms": dist(self.itl_ms),
            "e2e_ms": dist(self.e2e_ms),
            "queue_ms": dist(self.queue_ms),
            "goodput_ratio": self.goodput_ratio,
            "service_level": asdict(self.service_level) if self.service_level else None,
            "max_concurrent_requests": self.max_concurrent_requests,
            "drift_ratio": self.drift_ratio,
            "labels": self.labels,
            "errors": self.errors,
            "gpu_memory": self.gpu_memory,
        }


def service_time_drift(results: Sequence[GenerationResult]) -> float | None:
    """How much per-token cost changed between the start and end of a cell.

    Returns ``last third / first third`` of median TPOT, ordered by arrival.
    A healthy run sits near 1.0. Values far from it mean the machine changed
    underneath the measurement -- thermal throttling, another process taking
    the GPU, or a memory leak -- and the cell is not a measurement of the
    engine.

    TPOT rather than end-to-end latency, because under open-loop load the
    later requests legitimately queue longer; per-token decode cost should
    not drift regardless of queueing.
    """
    ordered = sorted(
        (r for r in results if r.metrics.tpot_s is not None),
        key=lambda r: r.metrics.arrival_time,
    )
    # Thirds are meaningless below this many samples; the ratio would swing
    # on single-request noise and cry wolf on every small run.
    if len(ordered) < 6:
        return None

    third = len(ordered) // 3
    head = [r.metrics.tpot_s for r in ordered[:third]]
    tail = [r.metrics.tpot_s for r in ordered[-third:]]

    first = float(np.median([v for v in head if v is not None]))
    last = float(np.median([v for v in tail if v is not None]))
    if first <= 0:
        return None
    return last / first


def peak_concurrency(results: Sequence[GenerationResult]) -> int:
    """Largest number of requests in flight at any instant.

    Computed by sweeping arrival and completion events. This is the
    "max concurrent sequences" figure from the PRD, and it is measured rather
    than assumed because admission control may hold requests back well below
    the concurrency the load generator asked for.
    """
    events: list[tuple[float, int]] = []
    for result in results:
        finish = result.metrics.finish_time
        if finish is None:
            continue
        events.append((result.metrics.arrival_time, 1))
        events.append((finish, -1))

    # Process completions before arrivals at identical timestamps so a
    # hand-off is not counted as two concurrent requests.
    events.sort(key=lambda e: (e[0], e[1]))

    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak


def concurrency_timeline(
    results: Sequence[GenerationResult], resolution_s: float = 0.1
) -> tuple[list[float], list[int]]:
    """In-flight request count over time, for the queue-depth plot."""
    spans = [
        (r.metrics.arrival_time, r.metrics.finish_time)
        for r in results
        if r.metrics.finish_time is not None
    ]
    if not spans:
        return [], []

    start = min(s for s, _ in spans)
    end = max(f for _, f in spans)
    steps = max(1, int((end - start) / resolution_s) + 1)

    times = [i * resolution_s for i in range(steps)]
    counts = [sum(1 for s, f in spans if s - start <= t <= f - start) for t in times]
    return times, counts
