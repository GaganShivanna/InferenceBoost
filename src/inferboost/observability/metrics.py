"""Prometheus metrics for the serving layer.

Each :class:`ServingMetrics` owns its own ``CollectorRegistry`` instead of
using the process-global default. Two apps in one process -- every test that
builds a fresh app, or an hf and a torch server side by side -- would
otherwise collide on metric names at registration time, or silently share
counters.

Latency histograms are observed once per finished request, from the same
:class:`~inferboost.types.RequestMetrics` the benchmark harness uses, so a
TTFT on the dashboard and a TTFT in a report are computed by identical code.
The token counter is the exception: it is bumped per token as it streams, so
``rate()`` over it shows throughput while long requests are still running
rather than in bursts when they end.

Engine state (queue depth, running sequences, KV slots) is read at scrape time
through a callback rather than pushed on every step. The engine step loop
therefore carries no metrics cost, and a scrape always sees current state.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector

from inferboost.types import RequestMetrics

#: Seconds. TTFT spans a fast prefill on an idle GPU to a long queue under
#: overload, so the buckets cover four orders of magnitude.
TTFT_BUCKETS = (
    0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75,
    1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 20.0, 30.0, 60.0,
)  # fmt: skip
#: Seconds per token. Decode steps sit in the low milliseconds on a GPU.
TPOT_BUCKETS = (
    0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05,
    0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0,
)  # fmt: skip
E2E_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 60.0, 120.0)


@dataclass(frozen=True)
class EngineSnapshot:
    """Point-in-time engine occupancy.

    The KV fields are ``None`` for backends that do not own a cache (the HF
    baseline); those series are then omitted rather than reported as zero,
    because a flat zero on a dashboard reads as "cache empty", not "unknown".
    """

    inflight: int
    queue_depth: int
    running: int
    kv_slots_total: int | None = None
    kv_slots_free: int | None = None


class _EngineStateCollector(Collector):
    def __init__(self, snapshot: Callable[[], EngineSnapshot]) -> None:
        self._snapshot = snapshot

    def collect(self) -> Iterator[Metric]:
        snap = self._snapshot()
        yield GaugeMetricFamily(
            "inferboost_inflight_requests",
            "Requests accepted by the API and not yet finished",
            value=snap.inflight,
        )
        yield GaugeMetricFamily(
            "inferboost_queue_depth",
            "Requests waiting for admission to the running batch",
            value=snap.queue_depth,
        )
        yield GaugeMetricFamily(
            "inferboost_running_sequences",
            "Sequences in the running batch",
            value=snap.running,
        )
        if snap.kv_slots_total is not None and snap.kv_slots_free is not None:
            yield GaugeMetricFamily(
                "inferboost_kv_cache_slots_total",
                "KV cache slots allocated at startup",
                value=snap.kv_slots_total,
            )
            yield GaugeMetricFamily(
                "inferboost_kv_cache_slots_free",
                "KV cache slots not held by any sequence",
                value=snap.kv_slots_free,
            )
            yield GaugeMetricFamily(
                "inferboost_kv_cache_slots_used",
                "KV cache slots held by a running sequence",
                value=snap.kv_slots_total - snap.kv_slots_free,
            )


class ServingMetrics:
    """Every series the API exports, registered on a private registry."""

    def __init__(
        self,
        snapshot: Callable[[], EngineSnapshot] | None = None,
        registry: CollectorRegistry | None = None,
    ) -> None:
        self.registry = registry or CollectorRegistry(auto_describe=True)
        r = self.registry

        self.ttft = Histogram(
            "inferboost_request_ttft_seconds",
            "Time from request arrival to the first generated token",
            buckets=TTFT_BUCKETS,
            registry=r,
        )
        self.tpot = Histogram(
            "inferboost_request_tpot_seconds",
            "Mean time per output token after the first, per request",
            buckets=TPOT_BUCKETS,
            registry=r,
        )
        self.e2e = Histogram(
            "inferboost_request_e2e_seconds",
            "Time from request arrival to the final token",
            buckets=E2E_BUCKETS,
            registry=r,
        )
        self.queue = Histogram(
            "inferboost_request_queue_seconds",
            "Time from arrival to admission into the running batch",
            buckets=TTFT_BUCKETS,
            registry=r,
        )
        self.inter_token = Histogram(
            "inferboost_inter_token_latency_seconds",
            "Gap between consecutive tokens of one request",
            buckets=TPOT_BUCKETS,
            registry=r,
        )
        self.requests = Counter(
            "inferboost_requests",
            "Finished requests by HTTP status and finish reason",
            ["status", "finish_reason"],
            registry=r,
        )
        self.rejected = Counter(
            "inferboost_requests_rejected",
            "Requests turned away before admission (HTTP 429)",
            ["reason"],
            registry=r,
        )
        self.prompt_tokens = Counter(
            "inferboost_prompt_tokens", "Prompt tokens of accepted requests", registry=r
        )
        self.generation_tokens = Counter(
            "inferboost_generation_tokens", "Tokens generated and delivered", registry=r
        )
        if snapshot is not None:
            r.register(_EngineStateCollector(snapshot))

    def observe_token(self) -> None:
        self.generation_tokens.inc()

    def observe_request(self, metrics: RequestMetrics, *, status: int, finish_reason: str) -> None:
        self.requests.labels(status=str(status), finish_reason=finish_reason).inc()
        self.prompt_tokens.inc(metrics.prompt_tokens)
        for histogram, value in (
            (self.ttft, metrics.ttft_s),
            (self.tpot, metrics.tpot_s),
            (self.e2e, metrics.e2e_s),
            (self.queue, metrics.queue_s),
        ):
            if value is not None:
                histogram.observe(value)
        for gap in metrics.inter_token_latencies:
            self.inter_token.observe(gap)

    def observe_rejection(self, reason: str = "queue_full") -> None:
        self.rejected.labels(reason=reason).inc()
        self.requests.labels(status="429", finish_reason="rejected").inc()

    def render(self) -> tuple[bytes, str]:
        """Exposition-format payload and its content type."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
