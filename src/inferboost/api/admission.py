"""Admission control and engine introspection.

Backpressure has to be enforced by *someone* for every backend. Our engine
owns a bounded admission queue and raises
:class:`~inferboost.engine.scheduler.QueueFullError` itself; the HF baseline
has no queue at all -- requests pile up behind its generate lock without
limit. For such backends the API enforces the same bound with an in-flight
counter: one request running plus ``scheduler.max_queue_size`` waiting, the
same shape the engine's scheduler has. Either way the client sees one
behaviour: HTTP 429.

A ticket is released when the backend stream has actually finished, not when
the HTTP response ends. For the HF backend a cancelled request keeps its
generate thread running to completion, and releasing early would admit more
work than the device is really doing.
"""

from __future__ import annotations

from inferboost.backends.base import InferenceBackend
from inferboost.engine.engine import LLMEngine
from inferboost.engine.scheduler import QueueFullError
from inferboost.observability.metrics import EngineSnapshot


def engine_of(backend: InferenceBackend) -> LLMEngine | None:
    """The engine core behind a backend, if it has one and it is running."""
    try:
        engine = getattr(backend, "engine", None)
    except RuntimeError:
        return None
    return engine if isinstance(engine, LLMEngine) else None


class Ticket:
    """An admitted request's claim on capacity; release is idempotent."""

    def __init__(self, controller: AdmissionController) -> None:
        self._controller = controller
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._controller._inflight -= 1


class AdmissionController:
    def __init__(self, backend: InferenceBackend, max_queue_size: int) -> None:
        self.backend = backend
        self.max_queue_size = max_queue_size
        self._inflight = 0

    @property
    def inflight(self) -> int:
        return self._inflight

    @property
    def engine_enforces_queue(self) -> bool:
        return engine_of(self.backend) is not None

    def acquire(self) -> Ticket:
        """Admit a request, or raise ``QueueFullError`` when the API must enforce the bound."""
        if not self.engine_enforces_queue and self._inflight >= self.max_queue_size + 1:
            raise QueueFullError(
                f"{self._inflight} requests in flight (1 running + "
                f"{self.max_queue_size} queued); retry later"
            )
        self._inflight += 1
        return Ticket(self)

    def schedule_time(self, request_id: str) -> float | None:
        """When the engine admitted a running request into the batch, if knowable."""
        engine = engine_of(self.backend)
        if engine is None:
            return None
        for seq in engine.scheduler.running:
            if seq.request_id == request_id:
                return seq.schedule_time
        return None

    def snapshot(self) -> EngineSnapshot:
        engine = engine_of(self.backend)
        if engine is None:
            # A serialised backend runs at most one request; the rest wait.
            return EngineSnapshot(
                inflight=self._inflight,
                queue_depth=max(self._inflight - 1, 0),
                running=min(self._inflight, 1),
            )
        cache = engine.kv_cache
        return EngineSnapshot(
            inflight=self._inflight,
            queue_depth=engine.num_waiting,
            running=engine.num_running,
            kv_slots_total=cache.num_slots,
            kv_slots_free=cache.num_free_slots,
        )
