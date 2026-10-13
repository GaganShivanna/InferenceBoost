"""Continuous batching: which sequences run in the next step.

Iteration-level scheduling
--------------------------
Static batching waits for a whole batch to finish before starting the next,
so one long response holds every slot hostage. Here the decision is remade
every step: sequences that finished last step have already released their
slots, and waiting requests are admitted into them immediately, joining the
running decode batch on the following step. Nothing waits for a batch to
drain.

Each step is planned in two phases.

1. **Keep the running batch growing.** Every running sequence needs room for
   one more token. If the cache cannot provide it, the most recently admitted
   sequence is *preempted by recompute*: its cache is freed, and it returns to
   the front of the queue keeping its generated tokens. On re-admission its
   prompt plus output is prefilled again, which regenerates the KV entries
   exactly. Evicting the youngest first means the sequences with the most
   invested work keep running.
2. **Admit in strict FCFS order** while there is a free slot, the step stays
   under ``max_num_batched_tokens`` (one per decoding sequence, the full
   length per prefill), the batch stays under ``max_num_seqs``, and admission
   would not eat into the ``watermark`` reserve. The head of the queue is
   never skipped for a smaller request behind it: that is what rules out
   starvation. No admission happens in a step that had to preempt, since the
   cache has just shown it is under pressure.

With the contiguous cache a slot always has room up to ``max_model_len`` (the
engine finishes a sequence there), so phase 1 never fires; it exists for the
paged cache in M8, and is exercised in tests through a cache with a token
budget.

Thread-safety: :meth:`add` and :meth:`abort` may be called from the event
loop while the engine thread is inside :meth:`schedule` or :meth:`finish`.
A lock guards the shared queues; running-set mutation happens only on the
engine thread.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

from inferboost.config import SchedulerConfig
from inferboost.engine.types import SequenceState, SequenceStatus
from inferboost.types import FinishReason, now


class QueueFullError(RuntimeError):
    """The admission queue is at ``max_queue_size``; the caller should back off.

    Maps to HTTP 429. Rejecting at the door keeps latency bounded for the
    requests already accepted, instead of letting the queue grow without
    limit under overload.
    """


class SchedulableCache(Protocol):
    """What the scheduler needs to know about KV cache capacity."""

    @property
    def num_slots(self) -> int: ...

    @property
    def num_free_slots(self) -> int: ...

    def can_allocate(self, num_tokens: int) -> bool: ...

    def allocate(self, num_tokens: int) -> int: ...

    def can_append(self, slot: int) -> bool: ...

    def free(self, slot: int) -> None: ...

    def begin_schedule(self) -> None:
        """Reset per-step reservations. Default is a no-op."""
        return None


@dataclass
class SchedulerOutput:
    prefills: list[SequenceState] = field(default_factory=list)
    decodes: list[SequenceState] = field(default_factory=list)
    preempted: list[SequenceState] = field(default_factory=list)
    #: Sequences finished by the scheduler itself (aborts, capacity).
    finished: list[SequenceState] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not (self.prefills or self.decodes)


class Scheduler:
    def __init__(self, config: SchedulerConfig, cache: SchedulableCache) -> None:
        self.config = config
        self.cache = cache
        self._lock = threading.Lock()
        self._waiting: deque[SequenceState] = deque()
        #: Admission order, oldest first; preemption takes from the end.
        self._running: list[SequenceState] = []
        self._pending_aborts: set[str] = set()
        self._active: dict[str, SequenceState] = {}
        #: Slots withheld from admission so running sequences can still grow.
        self.reserved_slots = int(config.watermark * cache.num_slots)

    # -- called from any thread ----------------------------------------

    def add(self, seq: SequenceState) -> None:
        with self._lock:
            if seq.request_id in self._active:
                raise ValueError(f"request id {seq.request_id!r} is already in flight")
            if len(self._waiting) >= self.config.max_queue_size:
                raise QueueFullError(
                    f"admission queue is full ({self.config.max_queue_size} waiting); retry later"
                )
            self._active[seq.request_id] = seq
            self._waiting.append(seq)

    def abort(self, request_id: str) -> None:
        """Cancel a request; takes effect at the next :meth:`schedule`."""
        with self._lock:
            if request_id in self._active:
                self._pending_aborts.add(request_id)

    def has_work(self) -> bool:
        with self._lock:
            return bool(self._waiting or self._running or self._pending_aborts)

    @property
    def num_waiting(self) -> int:
        return len(self._waiting)

    @property
    def num_running(self) -> int:
        return len(self._running)

    @property
    def running(self) -> list[SequenceState]:
        return list(self._running)

    # -- engine thread only ----------------------------------------------

    def schedule(self) -> SchedulerOutput:
        self.cache.begin_schedule()
        out = SchedulerOutput()
        self._apply_aborts(out)
        self._reserve_growth(out)
        if not out.preempted:
            self._admit(out)
        return out

    def finish(self, seq: SequenceState, reason: FinishReason) -> None:
        """Retire a running sequence and release its slot."""
        if seq in self._running:
            self._running.remove(seq)
        self._release(seq, reason)

    def fail_all(self, reason: FinishReason = "error") -> list[SequenceState]:
        with self._lock:
            victims = list(self._waiting)
            self._waiting.clear()
        victims += self._running
        self._running.clear()
        for seq in victims:
            self._release(seq, reason)
        return victims

    def _apply_aborts(self, out: SchedulerOutput) -> None:
        with self._lock:
            aborts, self._pending_aborts = self._pending_aborts, set()
            if not aborts:
                return
            aborted_waiting = [s for s in self._waiting if s.request_id in aborts]
            self._waiting = deque(s for s in self._waiting if s.request_id not in aborts)
        aborted_running = [s for s in self._running if s.request_id in aborts]
        for seq in aborted_waiting + aborted_running:
            self.finish(seq, "cancelled")
            out.finished.append(seq)

    def _reserve_growth(self, out: SchedulerOutput) -> None:
        queue = list(self._running)
        keep: list[SequenceState] = []
        while queue:
            seq = queue.pop(0)
            assert seq.slot is not None
            while not self.cache.can_append(seq.slot):
                if self.config.preemption == "none":
                    # Nothing may be evicted, so the sequence that cannot
                    # grow ends here, as if it had hit its context limit.
                    self.finish(seq, "length")
                    out.finished.append(seq)
                    break
                victim = queue.pop() if queue else seq
                self._preempt(victim)
                out.preempted.append(victim)
                if victim is seq:
                    break
            else:
                keep.append(seq)
        self._running = keep
        out.decodes = list(keep)

    def _preempt(self, seq: SequenceState) -> None:
        assert seq.slot is not None
        self.cache.free(seq.slot)
        seq.slot = None
        seq.status = SequenceStatus.WAITING
        seq.num_preemptions += 1
        with self._lock:
            # Victims are taken youngest first, so pushing each to the front
            # leaves the oldest victim at the head: FCFS order is preserved.
            self._waiting.appendleft(seq)

    def _admit(self, out: SchedulerOutput) -> None:
        budget = self.config.max_num_batched_tokens - len(out.decodes)
        while len(self._running) < self.config.max_num_seqs:
            with self._lock:
                if not self._waiting:
                    return
                seq = self._waiting[0]
            n = seq.num_tokens
            # A prompt larger than the whole budget still runs when it would
            # be alone, otherwise it could never be scheduled at all.
            if n > budget and self._running:
                return
            if not self.cache.can_allocate(n):
                return
            if self.cache.num_free_slots - 1 < self.reserved_slots:
                return
            with self._lock:
                self._waiting.popleft()
            seq.slot = self.cache.allocate(n)
            seq.status = SequenceStatus.RUNNING
            if seq.schedule_time is None:
                seq.schedule_time = now()
            self._running.append(seq)
            out.prefills.append(seq)
            budget -= n

    def _release(self, seq: SequenceState, reason: FinishReason) -> None:
        if seq.slot is not None:
            self.cache.free(seq.slot)
            seq.slot = None
        seq.status = SequenceStatus.FINISHED
        seq.finish_reason = reason
        with self._lock:
            self._active.pop(seq.request_id, None)
            self._pending_aborts.discard(seq.request_id)
