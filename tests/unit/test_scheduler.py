"""Scheduling decisions, without a model.

A fake cache with a *token* budget stands in for the KV cache. The contiguous
cache never runs out of room mid-sequence, so preemption can only be
exercised against a cache that can; the fake is also what the paged cache in
M8 will look like to the scheduler.
"""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from inferboost.config import SchedulerConfig
from inferboost.engine.kv_cache import SlotAllocator
from inferboost.engine.scheduler import QueueFullError, Scheduler
from inferboost.engine.types import SequenceState, SequenceStatus
from inferboost.types import GenerationRequest


class FakeCache:
    """Slots plus a shared token budget; a slot's usage is its sequence length."""

    def __init__(self, num_slots: int, token_budget: int = 10_000) -> None:
        self.allocator = SlotAllocator(num_slots)
        self.token_budget = token_budget
        self.used: dict[int, int] = {}

    @property
    def num_slots(self) -> int:
        return self.allocator.num_slots

    @property
    def num_free_slots(self) -> int:
        return self.allocator.num_free

    def begin_schedule(self) -> None:
        return None

    def free_tokens(self) -> int:
        return self.token_budget - sum(self.used.values())

    def can_allocate(self, num_tokens: int) -> bool:
        return self.allocator.num_free > 0 and num_tokens <= self.free_tokens()

    def allocate(self, num_tokens: int) -> int:
        slot = self.allocator.allocate()
        self.used[slot] = num_tokens
        return slot

    def can_append(self, slot: int) -> bool:
        return self.free_tokens() >= 1

    def free(self, slot: int) -> None:
        self.allocator.free(slot)
        del self.used[slot]

    def grow(self, seqs: list[SequenceState]) -> None:
        """What a decode step does to the cache: one more token per sequence."""
        for seq in seqs:
            assert seq.slot is not None
            self.used[seq.slot] += 1
            seq.output_token_ids.append(0)


def seq(n_prompt: int = 4, rid: str | None = None) -> SequenceState:
    req = GenerationRequest(prompt="x", request_id=rid) if rid else GenerationRequest(prompt="x")
    return SequenceState(request=req, prompt_token_ids=[1] * n_prompt)


def scheduler(cache: FakeCache | None = None, **config: Any) -> Scheduler:
    config.setdefault("watermark", 0.0)
    return Scheduler(SchedulerConfig(**config), cache or FakeCache(4))


def ids(seqs: list[SequenceState]) -> list[str]:
    return [s.request_id for s in seqs]


class TestAdmission:
    def test_fcfs_order(self) -> None:
        sched = scheduler(FakeCache(8))
        seqs = [seq(rid=f"r{i}") for i in range(5)]
        for s in seqs:
            sched.add(s)
        assert ids(sched.schedule().prefills) == ids(seqs)

    def test_bounded_by_free_slots(self) -> None:
        sched = scheduler(FakeCache(2))
        for _ in range(5):
            sched.add(seq())
        out = sched.schedule()
        assert len(out.prefills) == 2
        assert sched.num_waiting == 3
        assert all(s.status is SequenceStatus.RUNNING and s.slot is not None for s in out.prefills)

    def test_bounded_by_max_num_seqs(self) -> None:
        sched = scheduler(FakeCache(8), max_num_seqs=3)
        for _ in range(5):
            sched.add(seq())
        assert len(sched.schedule().prefills) == 3

    def test_bounded_by_the_token_budget(self) -> None:
        sched = scheduler(FakeCache(8), max_num_batched_tokens=10)
        for _ in range(4):
            sched.add(seq(n_prompt=4))
        assert len(sched.schedule().prefills) == 2

    def test_decoding_sequences_count_against_the_budget(self) -> None:
        sched = scheduler(FakeCache(8), max_num_batched_tokens=10)
        sched.add(seq(n_prompt=1))
        sched.add(seq(n_prompt=1))
        sched.schedule()
        sched.add(seq(n_prompt=8))
        # Two decode tokens plus an 8-token prefill fits exactly.
        out = sched.schedule()
        assert len(out.decodes) == 2 and len(out.prefills) == 1

    def test_oversized_prompt_runs_when_alone(self) -> None:
        # Otherwise a prompt above the budget could never be scheduled.
        sched = scheduler(FakeCache(8), max_num_batched_tokens=10)
        sched.add(seq(n_prompt=50))
        assert len(sched.schedule().prefills) == 1

    def test_head_of_line_is_never_skipped(self) -> None:
        # A small request behind a large one must not jump the queue: that
        # would let a stream of small requests starve the large one forever.
        sched = scheduler(FakeCache(8, token_budget=20))
        sched.add(seq(n_prompt=10, rid="running"))
        sched.schedule()
        sched.add(seq(n_prompt=15, rid="big"))
        sched.add(seq(n_prompt=2, rid="small"))
        out = sched.schedule()
        assert out.prefills == []
        assert ids(list(sched._waiting)) == ["big", "small"]

    def test_new_requests_join_while_others_decode(self) -> None:
        sched = scheduler(FakeCache(4))
        sched.add(seq(rid="a"))
        sched.schedule()
        sched.add(seq(rid="b"))
        out = sched.schedule()
        assert ids(out.decodes) == ["a"] and ids(out.prefills) == ["b"]
        assert ids(sched.schedule().decodes) == ["a", "b"]

    def test_finished_slots_are_reused_next_step(self) -> None:
        sched = scheduler(FakeCache(1))
        first, second = seq(), seq()
        sched.add(first)
        sched.add(second)
        sched.schedule()
        sched.finish(first, "length")
        assert sched.schedule().prefills == [second]

    def test_watermark_holds_slots_back(self) -> None:
        sched = scheduler(FakeCache(10), watermark=0.2)
        assert sched.reserved_slots == 2
        for _ in range(10):
            sched.add(seq())
        assert len(sched.schedule().prefills) == 8

    def test_watermark_never_blocks_an_idle_engine(self) -> None:
        sched = scheduler(FakeCache(1), watermark=0.9)
        sched.add(seq())
        assert len(sched.schedule().prefills) == 1


class TestQueueLimit:
    def test_full_queue_raises(self) -> None:
        sched = scheduler(max_queue_size=2)
        sched.add(seq())
        sched.add(seq())
        with pytest.raises(QueueFullError, match="full"):
            sched.add(seq())

    def test_admitted_requests_free_queue_space(self) -> None:
        sched = scheduler(FakeCache(4), max_queue_size=2)
        sched.add(seq())
        sched.add(seq())
        sched.schedule()
        sched.add(seq())

    def test_duplicate_ids_are_rejected(self) -> None:
        sched = scheduler()
        sched.add(seq(rid="same"))
        with pytest.raises(ValueError, match="already in flight"):
            sched.add(seq(rid="same"))


class TestAbort:
    def test_abort_waiting(self) -> None:
        sched = scheduler(FakeCache(1))
        running, waiting = seq(), seq()
        sched.add(running)
        sched.add(waiting)
        sched.schedule()
        sched.abort(waiting.request_id)
        out = sched.schedule()
        assert out.finished == [waiting] and waiting.finish_reason == "cancelled"
        assert out.decodes == [running]

    def test_abort_running_frees_the_slot_for_the_next_request(self) -> None:
        cache = FakeCache(1)
        sched = scheduler(cache)
        running, waiting = seq(), seq()
        sched.add(running)
        sched.add(waiting)
        sched.schedule()
        sched.abort(running.request_id)
        out = sched.schedule()
        assert running.finish_reason == "cancelled" and running.slot is None
        assert out.prefills == [waiting]

    def test_abort_after_finish_is_ignored(self) -> None:
        sched = scheduler()
        s = seq()
        sched.add(s)
        sched.schedule()
        sched.finish(s, "eos")
        sched.abort(s.request_id)
        assert not sched.has_work()
        assert s.finish_reason == "eos"


class TestPreemption:
    def test_youngest_is_preempted_and_requeued_first(self) -> None:
        cache = FakeCache(4, token_budget=10)
        sched = scheduler(cache)
        old, young = seq(n_prompt=4, rid="old"), seq(n_prompt=4, rid="young")
        sched.add(old)
        sched.add(young)
        sched.schedule()
        sched.add(seq(n_prompt=1, rid="later"))
        cache.grow([old, young])  # 10 of 10 tokens used

        out = sched.schedule()
        assert ids(out.preempted) == ["young"]
        assert ids(out.decodes) == ["old"]
        assert out.prefills == []  # no admission while under pressure
        assert young.status is SequenceStatus.WAITING and young.slot is None
        assert young.num_preemptions == 1
        assert ids(list(sched._waiting)) == ["young", "later"]

    def test_preempted_sequence_keeps_its_output_for_recompute(self) -> None:
        cache = FakeCache(4, token_budget=10)
        sched = scheduler(cache)
        a, b = seq(n_prompt=4), seq(n_prompt=4)
        sched.add(a)
        sched.add(b)
        sched.schedule()
        cache.grow([a, b])
        sched.schedule()
        assert b.output_token_ids == [0]

        sched.finish(a, "length")
        out = sched.schedule()
        # Re-admission prefills prompt plus generated tokens.
        assert out.prefills == [b]
        assert cache.used[b.slot] == b.num_tokens == 5  # type: ignore[index]

    def test_sole_sequence_preempts_itself(self) -> None:
        cache = FakeCache(2, token_budget=4)
        sched = scheduler(cache)
        s = seq(n_prompt=4)
        sched.add(s)
        sched.schedule()
        out = sched.schedule()
        assert out.preempted == [s] and out.decodes == []

    def test_preemption_none_ends_the_sequence_instead(self) -> None:
        cache = FakeCache(2, token_budget=4)
        sched = scheduler(cache, preemption="none")
        s = seq(n_prompt=4)
        sched.add(s)
        sched.schedule()
        out = sched.schedule()
        assert out.preempted == [] and out.finished == [s]
        assert s.finish_reason == "length"
        assert cache.num_free_slots == 2


def test_fail_all_releases_every_slot() -> None:
    cache = FakeCache(2)
    sched = scheduler(cache)
    seqs = [seq() for _ in range(4)]
    for s in seqs:
        sched.add(s)
    sched.schedule()
    assert set(sched.fail_all()) == set(seqs)
    assert cache.num_free_slots == 2 and not sched.has_work()


@settings(max_examples=150, deadline=None)
@given(
    num_slots=st.integers(1, 6),
    budget=st.integers(8, 60),
    ops=st.lists(st.sampled_from(["add", "step", "finish", "abort"]), max_size=60),
)
def test_invariants_under_random_traffic(num_slots: int, budget: int, ops: list[str]) -> None:
    """Slots are never shared, limits always hold, and every request is accounted for."""
    cache = FakeCache(num_slots, token_budget=budget)
    sched = scheduler(cache, max_num_seqs=4, max_num_batched_tokens=16)
    added: list[SequenceState] = []
    for i, op in enumerate(ops):
        if op == "add":
            s = seq(n_prompt=1 + i % 5)
            sched.add(s)
            added.append(s)
        elif op == "step":
            out = sched.schedule()
            cache.grow(out.decodes)
        elif op == "finish" and sched.running:
            sched.finish(sched.running[0], "length")
        elif op == "abort" and added:
            sched.abort(added[i % len(added)].request_id)

        running = sched.running
        slots = [s.slot for s in running]
        assert None not in slots and len(set(slots)) == len(slots)
        assert len(running) <= min(4, num_slots)
        assert cache.allocator.num_allocated == len(running)
        assert all(s.status is SequenceStatus.RUNNING for s in running)

    sched.fail_all()
    assert cache.num_free_slots == num_slots
    assert all(s.is_finished for s in added)
