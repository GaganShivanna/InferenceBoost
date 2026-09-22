"""The synchronous engine core, one step at a time.

The backend tests check what a client sees; these check the bookkeeping
underneath it -- that the cache length of every slot tracks exactly the tokens
whose keys it holds, and that every exit path gives the slot back.
"""

from __future__ import annotations

from typing import Any

import pytest

from inferboost.engine.engine import LLMEngine
from inferboost.engine.types import SequenceStatus
from inferboost.types import GenerationRequest, SamplingParams


@pytest.fixture
def engine(tiny_config: Any, tiny_model: Any) -> LLMEngine:
    return LLMEngine(tiny_config, tiny_model)


def request(prompt: str = "Hello world", **sampling: Any) -> GenerationRequest:
    sampling.setdefault("max_tokens", 6)
    return GenerationRequest(prompt=prompt, sampling=SamplingParams(**sampling))


class TestCacheBookkeeping:
    def test_slot_length_tracks_cached_tokens_each_step(self, engine: LLMEngine) -> None:
        seq = engine.add_request(request(max_tokens=6))
        cache = engine.kv_cache

        engine.step()  # prefill: prompt cached, first token sampled but not cached
        assert seq.slot is not None
        slot = seq.slot
        assert cache.lengths[slot] == seq.num_prompt_tokens
        assert len(seq.output_token_ids) == 1

        for n in range(2, 6):
            engine.step()
            assert cache.lengths[slot] == seq.num_prompt_tokens + n - 1
            assert len(seq.output_token_ids) == n

        engine.step()
        assert seq.is_finished and seq.slot is None
        assert cache.num_free_slots == cache.num_slots
        assert cache.lengths[slot] == 0

    def test_step_output_reports_prefill_and_decode(self, engine: LLMEngine) -> None:
        seq = engine.add_request(request(max_tokens=3))
        first = engine.step()
        assert (first.num_prefill_seqs, first.num_decode_seqs) == (1, 0)
        assert first.num_prefill_tokens == seq.num_prompt_tokens
        second = engine.step()
        assert (second.num_prefill_seqs, second.num_decode_seqs) == (0, 1)

    def test_timings_are_recorded(self, engine: LLMEngine) -> None:
        seq = engine.add_request(request(max_tokens=4))
        while engine.has_work():
            engine.step()
        assert seq.schedule_time is not None and seq.first_token_time is not None
        assert seq.request.arrival_time <= seq.schedule_time <= seq.first_token_time
        assert len(seq.token_times) == 4


class TestExitPaths:
    def test_abort_while_waiting(self, engine: LLMEngine) -> None:
        seq = engine.add_request(request())
        engine.abort(seq.request_id)
        out = engine.step()
        assert seq.finish_reason == "cancelled" and seq.status is SequenceStatus.FINISHED
        assert out.finished == [seq] and not out.events
        assert not engine.has_work()

    def test_abort_while_running_frees_the_slot(self, engine: LLMEngine) -> None:
        seq = engine.add_request(request(max_tokens=50))
        engine.step()
        engine.step()
        engine.abort(seq.request_id)
        engine.step()
        assert seq.finish_reason == "cancelled"
        assert engine.kv_cache.num_free_slots == engine.kv_cache.num_slots

    def test_abort_of_unknown_or_finished_request_is_a_no_op(self, engine: LLMEngine) -> None:
        seq = engine.add_request(request(max_tokens=1))
        engine.step()
        engine.abort(seq.request_id)
        engine.abort("never-existed")
        assert not engine.has_work()

    def test_fail_all_releases_everything(self, engine: LLMEngine) -> None:
        seqs = [engine.add_request(request(max_tokens=20)) for _ in range(3)]
        engine.step()
        failed = engine.fail_all()
        assert set(failed) == set(seqs)
        assert all(s.finish_reason == "error" for s in seqs)
        assert engine.kv_cache.num_free_slots == engine.kv_cache.num_slots
        assert not engine.has_work()

    def test_duplicate_request_id_is_rejected(self, engine: LLMEngine) -> None:
        req = request()
        engine.add_request(req)
        with pytest.raises(ValueError, match="already in flight"):
            engine.add_request(req)

    def test_empty_prompt_is_rejected(self, engine: LLMEngine) -> None:
        with pytest.raises(ValueError, match="empty"):
            engine.add_request(GenerationRequest(prompt="", prompt_token_ids=()))


def test_generate_sync_runs_everything_to_completion(engine: LLMEngine) -> None:
    reqs = [request(p, max_tokens=5) for p in ("a", "b c", "d e f")]
    streams = engine.generate_sync(reqs)
    assert all(len(streams[r.request_id]) == 5 for r in reqs)
    assert all(streams[r.request_id][-1].finish_reason == "length" for r in reqs)
