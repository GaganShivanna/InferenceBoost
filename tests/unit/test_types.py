"""Request types and metric arithmetic.

The metric definitions here are the ones every report quotes, so an error in
this file would misstate every benchmark in the repository rather than break
anything visibly.
"""

from __future__ import annotations

import pytest

from inferboost.types import GenerationRequest, RequestMetrics, SamplingParams


class TestSamplingParams:
    def test_defaults_are_greedy(self) -> None:
        assert SamplingParams().is_greedy

    def test_any_temperature_disables_greedy(self) -> None:
        assert not SamplingParams(temperature=0.7).is_greedy

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_tokens": 0},
            {"max_tokens": -1},
            {"temperature": -0.5},
            {"top_p": 0.0},
            {"top_p": 1.5},
            {"top_k": -1},
            {"repetition_penalty": 0.0},
            {"repetition_penalty": -1.1},
            {"repetition_penalty": float("nan")},
        ],
    )
    def test_invalid_values_are_rejected(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(ValueError):
            SamplingParams(**kwargs)  # type: ignore[arg-type]

    def test_top_k_zero_means_disabled(self) -> None:
        assert SamplingParams(top_k=0).top_k == 0

    def test_repetition_penalty_defaults_to_off(self) -> None:
        assert SamplingParams().repetition_penalty == 1.0


class TestGenerationRequest:
    def test_ids_are_unique(self) -> None:
        assert GenerationRequest(prompt="a").request_id != GenerationRequest(prompt="a").request_id

    def test_arrival_time_is_stamped_on_construction(self) -> None:
        assert GenerationRequest(prompt="a").arrival_time > 0

    def test_pretokenised_prompts_are_carried_through(self) -> None:
        # Benchmarks hold prompt length exactly fixed by supplying ids.
        assert GenerationRequest(prompt="", prompt_token_ids=(1, 2, 3)).prompt_token_ids == (
            1,
            2,
            3,
        )


def metrics(**kwargs: object) -> RequestMetrics:
    base: dict[str, object] = {"arrival_time": 100.0}
    base.update(kwargs)
    return RequestMetrics(**base)  # type: ignore[arg-type]


class TestMetrics:
    def test_ttft_measures_from_arrival_not_from_scheduling(self) -> None:
        # Queueing delay belongs in TTFT; that is what the user waits through.
        m = metrics(schedule_time=100.5, first_token_time=101.0)
        assert m.ttft_s == pytest.approx(1.0)

    def test_queue_time_is_reported_separately(self) -> None:
        assert metrics(schedule_time=100.5).queue_s == pytest.approx(0.5)

    def test_tpot_excludes_the_first_token(self) -> None:
        # 5 tokens: first at t=101, last at t=105 -> 4 gaps over 4 seconds.
        m = metrics(first_token_time=101.0, finish_time=105.0, output_tokens=5)
        assert m.tpot_s == pytest.approx(1.0)

    def test_tpot_is_undefined_for_a_single_token(self) -> None:
        m = metrics(first_token_time=101.0, finish_time=101.0, output_tokens=1)
        assert m.tpot_s is None

    def test_e2e_spans_arrival_to_finish(self) -> None:
        assert metrics(finish_time=103.0).e2e_s == pytest.approx(3.0)

    def test_output_throughput_counts_the_whole_request(self) -> None:
        m = metrics(finish_time=102.0, output_tokens=20)
        assert m.output_tps == pytest.approx(10.0)

    def test_unfinished_requests_report_none_rather_than_zero(self) -> None:
        # A zero would silently drag down an aggregate; None is dropped.
        m = metrics()
        assert m.ttft_s is None and m.e2e_s is None and m.tpot_s is None

    def test_zero_output_tokens_does_not_divide_by_zero(self) -> None:
        assert metrics(finish_time=102.0, output_tokens=0).output_tps is None

    def test_inter_token_latencies_are_the_gaps(self) -> None:
        m = metrics(token_timestamps=[1.0, 1.5, 2.5])
        assert m.inter_token_latencies == pytest.approx([0.5, 1.0])

    def test_single_token_has_no_gaps(self) -> None:
        assert metrics(token_timestamps=[1.0]).inter_token_latencies == []

    def test_dict_export_carries_the_primary_metrics(self) -> None:
        m = metrics(first_token_time=101.0, finish_time=105.0, output_tokens=5)
        exported = m.to_dict()
        assert set(exported) >= {"ttft_s", "tpot_s", "e2e_s", "output_tps", "output_tokens"}
