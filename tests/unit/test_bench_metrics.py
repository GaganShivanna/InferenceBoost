"""Metric aggregation.

Every number in every report passes through this module, so the percentile
implementation is pinned against hand-computed fixtures rather than against
whatever numpy happens to do. A change in interpolation method would shift
every p95 in the repository by a few percent and look like a real regression.
"""

from __future__ import annotations

import pytest

from bench.metrics import (
    BenchmarkSummary,
    Distribution,
    ServiceLevel,
    concurrency_timeline,
    peak_concurrency,
    service_time_drift,
)
from inferboost.types import GenerationResult, RequestMetrics


def result(
    *,
    arrival: float = 0.0,
    first_token: float | None = 0.1,
    finish: float | None = 1.0,
    output_tokens: int = 10,
    prompt_tokens: int = 100,
    succeeded: bool = True,
    timestamps: list[float] | None = None,
) -> GenerationResult:
    metrics = RequestMetrics(
        arrival_time=arrival,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        first_token_time=first_token,
        finish_time=finish,
        token_timestamps=timestamps or [],
    )
    return GenerationResult(
        request_id="r",
        prompt="",
        text="",
        token_ids=[0] * output_tokens,
        finish_reason="length" if succeeded else "error",
        metrics=metrics,
        error=None if succeeded else "boom",
    )


class TestDistribution:
    def test_percentiles_match_hand_computed_values(self) -> None:
        # values 1..100 seconds -> 1000..100000 ms. With linear interpolation
        # numpy's p50 of 1..100 is 50.5, p95 is 95.05, p99 is 99.01.
        dist = Distribution.from_values([float(i) for i in range(1, 101)])
        assert dist is not None
        assert dist.p50 == pytest.approx(50_500.0)
        assert dist.p95 == pytest.approx(95_050.0)
        assert dist.p99 == pytest.approx(99_010.0)

    def test_converts_seconds_to_milliseconds(self) -> None:
        dist = Distribution.from_values([0.25])
        assert dist is not None and dist.p50 == pytest.approx(250.0)

    def test_scale_can_be_overridden(self) -> None:
        dist = Distribution.from_values([2.0], scale=1.0)
        assert dist is not None and dist.mean == pytest.approx(2.0)

    def test_single_value_has_zero_spread(self) -> None:
        dist = Distribution.from_values([1.0])
        assert dist is not None
        assert dist.std == 0.0
        assert dist.min == dist.max == dist.p50

    def test_empty_sample_is_none_not_zero(self) -> None:
        # Zeros would silently read as "instantaneous" in a report.
        assert Distribution.from_values([]) is None

    def test_none_and_nan_are_dropped(self) -> None:
        dist = Distribution.from_values([1.0, None, float("nan"), 3.0])  # type: ignore[list-item]
        assert dist is not None and dist.count == 2

    def test_all_invalid_values_is_none(self) -> None:
        assert Distribution.from_values([None, float("inf")]) is None  # type: ignore[list-item]

    def test_uses_sample_standard_deviation(self) -> None:
        # ddof=1: for [1,2,3] seconds the sample std is 1.0 s = 1000 ms.
        dist = Distribution.from_values([1.0, 2.0, 3.0])
        assert dist is not None and dist.std == pytest.approx(1000.0)


class TestServiceLevel:
    def test_fast_request_meets_the_sla(self) -> None:
        sla = ServiceLevel(ttft_ms=1000, tpot_ms=100)
        assert sla.met_by(result(first_token=0.5, finish=0.9, output_tokens=10))

    def test_slow_first_token_violates(self) -> None:
        sla = ServiceLevel(ttft_ms=100, tpot_ms=1000)
        assert not sla.met_by(result(first_token=0.5))

    def test_slow_decode_violates(self) -> None:
        sla = ServiceLevel(ttft_ms=10_000, tpot_ms=1)
        assert not sla.met_by(result(first_token=0.1, finish=5.0, output_tokens=10))

    def test_unfinished_request_violates(self) -> None:
        assert not ServiceLevel().met_by(result(first_token=None))

    def test_single_token_response_has_no_tpot_to_violate(self) -> None:
        sla = ServiceLevel(ttft_ms=10_000, tpot_ms=0.001)
        assert sla.met_by(result(first_token=0.1, finish=0.1, output_tokens=1))


class TestSummary:
    def test_throughput_uses_wall_clock_not_summed_rates(self) -> None:
        # Two overlapping requests of 10 tokens each over a 1 s window is
        # 20 tok/s, not the sum of their individual 10 tok/s rates.
        results = [result(finish=1.0), result(finish=1.0)]
        summary = BenchmarkSummary.from_results(results, duration_s=1.0)
        assert summary.output_throughput == pytest.approx(20.0)

    def test_failures_are_counted_and_excluded_from_latency(self) -> None:
        # A configuration must not look fast by crashing quickly.
        results = [result(), result(succeeded=False, output_tokens=0)]
        summary = BenchmarkSummary.from_results(results, duration_s=1.0)
        assert summary.num_failed == 1
        assert summary.ttft_ms is not None and summary.ttft_ms.count == 1

    def test_zero_token_responses_count_as_failures(self) -> None:
        summary = BenchmarkSummary.from_results([result(output_tokens=0)], duration_s=1.0)
        assert summary.num_succeeded == 0

    def test_error_kinds_are_tallied(self) -> None:
        summary = BenchmarkSummary.from_results(
            [result(succeeded=False, output_tokens=0) for _ in range(3)], duration_s=1.0
        )
        assert sum(summary.errors.values()) == 3

    def test_success_rate(self) -> None:
        results = [result(), result(), result(succeeded=False, output_tokens=0)]
        assert BenchmarkSummary.from_results(results, duration_s=1.0).success_rate == pytest.approx(
            2 / 3
        )

    def test_zero_duration_does_not_divide_by_zero(self) -> None:
        assert BenchmarkSummary.from_results([result()], duration_s=0.0).output_throughput == 0.0

    def test_goodput_is_a_fraction_of_all_requests(self) -> None:
        # Failed requests count against goodput; they did not meet the SLA.
        results = [result(first_token=0.05), result(succeeded=False, output_tokens=0)]
        summary = BenchmarkSummary.from_results(
            results, duration_s=1.0, service_level=ServiceLevel(ttft_ms=100, tpot_ms=10_000)
        )
        assert summary.goodput_ratio == pytest.approx(0.5)

    def test_inter_token_latencies_are_pooled_across_requests(self) -> None:
        results = [
            result(timestamps=[0.0, 0.1, 0.2]),
            result(timestamps=[0.0, 0.5]),
        ]
        summary = BenchmarkSummary.from_results(results, duration_s=1.0)
        assert summary.itl_ms is not None and summary.itl_ms.count == 3

    def test_summary_is_json_serialisable(self) -> None:
        import json

        payload = BenchmarkSummary.from_results(
            [result()], duration_s=1.0, gpu_memory={"allocated_bytes": 1}
        ).to_dict()
        json.dumps(payload)
        assert payload["gpu_memory"]["allocated_bytes"] == 1


class TestServiceTimeDrift:
    def make(self, tpots: list[float]) -> list[GenerationResult]:
        # Build requests whose TPOT is exactly the requested value.
        out = []
        for i, tpot in enumerate(tpots):
            out.append(
                result(
                    arrival=float(i),
                    first_token=float(i),
                    finish=float(i) + tpot * 9,
                    output_tokens=10,
                )
            )
        return out

    def test_a_steady_machine_reports_about_one(self) -> None:
        drift = service_time_drift(self.make([0.1] * 12))
        assert drift == pytest.approx(1.0)

    def test_a_slowing_machine_is_detected(self) -> None:
        # This is the contention signature: later requests cost more per
        # token even though the work is identical.
        drift = service_time_drift(self.make([0.1] * 6 + [0.3] * 6))
        assert drift is not None and drift > 2.5

    def test_a_warming_up_machine_is_detected(self) -> None:
        drift = service_time_drift(self.make([0.3] * 6 + [0.1] * 6))
        assert drift is not None and drift < 0.5

    def test_ordering_follows_arrival_not_list_order(self) -> None:
        results = self.make([0.1] * 6 + [0.3] * 6)
        assert service_time_drift(list(reversed(results))) == pytest.approx(
            service_time_drift(results)
        )

    def test_small_samples_return_none_rather_than_crying_wolf(self) -> None:
        assert service_time_drift(self.make([0.1, 0.5, 0.1])) is None

    def test_requests_without_tpot_are_ignored(self) -> None:
        assert service_time_drift([result(output_tokens=1) for _ in range(10)]) is None

    def test_drift_is_carried_into_the_summary(self) -> None:
        summary = BenchmarkSummary.from_results(self.make([0.1] * 6 + [0.3] * 6), duration_s=1.0)
        assert summary.drift_ratio is not None and summary.drift_ratio > 2.5


class TestPeakConcurrency:
    def test_sequential_requests_never_overlap(self) -> None:
        results = [result(arrival=0.0, finish=1.0), result(arrival=1.0, finish=2.0)]
        assert peak_concurrency(results) == 1

    def test_overlapping_requests_are_counted(self) -> None:
        results = [
            result(arrival=0.0, finish=3.0),
            result(arrival=1.0, finish=4.0),
            result(arrival=2.0, finish=5.0),
        ]
        assert peak_concurrency(results) == 3

    def test_handoff_at_an_identical_timestamp_is_not_overlap(self) -> None:
        # One finishing exactly as the next arrives is a handoff, not two in
        # flight; ordering completions first is what makes that come out right.
        results = [result(arrival=0.0, finish=1.0), result(arrival=1.0, finish=2.0)]
        assert peak_concurrency(results) == 1

    def test_unfinished_requests_are_ignored(self) -> None:
        assert peak_concurrency([result(finish=None)]) == 0

    def test_empty_input(self) -> None:
        assert peak_concurrency([]) == 0


class TestConcurrencyTimeline:
    def test_produces_a_sample_per_resolution_step(self) -> None:
        times, counts = concurrency_timeline([result(arrival=0.0, finish=1.0)], resolution_s=0.25)
        assert len(times) == len(counts) == 5

    def test_counts_in_flight_requests(self) -> None:
        results = [result(arrival=0.0, finish=1.0), result(arrival=0.0, finish=1.0)]
        _, counts = concurrency_timeline(results, resolution_s=0.5)
        assert max(counts) == 2

    def test_empty_input(self) -> None:
        assert concurrency_timeline([]) == ([], [])
