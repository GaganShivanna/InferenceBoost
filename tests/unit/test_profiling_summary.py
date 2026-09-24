"""The profile summariser, on synthetic profiler output.

Real profiles are neither deterministic nor available without CUDA, so every
counter the M8 decision relies on (phase shares, sync points, memcpy bytes,
GPU idle) is checked here against hand-built trace events and
``key_averages``-shaped rows with known answers.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from inferboost.profiling import phases as ph
from inferboost.profiling.summary import (
    OpStat,
    gpu_stats,
    memcpy_stats,
    memory_stats,
    op_stats_from_key_averages,
    phase_stats,
    profiled_window,
    render_markdown,
    summarize,
    sync_stats,
    top_ops,
)


def x(
    name: str, ts: float, dur: float, cat: str = "user_annotation", **args: Any
) -> dict[str, Any]:
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "args": args}


def mem(total: int, device_type: int) -> dict[str, Any]:
    return {
        "ph": "i",
        "cat": "cpu_instant_event",
        "name": "[memory]",
        "ts": 0,
        "args": {"Total Allocated": total, "Device Type": device_type},
    }


def two_step_trace() -> list[dict[str, Any]]:
    """Two 100us profiler steps, each one engine step with known phase times."""
    events: list[dict[str, Any]] = []
    for base in (0.0, 100.0):
        events += [
            x(f"ProfilerStep#{int(base // 100)}", base, 100),
            x(ph.STEP, base + 5, 90),
            x(ph.SCHEDULE, base + 5, 5),
            x(ph.DECODE, base + 10, 40),
            x(ph.FORWARD, base + 15, 30),
            x(ph.CACHE_GATHER, base + 20, 4),
            x(ph.SAMPLE, base + 50, 30),
            x(ph.POSTPROCESS, base + 80, 5),
            x(ph.POSTPROCESS, base + 85, 5),
        ]
    return events


class TestPhaseStats:
    def test_counts_totals_and_averages(self) -> None:
        stats = phase_stats(two_step_trace())
        assert stats[ph.STEP]["count"] == 2
        assert stats[ph.STEP]["cpu_total_us"] == 180
        assert stats[ph.POSTPROCESS]["count"] == 4
        assert stats[ph.POSTPROCESS]["cpu_avg_us"] == 5
        assert stats[ph.PREFILL]["count"] == 0

    def test_fraction_of_step(self) -> None:
        stats = phase_stats(two_step_trace())
        assert stats[ph.DECODE]["fraction_of_step"] == pytest.approx(80 / 180)
        assert stats[ph.SAMPLE]["fraction_of_step"] == pytest.approx(60 / 180)
        assert stats[ph.STEP]["fraction_of_step"] == pytest.approx(1.0)

    def test_every_engine_phase_is_reported(self) -> None:
        assert set(phase_stats(two_step_trace())) == set(ph.ENGINE_PHASES)

    def test_gpu_span_comes_from_gpu_annotations(self) -> None:
        events = [*two_step_trace(), x(ph.DECODE, 12, 70, cat="gpu_user_annotation")]
        stats = phase_stats(events)
        assert stats[ph.DECODE]["gpu_span_us"] == 70
        assert stats[ph.DECODE]["cpu_total_us"] == 80  # host time is separate
        assert stats[ph.SAMPLE]["gpu_span_us"] is None

    def test_no_steps_means_no_fraction(self) -> None:
        stats = phase_stats([x(ph.DECODE, 0, 10)])
        assert stats[ph.DECODE]["fraction_of_step"] is None

    def test_parents_describe_the_nesting(self) -> None:
        stats = phase_stats(two_step_trace())
        assert stats[ph.STEP]["parent"] is None
        assert stats[ph.DECODE]["parent"] == ph.STEP
        assert stats[ph.CACHE_GATHER]["parent"] == f"{ph.PREFILL}|{ph.DECODE}"


class TestWindow:
    def test_profiler_steps_define_the_window(self) -> None:
        assert profiled_window(two_step_trace()) == (0.0, 200.0)

    def test_falls_back_to_engine_steps(self) -> None:
        assert profiled_window([x(ph.STEP, 10, 20), x(ph.STEP, 50, 10)]) == (10.0, 60.0)

    def test_empty(self) -> None:
        assert profiled_window([]) is None


class TestSyncPoints:
    def test_device_syncs_are_the_total_when_present(self) -> None:
        ops = [
            OpStat("cudaStreamSynchronize", 64),
            OpStat("cudaDeviceSynchronize", 1),
            OpStat("aten::item", 3),
            OpStat("aten::_local_scalar_dense", 3),
            OpStat("aten::mm", 500),
        ]
        stats = sync_stats(ops, steps=32)
        assert stats["device_syncs"] == 65
        assert stats["total"] == 65
        assert stats["per_step"] == pytest.approx(65 / 32)
        assert stats["host_scalar_reads"] == 3
        assert stats["by_name"]["aten::item"] == 3

    def test_cpu_profile_counts_scalar_reads_without_double_counting_item(self) -> None:
        ops = [
            OpStat("aten::item", 5),
            OpStat("aten::_local_scalar_dense", 5),
            OpStat("aten::nonzero", 2),
        ]
        stats = sync_stats(ops, steps=5)
        assert stats["device_syncs"] == 0
        assert stats["total"] == 7

    def test_zero_steps(self) -> None:
        assert sync_stats([], steps=0)["per_step"] is None


class TestMemcpy:
    def test_counts_and_bytes_by_direction(self) -> None:
        events = [
            x("Memcpy HtoD (Pageable -> Device)", 0, 2, cat="gpu_memcpy", bytes=1024),
            x("Memcpy HtoD (Pinned -> Device)", 5, 2, cat="gpu_memcpy", bytes=512),
            x("Memcpy DtoH (Device -> Pageable)", 10, 3, cat="gpu_memcpy", bytes=128),
            x("Memcpy DtoD (Device -> Device)", 20, 1, cat="gpu_memcpy", bytes=4096),
            x("Memcpy HtoD (Pageable -> Device)", 30, 2, cat="cuda_runtime"),  # host side
        ]
        stats = memcpy_stats(events)
        assert stats["available"] is True
        assert stats["HtoD"] == {"count": 2, "bytes": 1536, "time_us": 4.0}
        assert stats["DtoH"]["count"] == 1 and stats["DtoH"]["bytes"] == 128
        assert stats["DtoD"]["bytes"] == 4096
        assert stats["other"] == {}

    def test_no_cuda_means_unavailable(self) -> None:
        stats = memcpy_stats(two_step_trace())
        assert stats["available"] is False
        assert stats["HtoD"]["count"] == 0

    def test_unknown_direction_is_kept(self) -> None:
        stats = memcpy_stats([x("Memcpy PtoP (Device -> Device)", 0, 1, cat="gpu_memcpy", bytes=8)])
        assert stats["other"]["PtoP"]["bytes"] == 8


class TestGpuIdle:
    def test_idle_is_one_minus_union_of_busy_over_wall(self) -> None:
        events = [
            *two_step_trace(),  # window 0..200
            x("gemm", 10, 30, cat="kernel"),
            x("softmax", 30, 20, cat="kernel"),  # overlaps: union 10..50
            x("Memcpy DtoH", 120, 10, cat="gpu_memcpy"),
            x("late", 190, 40, cat="kernel"),  # clipped to 190..200
        ]
        stats = gpu_stats(events)
        assert stats["available"] is True
        assert stats["kernel_count"] == 3
        assert stats["kernel_time_us"] == 90
        assert stats["busy_time_us"] == pytest.approx(40 + 10 + 10)
        assert stats["idle_fraction"] == pytest.approx(1 - 60 / 200)

    def test_no_kernels_no_estimate(self) -> None:
        stats = gpu_stats(two_step_trace())
        assert stats["available"] is False
        assert stats["idle_fraction"] is None


class TestMemory:
    def test_peak_per_device(self) -> None:
        events = [mem(100, 0), mem(300, 0), mem(200, 0), mem(5000, 1), mem(4000, 1)]
        assert memory_stats(events)["peak_allocated_bytes"] == {"cpu": 300, "cuda": 5000}


class TestKeyAverages:
    def test_adapter_reads_device_or_legacy_cuda_fields(self) -> None:
        rows = [
            SimpleNamespace(
                key="aten::mm",
                count=4,
                cpu_time_total=10.0,
                self_cpu_time_total=8.0,
                device_time_total=40.0,
                self_device_time_total=40.0,
                is_user_annotation=False,
            ),
            SimpleNamespace(
                key="old::op",
                count=1,
                cpu_time_total=1.0,
                self_cpu_time_total=1.0,
                cuda_time_total=3.0,
                self_cuda_time_total=2.0,
            ),
            SimpleNamespace(key="ib.step", count=2, cpu_time_total=50.0, self_cpu_time_total=5.0),
        ]
        stats = op_stats_from_key_averages(rows)
        assert stats[0] == OpStat("aten::mm", 4, 10.0, 8.0, 40.0, 40.0, False)
        assert stats[1].self_device_us == 2.0 and stats[1].device_total_us == 3.0
        assert stats[2].is_annotation  # by name, even without the attribute

    def test_top_ops_excludes_annotations_and_sorts(self) -> None:
        ops = [
            OpStat("ib.step", 1, self_cpu_us=1000, is_annotation=True),
            OpStat("ProfilerStep*", 1, self_cpu_us=900, is_annotation=True),
            OpStat("aten::mm", 3, self_cpu_us=50, self_device_us=300),
            OpStat("aten::add", 9, self_cpu_us=80, self_device_us=10),
            OpStat("aten::zero", 1, self_cpu_us=0),
        ]
        by_cpu = top_ops(ops, 5, "self_cpu_us")
        assert [r["name"] for r in by_cpu] == ["aten::add", "aten::mm"]
        assert [r["name"] for r in top_ops(ops, 1, "self_device_us")] == ["aten::mm"]
        assert "is_annotation" not in by_cpu[0]


class TestSummarize:
    def ops(self) -> list[OpStat]:
        return [
            OpStat("aten::mm", 48, self_cpu_us=100, self_device_us=900),
            OpStat("cudaLaunchKernel", 600),
            OpStat("cudaMemcpyAsync", 6),
            OpStat("cudaStreamSynchronize", 2),
        ]

    def test_has_every_documented_key(self) -> None:
        summary = summarize(self.ops(), two_step_trace(), extra={"scenario": {"workload": "w"}})
        for key in (
            "schema_version",
            "steps",
            "phases",
            "step_breakdown",
            "top_ops",
            "sync_points",
            "kernel_launches",
            "memcpy",
            "memory",
            "gpu",
            "scenario",
        ):
            assert key in summary

    def test_step_breakdown_and_counters(self) -> None:
        summary = summarize(self.ops(), two_step_trace())
        assert summary["steps"] == {"profiled": 2, "engine_steps": 2, "step_phase": ph.STEP}
        breakdown = summary["step_breakdown"]
        # schedule 10 + decode 80 + sample 60 + postprocess 20 of 180
        assert breakdown["covered_fraction"] == pytest.approx(170 / 180)
        assert breakdown["other_fraction"] == pytest.approx(10 / 180)
        assert summary["kernel_launches"]["per_step"] == 300
        assert summary["sync_points"]["per_step"] == 1
        assert summary["memcpy"]["runtime_calls"]["cudaMemcpyAsync"] == 6

    def test_custom_step_phase_for_the_hf_contrast(self) -> None:
        events = [x("ProfilerStep#0", 0, 50), x(ph.HF_GENERATE, 1, 48)]
        summary = summarize([], events, phase_names=(ph.HF_GENERATE,), step_phase=ph.HF_GENERATE)
        assert summary["steps"]["engine_steps"] == 1
        assert summary["step_breakdown"]["top_level_phases"] == []
        assert summary["phases"][ph.HF_GENERATE]["fraction_of_step"] == 1.0

    def test_markdown_flags_non_cuda_runs(self) -> None:
        summary = summarize(self.ops(), two_step_trace())
        combined = {
            "profile": "p",
            "run_id": "r",
            "measurement_valid": False,
            "scenarios": {"s": summary},
        }
        text = render_markdown(combined)
        assert "Not a measurement" in text
        assert "`ib.decode`" in text
        assert "### `s`" in text
        valid = render_markdown({**combined, "measurement_valid": True})
        assert "Not a measurement" not in valid
