"""Report generation.

Built from synthetic run directories rather than real benchmarks, so the
refusals can be tested: no manifest, and comparison across different GPUs.
Those two guards are the reason the reports in `docs/benchmarks/` can be
believed months later.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from bench.report import (
    CellGroup,
    group_cells,
    load_run,
    render_comparison,
    render_matrix_table,
    write_report,
)

from inferboost.config import AppConfig
from inferboost.device import detect
from inferboost.manifest import HardwareInfo, IncomparableRunsError, RunManifest


def cell(engine: str, load: Any, repeat: int, *, ttft_p95: float, tps: float) -> dict[str, Any]:
    return {
        "labels": {
            "engine": engine,
            "workload": "short",
            "load_level": load,
            "repeat": repeat,
            "harness_kept_up": True,
        },
        "summary": {
            "num_requests": 10,
            "num_succeeded": 10,
            "num_failed": 0,
            "duration_s": 1.0,
            "request_throughput": tps / 100,
            "output_throughput": tps,
            "ttft_ms": {"p50": ttft_p95 * 0.6, "p95": ttft_p95, "p99": ttft_p95 * 1.1},
            "tpot_ms": {"p50": 10.0, "p95": 12.0, "p99": 13.0},
            "e2e_ms": {"p50": 100.0, "p95": 150.0, "p99": 170.0},
            "goodput_ratio": 1.0,
            "max_concurrent_requests": 4,
        },
    }


def make_run(
    tmp_path: Path,
    cells: list[dict[str, Any]],
    *,
    baseline_engine: str | None = None,
    hardware: HardwareInfo | None = None,
    with_manifest: bool = True,
) -> Path:
    root = tmp_path / "run"
    root.mkdir(parents=True, exist_ok=True)

    (root / "summary.json").write_text(
        json.dumps(
            {
                "run_id": "run-test",
                "experiment": "synthetic",
                "description": "A synthetic run.",
                "mode": "open_loop",
                "baseline_engine": baseline_engine,
                "cells": cells,
            }
        ),
        encoding="utf-8",
    )

    if with_manifest:
        manifest = RunManifest.collect(AppConfig(), detect("cpu"), label="synthetic")
        if hardware is not None:
            manifest = RunManifest(
                **{**manifest.to_dict(), "git": manifest.git, "hardware": hardware}
            )
        manifest.save(root)

    return root


def gpu_hardware(name: str) -> HardwareInfo:
    return HardwareInfo(
        device_kind="cuda",
        device_name=name,
        total_memory_bytes=None,
        compute_capability="8.0",
        cuda_version=None,
        driver_version=None,
        hostname="node",
        platform="linux",
        cpu_count=8,
    )


class TestLoading:
    def test_a_run_without_a_manifest_is_refused(self, tmp_path: Path) -> None:
        # Provenance is not optional: an orphaned number cannot be reproduced.
        root = make_run(tmp_path, [cell("a", 1, 0, ttft_p95=10, tps=100)], with_manifest=False)
        with pytest.raises(FileNotFoundError, match="provenance"):
            load_run(root)

    def test_a_run_without_summaries_is_refused(self, tmp_path: Path) -> None:
        root = tmp_path / "empty"
        root.mkdir()
        RunManifest.collect(AppConfig(), detect("cpu"), label="x").save(root)
        with pytest.raises(FileNotFoundError, match=r"summary\.json"):
            load_run(root)


class TestGrouping:
    def test_repeats_collapse_into_one_group(self, tmp_path: Path) -> None:
        cells = [cell("a", 1, r, ttft_p95=10, tps=100) for r in range(3)]
        groups = group_cells({"cells": cells})
        assert len(groups) == 1 and len(groups[0].summaries) == 3

    def test_distinct_load_levels_stay_separate(self) -> None:
        cells = [cell("a", 1, 0, ttft_p95=10, tps=100), cell("a", 2, 0, ttft_p95=20, tps=90)]
        assert len(group_cells({"cells": cells})) == 2

    def test_median_across_repeats(self) -> None:
        group = CellGroup(
            engine="a",
            workload="short",
            load_level=1,
            summaries=[
                c["summary"]
                for c in [
                    cell("a", 1, 0, ttft_p95=10, tps=100),
                    cell("a", 1, 1, ttft_p95=20, tps=200),
                    cell("a", 1, 2, ttft_p95=30, tps=300),
                ]
            ],
        )
        assert group.median("output_throughput") == pytest.approx(200.0)
        assert group.median("ttft_ms", "p95") == pytest.approx(20.0)

    def test_spread_is_the_observed_range(self) -> None:
        group = CellGroup(
            engine="a",
            workload="short",
            load_level=1,
            summaries=[
                c["summary"]
                for c in [
                    cell("a", 1, 0, ttft_p95=10, tps=100),
                    cell("a", 1, 1, ttft_p95=30, tps=300),
                ]
            ],
        )
        assert group.spread("output_throughput") == pytest.approx(200.0)

    def test_a_single_repeat_has_no_spread(self) -> None:
        group = CellGroup("a", "short", 1, [cell("a", 1, 0, ttft_p95=10, tps=100)["summary"]])
        assert group.spread("output_throughput") is None


class TestRendering:
    def test_matrix_table_has_a_row_per_group(self) -> None:
        groups = group_cells(
            {"cells": [cell("a", 1, 0, ttft_p95=10, tps=100), cell("b", 1, 0, ttft_p95=5, tps=200)]}
        )
        table = render_matrix_table(groups)
        assert table.count("\n") == 3  # header, separator, two rows

    def test_spread_is_shown_when_repeats_disagree(self) -> None:
        cells = [cell("a", 1, 0, ttft_p95=10, tps=100), cell("a", 1, 1, ttft_p95=30, tps=300)]
        assert "±" in render_matrix_table(group_cells({"cells": cells}))

    def test_comparison_reports_speedup_against_the_baseline(self) -> None:
        cells = [
            cell("base", 1, 0, ttft_p95=100, tps=100),
            cell("fast", 1, 0, ttft_p95=50, tps=300),
        ]
        text = render_comparison(group_cells({"cells": cells}), "base")
        assert "3.00x faster" in text  # throughput
        assert "2.00x faster" in text  # TTFT, where lower is better

    def test_a_regression_is_labelled_slower(self) -> None:
        cells = [
            cell("base", 1, 0, ttft_p95=100, tps=200),
            cell("slow", 1, 0, ttft_p95=100, tps=100),
        ]
        assert "0.50x slower" in render_comparison(group_cells({"cells": cells}), "base")

    def test_a_baseline_only_run_says_so_instead_of_rendering_an_empty_table(self) -> None:
        groups = group_cells({"cells": [cell("base", 1, 0, ttft_p95=10, tps=100)]})
        assert "nothing to compare" in render_comparison(groups, "base")

    def test_a_missing_baseline_engine_is_reported(self) -> None:
        groups = group_cells({"cells": [cell("a", 1, 0, ttft_p95=10, tps=100)]})
        assert "No cells for baseline" in render_comparison(groups, "absent")


class TestWriteReport:
    def test_writes_markdown_with_the_expected_sections(self, tmp_path: Path) -> None:
        root = make_run(tmp_path, [cell("a", 1, 0, ttft_p95=10, tps=100)])
        text = write_report(root).read_text(encoding="utf-8")
        assert "# Benchmark: synthetic" in text
        assert "## Configuration matrix" in text
        assert "## Provenance" in text

    def test_provenance_records_the_commit_and_hardware(self, tmp_path: Path) -> None:
        root = make_run(tmp_path, [cell("a", 1, 0, ttft_p95=10, tps=100)])
        text = write_report(root).read_text(encoding="utf-8")
        assert "Commit:" in text and "Hardware:" in text

    def test_a_plot_is_produced(self, tmp_path: Path) -> None:
        root = make_run(tmp_path, [cell("a", 1, 0, ttft_p95=10, tps=100)])
        write_report(root)
        assert (root / "latency_vs_load.png").exists()

    def test_noisy_repeats_raise_a_warning(self, tmp_path: Path) -> None:
        cells = [cell("a", 1, 0, ttft_p95=10, tps=100), cell("a", 1, 1, ttft_p95=10, tps=300)]
        root = make_run(tmp_path, cells)
        assert "treat small differences as noise" in write_report(root).read_text(encoding="utf-8")

    def test_failed_requests_raise_a_warning(self, tmp_path: Path) -> None:
        c = cell("a", 1, 0, ttft_p95=10, tps=100)
        c["summary"]["num_failed"] = 2
        root = make_run(tmp_path, [c])
        assert "failed request" in write_report(root).read_text(encoding="utf-8")

    def test_service_time_drift_raises_a_warning(self, tmp_path: Path) -> None:
        # The signature of GPU contention or thermal throttling mid-cell.
        c = cell("a", 1, 0, ttft_p95=10, tps=100)
        c["summary"]["drift_ratio"] = 3.0
        root = make_run(tmp_path, [c])
        assert "measures the environment" in write_report(root).read_text(encoding="utf-8")

    def test_a_steady_machine_raises_no_drift_warning(self, tmp_path: Path) -> None:
        c = cell("a", 1, 0, ttft_p95=10, tps=100)
        c["summary"]["drift_ratio"] = 1.05
        root = make_run(tmp_path, [c])
        assert "measures the environment" not in write_report(root).read_text(encoding="utf-8")

    def test_a_lagging_harness_raises_a_warning(self, tmp_path: Path) -> None:
        c = cell("a", 1, 0, ttft_p95=10, tps=100)
        c["labels"]["harness_kept_up"] = False
        root = make_run(tmp_path, [c])
        assert "fell behind schedule" in write_report(root).read_text(encoding="utf-8")

    def test_comparing_across_different_gpus_is_refused(self, tmp_path: Path) -> None:
        # An A100 result next to a T4 result looks like a speedup and is not.
        a100 = make_run(
            tmp_path / "a", [cell("a", 1, 0, ttft_p95=10, tps=100)], hardware=gpu_hardware("A100")
        )
        t4 = make_run(
            tmp_path / "b", [cell("a", 1, 0, ttft_p95=20, tps=50)], hardware=gpu_hardware("T4")
        )
        with pytest.raises(IncomparableRunsError, match="different hardware"):
            write_report(a100, baseline_dir=t4)

    def test_comparing_runs_from_the_same_gpu_is_allowed(self, tmp_path: Path) -> None:
        first = make_run(
            tmp_path / "a", [cell("a", 1, 0, ttft_p95=10, tps=100)], hardware=gpu_hardware("A100")
        )
        second = make_run(
            tmp_path / "b", [cell("a", 1, 0, ttft_p95=20, tps=50)], hardware=gpu_hardware("A100")
        )
        assert write_report(first, baseline_dir=second).exists()

    def test_output_path_can_be_overridden(self, tmp_path: Path) -> None:
        root = make_run(tmp_path, [cell("a", 1, 0, ttft_p95=10, tps=100)])
        target = tmp_path / "docs" / "custom.md"
        assert write_report(root, output=target) == target and target.exists()
