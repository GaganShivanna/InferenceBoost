"""Run provenance.

The manifest is the mechanism that keeps benchmark claims honest, so the
tests focus on the two ways it could quietly fail: reporting a dirty tree as
clean, and letting two runs from different hardware be compared.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from inferboost.config import AppConfig
from inferboost.device import detect
from inferboost.manifest import (
    GitInfo,
    HardwareInfo,
    IncomparableRunsError,
    RunManifest,
    _git,
    comparable,
    new_run_id,
)


def make_manifest(**kwargs: object) -> RunManifest:
    return RunManifest.collect(AppConfig(), detect("cpu"), label="test", **kwargs)  # type: ignore[arg-type]


class TestRunId:
    def test_ids_are_unique(self) -> None:
        assert len({new_run_id() for _ in range(100)}) == 100

    def test_ids_sort_chronologically(self) -> None:
        # Sortable ids let results/ be listed in run order without parsing.
        first, second = new_run_id(), new_run_id()
        assert first[:20] <= second[:20]

    def test_prefix_is_used(self) -> None:
        assert new_run_id("bench").startswith("bench-")


class TestCollection:
    def test_captures_git_state(self) -> None:
        if _git("rev-parse", "HEAD") is None:
            pytest.skip("not running inside a git repository with commits")
        manifest = make_manifest()
        assert manifest.git.sha is not None
        assert isinstance(manifest.git.dirty, bool)

    def test_captures_hardware(self) -> None:
        manifest = make_manifest()
        assert manifest.hardware.device_kind == "cpu"
        assert manifest.hardware.hostname

    def test_captures_tracked_package_versions(self) -> None:
        packages = make_manifest().packages
        assert packages["torch"] is not None
        # Absence is recorded explicitly rather than omitted, so a report can
        # tell "vllm not installed" apart from "we forgot to look".
        assert "vllm" in packages

    def test_captures_resolved_config(self) -> None:
        manifest = make_manifest()
        assert manifest.config["model"]["name"] == AppConfig().model.name

    def test_records_resolved_dtype(self) -> None:
        assert make_manifest(resolved_dtype="float16").resolved_dtype == "float16"

    def test_failed_git_call_reports_dirty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Assuming clean on failure would let an unreproducible run look
        # reproducible, which is the one mistake this class exists to prevent.
        monkeypatch.setattr("inferboost.manifest._git", lambda *a: None)
        assert GitInfo.collect().dirty is True


class TestPersistence:
    def test_round_trips_through_disk(self, tmp_path: Path) -> None:
        original = make_manifest(resolved_dtype="float32", baseline_run_id="run-abc")
        original.save(tmp_path)
        loaded = RunManifest.load(tmp_path)
        assert loaded == original

    def test_loads_from_directory_or_file(self, tmp_path: Path) -> None:
        path = make_manifest().save(tmp_path)
        assert RunManifest.load(path).run_id == RunManifest.load(tmp_path).run_id

    def test_creates_missing_directories(self, tmp_path: Path) -> None:
        target = tmp_path / "deep" / "nested"
        assert make_manifest().save(target).exists()

    def test_written_json_is_human_readable(self, tmp_path: Path) -> None:
        path = make_manifest().save(tmp_path)
        assert "\n  " in path.read_text(encoding="utf-8")


class TestComparability:
    def test_same_hardware_compares(self) -> None:
        assert comparable(make_manifest(), make_manifest())

    def test_different_hardware_raises(self) -> None:
        a = make_manifest()
        b_hw = HardwareInfo(
            device_kind="cuda",
            device_name="NVIDIA A100",
            total_memory_bytes=None,
            compute_capability="8.0",
            cuda_version=None,
            driver_version=None,
            hostname="gpu-node",
            platform="linux",
            cpu_count=64,
        )
        b = RunManifest(**{**a.to_dict(), "git": a.git, "hardware": b_hw})
        with pytest.raises(IncomparableRunsError, match="different hardware"):
            comparable(a, b)

    def test_non_strict_returns_false_instead_of_raising(self) -> None:
        a = make_manifest()
        b_hw = HardwareInfo(
            device_kind="cuda",
            device_name="NVIDIA T4",
            total_memory_bytes=None,
            compute_capability="7.5",
            cuda_version=None,
            driver_version=None,
            hostname="colab",
            platform="linux",
            cpu_count=2,
        )
        b = RunManifest(**{**a.to_dict(), "git": a.git, "hardware": b_hw})
        assert comparable(a, b, strict=False) is False


class TestSummary:
    def test_summary_line_mentions_run_and_hardware(self) -> None:
        line = make_manifest(resolved_dtype="float32").summary_line()
        assert "cpu:" in line and "float32" in line
