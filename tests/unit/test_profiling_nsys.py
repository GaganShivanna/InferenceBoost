"""The nsys command builder, and what happens on a machine without nsys."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from inferboost.profiling import nsys


def test_command_line_is_exact() -> None:
    target = ["python", "-m", "inferboost.profiling.torch_profiler", "--mode", "nvtx"]
    argv = nsys.build_nsys_command(target, "out/report", nsys="/opt/nsys")
    assert argv == [
        "/opt/nsys",
        "profile",
        "--output",
        "out/report",
        "--force-overwrite=true",
        "--trace=cuda,nvtx,osrt,cublas,cudnn",
        "--sample=none",
        "--cpuctxsw=none",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--stats=true",
        *target,
    ]


def test_options_toggle_flags() -> None:
    argv = nsys.build_nsys_command(
        ["t"],
        Path("r"),
        trace=("cuda", "nvtx"),
        capture_range=False,
        cuda_memory_usage=True,
        stats=False,
        extra_args=["--delay=5"],
    )
    assert "--trace=cuda,nvtx" in argv
    assert not any(a.startswith("--capture-range") for a in argv)
    assert "--cuda-memory-usage=true" in argv
    assert "--stats=true" not in argv
    assert argv[-2:] == ["--delay=5", "t"]


def test_empty_target_is_rejected() -> None:
    with pytest.raises(ValueError):
        nsys.build_nsys_command([], "r")


def test_target_runs_the_harness_in_nvtx_mode() -> None:
    argv = nsys.profiling_target("m7_profile", scenarios=["decode_heavy"], out="results")
    assert argv[:3] == [sys.executable, "-m", "inferboost.profiling.torch_profiler"]
    assert argv[3:] == [
        "--experiment",
        "m7_profile",
        "--mode",
        "nvtx",
        "--scenario",
        "decode_heavy",
        "--out",
        "results",
    ]


@pytest.fixture
def no_nsys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NSYS", raising=False)
    monkeypatch.setattr(nsys.shutil, "which", lambda _: None)
    monkeypatch.setattr(nsys.glob, "glob", lambda _: [])


def test_find_nsys_absent(no_nsys: None) -> None:
    assert nsys.find_nsys() is None


def test_find_nsys_prefers_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = tmp_path / "nsys"
    fake.write_text("")
    monkeypatch.setenv("NSYS", str(fake))
    assert nsys.find_nsys() == str(fake)


def test_find_nsys_searches_install_dirs(no_nsys: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        nsys.glob,
        "glob",
        lambda p: ["/opt/nvidia/nsight-systems/2024.1/bin/nsys"] if "nsight-systems/" in p else [],
    )
    assert nsys.find_nsys() == "/opt/nvidia/nsight-systems/2024.1/bin/nsys"


def _cli() -> typer.Typer:
    app = typer.Typer()
    app.command()(nsys.main)
    return app


def test_missing_nsys_degrades_gracefully(no_nsys: None) -> None:
    result = CliRunner().invoke(_cli(), ["--scenario", "decode_heavy"])
    assert result.exit_code == 0
    assert "nsys" in result.output and "not found" in result.output
    assert "nsight-systems-cli" in result.output  # the install hint
    assert "would run:" in result.output


def test_missing_nsys_can_be_made_fatal(no_nsys: None) -> None:
    assert CliRunner().invoke(_cli(), ["--strict"]).exit_code == 1


def test_dry_run_prints_the_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nsys, "find_nsys", lambda: "/usr/bin/nsys")
    result = CliRunner().invoke(_cli(), ["--dry-run", "--out", "res"])
    assert result.exit_code == 0
    assert result.output.startswith("/usr/bin/nsys profile --output res/nsys/m7_profile ")
    assert "--mode nvtx" in result.output
