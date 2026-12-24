"""GPU tracing, against a fake driver: the laptop has no NVML."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bench.gpu_trace import GpuTrace, token_rate
from bench.plot_compare import display_name
from bench.plot_gpu_trace import load_traces, plot_gpu_trace


class FakeNvml:
    def __init__(self) -> None:
        self.energy = 1_000
        self.closed = False

    def nvmlDeviceGetHandleByIndex(self, index: int) -> int:  # noqa: N802
        return index

    def nvmlDeviceGetUtilizationRates(self, handle: int) -> Any:  # noqa: N802
        return SimpleNamespace(gpu=80)

    def nvmlDeviceGetPowerUsage(self, handle: int) -> int:  # noqa: N802
        return 250_000

    def nvmlDeviceGetMemoryInfo(self, handle: int) -> Any:  # noqa: N802
        return SimpleNamespace(used=1024)

    def nvmlDeviceGetTotalEnergyConsumption(self, handle: int) -> int:  # noqa: N802
        self.energy += 5_000
        return self.energy

    def nvmlShutdown(self) -> None:  # noqa: N802
        self.closed = True


def result(*stamps: float) -> Any:
    return SimpleNamespace(metrics=SimpleNamespace(token_timestamps=list(stamps)))


def test_records_utilisation_power_and_energy() -> None:
    nvml = FakeNvml()
    with GpuTrace(0.01, lambda: (nvml, None)) as trace:
        time.sleep(0.1)
    activity = trace.activity(output_tokens=10)
    assert activity is not None and activity["samples"] >= 2
    assert activity["mean_util_pct"] == 80
    assert activity["mean_power_w"] == 250
    assert activity["energy_j"] == 5
    assert activity["joules_per_token"] == 0.5
    assert nvml.closed


def test_without_a_driver_nothing_is_reported() -> None:
    with GpuTrace(nvml_loader=lambda: (None, "no driver")) as trace:
        pass
    assert trace.activity(10) is None
    assert trace.timeline(0.0) == []


def test_token_rate_counts_every_token_once() -> None:
    rates = token_rate([result(10.1, 10.3), result(10.4, 11.0)], 10.0, 11.0, bin_s=0.5)
    # The last token lands exactly on the end of the run and belongs to the last bin.
    assert rates == pytest.approx([6.0, 2.0])


def write_run(root: Path, capability: str) -> None:
    lines, cells = [], []
    for engine, seconds in (("torch-engine", 4.0), ("vllm-tuned", 2.0)):
        for repeat in range(3):
            labels = {"engine": engine, "load_level": "inf", "repeat": repeat, "workload": "w"}
            lines.append(
                {
                    "labels": labels,
                    "duration_s": seconds + repeat,
                    "gpu": [{"t": i / 10, "util_pct": 50.0, "power_w": 90.0} for i in range(20)],
                    "token_bin_s": 0.25,
                    "tokens_per_s": [100.0] * 8,
                }
            )
            cells.append({"labels": labels, "summary": {"total_output_tokens": 400}})
    (root / "gpu_trace.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    (root / "summary.json").write_text(json.dumps({"cells": cells}))
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "hardware": {"device_name": "GPU", "compute_capability": capability},
                "config": {"model": {"name": "org/model"}},
            }
        )
    )


def test_the_plotted_repeat_is_the_median_one(tmp_path: Path) -> None:
    write_run(tmp_path, "8.0")
    assert [t["duration_s"] for t in load_traces(tmp_path)] == [5.0, 3.0]
    out = plot_gpu_trace(tmp_path)
    assert out is not None and out.stat().st_size > 0


def test_a_run_without_samples_draws_nothing(tmp_path: Path) -> None:
    assert plot_gpu_trace(tmp_path) is None


def test_label_admits_when_vllm_ran_without_graphs(tmp_path: Path) -> None:
    write_run(tmp_path, "7.5")
    assert "OFF" in display_name("vllm-tuned", tmp_path)
    assert "OFF" not in display_name("torch-engine", tmp_path)
    write_run(tmp_path, "8.0")
    assert "OFF" not in display_name("vllm-tuned", tmp_path)
