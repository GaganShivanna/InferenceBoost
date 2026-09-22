"""Metrics, GPU sampling, traces and admission, without a model.

The serving tests show these pieces working together; these pin down the
edges that a dashboard or a CPU-only laptop depend on: registries that do not
collide, series that are omitted rather than faked when unknown, and a GPU
sampler that degrades to a logged no-op.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from prometheus_client import generate_latest

from inferboost.api.admission import AdmissionController
from inferboost.engine.scheduler import QueueFullError
from inferboost.observability import EngineSnapshot, GpuSampler, ServingMetrics, TraceWriter
from inferboost.types import RequestMetrics


def samples(metrics: ServingMetrics) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in generate_latest(metrics.registry).decode().splitlines():
        if line and not line.startswith("#"):
            name, _, value = line.rpartition(" ")
            out[name] = float(value)
    return out


def finished(ttft: float = 0.1, gaps: tuple[float, ...] = (0.02, 0.03)) -> RequestMetrics:
    first = 10.0 + ttft
    stamps = [first]
    for gap in gaps:
        stamps.append(stamps[-1] + gap)
    return RequestMetrics(
        arrival_time=10.0,
        prompt_tokens=7,
        output_tokens=len(stamps),
        schedule_time=10.01,
        first_token_time=first,
        finish_time=stamps[-1],
        token_timestamps=stamps,
    )


class TestServingMetrics:
    def test_instances_do_not_share_a_registry(self) -> None:
        """Two apps in one process must be able to register the same names."""
        a, b = ServingMetrics(), ServingMetrics()
        a.observe_token()
        assert samples(a)["inferboost_generation_tokens_total"] == 1
        assert samples(b)["inferboost_generation_tokens_total"] == 0

    def test_request_feeds_every_histogram(self) -> None:
        m = ServingMetrics()
        m.observe_request(finished(), status=200, finish_reason="length")
        s = samples(m)
        assert s['inferboost_requests_total{finish_reason="length",status="200"}'] == 1
        assert s["inferboost_prompt_tokens_total"] == 7
        for name in ("ttft", "tpot", "e2e", "queue"):
            assert s[f"inferboost_request_{name}_seconds_count"] == 1
        assert s["inferboost_inter_token_latency_seconds_count"] == 2
        assert s["inferboost_request_ttft_seconds_sum"] == pytest.approx(0.1)
        assert s["inferboost_request_queue_seconds_sum"] == pytest.approx(0.01)

    def test_unknown_timings_are_skipped_not_recorded_as_zero(self) -> None:
        """A cancelled request has no TTFT; observing 0 would drag the percentiles down."""
        m = ServingMetrics()
        m.observe_request(RequestMetrics(arrival_time=1.0), status=499, finish_reason="cancelled")
        s = samples(m)
        assert s["inferboost_request_ttft_seconds_count"] == 0
        assert s['inferboost_requests_total{finish_reason="cancelled",status="499"}'] == 1

    def test_rejection_counts_in_both_series(self) -> None:
        m = ServingMetrics()
        m.observe_rejection()
        s = samples(m)
        assert s['inferboost_requests_rejected_total{reason="queue_full"}'] == 1
        assert s['inferboost_requests_total{finish_reason="rejected",status="429"}'] == 1

    def test_engine_state_is_read_at_scrape_time(self) -> None:
        state = {
            "snap": EngineSnapshot(
                inflight=3, queue_depth=1, running=2, kv_slots_total=8, kv_slots_free=6
            )
        }
        m = ServingMetrics(snapshot=lambda: state["snap"])
        s = samples(m)
        assert s["inferboost_queue_depth"] == 1 and s["inferboost_running_sequences"] == 2
        assert s["inferboost_kv_cache_slots_used"] == 2 and s["inferboost_kv_cache_slots_free"] == 6
        state["snap"] = EngineSnapshot(inflight=0, queue_depth=0, running=0)
        s = samples(m)
        assert s["inferboost_queue_depth"] == 0
        assert not any(k.startswith("inferboost_kv_cache") for k in s)


class FakeNvml:
    def __init__(self, devices: int = 1) -> None:
        self.devices = devices
        self.shutdowns = 0

    def nvmlDeviceGetCount(self) -> int:  # noqa: N802 - mirrors the NVML API
        return self.devices

    def nvmlDeviceGetHandleByIndex(self, index: int) -> int:  # noqa: N802
        return index

    def nvmlDeviceGetUtilizationRates(self, handle: int) -> Any:  # noqa: N802
        return SimpleNamespace(gpu=73)

    def nvmlDeviceGetMemoryInfo(self, handle: int) -> Any:  # noqa: N802
        return SimpleNamespace(used=5 * 2**30, total=16 * 2**30)

    def nvmlShutdown(self) -> None:  # noqa: N802
        self.shutdowns += 1


class TestGpuSampler:
    def test_no_op_without_nvml(self, caplog: pytest.LogCaptureFixture) -> None:
        """On a Mac the sampler must say why it is off, start no thread, and export nothing."""
        m = ServingMetrics()
        sampler = GpuSampler(
            m.registry,
            nvml_loader=lambda: (None, "nvidia-ml-py is not installed"),
            torch_memory=dict,
        )
        with caplog.at_level(logging.INFO, logger="inferboost.observability.gpu"):
            sampler.start()
        assert not sampler.enabled
        assert sampler.disabled_reason == "nvidia-ml-py is not installed"
        assert "GPU sampling disabled" in caplog.text
        assert not any(k.startswith("inferboost_gpu") for k in samples(m))
        sampler.stop()

    def test_default_loader_degrades_on_this_machine(self) -> None:
        """The real import path must not raise on a host without NVIDIA hardware."""
        pytest.importorskip("torch")
        import torch

        if torch.cuda.is_available():
            pytest.skip("CUDA host: the no-op path is not exercised here")
        sampler = GpuSampler(ServingMetrics().registry)
        sampler.start()
        assert not sampler.enabled and sampler.disabled_reason
        sampler.stop()

    def test_samples_nvml_and_torch_peak_into_gauges(self) -> None:
        m = ServingMetrics()
        nvml = FakeNvml(devices=2)
        sampler = GpuSampler(
            m.registry,
            interval_s=60,
            nvml_loader=lambda: (nvml, None),
            torch_memory=lambda: {0: 123, 1: 456},
        )
        sampler.start()
        try:
            assert sampler.enabled and sampler.disabled_reason is None
            s = samples(m)
        finally:
            sampler.stop()
        assert s['inferboost_gpu_utilization_percent{gpu="1"}'] == 73
        assert s['inferboost_gpu_memory_used_bytes{gpu="0"}'] == 5 * 2**30
        assert s['inferboost_gpu_memory_total_bytes{gpu="0"}'] == 16 * 2**30
        assert s['inferboost_torch_max_memory_allocated_bytes{gpu="1"}'] == 456
        assert nvml.shutdowns == 1 and not sampler.enabled

    def test_zero_devices_is_a_no_op(self) -> None:
        nvml = FakeNvml(devices=0)
        sampler = GpuSampler(ServingMetrics().registry, nvml_loader=lambda: (nvml, None))
        sampler.start()
        assert not sampler.enabled and nvml.shutdowns == 1


class TestTraceWriter:
    def test_writes_one_flushed_line_per_record(self, tmp_path: Path) -> None:
        """Flushing per line means a killed server still leaves every finished request."""
        writer = TraceWriter(tmp_path / "t" / "trace.jsonl")
        writer.open()
        writer.write({"request_id": "a", "ttft_s": 0.1})
        assert (tmp_path / "t" / "trace.jsonl").read_text().count("\n") == 1
        writer.write({"request_id": "b", "ttft_s": None})
        writer.close()
        lines = [json.loads(x) for x in (tmp_path / "t" / "trace.jsonl").read_text().splitlines()]
        assert [r["request_id"] for r in lines] == ["a", "b"]
        assert all("time" in r for r in lines)

    def test_write_after_close_is_ignored(self, tmp_path: Path) -> None:
        writer = TraceWriter.for_run(tmp_path)
        writer.open()
        writer.close()
        writer.write({"request_id": "late"})
        assert writer.path.parent == tmp_path and writer.path.read_text() == ""


class TestDeployArtifacts:
    def test_dashboard_only_queries_series_the_server_exports(self, repo_root: Path) -> None:
        """A renamed metric leaves a Grafana panel silently empty; catch it here instead."""
        dashboard = json.loads(
            (repo_root / "deploy/grafana/dashboards/inferboost.json").read_text()
        )
        queried = {
            name
            for panel in dashboard["panels"]
            for target in panel.get("targets", [])
            for name in re.findall(r"inferboost_[a-z0-9_]+", target["expr"])
        }
        assert queried

        m = ServingMetrics(
            snapshot=lambda: EngineSnapshot(1, 0, 1, kv_slots_total=4, kv_slots_free=3)
        )
        m.observe_request(finished(), status=200, finish_reason="length")
        m.observe_rejection()
        sampler = GpuSampler(
            m.registry,
            interval_s=60,
            nvml_loader=lambda: (FakeNvml(), None),
            torch_memory=lambda: {0: 1},
        )
        sampler.start()
        sampler.stop()
        exported = {name.split("{")[0] for name in samples(m)}
        assert queried <= exported, sorted(queried - exported)

    def test_deploy_configs_parse(self, repo_root: Path) -> None:
        import yaml

        files = sorted((repo_root / "deploy").glob("**/*.yml"))
        assert any(f.name == "docker-compose.yml" for f in files)
        for path in files:
            assert isinstance(yaml.safe_load(path.read_text()), dict), path
        compose = yaml.safe_load((repo_root / "deploy/compose/docker-compose.yml").read_text())
        assert set(compose["services"]) == {"inferboost", "prometheus", "grafana"}


class TestAdmission:
    def test_bound_is_one_running_plus_queue_for_a_backend_without_a_queue(self) -> None:
        """Mirrors the engine's shape so hf and torch saturate at comparable depths."""
        admission = AdmissionController(SimpleNamespace(), max_queue_size=2)  # type: ignore[arg-type]
        tickets = [admission.acquire() for _ in range(3)]
        with pytest.raises(QueueFullError):
            admission.acquire()
        snap = admission.snapshot()
        assert (snap.running, snap.queue_depth, snap.inflight) == (1, 2, 3)
        assert snap.kv_slots_total is None

        tickets[0].release()
        tickets[0].release()  # idempotent: a double release must not free extra capacity
        assert admission.inflight == 2
        admission.acquire()
        with pytest.raises(QueueFullError):
            admission.acquire()
