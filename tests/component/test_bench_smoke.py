"""End-to-end harness smoke test.

Runs a real (tiny) matrix through the real runner and asserts the pipeline
produces valid artifacts. It never asserts that a number is good -- the
point is that the machinery cannot rot silently between GPU sessions, since
months can pass between runs on real hardware.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench.report import write_report
from bench.runner import ExperimentSpec, run_experiment
from inferboost.manifest import RunManifest


@pytest.fixture(scope="module")
async def smoke_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    spec = ExperimentSpec.load("smoke")
    return await run_experiment(spec, tmp_path_factory.mktemp("results"))


class TestExperimentSpec:
    def test_shipped_experiments_load(self) -> None:
        for name in (
            "smoke",
            "m1_baseline",
            "m8_optim_colab",
            "m8_compile",
            "m8_quant",
            "m9_vllm_colab",
            "m9_vllm_a100",
            "m9_vllm_rehearsal",
            "m5_batching_a100",
            "m5_batching_a100_8b",
            "m9_vllm_a100_8b",
            "m9_kv_a100",
            "m9_kv_a100_8b",
            "m9_kv_rehearsal",
            "m10_trt",
        ):
            assert ExperimentSpec.load(name).name == name

    def test_optional_engine_flag_parses(self) -> None:
        spec = ExperimentSpec.load("m9_vllm_colab")
        by_name = {e.name: e for e in spec.engines}
        assert by_name["vllm"].optional is True
        assert by_name["torch-engine"].optional is False

    def test_infinite_rate_parses_from_yaml(self) -> None:
        import math

        assert math.inf in ExperimentSpec.load("smoke").request_rates

    def test_cell_count_is_the_cross_product(self) -> None:
        spec = ExperimentSpec.load("smoke")
        expected = len(spec.engines) * len(spec.workloads) * len(spec.request_rates) * spec.repeats
        assert spec.total_cells() == expected


class TestArtifacts:
    async def test_a_manifest_is_always_written(self, smoke_run: Path) -> None:
        assert (smoke_run / "manifest.json").exists()

    async def test_the_manifest_records_the_experiment(self, smoke_run: Path) -> None:
        manifest = RunManifest.load(smoke_run)
        assert manifest.label == "smoke"
        assert manifest.extra["experiment"]["name"] == "smoke"
        assert manifest.resolved_dtype is not None

    async def test_every_cell_is_summarised(self, smoke_run: Path) -> None:
        summary = json.loads((smoke_run / "summary.json").read_text(encoding="utf-8"))
        assert len(summary["cells"]) == ExperimentSpec.load("smoke").total_cells()

    async def test_per_request_records_are_written(self, smoke_run: Path) -> None:
        lines = (smoke_run / "requests.jsonl").read_text(encoding="utf-8").strip().splitlines()
        spec = ExperimentSpec.load("smoke")
        from bench.workloads import WorkloadSpec

        expected = spec.total_cells() * WorkloadSpec.load("smoke").num_requests
        assert len(lines) == expected

    async def test_records_carry_their_cell_labels(self, smoke_run: Path) -> None:
        first = json.loads(
            (smoke_run / "requests.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        assert {"engine", "workload", "load_level", "repeat"} <= set(first)

    async def test_warmup_requests_are_excluded(self, smoke_run: Path) -> None:
        # Warmup absorbs lazy initialisation; letting it into the summary
        # would dominate the tail.
        from bench.workloads import WorkloadSpec

        workload = WorkloadSpec.load("smoke")
        summary = json.loads((smoke_run / "summary.json").read_text(encoding="utf-8"))
        assert all(c["summary"]["num_requests"] == workload.num_requests for c in summary["cells"])


class TestMeasurements:
    async def test_requests_actually_generated_tokens(self, smoke_run: Path) -> None:
        summary = json.loads((smoke_run / "summary.json").read_text(encoding="utf-8"))
        assert all(c["summary"]["total_output_tokens"] > 0 for c in summary["cells"])

    async def test_nothing_failed(self, smoke_run: Path) -> None:
        summary = json.loads((smoke_run / "summary.json").read_text(encoding="utf-8"))
        assert all(c["summary"]["num_failed"] == 0 for c in summary["cells"])

    async def test_latency_distributions_are_populated(self, smoke_run: Path) -> None:
        summary = json.loads((smoke_run / "summary.json").read_text(encoding="utf-8"))
        for c in summary["cells"]:
            assert c["summary"]["ttft_ms"] is not None
            assert c["summary"]["ttft_ms"]["p95"] > 0

    async def test_prompt_token_counts_are_recorded(self, smoke_run: Path) -> None:
        # The engine does not tokenise pre-tokenised workloads, so the
        # harness has to fill these in or throughput would be understated.
        summary = json.loads((smoke_run / "summary.json").read_text(encoding="utf-8"))
        assert all(c["summary"]["total_prompt_tokens"] > 0 for c in summary["cells"])

    async def test_a_burst_reaches_higher_concurrency_than_a_rate_limited_run(
        self, smoke_run: Path
    ) -> None:
        summary = json.loads((smoke_run / "summary.json").read_text(encoding="utf-8"))
        by_load: dict[str, int] = {}
        for c in summary["cells"]:
            load = str(c["labels"]["load_level"])
            by_load[load] = max(by_load.get(load, 0), c["summary"]["max_concurrent_requests"])
        assert by_load["inf"] >= by_load["4.0"]


class TestReport:
    async def test_a_report_can_be_generated(self, smoke_run: Path) -> None:
        text = write_report(smoke_run).read_text(encoding="utf-8")
        assert "## Configuration matrix" in text
        assert "## Provenance" in text


class TestIsolation:
    async def test_each_engine_runs_in_its_own_process(self, tmp_path: Path) -> None:
        spec = ExperimentSpec.load("smoke")
        root = await run_experiment(spec, tmp_path, isolate=True)
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        assert len(summary["cells"]) == spec.total_cells()
        assert all(c["summary"]["num_failed"] == 0 for c in summary["cells"])
        assert RunManifest.load(root).extra["process_per_engine"] is True
        assert (root / "requests.jsonl").read_text(encoding="utf-8").strip()

    async def test_a_failed_engine_keeps_the_finished_ones(self, tmp_path: Path) -> None:
        spec = ExperimentSpec(
            name="partial",
            engines=[
                {"name": "ok", "configs": ["tiny"]},
                {"name": "broken", "configs": ["tiny"], "overrides": {"backend": "vllm"}},
            ],
            workloads=["smoke"],
            repeats=1,
        )
        with pytest.raises(RuntimeError, match="completed cells are saved"):
            await run_experiment(spec, tmp_path)
        saved = json.loads(next(tmp_path.glob("*/summary.json")).read_text(encoding="utf-8"))
        assert {c["labels"]["engine"] for c in saved["cells"]} == {"ok"}
        assert saved["skipped_engines"][0]["reason"].startswith("FAILED")


async def test_chart_names_the_hardware_that_was_measured(smoke_run: Path, tmp_path: Path) -> None:
    from bench.plot_compare import chart_title, plot_torch_vs_vllm

    title = chart_title(smoke_run / "summary.json")
    assert RunManifest.load(smoke_run).hardware.device_name in title
    assert "T4" not in title
    out = plot_torch_vs_vllm(smoke_run / "summary.json", tmp_path / "c.png", show=False)
    assert out is not None and out.stat().st_size > 0
