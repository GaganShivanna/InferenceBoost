"""The profiling harness end to end on the tiny model.

These check plumbing, never timings: a CPU profile of a random-weight model
says nothing about where time goes on a T4. What must hold everywhere is
that a profile run writes a manifest, a loadable Chrome trace and a summary
with every phase present, and that the profiled engine emits exactly the
tokens the plain engine does.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from inferboost.cli import app
from inferboost.engine.engine import LLMEngine
from inferboost.manifest import RunManifest
from inferboost.profiling import phases as ph
from inferboost.profiling.torch_profiler import ProfileSpec, run_profile
from inferboost.types import GenerationRequest, SamplingParams

ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def tiny_spec(**overrides: Any) -> ProfileSpec:
    data: dict[str, Any] = {
        "name": "tiny_profile",
        "schedule": {"wait_steps": 1, "warmup_steps": 1, "active_steps": 4},
        "top_n": 10,
        "scenarios": [
            {
                "name": "engine",
                "engine": {
                    "name": "torch-tiny",
                    "configs": ["tiny"],
                    "overrides": {"backend": "torch"},
                },
                "workload": "smoke",
                "concurrency": 3,
            },
            {
                "name": "hf",
                "engine": {"name": "hf-tiny", "configs": ["tiny"], "overrides": {"backend": "hf"}},
                "workload": "smoke",
                "concurrency": 1,
                "schedule": {"wait_steps": 0, "warmup_steps": 1, "active_steps": 1},
            },
        ],
    }
    data.update(overrides)
    return ProfileSpec(**data)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return run_profile(tiny_spec(), tmp_path_factory.mktemp("profiles"))


@pytest.fixture(scope="module")
def summary(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "profiles" / "profile_summary.json").read_text())


class TestArtifacts:
    def test_manifest_makes_the_profile_traceable(self, run_dir: Path) -> None:
        manifest = RunManifest.load(run_dir)
        assert manifest.run_id == run_dir.name
        assert manifest.label == "tiny_profile"
        assert manifest.extra["mode"] == "torch"
        assert set(manifest.extra["scenario_configs"]) == {"engine", "hf"}
        assert manifest.extra["profile"]["schedule"]["active_steps"] == 4

    def test_chrome_trace_is_valid(self, run_dir: Path) -> None:
        for scenario in ("engine", "hf"):
            trace = json.loads((run_dir / "profiles" / scenario / "trace.json").read_text())
            names = {ev.get("name") for ev in trace["traceEvents"]}
            assert any(str(n).startswith("ProfilerStep#") for n in names)

    def test_key_averages_tables(self, run_dir: Path) -> None:
        table = (run_dir / "profiles" / "engine" / "key_averages_self_cpu.txt").read_text()
        assert "Self CPU" in table and "aten::" in table
        assert (run_dir / "profiles" / "engine" / "key_averages_by_shape.txt").exists()

    def test_markdown_report_is_marked_invalid_off_cuda(self, run_dir: Path) -> None:
        report = (run_dir / "profiles" / "profile_report.md").read_text()
        assert "Not a measurement" in report

    @pytest.mark.parametrize(
        ("path", "ignored"),
        [
            ("profiles/profile_summary.json", False),
            ("profiles/decode_heavy/key_averages_self_cuda.txt", False),
            ("profiles/decode_heavy/trace.json", True),
            ("profiles/profile_report.md", True),
        ],
    )
    def test_only_small_outputs_are_committable(
        self, repo_root: Path, path: str, ignored: bool
    ) -> None:
        check = subprocess.run(
            ["git", "check-ignore", "-q", f"results/m7_profile-x/{path}"],
            cwd=repo_root,
            check=False,
        )
        assert (check.returncode == 0) is ignored


class TestSummary:
    def test_top_level_fields(self, summary: dict[str, Any]) -> None:
        assert summary["profile"] == "tiny_profile"
        assert summary["device"] == "cpu"
        assert summary["measurement_valid"] is False
        assert set(summary["scenarios"]) == {"engine", "hf"}

    def test_engine_phases_are_present(self, summary: dict[str, Any]) -> None:
        engine = summary["scenarios"]["engine"]
        assert set(engine["phases"]) == set(ph.ENGINE_PHASES)
        assert engine["steps"]["engine_steps"] == 4
        assert engine["steps"]["profiled"] == 4
        for phase in (ph.STEP, ph.SCHEDULE, ph.DECODE, ph.FORWARD, ph.SAMPLE, ph.POSTPROCESS):
            assert engine["phases"][phase]["count"] > 0, phase
        # Two decoder layers in the tiny model: one gather and one write each.
        decodes = engine["phases"][ph.DECODE]["count"]
        assert engine["phases"][ph.CACHE_GATHER]["count"] == 2 * decodes
        fractions = [engine["phases"][p]["fraction_of_step"] for p in ph.TOP_LEVEL_PHASES]
        assert sum(f for f in fractions if f is not None) <= 1.0 + 1e-6

    def test_expected_keys(self, summary: dict[str, Any]) -> None:
        engine = summary["scenarios"]["engine"]
        for key in (
            "phases",
            "step_breakdown",
            "top_ops",
            "sync_points",
            "kernel_launches",
            "memcpy",
            "memory",
            "gpu",
            "scenario",
            "workload_stats",
        ):
            assert key in engine, key
        assert engine["top_ops"]["by_self_cpu"], "no ops recorded"
        assert engine["gpu"]["idle_fraction"] is None  # no CUDA here
        assert engine["memcpy"]["available"] is False
        assert engine["workload_stats"]["mean_decode_batch"] > 0
        assert engine["memory"]["peak_allocated_bytes"].get("cpu", 0) > 0

    def test_hf_contrast_records_generate_calls(self, summary: dict[str, Any]) -> None:
        hf = summary["scenarios"]["hf"]
        assert set(hf["phases"]) == {ph.HF_GENERATE}
        assert hf["phases"][ph.HF_GENERATE]["count"] == 1
        # The generate() ops ran on the profiled thread, so they were captured.
        assert any(op["name"].startswith("aten::") for op in hf["top_ops"]["by_self_cpu"])


class TestSpecs:
    def test_m7_profile_config_is_valid(self) -> None:
        spec = ProfileSpec.load("m7_profile")
        names = [s.name for s in spec.scenarios]
        assert names == ["decode_heavy", "prefill_heavy", "hf_contrast"]
        decode = spec.scenarios[0]
        assert decode.workload == "short_colab" and decode.concurrency == 16
        assert spec.scenarios[1].workload == "long"
        assert spec.scenarios[1].concurrency == 8
        assert spec.record_shapes is False
        assert spec.profile_memory is False
        for scenario in spec.scenarios:
            scenario.engine.build()  # every engine config resolves

    def test_select_scenarios(self) -> None:
        spec = ProfileSpec.load("m7_profile").select(["prefill_heavy"])
        assert [s.name for s in spec.scenarios] == ["prefill_heavy"]
        with pytest.raises(ValueError, match="unknown scenario"):
            ProfileSpec.load("m7_profile").select(["nope"])

    def test_m7_profile_colab_is_t4_safe(self) -> None:
        spec = ProfileSpec.load("m7_profile_colab")
        names = [s.name for s in spec.scenarios]
        assert names == ["decode_heavy", "hf_contrast"]
        assert spec.export_chrome_trace is False
        assert spec.record_shapes is False
        assert spec.profile_memory is False
        decode = spec.scenarios[0]
        assert decode.concurrency == 8
        assert spec.schedule.active_steps == 16
        for scenario in spec.scenarios:
            scenario.engine.build()

    def test_m5_colab_mirrors_the_m1_colab_workload(self) -> None:
        from bench.runner import ExperimentSpec

        m1 = ExperimentSpec.load("m1_baseline_colab")
        m5 = ExperimentSpec.load("m5_batching_colab")
        assert m5.workloads == m1.workloads
        assert m5.request_rates == m1.request_rates
        assert math.isinf(m5.request_rates[-1])
        assert m5.repeats == m1.repeats
        assert [e.name for e in m5.engines] == ["hf-baseline", "torch-engine"]
        assert m5.baseline_engine == "hf-baseline"


def test_nvtx_mode_needs_cuda(tmp_path: Path) -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA present; nvtx mode is valid here")
    with pytest.raises(RuntimeError, match="needs a CUDA device"):
        run_profile(tiny_spec(scenarios=tiny_spec().scenarios[:1]), tmp_path, mode="nvtx")


def test_profiled_engine_emits_the_same_tokens(tiny_config: Any, tiny_model: Any) -> None:
    def run(engine: LLMEngine) -> dict[str, list[int]]:
        requests = [
            GenerationRequest(
                prompt=p, request_id=f"r{i}", sampling=SamplingParams(max_tokens=6, **s)
            )
            for i, (p, s) in enumerate(
                [
                    ("Hello world", {}),
                    ("The quick brown fox", {}),
                    ("Sampled", {"temperature": 0.8, "top_p": 0.9, "seed": 7}),
                ]
            )
        ]
        streams = engine.generate_sync(requests)
        return {rid: [e.token_id for e in events] for rid, events in streams.items()}

    plain = run(LLMEngine(tiny_config, tiny_model))
    profiled_engine = ph.ProfiledLLMEngine(tiny_config, tiny_model)
    assert run(profiled_engine) == plain
    kv = profiled_engine.kv_cache
    assert kv.num_free_slots == kv.num_slots
    assert all(n == 0 for n in kv.lengths)


def test_cli_profile_command(tmp_path: Path) -> None:
    runner = CliRunner()
    help_text = ANSI_ESCAPE.sub("", runner.invoke(app, ["profile", "--help"]).output)
    for option in ("--config", "--workload", "--steps", "--out", "--experiment", "--mode"):
        assert option in help_text

    result = runner.invoke(
        app,
        [
            "profile",
            "-c",
            "tiny",
            "-w",
            "smoke",
            "--concurrency",
            "2",
            "--steps",
            "2",
            "--warmup-steps",
            "1",
            "--wait-steps",
            "0",
            "--out",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    run_dir = Path(result.output.strip().splitlines()[-1].split("results: ", 1)[1])
    summary = json.loads((run_dir / "profiles" / "profile_summary.json").read_text())
    assert summary["scenarios"]["smoke"]["steps"]["engine_steps"] == 2


@pytest.mark.gpu
def test_cuda_profile_sees_kernels_copies_and_syncs(tmp_path: Path) -> None:
    spec = tiny_spec(
        scenarios=[
            {
                "name": "engine",
                "engine": {
                    "name": "torch-tiny-cuda",
                    "configs": ["tiny"],
                    "overrides": {"backend": "torch", "device": "cuda"},
                },
                "workload": "smoke",
                "concurrency": 3,
            }
        ]
    )
    run_dir = run_profile(spec, tmp_path)
    summary = json.loads((run_dir / "profiles" / "profile_summary.json").read_text())
    engine = summary["scenarios"]["engine"]
    assert summary["measurement_valid"] is True
    assert engine["gpu"]["available"] and 0.0 <= engine["gpu"]["idle_fraction"] <= 1.0
    assert engine["kernel_launches"]["total"] > 0
    assert engine["memcpy"]["available"]
    assert engine["memcpy"]["HtoD"]["count"] > 0  # input ids, positions per step
    assert engine["sync_points"]["device_syncs"] > 0  # the sampler's tolist()
    assert engine["cuda_max_allocated_bytes"] > 0
    assert (run_dir / "profiles" / "engine" / "key_averages_self_cuda.txt").exists()
