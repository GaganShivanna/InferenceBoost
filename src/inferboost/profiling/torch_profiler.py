"""Profile the engine on a fixed workload with ``torch.profiler``.

A profile run is a list of *scenarios* (engine config x workload x
concurrency), each driven for a fixed number of engine steps:

* ``wait`` steps run unrecorded so the decode batch fills,
* ``warmup`` steps are recorded and thrown away (profiler start-up cost),
* ``active`` steps are kept.

The engine is kept at ``concurrency`` in-flight requests throughout: after
every step, finished requests are replaced from the workload (cycling it),
so the active window sees a full decode batch plus the prefills that refill
it, which is what the server does under saturating load.

The HF reference backend can be profiled for contrast; there a "step" is one
whole ``generate()`` call, run on the calling thread because the profiler
does not follow the worker thread the backend normally uses.

Outputs, under ``<results>/<run_id>/``::

    manifest.json
    profiles/profile_summary.json        all scenarios, machine-readable
    profiles/profile_report.md           the same, rendered
    profiles/<scenario>/trace.json       Chrome trace (chrome://tracing, Perfetto)
    profiles/<scenario>/key_averages_self_cpu.txt
    profiles/<scenario>/key_averages_self_cuda.txt   (CUDA only)
    profiles/<scenario>/key_averages_by_shape.txt    (with record_shapes)

Only the summary and the key_averages tables are committed; traces are
large and regenerable from the manifest.

``mode="nvtx"`` is the target for Nsight Systems (see
:mod:`inferboost.profiling.nsys`): no ``torch.profiler``, NVTX ranges on the
same phases, and ``cudaProfilerStart/Stop`` around the active window so
``nsys --capture-range=cudaProfilerApi`` records exactly those steps.

Timings are only meaningful on CUDA. On CPU the run exists to check the
plumbing, and the summary says so (``measurement_valid: false``).
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
import typer
from pydantic import Field

from inferboost.config import AppConfig, StrictModel, load_config, load_yaml, repo_root
from inferboost.device import (
    DeviceCapabilities,
    detect,
    dtype_name,
    resolve_dtype,
    seed_everything,
    synchronize,
)
from inferboost.engine.types import StepOutput
from inferboost.manifest import RunManifest, new_run_id
from inferboost.profiling.phases import (
    ENGINE_PHASES,
    HF_GENERATE,
    STEP,
    PhaseRecorder,
    ProfiledLLMEngine,
)
from inferboost.profiling.summary import op_stats_from_key_averages, render_markdown, summarize
from inferboost.types import GenerationRequest

if TYPE_CHECKING:
    from inferboost.models.loader import LoadedModel

logger = logging.getLogger(__name__)

ProfileMode = Literal["torch", "nvtx"]
PROFILE_MODES: tuple[str, ...] = ("torch", "nvtx")


class ProfileEngine(StrictModel):
    name: str
    configs: list[str] = ["base"]
    overrides: dict[str, Any] = {}

    def build(self) -> AppConfig:
        return load_config(*self.configs, overrides=self.overrides)


class ProfileSchedule(StrictModel):
    wait_steps: int = Field(default=2, ge=0)
    warmup_steps: int = Field(default=3, ge=0)
    active_steps: int = Field(default=32, gt=0)

    @property
    def total_steps(self) -> int:
        return self.wait_steps + self.warmup_steps + self.active_steps


class ProfileScenario(StrictModel):
    name: str
    description: str = ""
    engine: ProfileEngine
    workload: str
    concurrency: int = Field(default=16, gt=0)
    #: Overrides the spec-level schedule for this scenario only.
    schedule: ProfileSchedule | None = None


class ProfileSpec(StrictModel):
    name: str
    description: str = ""
    seed: int = 0
    schedule: ProfileSchedule = ProfileSchedule()
    record_shapes: bool = True
    profile_memory: bool = True
    with_stack: bool = False
    export_chrome_trace: bool = True
    top_n: int = Field(default=25, gt=0)
    scenarios: list[ProfileScenario] = Field(min_length=1)

    @classmethod
    def load(cls, source: str | Path) -> ProfileSpec:
        return cls(**load_yaml(source, category="experiment"))

    def select(self, names: Sequence[str]) -> ProfileSpec:
        if not names:
            return self
        known = {s.name for s in self.scenarios}
        unknown = sorted(set(names) - known)
        if unknown:
            raise ValueError(f"unknown scenario(s) {unknown}; {self.name} has {sorted(known)}")
        return self.model_copy(update={"scenarios": [s for s in self.scenarios if s.name in names]})

    def schedule_for(self, scenario: ProfileScenario) -> ProfileSchedule:
        return scenario.schedule or self.schedule


def _workloads() -> Any:
    """``bench.workloads``, which lives beside ``src/`` in the checkout."""
    try:
        import bench.workloads as workloads
    except ModuleNotFoundError:
        sys.path.insert(0, str(repo_root()))
        import bench.workloads as workloads
    return workloads


def build_workload(
    name: str, tokenizer: Any
) -> tuple[list[GenerationRequest], list[GenerationRequest]]:
    workloads = _workloads()
    spec = workloads.WorkloadSpec.load(name)
    warm, measured = workloads.build_requests(spec, tokenizer)
    return list(warm), list(measured)


class RequestFeeder:
    """Hands out the workload's requests in order, cycling, each with a fresh id."""

    def __init__(self, requests: Sequence[GenerationRequest], prefix: str = "prof") -> None:
        if not requests:
            raise ValueError("workload has no requests")
        self._requests = list(requests)
        self._prefix = prefix
        self.issued = 0

    def next(self) -> GenerationRequest:
        base = self._requests[self.issued % len(self._requests)]
        self.issued += 1
        return replace(base, request_id=f"{self._prefix}-{self.issued}")


@dataclass
class StepStats:
    """What the recorded steps actually did, so the summary can be read in context."""

    steps: int = 0
    prefill_seqs: int = 0
    prefill_tokens: int = 0
    decode_seqs: int = 0
    tokens_emitted: int = 0
    preempted: int = 0

    def add(self, out: StepOutput) -> None:
        self.steps += 1
        self.prefill_seqs += out.num_prefill_seqs
        self.prefill_tokens += out.num_prefill_tokens
        self.decode_seqs += out.num_decode_seqs
        self.tokens_emitted += len(out.events)
        self.preempted += out.num_preempted

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "prefill_seqs": self.prefill_seqs,
            "prefill_tokens": self.prefill_tokens,
            "decode_seqs": self.decode_seqs,
            "mean_decode_batch": round(self.decode_seqs / self.steps, 2) if self.steps else 0.0,
            "tokens_emitted": self.tokens_emitted,
            "preempted": self.preempted,
        }


StepBody = Callable[[bool], None]


def _drive(
    body: StepBody,
    schedule: ProfileSchedule,
    caps: DeviceCapabilities,
    *,
    mode: ProfileMode,
    profiler: torch.profiler.profile | None,
) -> None:
    """Run ``schedule.total_steps`` iterations of ``body(recorded)``."""
    first_active = schedule.wait_steps + schedule.warmup_steps
    if mode == "torch":
        assert profiler is not None
        with profiler:
            for i in range(schedule.total_steps):
                body(i >= first_active)
                profiler.step()
        return

    for i in range(schedule.total_steps):
        if i == first_active:
            synchronize(caps)
            torch.cuda.profiler.start()
        body(i >= first_active)
    synchronize(caps)
    torch.cuda.profiler.stop()


def _make_profiler(
    spec: ProfileSpec, schedule: ProfileSchedule, caps: DeviceCapabilities, trace_path: Path
) -> torch.profiler.profile:
    activities = [torch.profiler.ProfilerActivity.CPU]
    if caps.kind == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    def on_ready(prof: torch.profiler.profile) -> None:
        prof.export_chrome_trace(str(trace_path))

    return torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=schedule.wait_steps,
            warmup=schedule.warmup_steps,
            active=schedule.active_steps,
            repeat=1,
        ),
        on_trace_ready=on_ready if spec.export_chrome_trace else None,
        record_shapes=spec.record_shapes,
        profile_memory=spec.profile_memory,
        with_stack=spec.with_stack,
    )


def _engine_body(
    engine: ProfiledLLMEngine, feeder: RequestFeeder, concurrency: int, stats: StepStats
) -> StepBody:
    def body(recorded: bool) -> None:
        while engine.num_running + engine.num_waiting < concurrency:
            engine.add_request(feeder.next())
        out = engine.step()
        if recorded:
            stats.add(out)

    return body


def _hf_body(
    backend: Any, feeder: RequestFeeder, phases: PhaseRecorder, stats: StepStats
) -> StepBody:
    from inferboost.backends.hf_baseline import _TimestampingStreamer

    model = backend.model

    def body(recorded: bool) -> None:
        request = feeder.next()
        assert request.prompt_token_ids is not None
        input_ids = torch.tensor([list(request.prompt_token_ids)], dtype=torch.long)
        input_ids = input_ids.to(model.device)
        # Same kwargs and the same per-token streamer (with its host sync) as
        # the benchmarked path; only the thread differs.
        streamer = _TimestampingStreamer()
        with phases(HF_GENERATE), torch.inference_mode():
            model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                streamer=streamer,
                **backend._generation_kwargs(request),
            )
        if recorded:
            stats.steps += 1
            stats.prefill_seqs += 1
            stats.prefill_tokens += input_ids.shape[1]
            stats.tokens_emitted += request.sampling.max_tokens

    return body


def _write_tables(
    prof: torch.profiler.profile, out_dir: Path, caps: DeviceCapabilities, spec: ProfileSpec
) -> list[str]:
    averages = prof.key_averages()
    written: list[str] = []
    tables = {"key_averages_self_cpu.txt": "self_cpu_time_total"}
    if caps.kind == "cuda":
        tables["key_averages_self_cuda.txt"] = "self_device_time_total"
    for filename, sort_by in tables.items():
        (out_dir / filename).write_text(
            averages.table(sort_by=sort_by, row_limit=spec.top_n, max_name_column_width=80) + "\n",
            encoding="utf-8",
        )
        written.append(filename)
    if spec.record_shapes:
        by_shape = prof.key_averages(group_by_input_shape=True)
        sort_by = "self_device_time_total" if caps.kind == "cuda" else "self_cpu_time_total"
        (out_dir / "key_averages_by_shape.txt").write_text(
            by_shape.table(sort_by=sort_by, row_limit=spec.top_n, max_name_column_width=60) + "\n",
            encoding="utf-8",
        )
        written.append("key_averages_by_shape.txt")
    return written


def profile_scenario(
    spec: ProfileSpec,
    scenario: ProfileScenario,
    config: AppConfig,
    out_dir: Path,
    *,
    mode: ProfileMode = "torch",
    model: LoadedModel | None = None,
) -> dict[str, Any]:
    """Profile one scenario; returns its summary (``mode="torch"``) or run metadata."""
    caps = detect(config.device)
    if mode == "nvtx" and caps.kind != "cuda":
        raise RuntimeError("mode=nvtx drives Nsight Systems and needs a CUDA device")
    schedule = spec.schedule_for(scenario)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(spec.seed)

    phases = PhaseRecorder(nvtx=mode == "nvtx")
    stats = StepStats()
    backend: Any = None
    engine: Any = None
    body: StepBody | None = None
    if config.backend == "torch":
        from inferboost.models.loader import load_model

        model = model or load_model(config, caps)
        warm, measured = build_workload(scenario.workload, model.tokenizer)
        engine = ProfiledLLMEngine(config, model, phases)
        # Kernel selection, allocator growth, lazy init: paid before step 0.
        warm_feeder = RequestFeeder(warm or measured[:1], prefix="warm")
        engine.generate_sync([warm_feeder.next() for _ in range(max(1, len(warm)))])
        synchronize(caps)
        body = _engine_body(engine, RequestFeeder(measured), scenario.concurrency, stats)
        phase_names: Sequence[str] = ENGINE_PHASES
        step_phase = STEP
    elif config.backend == "hf":
        from inferboost.backends.hf_baseline import HFBaselineBackend

        backend = HFBaselineBackend(config)
        asyncio.run(backend.start())
        _, measured = build_workload(scenario.workload, backend.tokenizer)
        body = _hf_body(backend, RequestFeeder(measured), phases, stats)
        phase_names = (HF_GENERATE,)
        step_phase = HF_GENERATE
    else:
        raise ValueError(f"cannot profile backend {config.backend!r}; use torch or hf")

    if caps.kind == "cuda":
        torch.cuda.reset_peak_memory_stats()

    trace_path = out_dir / "trace.json"
    profiler = _make_profiler(spec, schedule, caps, trace_path) if mode == "torch" else None
    try:
        _drive(body, schedule, caps, mode=mode, profiler=profiler)
        synchronize(caps)
    finally:
        if backend is not None:
            asyncio.run(backend.stop())
            backend = None
        body = None
        engine = None
        gc.collect()
        if caps.kind == "cuda":
            torch.cuda.empty_cache()

    extra: dict[str, Any] = {
        "scenario": {
            "engine": scenario.engine.name,
            "backend": config.backend,
            "workload": scenario.workload,
            "concurrency": scenario.concurrency,
            **schedule.model_dump(),
        },
        "workload_stats": stats.to_dict(),
    }
    if caps.kind == "cuda":
        extra["cuda_max_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        extra["cuda_max_reserved_bytes"] = int(torch.cuda.max_memory_reserved())

    if profiler is None:
        return {"mode": mode, **extra}

    files = _write_tables(profiler, out_dir, caps, spec)
    if spec.export_chrome_trace and (out_dir / "trace.json").exists():
        files = ["trace.json", *files]
    extra["files"] = files
    ops = op_stats_from_key_averages(profiler.key_averages())
    events: list[Any] = []
    if spec.export_chrome_trace and trace_path.is_file():
        events = json.loads(trace_path.read_text(encoding="utf-8")).get("traceEvents", []) or []
    return summarize(
        ops,
        events,
        top_n=spec.top_n,
        phase_names=phase_names,
        step_phase=step_phase,
        extra=extra,
    )


def run_profile(
    spec: ProfileSpec,
    results_root: Path | None = None,
    *,
    mode: ProfileMode = "torch",
) -> Path:
    """Profile every scenario of ``spec``; returns the run directory."""
    if mode not in PROFILE_MODES:
        raise ValueError(f"mode must be one of {PROFILE_MODES}, got {mode!r}")
    configs = {s.name: s.engine.build() for s in spec.scenarios}
    first = configs[spec.scenarios[0].name]
    caps = detect(first.device)
    if caps.kind != "cuda":
        logger.warning(
            "profiling on %s: this checks the plumbing only; timings are not a measurement",
            caps.kind,
        )

    run_id = new_run_id(spec.name if mode == "torch" else f"{spec.name}-nvtx")
    root = Path(results_root or repo_root() / "results") / run_id
    profiles = root / "profiles"
    profiles.mkdir(parents=True, exist_ok=True)
    resolved = dtype_name(resolve_dtype(first.model.dtype, caps))
    # Collected before any output exists, so the git state it records is the
    # code's, not the untracked results directory's.
    manifest = RunManifest.collect(
        first, caps, label=spec.name, run_id=run_id, resolved_dtype=resolved, notes=spec.description
    )

    summaries: dict[str, Any] = {}
    cached: tuple[str, LoadedModel] | None = None
    for scenario in spec.scenarios:
        config = configs[scenario.name]
        model: LoadedModel | None = None
        if config.backend == "torch":
            # Consecutive scenarios on the same model share one load.
            key = json.dumps([config.model.model_dump(mode="json"), config.device])
            if cached is None or cached[0] != key:
                from inferboost.models.loader import load_model

                cached = None
                gc.collect()
                if caps.kind == "cuda":
                    torch.cuda.empty_cache()
                cached = (key, load_model(config, detect(config.device)))
            model = cached[1]
        else:
            # HF contrast loads its own copy; drop the torch weights first so
            # a 16 GB T4 is not holding two Qwen checkpoints plus the profiler.
            cached = None
            gc.collect()
            if caps.kind == "cuda":
                torch.cuda.empty_cache()
        logger.info("profiling scenario %s (%s, %s)", scenario.name, scenario.engine.name, mode)
        summaries[scenario.name] = profile_scenario(
            spec, scenario, config, profiles / scenario.name, mode=mode, model=model
        )
        # Drop weights between scenarios so HF contrast does not sit next to
        # the torch copy on a 16 GB T4.
        cached = None
        model = None
        gc.collect()
        if caps.kind == "cuda":
            torch.cuda.empty_cache()

    combined = {
        "schema_version": 1,
        "run_id": run_id,
        "profile": spec.name,
        "mode": mode,
        "device": caps.kind,
        "device_name": caps.name,
        "dtype": resolved,
        "measurement_valid": caps.kind == "cuda",
        "scenarios": summaries,
    }
    name = "profile_summary.json" if mode == "torch" else "nvtx_run.json"
    (profiles / name).write_text(json.dumps(combined, indent=2), encoding="utf-8")
    if mode == "torch":
        (profiles / "profile_report.md").write_text(render_markdown(combined), encoding="utf-8")

    replace(
        manifest,
        extra={
            "profile": spec.model_dump(mode="json"),
            "mode": mode,
            "scenario_configs": {n: c.to_dict() for n, c in configs.items()},
        },
    ).save(root)
    logger.info("wrote %s", root)
    return root


def adhoc_spec(
    configs: Sequence[str],
    workload: str,
    concurrency: int,
    schedule: ProfileSchedule,
    with_stack: bool = False,
) -> ProfileSpec:
    """A one-scenario spec from command-line flags."""
    return ProfileSpec(
        name="profile",
        description=f"ad hoc profile: {'+'.join(configs)} on {workload} x{concurrency}",
        schedule=schedule,
        with_stack=with_stack,
        scenarios=[
            ProfileScenario(
                name=workload,
                engine=ProfileEngine(name="+".join(configs), configs=list(configs)),
                workload=workload,
                concurrency=concurrency,
            )
        ],
    )


if __name__ == "__main__":
    from inferboost.profiling.command import profile_main

    typer.run(profile_main)
