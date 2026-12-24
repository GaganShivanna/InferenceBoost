"""Executes a benchmark matrix and writes traceable artifacts.

An experiment is a cross product of engine variants, workloads and load
levels, repeated a few times. Each cell produces one
:class:`~bench.metrics.BenchmarkSummary`; the whole run produces one
directory under ``results/`` containing a manifest, per-request records and
the summaries.

Three rules are enforced here rather than left to discipline:

* a run always writes a manifest, so no number is ever orphaned from the
  hardware and git state that produced it;
* warmup requests are excluded from every summary;
* repeats are kept individually rather than pre-averaged, so the report can
  show spread and the reader can see whether a difference is real.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import typer

from bench.gpu_trace import TOKEN_BIN_S, GpuTrace, token_rate
from bench.loadgen import (
    InProcessClient,
    LoadTestOutcome,
    run_closed_loop,
    run_open_loop,
    warmup,
)
from bench.metrics import BenchmarkSummary, ServiceLevel
from bench.workloads import WorkloadSpec, build_requests
from inferboost.backends import create_backend
from inferboost.backends.base import BackendUnavailableError, InferenceBackend
from inferboost.config import AppConfig, StrictModel, load_config, load_yaml, repo_root
from inferboost.device import (
    detect,
    dtype_name,
    resolve_dtype,
    seed_everything,
    snapshot_cuda_memory,
)
from inferboost.manifest import RunManifest, new_run_id
from inferboost.types import GenerationResult

logger = logging.getLogger(__name__)

TRACE_FILE = "gpu_trace.jsonl"


class EngineVariant(StrictModel):
    """One column of the configuration matrix."""

    name: str
    configs: list[str] = ["base"]
    overrides: dict[str, Any] = {}
    optional: bool = False

    def build(self) -> AppConfig:
        return load_config(*self.configs, overrides=self.overrides)


class SLASpec(StrictModel):
    ttft_ms: float = 1000.0
    tpot_ms: float = 100.0

    def to_service_level(self) -> ServiceLevel:
        return ServiceLevel(ttft_ms=self.ttft_ms, tpot_ms=self.tpot_ms)


class ExperimentSpec(StrictModel):
    """A full benchmark matrix."""

    name: str
    description: str = ""
    mode: Literal["open_loop", "closed_loop"] = "open_loop"
    engines: list[EngineVariant]
    workloads: list[str]
    request_rates: list[float] = [math.inf]
    concurrency: list[int] = [1]
    repeats: int = 3
    seed: int = 0
    sla: SLASpec = SLASpec()
    baseline_engine: str | None = None
    baseline_run_id: str | None = None

    @classmethod
    def load(cls, source: str | Path) -> ExperimentSpec:
        data = load_yaml(source, category="experiment")
        # YAML has no literal for infinity that round-trips everywhere.
        data["request_rates"] = [
            math.inf if str(r).lower() in {"inf", "infinity", ".inf"} else float(r)
            for r in data.get("request_rates", [math.inf])
        ]
        return cls(**data)

    @property
    def load_levels(self) -> list[float | int]:
        return list(self.request_rates) if self.mode == "open_loop" else list(self.concurrency)

    def total_cells(self) -> int:
        return len(self.engines) * len(self.workloads) * len(self.load_levels) * self.repeats


@dataclass
class CellResult:
    """One (engine, workload, load level, repeat) measurement."""

    labels: dict[str, Any]
    summary: BenchmarkSummary
    outcome: LoadTestOutcome
    trace: GpuTrace

    def to_dict(self) -> dict[str, Any]:
        summary = self.summary.to_dict()
        summary["gpu_activity"] = self.trace.activity(summary["total_output_tokens"])
        return {"labels": self.labels, "summary": summary}


async def run_cell(
    variant: EngineVariant,
    config: AppConfig,
    workload: WorkloadSpec,
    spec: ExperimentSpec,
    load_level: float | int,
    repeat: int,
    backend: InferenceBackend,
) -> CellResult:
    """Run one cell of the matrix."""
    client = InProcessClient(backend)
    warmup_requests, measured = build_requests(workload, backend.tokenizer)

    # Warm up on every repeat, not just the first: torch.compile recompiles on
    # shape changes and the allocator resets between configurations.
    await warmup(client, warmup_requests)

    seed_everything(spec.seed + repeat)

    with GpuTrace() as trace:
        if spec.mode == "open_loop":
            outcome = await run_open_loop(
                client, measured, request_rate=float(load_level), seed=spec.seed + repeat
            )
        else:
            outcome = await run_closed_loop(client, measured, concurrency=int(load_level))

    # The engine reports prompt token counts only when it tokenises; for
    # pre-tokenised synthetic workloads the harness knows them exactly.
    for result, request in zip(outcome.results, measured, strict=False):
        if result.metrics.prompt_tokens == 0:
            result.metrics.prompt_tokens = int(request.metadata.get("input_len", 0))

    labels = {
        "engine": variant.name,
        "workload": workload.name,
        "mode": spec.mode,
        "load_level": "inf" if math.isinf(float(load_level)) else load_level,
        "repeat": repeat,
        "backend": config.backend,
        "dtype": dtype_name(resolve_dtype(config.model.dtype, detect(config.device))),
        "device": detect(config.device).kind,
        "harness_kept_up": outcome.harness_kept_up,
    }

    summary = BenchmarkSummary.from_results(
        outcome.results,
        duration_s=outcome.duration_s,
        service_level=spec.sla.to_service_level(),
        labels=labels,
        gpu_memory=snapshot_cuda_memory(),
    )
    return CellResult(labels=labels, summary=summary, outcome=outcome, trace=trace)


async def _run_variant(
    spec: ExperimentSpec, variant: EngineVariant, records_path: Path
) -> dict[str, Any]:
    """Every cell of one engine. Appends request records, returns the summaries."""
    config = variant.build()
    try:
        backend = create_backend(config)
        await backend.start()
    except BackendUnavailableError as exc:
        if not variant.optional:
            raise
        logger.warning("skipping optional engine %s: %s", variant.name, exc)
        return {"cells": [], "skipped": str(exc)}

    cells: list[dict[str, Any]] = []
    try:
        with records_path.open("a", encoding="utf-8") as records:
            for workload_name in spec.workloads:
                workload = WorkloadSpec.load(workload_name)
                for load_level in spec.load_levels:
                    for repeat in range(spec.repeats):
                        logger.info(
                            "cell engine=%s workload=%s load=%s repeat=%d",
                            variant.name,
                            workload_name,
                            load_level,
                            repeat,
                        )
                        cell = await run_cell(
                            variant, config, workload, spec, load_level, repeat, backend
                        )
                        cells.append(cell.to_dict())
                        _write_records(records, cell)
                        _write_trace(records_path.with_name(TRACE_FILE), cell)
    finally:
        await backend.stop()
    return {"cells": cells, "skipped": None}


def _run_variant_isolated(
    spec: ExperimentSpec, variant: EngineVariant, records_path: Path
) -> dict[str, Any]:
    """:func:`_run_variant` in a fresh interpreter.

    Process exit is the only thing that reliably returns GPU memory. An engine
    started after another in the same process competes with the first one's
    leftovers, and vLLM sizes its cache from whatever it finds free.
    """
    with tempfile.TemporaryDirectory(prefix="inferboost-cell-") as tmp:
        job, out = Path(tmp) / "job.json", Path(tmp) / "out.json"
        job.write_text(
            json.dumps(
                {
                    "spec": spec.model_dump(mode="python"),
                    "engine": variant.name,
                    "records": str(records_path.resolve()),
                    "out": str(out),
                }
            ),
            encoding="utf-8",
        )
        # Its own session, so an engine worker that outlives it can be cleaned up.
        proc = subprocess.Popen(
            [sys.executable, "-m", "bench.runner", "--job", str(job)],
            cwd=repo_root(),
            start_new_session=True,
        )
        try:
            code = proc.wait()
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        if code == 0 and out.exists():
            result: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
            return result

    reason = f"engine process exited with code {code}"
    if not variant.optional:
        raise RuntimeError(f"{variant.name}: {reason}; its log is above")
    logger.warning("skipping optional engine %s: %s", variant.name, reason)
    return {"cells": [], "skipped": reason}


async def _run_job(path: Path) -> None:
    """Child side of :func:`_run_variant_isolated`."""
    job = json.loads(path.read_text(encoding="utf-8"))
    spec = ExperimentSpec(**job["spec"])
    variant = next(e for e in spec.engines if e.name == job["engine"])
    result = await _run_variant(spec, variant, Path(job["records"]))
    Path(job["out"]).write_text(json.dumps(result), encoding="utf-8")


async def run_experiment(
    spec: ExperimentSpec, results_root: Path | None = None, *, isolate: bool = False
) -> Path:
    """Execute every cell and write the run directory. Returns that directory.

    ``isolate`` gives each engine its own process. The command line turns it on;
    it is off here so tests can run a tiny matrix without the start-up cost.
    """
    run_id = new_run_id(spec.name)
    root = Path(results_root or repo_root() / "results") / run_id
    root.mkdir(parents=True, exist_ok=True)

    logger.info("experiment %s: %d cells -> %s", spec.name, spec.total_cells(), root)

    cells: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    records_path = root / "requests.jsonl"
    records_path.touch()
    first_config: AppConfig | None = None
    failure: Exception | None = None

    for variant in spec.engines:
        try:
            if isolate:
                part = await asyncio.to_thread(_run_variant_isolated, spec, variant, records_path)
            else:
                part = await _run_variant(spec, variant, records_path)
        except Exception as exc:
            # Keep what earlier engines measured: on a rented GPU those cells
            # are paid for. The failure is re-raised once they are on disk.
            failure = exc
            skipped.append({"engine": variant.name, "reason": f"FAILED: {exc}"})
            break
        if part["skipped"] is not None:
            skipped.append({"engine": variant.name, "reason": part["skipped"]})
            continue
        cells += part["cells"]
        first_config = first_config or variant.build()

    if first_config is None:
        if failure is not None:
            raise failure
        raise RuntimeError(
            f"experiment {spec.name!r} started no engines "
            f"(skipped: {', '.join(s['engine'] for s in skipped) or 'none'})"
        )

    # Touch the GPU only now: a CUDA context in this process during the runs
    # would be counted against every engine.
    caps = detect(first_config.device)
    manifest = RunManifest.collect(
        first_config,
        caps,
        label=spec.name,
        run_id=run_id,
        resolved_dtype=dtype_name(resolve_dtype(first_config.model.dtype, caps)),
        baseline_run_id=spec.baseline_run_id,
        notes=spec.description,
        extra={
            "experiment": spec.model_dump(mode="json"),
            "num_cells": len(cells),
            "skipped_engines": skipped,
            "process_per_engine": isolate,
        },
    )
    manifest.save(root)

    (root / "summary.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "experiment": spec.name,
                "description": spec.description,
                "mode": spec.mode,
                "baseline_engine": spec.baseline_engine,
                "skipped_engines": skipped,
                "sla": asdict(spec.sla.to_service_level()),
                "cells": cells,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info("wrote %s", root)
    if failure is not None:
        raise RuntimeError(f"{failure} (completed cells are saved in {root})") from failure
    return root


def _write_records(handle: Any, cell: CellResult) -> None:
    """Append one JSON line per request, tagged with its cell."""
    for result in cell.outcome.results:
        record: dict[str, Any] = {**cell.labels, **_result_record(result)}
        handle.write(json.dumps(record) + "\n")


def _write_trace(path: Path, cell: CellResult) -> None:
    """Append one JSON line with the cell's GPU and token timeline."""
    outcome = cell.outcome
    line = {
        "labels": cell.labels,
        "duration_s": outcome.duration_s,
        "gpu": cell.trace.timeline(outcome.started_at),
        "token_bin_s": TOKEN_BIN_S,
        "tokens_per_s": token_rate(outcome.results, outcome.started_at, outcome.finished_at),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")


def _result_record(result: GenerationResult) -> dict[str, Any]:
    return {
        "request_id": result.request_id,
        "finish_reason": result.finish_reason,
        "succeeded": result.succeeded,
        "error": result.error,
        **result.metrics.to_dict(),
    }


app = typer.Typer(add_completion=False, help="Run a benchmark experiment.")


@app.command()
def main(
    experiment: str | None = typer.Option(
        None, "--experiment", "-e", help="Experiment config name or path"
    ),
    results_dir: str | None = typer.Option(None, "--results-dir", help="Override results root"),
    report: bool = typer.Option(True, help="Generate a markdown report afterwards"),
    isolate: bool = typer.Option(True, help="Run each engine in its own process"),
    job: str | None = typer.Option(None, "--job", hidden=True),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    logging.basicConfig(
        level=log_level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    if job is not None:
        asyncio.run(_run_job(Path(job)))
        return
    if experiment is None:
        raise typer.BadParameter("--experiment is required")
    spec = ExperimentSpec.load(experiment)
    root = asyncio.run(
        run_experiment(spec, Path(results_dir) if results_dir else None, isolate=isolate)
    )

    if report:
        from bench.report import write_report

        path = write_report(root)
        typer.echo(f"report: {path}")
    typer.echo(f"results: {root}")


if __name__ == "__main__":
    app()
