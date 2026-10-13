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
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import typer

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

    def to_dict(self) -> dict[str, Any]:
        return {"labels": self.labels, "summary": self.summary.to_dict()}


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
    return CellResult(labels=labels, summary=summary, outcome=outcome)


async def run_experiment(spec: ExperimentSpec, results_root: Path | None = None) -> Path:
    """Execute every cell and write the run directory. Returns that directory."""
    run_id = new_run_id(spec.name)
    root = Path(results_root or repo_root() / "results") / run_id
    root.mkdir(parents=True, exist_ok=True)

    logger.info("experiment %s: %d cells -> %s", spec.name, spec.total_cells(), root)

    cells: list[CellResult] = []
    skipped: list[dict[str, str]] = []
    records_path = root / "requests.jsonl"
    first_config: AppConfig | None = None
    first_dtype: str | None = None

    with records_path.open("w", encoding="utf-8") as records:
        for variant in spec.engines:
            config = variant.build()
            try:
                backend = create_backend(config)
                await backend.start()
            except BackendUnavailableError as exc:
                if not variant.optional:
                    raise
                logger.warning("skipping optional engine %s: %s", variant.name, exc)
                skipped.append({"engine": variant.name, "reason": str(exc)})
                continue

            if first_config is None:
                first_config = config
                first_dtype = dtype_name(resolve_dtype(config.model.dtype, backend.caps))

            try:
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
                            cells.append(cell)
                            _write_records(records, cell)
            finally:
                await backend.stop()

    if first_config is None:
        raise RuntimeError(
            f"experiment {spec.name!r} started no engines "
            f"(skipped: {', '.join(s['engine'] for s in skipped) or 'none'})"
        )

    manifest = RunManifest.collect(
        first_config,
        detect(first_config.device),
        label=spec.name,
        run_id=run_id,
        resolved_dtype=first_dtype,
        baseline_run_id=spec.baseline_run_id,
        notes=spec.description,
        extra={
            "experiment": spec.model_dump(mode="json"),
            "num_cells": len(cells),
            "skipped_engines": skipped,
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
                "cells": [c.to_dict() for c in cells],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info("wrote %s", root)
    return root


def _write_records(handle: Any, cell: CellResult) -> None:
    """Append one JSON line per request, tagged with its cell."""
    for result in cell.outcome.results:
        record: dict[str, Any] = {**cell.labels, **_result_record(result)}
        handle.write(json.dumps(record) + "\n")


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
    experiment: str = typer.Option(
        ..., "--experiment", "-e", help="Experiment config name or path"
    ),
    results_dir: str | None = typer.Option(None, "--results-dir", help="Override results root"),
    report: bool = typer.Option(True, help="Generate a markdown report afterwards"),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    logging.basicConfig(
        level=log_level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    spec = ExperimentSpec.load(experiment)
    root = asyncio.run(run_experiment(spec, Path(results_dir) if results_dir else None))

    if report:
        from bench.report import write_report

        path = write_report(root)
        typer.echo(f"report: {path}")
    typer.echo(f"results: {root}")


if __name__ == "__main__":
    app()
