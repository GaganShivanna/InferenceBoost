"""``inferboost profile``: option parsing only, so importing the CLI stays cheap."""

from __future__ import annotations

import logging
from pathlib import Path

import typer


def profile_main(
    experiment: str | None = typer.Option(
        None,
        "--experiment",
        "-e",
        help="Profile spec name or path (e.g. m7_profile); overrides --config/--workload",
    ),
    scenario: list[str] = typer.Option(
        [], "--scenario", "-s", help="With --experiment: only these scenarios (repeatable)"
    ),
    config: list[str] = typer.Option(
        ["base", "torch"], "--config", "-c", help="Engine config layers (later wins)"
    ),
    workload: str = typer.Option("short_colab", "--workload", "-w", help="Workload name"),
    concurrency: int = typer.Option(16, help="Requests kept in flight"),
    steps: int | None = typer.Option(None, "--steps", help="Recorded (active) engine steps"),
    warmup_steps: int | None = typer.Option(None, help="Profiled-but-discarded steps"),
    wait_steps: int | None = typer.Option(None, help="Unprofiled steps before warmup"),
    out: str | None = typer.Option(None, "--out", help="Results root (default: results/)"),
    mode: str = typer.Option(
        "torch", help="torch: torch.profiler; nvtx: NVTX ranges for an nsys capture (CUDA)"
    ),
    with_stack: bool = typer.Option(False, help="Record Python stacks (large traces)"),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Profile the engine: phase ranges, top ops, syncs, memcpy, GPU idle."""
    from inferboost.profiling.torch_profiler import (
        PROFILE_MODES,
        ProfileSchedule,
        ProfileSpec,
        adhoc_spec,
        run_profile,
    )

    logging.basicConfig(
        level=log_level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    if mode not in PROFILE_MODES:
        raise typer.BadParameter(f"--mode must be one of {', '.join(PROFILE_MODES)}")

    overrides = {
        k: v
        for k, v in (
            ("active_steps", steps),
            ("warmup_steps", warmup_steps),
            ("wait_steps", wait_steps),
        )
        if v is not None
    }
    if experiment:
        spec = ProfileSpec.load(experiment).select(scenario)
        if overrides:
            spec = spec.model_copy(
                update={
                    "schedule": spec.schedule.model_copy(update=overrides),
                    "scenarios": [
                        s.model_copy(update={"schedule": s.schedule.model_copy(update=overrides)})
                        if s.schedule
                        else s
                        for s in spec.scenarios
                    ],
                }
            )
    else:
        spec = adhoc_spec(
            config, workload, concurrency, ProfileSchedule(**overrides), with_stack=with_stack
        )
    if with_stack:
        spec = spec.model_copy(update={"with_stack": True})

    root = run_profile(spec, Path(out) if out else None, mode=mode)  # type: ignore[arg-type]
    summary = root / "profiles" / "profile_summary.json"
    if summary.exists():
        typer.echo(f"profile summary: {summary}")
    typer.echo(f"results: {root}")
