"""The ``inferboost`` command.

``serve`` runs the HTTP API under uvicorn; ``generate`` runs one prompt
in-process for a quick sanity check without a server; ``profile`` runs the
M7 profiler (:mod:`inferboost.profiling.torch_profiler`). All resolve config
through :func:`~inferboost.config.load_config`, so a flag here is just the
highest-priority YAML layer (environment variables still win) and the server
never reads a setting the manifest would not record.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import typer

from inferboost.config import AppConfig, load_config
from inferboost.profiling.command import profile_main

app = typer.Typer(add_completion=False, help="InferenceBoost LLM inference engine.")

_CONFIG_HELP = "Engine config name or path; repeat to layer (later wins)"


def _resolve(
    configs: list[str], backend: str | None, extra: dict[str, Any] | None = None
) -> AppConfig:
    overrides: dict[str, Any] = dict(extra or {})
    if backend is not None:
        overrides["backend"] = backend
    return load_config(*configs, overrides=overrides)


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )


@app.command()
def serve(
    config: list[str] = typer.Option(["base"], "--config", "-c", help=_CONFIG_HELP),
    host: str | None = typer.Option(None, help="Bind address (default: server.host)"),
    port: int | None = typer.Option(None, help="Port (default: server.port)"),
    backend: str | None = typer.Option(None, help="hf | torch | vllm | trt (default: config)"),
    log_level: str | None = typer.Option(None, help="Default: observability.log_level"),
) -> None:
    """Serve the HTTP API: /v1/generate, /health, /ready, /metrics."""
    import uvicorn

    from inferboost.api import create_app

    server: dict[str, Any] = {}
    if host is not None:
        server["host"] = host
    if port is not None:
        server["port"] = port
    cfg = _resolve(config, backend, {"server": server} if server else None)
    level = (log_level or cfg.observability.log_level).upper()
    _setup_logging(level)
    uvicorn.run(
        create_app(cfg),
        host=cfg.server.host,
        port=cfg.server.port,
        log_level=level.lower(),
    )


@app.command()
def generate(
    prompt: str = typer.Argument(..., help="Prompt text"),
    config: list[str] = typer.Option(["base"], "--config", "-c", help=_CONFIG_HELP),
    backend: str | None = typer.Option(None, help="hf | torch | vllm | trt (default: config)"),
    max_tokens: int | None = typer.Option(None, help="Default: sampling.max_tokens"),
    temperature: float | None = typer.Option(None, help="Default: sampling.temperature"),
    seed: int | None = typer.Option(None),
    log_level: str = typer.Option("WARNING"),
) -> None:
    """Generate one completion in-process and print it with its latency."""
    from rich.console import Console

    from inferboost.backends import create_backend
    from inferboost.types import GenerationRequest, SamplingParams

    _setup_logging(log_level)
    cfg = _resolve(config, backend)
    defaults = cfg.sampling
    sampling = SamplingParams(
        max_tokens=max_tokens or defaults.max_tokens,
        temperature=defaults.temperature if temperature is None else temperature,
        top_p=defaults.top_p,
        top_k=defaults.top_k,
        seed=defaults.seed if seed is None else seed,
    )
    console = Console()

    async def run() -> None:
        async with create_backend(cfg) as engine:
            result = await engine.generate(GenerationRequest(prompt=prompt, sampling=sampling))
        if result.error:
            console.print(f"[red]error:[/red] {result.error}")
            raise typer.Exit(1)
        console.print(result.text, highlight=False, markup=False)
        m = result.metrics
        console.print(
            f"[dim]{m.output_tokens} tokens, finish={result.finish_reason}, "
            f"ttft={_ms(m.ttft_s)}, tpot={_ms(m.tpot_s)}, e2e={_ms(m.e2e_s)} "
            f"({engine.name} on {engine.caps.kind})[/dim]"
        )

    asyncio.run(run())


app.command("profile")(profile_main)


def _ms(seconds: float | None) -> str:
    return "n/a" if seconds is None else f"{seconds * 1000:.1f}ms"


if __name__ == "__main__":
    app()
