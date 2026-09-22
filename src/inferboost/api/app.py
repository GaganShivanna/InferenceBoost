"""FastAPI application factory.

``create_app`` builds everything from one resolved :class:`AppConfig`, the
same object a benchmark run records in its manifest, so a served
configuration and a benchmarked one cannot drift apart.

The backend is loaded in the lifespan rather than at import or construction
time: uvicorn binds the port first, ``/health`` answers immediately, and
``/ready`` flips once weights are loaded and warm. A backend passed in by the
caller is started (``start`` is idempotent) but belongs to the caller and is
not stopped on shutdown -- that is what lets a test suite load a model once
and serve it through many short-lived apps.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from inferboost import __version__
from inferboost.api.admission import AdmissionController
from inferboost.api.routes import generate, health
from inferboost.api.state import ServerState
from inferboost.backends.base import InferenceBackend, create_backend
from inferboost.config import AppConfig, repo_root
from inferboost.observability.gpu import GpuSampler
from inferboost.observability.metrics import ServingMetrics
from inferboost.observability.trace import TraceWriter

logger = logging.getLogger(__name__)


def _trace_dir(config: AppConfig) -> Path:
    results = Path(config.results_dir)
    if not results.is_absolute():
        results = repo_root() / results
    return results / "traces"


def create_app(config: AppConfig, backend: InferenceBackend | None = None) -> FastAPI:
    owns_backend = backend is None
    if backend is None:
        backend = create_backend(config)

    admission = AdmissionController(backend, config.scheduler.max_queue_size)
    metrics = ServingMetrics(snapshot=admission.snapshot)
    state = ServerState(
        config=config,
        backend=backend,
        admission=admission,
        metrics=metrics,
        gpu=GpuSampler(metrics.registry, config.observability.gpu_sample_interval_s),
        tracer=TraceWriter.for_run(_trace_dir(config))
        if config.observability.trace_enabled
        else None,
        owns_backend=owns_backend,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info("starting %s backend for %s", state.backend.name, config.model.name)
        await state.backend.start()
        if state.tracer is not None:
            state.tracer.open()
        if config.observability.metrics_enabled:
            state.gpu.start()
        state.ready = True
        logger.info("ready")
        try:
            yield
        finally:
            state.ready = False
            state.gpu.stop()
            if state.tracer is not None:
                state.tracer.close()
            if state.owns_backend:
                await state.backend.stop()

    app = FastAPI(
        title="InferenceBoost",
        version=__version__,
        summary="Continuous-batching LLM inference with streaming and Prometheus metrics",
        lifespan=lifespan,
    )
    app.state.inferboost = state
    app.include_router(generate.router)
    app.include_router(health.router)
    return app
