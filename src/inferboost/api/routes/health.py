"""Liveness, readiness and the Prometheus scrape endpoint.

Liveness and readiness are separate because loading and warming a model takes
seconds to minutes. An orchestrator that restarts a pod whose ``/health``
fails would kill a server that is merely still loading; ``/health`` therefore
only says the process is up, and ``/ready`` gates traffic.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from inferboost.api.state import get_state

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request) -> JSONResponse:
    state = get_state(request)
    body = {
        "ready": state.ready,
        "backend": state.backend.name,
        "model": state.config.model.name,
    }
    return JSONResponse(body, status_code=200 if state.ready else 503)


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    state = get_state(request)
    if not state.config.observability.metrics_enabled:
        return JSONResponse({"detail": "metrics are disabled"}, status_code=404)
    payload, content_type = state.metrics.render()
    return Response(payload, media_type=content_type)
