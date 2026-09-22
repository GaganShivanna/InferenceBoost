"""Everything a route needs, gathered in one object per app instance.

Held on ``app.state`` rather than in module globals so that several apps --
one per test, or an hf and a torch server in one process -- never share a
backend, a metrics registry or a trace file by accident.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from inferboost.api.admission import AdmissionController
from inferboost.backends.base import InferenceBackend
from inferboost.config import AppConfig
from inferboost.observability.gpu import GpuSampler
from inferboost.observability.metrics import ServingMetrics
from inferboost.observability.trace import TraceWriter


@dataclass
class ServerState:
    config: AppConfig
    backend: InferenceBackend
    admission: AdmissionController
    metrics: ServingMetrics
    gpu: GpuSampler
    tracer: TraceWriter | None
    #: Whether the app created the backend and therefore stops it on shutdown.
    owns_backend: bool
    #: Set once the backend has loaded weights and warmed up.
    ready: bool = False


def get_state(request: Request) -> ServerState:
    state: ServerState = request.app.state.inferboost
    return state
