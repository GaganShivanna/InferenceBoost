"""HTTP serving layer: FastAPI app, request schemas, SSE streaming, backpressure."""

from inferboost.api.app import create_app

__all__ = ["create_app"]
