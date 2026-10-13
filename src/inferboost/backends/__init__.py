"""Pluggable inference backends.

All backends satisfy :class:`~inferboost.backends.base.InferenceBackend`, so
the benchmark harness can point the same workload at stock HuggingFace, our
engine, or vLLM and compare the results without special-casing any of them.
"""

from inferboost.backends.base import (
    BackendUnavailableError,
    InferenceBackend,
    create_backend,
    register_backend,
)

__all__ = ["BackendUnavailableError", "InferenceBackend", "create_backend", "register_backend"]
