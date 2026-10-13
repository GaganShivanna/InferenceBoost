"""TensorRT-LLM backend (M10).

A real TRT-LLM engine has to be built ahead of time for a specific GPU
architecture. Free-tier Colab T4s are not a supported target for that build
in this project (see ``docs/benchmarks/m10-trt.md``). Construction still
registers the name so the benchmark harness can skip the column with
:class:`~inferboost.backends.base.BackendUnavailableError` rather than crashing.

The path that *does* run on this repository is the Triton Python backend in
``deploy/triton``, which serves our torch engine behind Triton's HTTP API.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from inferboost.backends.base import BackendUnavailableError, InferenceBackend, register_backend
from inferboost.config import AppConfig
from inferboost.device import detect
from inferboost.types import GenerationRequest, TokenEvent

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


_UNAVAILABLE = (
    "TensorRT-LLM is not available here. Build an engine on a supported GPU, set "
    "INFERBOOST_TRT_ENGINE to that directory, and install tensorrt-llm; or serve "
    "the torch engine through deploy/triton. Colab T4 is not a measurement target "
    "for this path."
)


@register_backend("trt")
class TensorRTLLMBackend(InferenceBackend):
    """Loads a pre-built TensorRT-LLM engine when the extra and path are present."""

    name = "trt"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.caps = detect(config.device)
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._started = False

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        if self._tokenizer is None:
            raise RuntimeError(
                "backend used before start(); call start() or use it as a context manager"
            )
        return self._tokenizer

    async def start(self) -> None:
        if self._started:
            return
        try:
            import tensorrt_llm  # noqa: F401
        except ImportError as exc:
            raise BackendUnavailableError(_UNAVAILABLE) from exc
        engine_dir = os.environ.get("INFERBOOST_TRT_ENGINE")
        if not engine_dir:
            raise BackendUnavailableError(
                "tensorrt_llm is installed but INFERBOOST_TRT_ENGINE is unset; "
                "point it at a built engine directory"
            )
        raise BackendUnavailableError(
            f"TensorRT-LLM engine at {engine_dir!r} is not wired into this backend yet; "
            "M10 records the skip rather than pretending a runtime exists. "
            "Use deploy/triton to serve the torch engine."
        )

    async def stop(self) -> None:
        self._started = False
        self._tokenizer = None

    async def generate_stream(self, request: GenerationRequest) -> AsyncIterator[TokenEvent]:
        await self.start()
        raise AssertionError("TensorRT-LLM backend start() should have raised")
        yield TokenEvent(  # pragma: no cover
            request_id=request.request_id, index=0, token_id=0, text="", timestamp=0.0
        )
