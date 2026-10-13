"""The backend protocol.

One interface, three implementations: stock HuggingFace (the baseline we are
trying to beat), our engine, and vLLM (the reference we expect to lose to).
Keeping them interchangeable is what makes a comparison credible -- the same
load generator, the same metric code, the same clock.

Streaming is the primitive rather than a convenience. TTFT and TPOT cannot be
recovered from a response that arrives all at once, so a backend that can only
return complete strings cannot be benchmarked against the PRD's metrics.
"""

from __future__ import annotations

import abc
import importlib
import inspect
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any

from inferboost.device import DeviceCapabilities
from inferboost.types import GenerationRequest, GenerationResult, RequestMetrics, TokenEvent, now

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from inferboost.config import AppConfig


def filter_callable_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop kwargs the callable's signature does not accept.

    vLLM and TensorRT-LLM rename constructor fields across minor versions.
    Passing only known names keeps one backend working on more than one wheel.
    """
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        return dict(kwargs)
    known = set(signature.parameters)
    return {key: value for key, value in kwargs.items() if key in known}


class BackendUnavailableError(RuntimeError):
    """An optional backend (vLLM, TensorRT-LLM) is not installed or cannot run here.

    Distinct from a missing registry name: the config is valid, the machine
    just does not have the extra. Optional experiment columns catch this and
    skip the cell instead of failing the matrix.
    """


class InferenceBackend(abc.ABC):
    """Base class for anything that can turn prompts into token streams."""

    #: Short identifier recorded in manifests and report tables.
    name: str = "unnamed"

    #: Device the backend resolved to. Part of the interface because the
    #: benchmark harness records it in every manifest, and a run whose device
    #: is unknown cannot be compared against anything.
    caps: DeviceCapabilities

    @property
    @abc.abstractmethod
    def tokenizer(self) -> PreTrainedTokenizerBase:
        """Tokenizer for this backend's model.

        Exposed on the interface because workload construction needs exact
        token counts, and the harness must not reach into a backend's
        internals to get them -- vLLM and TensorRT backends hold their
        tokenizer somewhere quite different from ours.
        """

    @abc.abstractmethod
    async def start(self) -> None:
        """Load weights and warm up. Must be idempotent."""

    @abc.abstractmethod
    async def stop(self) -> None:
        """Release the model and any worker threads. Must be idempotent."""

    @abc.abstractmethod
    def generate_stream(self, request: GenerationRequest) -> AsyncIterator[TokenEvent]:
        """Yield tokens as they are produced.

        Each event is timestamped at the moment the token became available on
        the host, after any device synchronisation. A backend that timestamps
        before synchronising is measuring kernel launch rate, not latency.
        """

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Collect a full response.

        Implemented once here in terms of :meth:`generate_stream` so that
        every backend reports metrics computed the same way.
        """
        metrics = RequestMetrics(arrival_time=request.arrival_time)
        token_ids: list[int] = []
        pieces: list[str] = []
        finish_reason: str = "error"
        error: str | None = None

        try:
            async for event in self.generate_stream(request):
                if metrics.first_token_time is None:
                    metrics.first_token_time = event.timestamp
                metrics.token_timestamps.append(event.timestamp)
                token_ids.append(event.token_id)
                pieces.append(event.text)
                if event.finish_reason is not None:
                    finish_reason = event.finish_reason
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        metrics.finish_time = now()
        metrics.output_tokens = len(token_ids)

        return GenerationResult(
            request_id=request.request_id,
            prompt=request.prompt,
            text="".join(pieces),
            token_ids=token_ids,
            finish_reason=finish_reason,  # type: ignore[arg-type]
            metrics=metrics,
            error=error,
        )

    async def __aenter__(self) -> InferenceBackend:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()


BackendFactory = Callable[["AppConfig"], InferenceBackend]

_REGISTRY: dict[str, BackendFactory] = {}

#: Module that registers each backend name. Imported on demand so a laptop
#: without vLLM installed can still use every other backend.
_BACKEND_MODULES = {
    "hf": "inferboost.backends.hf_baseline",
    "torch": "inferboost.backends.torch_backend",
    "vllm": "inferboost.backends.vllm_backend",
    "trt": "inferboost.backends.trt_backend",
}


def register_backend(name: str) -> Callable[[BackendFactory], BackendFactory]:
    """Register a backend factory under a config-visible name."""

    def decorator(factory: BackendFactory) -> BackendFactory:
        _REGISTRY[name] = factory
        return factory

    return decorator


def create_backend(config: AppConfig, name: str | None = None) -> InferenceBackend:
    """Instantiate the backend named by the config."""
    backend_name = name or config.backend

    if backend_name not in _REGISTRY and backend_name in _BACKEND_MODULES:
        # Imported for its side effect: each module registers itself.
        importlib.import_module(_BACKEND_MODULES[backend_name])

    if backend_name not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY)) or "none loaded"
        raise KeyError(f"unknown backend {backend_name!r}; registered: {known}")

    return _REGISTRY[backend_name](config)
