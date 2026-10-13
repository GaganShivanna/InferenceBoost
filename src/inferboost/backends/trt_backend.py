"""TensorRT-LLM backend (M10).

Loads TensorRT-LLM's high-level ``LLM`` API when the extra is installed and
either a pre-built engine (``INFERBOOST_TRT_ENGINE``) or an explicit build
(``INFERBOOST_TRT_BUILD=1``) is provided. The Colab notebook sets the latter
so a T4 can compile Qwen2.5-0.5B and produce a real column. If the wheel is
missing or the build fails, the harness records
:class:`~inferboost.backends.base.BackendUnavailableError` instead of crashing.

The path that always runs without TensorRT-LLM is the Triton Python backend in
``deploy/triton``, which serves our torch engine behind Triton's HTTP API.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import logging
import os
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from inferboost.backends.base import (
    BackendUnavailableError,
    InferenceBackend,
    filter_callable_kwargs,
    register_backend,
)
from inferboost.backends.hf_baseline import _LoopLocks
from inferboost.config import AppConfig
from inferboost.device import detect, dtype_name, resolve_dtype
from inferboost.types import FinishReason, GenerationRequest, SamplingParams, TokenEvent, now

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


_UNAVAILABLE = (
    "TensorRT-LLM is not installed. pip install tensorrt-llm (NVIDIA index), "
    "then set INFERBOOST_TRT_ENGINE to a built engine directory or "
    "INFERBOOST_TRT_BUILD=1 to compile from the HuggingFace name."
)


def _llm_class() -> Any:
    errors: list[BaseException] = []
    for module_name in ("tensorrt_llm.llmapi", "tensorrt_llm"):
        try:
            module = importlib.import_module(module_name)
            cls = getattr(module, "LLM", None)
            if cls is not None:
                return cls
        except Exception as exc:
            errors.append(exc)
    raise BackendUnavailableError(_UNAVAILABLE) from (errors[-1] if errors else None)


def _sampling_class() -> Any:
    for module_name in ("tensorrt_llm.llmapi", "tensorrt_llm"):
        try:
            module = importlib.import_module(module_name)
            cls = getattr(module, "SamplingParams", None)
            if cls is not None:
                return cls
        except Exception:
            continue
    raise BackendUnavailableError("TensorRT-LLM SamplingParams is missing from the install")


def _trt_sampling(params: SamplingParams) -> Any:
    cls = _sampling_class()
    kwargs: dict[str, Any] = {
        "max_tokens": params.max_tokens,
        "max_new_tokens": params.max_tokens,
        "temperature": max(params.temperature, 0.0),
        "top_p": params.top_p,
        "ignore_eos": params.ignore_eos,
        "seed": params.seed,
        "top_k": params.top_k if params.top_k > 0 else None,
        "repetition_penalty": params.repetition_penalty,
        "stop": list(params.stop) or None,
    }
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    return cls(**filter_callable_kwargs(cls, kwargs))


@register_backend("trt")
class TensorRTLLMBackend(InferenceBackend):
    """TensorRT-LLM ``LLM`` behind the common streaming protocol."""

    name = "trt"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.caps = detect(config.device)
        self._llm: Any | None = None
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._started = False
        self._locks = _LoopLocks()

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        if self._tokenizer is None:
            raise RuntimeError(
                "backend used before start(); call start() or use it as a context manager"
            )
        return self._tokenizer

    async def start(self) -> None:
        async with self._locks.get("start"):
            if self._started:
                return
            if self.caps.kind != "cuda":
                raise BackendUnavailableError(
                    f"TensorRT-LLM needs CUDA; this machine resolved to {self.caps.kind}"
                )
            try:
                llm_cls = _llm_class()
            except BackendUnavailableError:
                raise
            except Exception as exc:
                raise BackendUnavailableError(_UNAVAILABLE) from exc

            engine_dir = os.environ.get("INFERBOOST_TRT_ENGINE")
            allow_build = os.environ.get("INFERBOOST_TRT_BUILD", "").lower() in {"1", "true", "yes"}
            if not engine_dir and not allow_build:
                raise BackendUnavailableError(
                    "tensorrt_llm is installed but INFERBOOST_TRT_ENGINE is unset; "
                    "point it at a built engine directory, or set INFERBOOST_TRT_BUILD=1 "
                    "to compile from the HuggingFace checkpoint (slow, GPU-specific)"
                )
            model = engine_dir or self.config.model.name
            dtype = dtype_name(resolve_dtype(self.config.model.dtype, self.caps))
            kwargs: dict[str, Any] = {
                "model": model,
                "tokenizer": self.config.model.tokenizer or self.config.model.name,
                "dtype": dtype,
                "max_seq_len": self.config.model.max_model_len,
                "max_batch_size": self.config.scheduler.max_num_seqs,
                "trust_remote_code": self.config.model.trust_remote_code,
            }
            try:
                llm = await asyncio.to_thread(self._construct, llm_cls, kwargs)
            except Exception as exc:
                raise BackendUnavailableError(
                    f"TensorRT-LLM failed to load {model!r}: {exc}"
                ) from exc

            self._llm = llm
            self._tokenizer = await asyncio.to_thread(self._load_tokenizer)
            self._started = True
            logger.info("TensorRT-LLM ready from %s on %s", model, self.caps.describe())

    @staticmethod
    def _construct(llm_cls: Any, kwargs: dict[str, Any]) -> Any:
        filtered = filter_callable_kwargs(llm_cls, kwargs)
        try:
            return llm_cls(**filtered)
        except TypeError:
            return llm_cls(kwargs["model"])

    def _load_tokenizer(self) -> PreTrainedTokenizerBase:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            self.config.model.tokenizer or self.config.model.name,
            revision=self.config.model.revision,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        return tok

    async def stop(self) -> None:
        async with self._locks.get("start"):
            llm, self._llm = self._llm, None
            self._tokenizer = None
            self._started = False
            if llm is None:
                return
            shutdown = getattr(llm, "shutdown", None)
            if callable(shutdown):
                result = shutdown()
                if asyncio.iscoroutine(result):
                    await result

    async def generate_stream(self, request: GenerationRequest) -> AsyncIterator[TokenEvent]:
        await self.start()
        llm = self._llm
        assert llm is not None
        prompt = self._prompt_text(request)
        sampling = _trt_sampling(request.sampling)
        emitted = 0
        text_so_far = ""
        async for completion in self._stream(llm, prompt, sampling):
            ids, text, raw_finish = completion
            timestamp = now()
            for offset, token_id in enumerate(ids[emitted:]):
                index = emitted + offset
                piece = text[len(text_so_far) :] if index == len(ids) - 1 else ""
                if index == len(ids) - 1:
                    text_so_far = text
                finish: FinishReason | None = None
                if raw_finish and index == len(ids) - 1:
                    finish = "length" if str(raw_finish) == "length" else "eos"
                    if request.sampling.ignore_eos and finish == "eos":
                        finish = "length"
                yield TokenEvent(
                    request_id=request.request_id,
                    index=index,
                    token_id=int(token_id),
                    text=piece,
                    timestamp=timestamp,
                    finish_reason=finish,
                )
            emitted = len(ids)

    def _prompt_text(self, request: GenerationRequest) -> str:
        if request.prompt_token_ids is None:
            return request.prompt
        decoded = self.tokenizer.decode(list(request.prompt_token_ids), skip_special_tokens=False)
        return decoded if isinstance(decoded, str) else "".join(decoded)

    async def _stream(
        self, llm: Any, prompt: str, sampling: Any
    ) -> AsyncIterator[tuple[list[int], str, Any]]:
        """Yield ``(token_ids, text, finish_reason)`` as TensorRT-LLM produces them."""
        generate_async = getattr(llm, "generate_async", None)
        if callable(generate_async):
            try:
                stream = generate_async(prompt, sampling, streaming=True)
            except TypeError:
                stream = generate_async(prompt, sampling)
            if inspect.isawaitable(stream):
                stream = await stream
            if hasattr(stream, "__aiter__"):
                async for chunk in stream:
                    yield self._parse_output(chunk)
                return
            if inspect.isgenerator(stream):

                def _consume() -> list[Any]:
                    return list(stream)

                for chunk in await asyncio.to_thread(_consume):
                    yield self._parse_output(chunk)
                return

        results = await asyncio.to_thread(llm.generate, [prompt], sampling)
        yield self._parse_output(results[0] if results else None)

    def _parse_output(self, result: Any) -> tuple[list[int], str, Any]:
        if result is None:
            return [], "", "length"
        completion = result.outputs[0] if hasattr(result, "outputs") else result
        raw_ids = getattr(completion, "token_ids", getattr(completion, "output_ids", []))
        ids = [int(t) for t in list(raw_ids)]
        raw_text = getattr(completion, "text", None)
        if not raw_text:
            decoded = self.tokenizer.decode(ids, skip_special_tokens=True)
            raw_text = decoded if isinstance(decoded, str) else "".join(decoded)
        text = raw_text if isinstance(raw_text, str) else "".join(raw_text)
        return ids, text, getattr(completion, "finish_reason", None)
