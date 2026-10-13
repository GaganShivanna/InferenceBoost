"""vLLM: the production engine we compare against on an identical workload (M9).

Installed as an extra (``inferboost[vllm]``). Construction is cheap; the
``vllm`` import and engine build happen in :meth:`start`, so a laptop without
the extra can still resolve the backend name and get a clean
:class:`~inferboost.backends.base.BackendUnavailableError` instead of an import
error at config load.
"""

from __future__ import annotations

import asyncio
import logging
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


def _vllm_sampling(params: SamplingParams) -> Any:
    from vllm.sampling_params import SamplingParams as VLLMSamplingParams

    kwargs: dict[str, Any] = {
        "max_tokens": params.max_tokens,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "ignore_eos": params.ignore_eos,
        "stop": list(params.stop) or None,
        "seed": params.seed,
    }
    if params.top_k > 0:
        kwargs["top_k"] = params.top_k
    if params.repetition_penalty != 1.0:
        kwargs["repetition_penalty"] = params.repetition_penalty
    return VLLMSamplingParams(**filter_callable_kwargs(VLLMSamplingParams, kwargs))


@register_backend("vllm")
class VLLMBackend(InferenceBackend):
    """Async vLLM engine behind the common streaming protocol."""

    name = "vllm"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.caps = detect(config.device)
        self._engine: Any | None = None
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._locks = _LoopLocks()

    def _require(self) -> Any:
        if self._engine is None:
            raise RuntimeError(
                "backend used before start(); call start() or use it as a context manager"
            )
        return self._engine

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        if self._tokenizer is None:
            raise RuntimeError(
                "backend used before start(); call start() or use it as a context manager"
            )
        return self._tokenizer

    async def start(self) -> None:
        async with self._locks.get("start"):
            if self._engine is not None:
                return
            if self.caps.kind != "cuda":
                raise BackendUnavailableError(
                    f"vLLM needs CUDA; this machine resolved to {self.caps.kind}"
                )
            try:
                from vllm import AsyncEngineArgs, AsyncLLMEngine
            except ImportError as exc:
                raise BackendUnavailableError(
                    "vLLM is not installed; pip install 'inferboost[vllm]'"
                ) from exc

            dtype = dtype_name(resolve_dtype(self.config.model.dtype, self.caps))
            kwargs: dict[str, Any] = {
                "model": self.config.model.name,
                "tokenizer": self.config.model.tokenizer or self.config.model.name,
                "revision": self.config.model.revision,
                "dtype": dtype,
                "max_model_len": self.config.model.max_model_len,
                "gpu_memory_utilization": self.config.cache.memory_fraction,
                "trust_remote_code": self.config.model.trust_remote_code,
                "disable_log_stats": True,
                "max_num_seqs": self.config.scheduler.max_num_seqs,
                "max_num_batched_tokens": self.config.scheduler.max_num_batched_tokens,
            }
            # vLLM CUDA graphs on Turing (T4, sm_75) often OOM a 16 GB card
            # during capture; eager is the comparison that actually finishes.
            cap = self.caps.compute_capability
            if cap is not None and cap < (8, 0):
                kwargs["enforce_eager"] = True
            args = AsyncEngineArgs(**filter_callable_kwargs(AsyncEngineArgs, kwargs))
            engine = await asyncio.to_thread(AsyncLLMEngine.from_engine_args, args)
            self._engine = engine
            self._tokenizer = await asyncio.to_thread(self._load_tokenizer)
            logger.info("vLLM engine ready on %s dtype=%s", self.caps.describe(), dtype)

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
            engine, self._engine = self._engine, None
            self._tokenizer = None
            if engine is None:
                return
            shutdown = getattr(engine, "shutdown", None)
            if callable(shutdown):
                result = shutdown()
                if asyncio.iscoroutine(result):
                    await result

    async def generate_stream(self, request: GenerationRequest) -> AsyncIterator[TokenEvent]:
        await self.start()
        engine = self._require()
        prompt = self._prompt(request)
        sampling = _vllm_sampling(request.sampling)
        stream = engine.generate(prompt, sampling, request.request_id)
        emitted = 0
        text_so_far = ""
        async for output in stream:
            completion = output.outputs[0]
            ids = list(completion.token_ids)
            timestamp = now()
            decoded = self.tokenizer.decode(ids, skip_special_tokens=True)
            full_text = decoded if isinstance(decoded, str) else "".join(decoded)
            for offset, token_id in enumerate(ids[emitted:]):
                index = emitted + offset
                piece = full_text[len(text_so_far) :] if index == len(ids) - 1 else ""
                if index == len(ids) - 1:
                    text_so_far = full_text
                finish: FinishReason | None = None
                if completion.finish_reason and index == len(ids) - 1:
                    finish = "length" if completion.finish_reason == "length" else "eos"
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

    def _prompt(self, request: GenerationRequest) -> Any:
        if request.prompt_token_ids is not None:
            try:
                from vllm.inputs import TokensPrompt

                return TokensPrompt(prompt_token_ids=list(request.prompt_token_ids))
            except ImportError:
                return {"prompt_token_ids": list(request.prompt_token_ids)}
        return request.prompt
