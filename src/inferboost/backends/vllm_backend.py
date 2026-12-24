"""vLLM comparison backend (M9).

This is not a wrap of our engine. It starts a real vLLM ``AsyncLLMEngine`` on
the same model, max length, batch limits and greedy / ``ignore_eos`` decoding
as the PyTorch server, then streams tokens through the common
:class:`~inferboost.backends.base.InferenceBackend` protocol so
``m9_vllm_colab`` measures both with one load generator.

The ``vllm`` import happens in :meth:`start`. A laptop without the extra still
resolves the backend name and gets
:class:`~inferboost.backends.base.BackendUnavailableError` instead of an import
error at config load.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, cast

from inferboost.backends.base import (
    BackendUnavailableError,
    InferenceBackend,
    filter_callable_kwargs,
    register_backend,
)
from inferboost.backends.hf_baseline import _LoopLocks
from inferboost.config import AppConfig
from inferboost.device import DeviceCapabilities, detect, dtype_name, resolve_dtype
from inferboost.types import FinishReason, GenerationRequest, SamplingParams, TokenEvent, now

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def engine_kwargs(config: AppConfig, caps: DeviceCapabilities) -> dict[str, Any]:
    """vLLM constructor fields matched to our engine config.

    Same checkpoint, context length, GPU memory fraction and in-flight batch
    as the torch column. Pre-Ampere GPUs (T4, sm_75) force eager mode so
    vLLM's CUDA-graph capture does not OOM a 16 GB card and abort the compare.

    ``vllm.tuned`` drops the batching and caching limits and lets vLLM choose,
    which is how it would really be deployed. Chunked prefill is left at vLLM's
    default in both modes: vLLM warns that disabling it on generative models can
    crash or corrupt output.
    """
    dtype = dtype_name(resolve_dtype(config.model.dtype, caps))
    kwargs: dict[str, Any] = {
        "model": config.model.name,
        "tokenizer": config.model.tokenizer or config.model.name,
        "revision": config.model.revision,
        "dtype": dtype,
        "max_model_len": config.model.max_model_len,
        "gpu_memory_utilization": config.cache.memory_fraction,
        "trust_remote_code": config.model.trust_remote_code,
        "disable_log_stats": True,
        "disable_log_requests": True,
    }
    if not config.vllm.tuned:
        kwargs["max_num_seqs"] = config.scheduler.max_num_seqs
        kwargs["max_num_batched_tokens"] = config.scheduler.max_num_batched_tokens
        kwargs["enable_prefix_caching"] = False
    cap = caps.compute_capability
    if cap is not None and cap < (8, 0):
        kwargs["enforce_eager"] = True
    return kwargs


def sampling_kwargs(params: SamplingParams) -> dict[str, Any]:
    """Map our sampling onto vLLM's.

    ``ignore_eos`` alone pins the output length to ``max_tokens``. Do not add
    ``min_tokens``: it makes vLLM mask stop tokens out of the logits on every
    step, which is extra work our engine does not do and changes which token
    greedy decoding picks.
    """
    kwargs: dict[str, Any] = {
        "max_tokens": params.max_tokens,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "ignore_eos": params.ignore_eos,
        "stop": list(params.stop) or None,
        "seed": params.seed,
        "n": 1,
        "detokenize": True,
    }
    if params.is_greedy:
        kwargs["temperature"] = 0.0
        kwargs["top_p"] = 1.0
    if params.top_k > 0:
        kwargs["top_k"] = params.top_k
    if params.repetition_penalty != 1.0:
        kwargs["repetition_penalty"] = params.repetition_penalty
    return {key: value for key, value in kwargs.items() if value is not None}


def _vllm_sampling(params: SamplingParams) -> Any:
    from vllm.sampling_params import SamplingParams as VLLMSamplingParams

    return VLLMSamplingParams(**filter_callable_kwargs(VLLMSamplingParams, sampling_kwargs(params)))


def _build_async_engine(args: Any) -> Any:
    """Construct whichever async engine this vLLM wheel still ships."""
    try:
        from vllm import AsyncLLMEngine
    except ImportError:
        from vllm.engine.async_llm_engine import AsyncLLMEngine  # type: ignore[no-redef]

    if hasattr(AsyncLLMEngine, "from_engine_args"):
        return AsyncLLMEngine.from_engine_args(args)
    try:
        from vllm.v1.engine.async_llm import AsyncLLM

        return AsyncLLM.from_engine_args(args)
    except Exception as exc:
        raise BackendUnavailableError(
            f"vLLM is installed but no async engine constructor worked: {exc}"
        ) from exc


@register_backend("vllm")
class VLLMBackend(InferenceBackend):
    """vLLM behind the same streaming protocol as the PyTorch engine."""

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
                from vllm import AsyncEngineArgs
            except ImportError:
                try:
                    from vllm.engine.arg_utils import AsyncEngineArgs
                except ImportError as inner:
                    raise BackendUnavailableError(
                        "vLLM is not installed; pip install 'inferboost[vllm]'"
                    ) from inner

            kwargs = engine_kwargs(self.config, self.caps)
            args = AsyncEngineArgs(**filter_callable_kwargs(AsyncEngineArgs, kwargs))
            try:
                engine = await asyncio.to_thread(_build_async_engine, args)
            except BackendUnavailableError:
                raise
            except Exception as exc:
                raise BackendUnavailableError(f"vLLM failed to start: {exc}") from exc
            self._engine = engine
            self._tokenizer = self._resolve_tokenizer(engine)
            await self._warmup()
            logger.info(
                "vLLM ready on %s dtype=%s max_len=%d",
                self.caps.describe(),
                kwargs.get("dtype"),
                self.config.model.max_model_len,
            )

    def _resolve_tokenizer(self, engine: Any) -> PreTrainedTokenizerBase:
        getter = getattr(engine, "get_tokenizer", None)
        if callable(getter):
            tok = getter()
            if _looks_like_tokenizer(tok):
                return cast("PreTrainedTokenizerBase", tok)
        inner = getattr(engine, "engine", None)
        for obj in (inner, getattr(inner, "tokenizer", None), engine):
            tok = getattr(obj, "tokenizer", None) if obj is not None else None
            if _looks_like_tokenizer(tok):
                return cast("PreTrainedTokenizerBase", tok)
        return self._load_hf_tokenizer()

    def _load_hf_tokenizer(self) -> PreTrainedTokenizerBase:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            self.config.model.tokenizer or self.config.model.name,
            revision=self.config.model.revision,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        return tok

    async def _warmup(self) -> None:
        """Pay vLLM compile / CUDA context before the first measured request."""
        engine = self._require()
        sampling = _vllm_sampling(SamplingParams(max_tokens=2, ignore_eos=True))
        prompt = self._prompt(
            GenerationRequest(prompt="warmup", sampling=SamplingParams(max_tokens=2))
        )
        stream = engine.generate(prompt, sampling, "inferboost-vllm-warmup")
        async for _ in stream:
            pass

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
            ids = [int(t) for t in list(completion.token_ids)]
            timestamp = now()
            decoded = getattr(completion, "text", None)
            if not decoded:
                raw = self.tokenizer.decode(ids, skip_special_tokens=True)
                decoded = raw if isinstance(raw, str) else "".join(raw)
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
                    token_id=token_id,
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


def _looks_like_tokenizer(tok: Any) -> bool:
    return tok is not None and callable(getattr(tok, "decode", None))
