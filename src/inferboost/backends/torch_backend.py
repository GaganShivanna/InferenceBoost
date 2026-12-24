"""Our engine behind the common backend protocol.

A thin adapter: model loading and lifecycle live here, everything about
producing tokens lives in :mod:`inferboost.engine`. The benchmark harness
therefore drives this backend exactly as it drives the HF reference.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

import torch

from inferboost.backends.base import InferenceBackend, register_backend
from inferboost.backends.hf_baseline import _LoopLocks
from inferboost.config import AppConfig
from inferboost.device import detect, synchronize
from inferboost.engine.engine import AsyncLLMEngine, LLMEngine
from inferboost.models.loader import load_model
from inferboost.types import GenerationRequest, SamplingParams, TokenEvent

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


@register_backend("torch")
class TorchEngineBackend(InferenceBackend):
    """Continuous-batching engine over our own KV cache."""

    name = "torch"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.caps = detect(config.device)
        self._engine: AsyncLLMEngine | None = None
        self._locks = _LoopLocks()

    @property
    def engine(self) -> LLMEngine:
        return self._require().engine

    def _require(self) -> AsyncLLMEngine:
        if self._engine is None:
            raise RuntimeError(
                "backend used before start(); call start() or use it as a context manager"
            )
        return self._engine

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self.engine.model.tokenizer

    async def start(self) -> None:
        async with self._locks.get("start"):
            if self._engine is not None:
                return
            core = await asyncio.to_thread(self._build)
            self._engine = AsyncLLMEngine(core)

    def _build(self) -> LLMEngine:
        model = load_model(self.config, self.caps)
        core = LLMEngine(self.config, model)
        core.runner.precapture_graphs(
            min(self.config.scheduler.max_num_seqs, core.kv_cache.num_slots)
        )
        # Pay for lazy context creation, kernel selection and allocator
        # growth here rather than in the first measured request.
        core.generate_sync(
            [GenerationRequest(prompt="warmup", sampling=SamplingParams(max_tokens=2))]
        )
        synchronize(self.caps)
        logger.debug("warmup complete for %s", model.describe())
        return core

    async def stop(self) -> None:
        async with self._locks.get("start"):
            if self._engine is None:
                return
            engine, self._engine = self._engine, None
            await engine.shutdown()
            if self.caps.kind == "cuda":
                torch.cuda.empty_cache()

    async def generate_stream(self, request: GenerationRequest) -> AsyncIterator[TokenEvent]:
        await self.start()
        async for event in self._require().generate(request):
            yield event
