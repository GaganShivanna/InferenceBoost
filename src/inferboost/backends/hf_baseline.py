"""Stock HuggingFace ``generate()``: the "before" number and the correctness oracle.

Two jobs, and they pull in opposite directions.

As a *baseline* it must be honestly unoptimised. Requests are serialised
behind a lock, because ``generate()`` has no continuous batching and pretending
otherwise would flatter the comparison. Concurrency therefore shows up as
queueing delay inside TTFT, which is exactly the pathology M5 sets out to fix.

As an *oracle* it must be exactly reproducible, because M4 asserts our engine
emits the identical token sequence. So decoding is greedy by default and the
sampling path is explicitly seeded.

Do not tune this file. Its value comes from being the unmodified starting point.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import torch
from transformers.generation.streamers import BaseStreamer

from inferboost.backends.base import InferenceBackend, register_backend
from inferboost.config import AppConfig
from inferboost.device import detect, synchronize
from inferboost.models.loader import LoadedModel, load_model
from inferboost.types import FinishReason, GenerationRequest, TokenEvent, now

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

#: Sentinel pushed onto the token queue when generation finishes.
_DONE = object()


class _LoopLocks:
    """Async locks bound to the event loop that uses them.

    ``asyncio.Lock`` attaches itself to the first loop that awaits it and
    raises from any other. A backend is constructed outside a loop -- the
    config-driven factory has no loop to attach to -- and may legitimately be
    reused across loops by a test suite or a restarted server. Creating one
    lock per loop keeps mutual exclusion correct within each loop and removes
    a failure mode that surfaces as requests completing with zero tokens
    rather than as an obvious crash.
    """

    def __init__(self) -> None:
        self._locks: dict[tuple[int, str], asyncio.Lock] = {}

    def get(self, name: str) -> asyncio.Lock:
        key = (id(asyncio.get_running_loop()), name)
        lock = self._locks.get(key)
        if lock is None:
            lock = self._locks[key] = asyncio.Lock()
        return lock


class _TimestampingStreamer(BaseStreamer):
    """Captures token ids with the time they became available on the host.

    ``generate()`` hands the streamer device tensors. Calling ``.tolist()``
    forces a device synchronisation, and only *after* that has returned is the
    token genuinely available -- so the timestamp is taken there. Stamping
    before the sync would measure how fast Python enqueues kernels, which on a
    GPU is roughly instant and completely wrong.
    """

    def __init__(self) -> None:
        self.queue: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._prompt_consumed = False

    def put(self, value: torch.Tensor) -> None:
        # The first call carries the prompt, not generated output.
        if not self._prompt_consumed:
            self._prompt_consumed = True
            return

        ids = value.flatten().tolist()  # forces device sync
        timestamp = now()
        for token_id in ids:
            self.queue.put((int(token_id), timestamp))

    def end(self) -> None:
        self.queue.put(_DONE)


@register_backend("hf")
class HFBaselineBackend(InferenceBackend):
    """Serialised, unbatched ``model.generate()``."""

    name = "hf"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.caps = detect(config.device)
        self._model: LoadedModel | None = None
        self._locks: _LoopLocks = _LoopLocks()

    @property
    def model(self) -> LoadedModel:
        if self._model is None:
            raise RuntimeError(
                "backend used before start(); call start() or use it as a context manager"
            )
        return self._model

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self.model.tokenizer

    async def start(self) -> None:
        async with self._locks.get("start"):
            if self._model is not None:
                return
            self._model = await asyncio.to_thread(load_model, self.config, self.caps)
            await self._warmup()

    async def stop(self) -> None:
        async with self._locks.get("start"):
            if self._model is None:
                return
            self._model = None
            if self.caps.kind == "cuda":
                torch.cuda.empty_cache()

    async def _warmup(self) -> None:
        """Run one throwaway generation.

        The first forward pass pays for lazy CUDA context creation, kernel
        autotuning and allocator growth. Leaving that in the measurement would
        put a multi-hundred-millisecond spike in the first request of every
        benchmark and corrupt the p99.
        """
        model = self.model
        inputs = model.tokenizer("warmup", return_tensors="pt").to(model.device)
        with torch.inference_mode():
            model.generate(**inputs, **model.plain_generation_kwargs(max_new_tokens=2))
        synchronize(self.caps)
        logger.debug("warmup complete for %s", model.describe())

    def _generation_kwargs(self, request: GenerationRequest) -> dict[str, Any]:
        # Everything comes from SamplingParams; the checkpoint's
        # generation_config must not add a penalty or a filter of its own.
        sampling = request.sampling
        overrides: dict[str, Any] = {
            "max_new_tokens": sampling.max_tokens,
            # HF's penalty processor rejects anything but a float.
            "repetition_penalty": float(sampling.repetition_penalty),
        }
        if not sampling.is_greedy:
            overrides |= {
                "do_sample": True,
                "temperature": sampling.temperature,
                "top_p": sampling.top_p,
                "top_k": sampling.top_k,
            }
        kwargs = self.model.plain_generation_kwargs(**overrides)
        if sampling.ignore_eos:
            kwargs["eos_token_id"] = None
        return kwargs

    async def generate_stream(self, request: GenerationRequest) -> AsyncIterator[TokenEvent]:
        await self.start()
        # One request at a time: this backend exists to show what happens
        # without a scheduler.
        async with self._locks.get("generate"):
            async for event in self._generate_locked(request):
                yield event

    async def _generate_locked(self, request: GenerationRequest) -> AsyncIterator[TokenEvent]:
        model = self.model
        sampling = request.sampling

        if sampling.seed is not None:
            torch.manual_seed(sampling.seed)

        if request.prompt_token_ids is not None:
            input_ids = torch.tensor([list(request.prompt_token_ids)], dtype=torch.long)
        else:
            input_ids = model.tokenizer(request.prompt, return_tensors="pt")["input_ids"]
        input_ids = input_ids.to(model.device)
        attention_mask = torch.ones_like(input_ids)

        streamer = _TimestampingStreamer()
        errors: list[BaseException] = []

        def run_generation() -> None:
            try:
                with torch.inference_mode():
                    model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        streamer=streamer,
                        **self._generation_kwargs(request),
                    )
            except BaseException as exc:
                errors.append(exc)
            finally:
                # Guarantee the consumer is released even if generate() threw
                # before the streamer's own end() could run.
                streamer.queue.put(_DONE)

        worker = threading.Thread(target=run_generation, name=f"hf-gen-{request.request_id}")
        worker.start()

        eos_ids = model.eos_token_ids
        emitted: list[int] = []
        text_so_far = ""
        finish_reason: FinishReason = "length"

        try:
            while True:
                item = await asyncio.to_thread(streamer.queue.get)
                if item is _DONE:
                    break

                token_id, timestamp = item
                emitted.append(token_id)

                # Decode the full sequence and emit the delta. Per-token
                # decoding would split multi-byte characters across events.
                full_text = model.decode(emitted)
                delta = full_text[len(text_so_far) :]
                text_so_far = full_text

                is_eos = token_id in eos_ids and not sampling.ignore_eos
                hit_stop = _matches_stop(text_so_far, sampling.stop)
                at_limit = len(emitted) >= sampling.max_tokens

                if is_eos:
                    finish_reason = "eos"
                elif hit_stop:
                    finish_reason = "stop"
                elif at_limit:
                    finish_reason = "length"

                terminal = is_eos or hit_stop or at_limit
                yield TokenEvent(
                    request_id=request.request_id,
                    index=len(emitted) - 1,
                    token_id=token_id,
                    text=delta,
                    timestamp=timestamp,
                    finish_reason=finish_reason if terminal else None,
                )

                if hit_stop:
                    break
        finally:
            # Join so an early exit (client disconnect, stop string) cannot
            # leave a generation thread holding the device. The queue is
            # unbounded, so the producer never blocks on put() and there is
            # nothing to drain. Joining off-loop matters: doing it inline
            # stalls every other coroutine for the length of the join.
            await asyncio.to_thread(worker.join)

        if errors:
            raise errors[0]


def _matches_stop(text: str, stop: tuple[str, ...]) -> bool:
    return any(s and s in text for s in stop)
