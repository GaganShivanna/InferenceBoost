"""The step loop.

:class:`LLMEngine` is synchronous: each :meth:`LLMEngine.step` asks the
:class:`~inferboost.engine.scheduler.Scheduler` what to run, prefills newly
admitted sequences one at a time, advances every other running sequence in a
single batched decode forward, samples, and turns the new tokens into
:class:`~inferboost.types.TokenEvent`\\ s. Keeping it synchronous makes it
testable without an event loop and lets it run in a worker thread, so a
forward pass never blocks the asyncio loop that is accepting requests.

:class:`AsyncLLMEngine` owns that worker: a background task that calls
``step`` whenever there is work and fans the events out to one queue per
request.

Streaming conventions (every generated token is emitted, EOS included; text
is the delta of a full ``skip_special_tokens`` decode; the final event carries
``eos``/``stop``/``length``) deliberately mirror the HF reference backend, so
parity tests compare like with like.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import threading
from collections.abc import AsyncIterator, Iterable
from typing import cast

import torch

from inferboost.config import AppConfig
from inferboost.engine.kv_cache import build_kv_cache
from inferboost.engine.runner import KVStore, ModelRunner
from inferboost.engine.sampler import Sampler, make_generator
from inferboost.engine.scheduler import Scheduler
from inferboost.engine.types import SequenceState, StepOutput
from inferboost.models.loader import LoadedModel
from inferboost.types import FinishReason, GenerationRequest, TokenEvent, now

logger = logging.getLogger(__name__)


class LLMEngine:
    """Engine core: one call to :meth:`step` is one scheduling iteration.

    Thread-safety contract: :meth:`add_request` and :meth:`abort` may be
    called from any thread at any time; :meth:`step` and :meth:`fail_all`
    must not run concurrently with each other (a lock enforces it).
    """

    def __init__(self, config: AppConfig, model: LoadedModel) -> None:
        self.config = config
        self.model = model
        self.kv_cache = build_kv_cache(
            config, model.architecture, model.dtype, model.caps, model.max_model_len
        )
        graphs = config.optim.cuda_graphs and not config.optim.compile
        if config.optim.cuda_graphs and config.optim.compile:
            logger.warning(
                "cuda_graphs ignored because torch.compile is on "
                "(reduce-overhead already captures graphs)"
            )
        self.runner = ModelRunner(
            model,
            cast(KVStore, self.kv_cache),
            cuda_graphs=graphs,
            inplace_kv=config.optim.inplace_kv,
        )
        self.sampler = Sampler()
        self.scheduler = Scheduler(config.scheduler, self.kv_cache)
        self.eos_token_ids = frozenset(model.eos_token_ids)
        self._seed_rng = random.Random(config.seed)
        self._seed_lock = threading.Lock()
        self._step_lock = threading.Lock()

    # -- request intake -------------------------------------------------

    def add_request(self, request: GenerationRequest) -> SequenceState:
        """Queue a request.

        Raises :class:`~inferboost.engine.scheduler.QueueFullError` when the
        admission queue is full, and ``ValueError`` for a prompt that can
        never fit.
        """
        seq = self._make_sequence(request)
        self.scheduler.add(seq)
        return seq

    def _make_sequence(self, request: GenerationRequest) -> SequenceState:
        if request.prompt_token_ids is not None:
            prompt_ids = list(request.prompt_token_ids)
        else:
            prompt_ids = self.model.encode(request.prompt)
        if not prompt_ids:
            raise ValueError("prompt is empty after tokenisation")
        if len(prompt_ids) >= self.kv_cache.max_model_len:
            raise ValueError(
                f"prompt has {len(prompt_ids)} tokens; max_model_len is "
                f"{self.kv_cache.max_model_len} and at least one must remain for output"
            )

        generator: torch.Generator | None = None
        sampling = request.sampling
        if not sampling.is_greedy:
            # Unseeded requests still get a private stream, seeded from the
            # engine's RNG, so a whole run is reproducible from config.seed.
            seed = sampling.seed
            if seed is None:
                with self._seed_lock:
                    seed = self._seed_rng.getrandbits(63)
            generator = make_generator(seed, self.model.device)
        return SequenceState(request=request, prompt_token_ids=prompt_ids, generator=generator)

    def abort(self, request_id: str) -> None:
        """Cancel a request. Takes effect at the start of the next step."""
        self.scheduler.abort(request_id)

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    @property
    def num_running(self) -> int:
        return self.scheduler.num_running

    @property
    def num_waiting(self) -> int:
        return self.scheduler.num_waiting

    # -- the iteration --------------------------------------------------

    def step(self) -> StepOutput:
        with self._step_lock:
            started = now()
            plan = self.scheduler.schedule()
            output = StepOutput(finished=list(plan.finished), num_preempted=len(plan.preempted))
            prefills, decodes = plan.prefills, plan.decodes

            # Prefill is one sequence per forward unless optim.batched_prefill
            # packs them. Decode is where batching always pays: every running
            # sequence shares one pass.
            logits_parts: list[torch.Tensor] = []
            if prefills and self.config.optim.batched_prefill and len(prefills) > 1:
                prefill_slots: list[int] = []
                for seq in prefills:
                    assert seq.slot is not None
                    prefill_slots.append(seq.slot)
                logits_parts.append(
                    self.runner.prefill_batch(prefill_slots, [s.all_token_ids for s in prefills])
                )
            else:
                for seq in prefills:
                    assert seq.slot is not None
                    logits_parts.append(
                        self.runner.prefill(seq.slot, seq.all_token_ids).unsqueeze(0)
                    )
            if decodes:
                slots: list[int] = []
                for seq in decodes:
                    assert seq.slot is not None
                    slots.append(seq.slot)
                logits_parts.append(self.runner.decode(slots, [s.last_token_id for s in decodes]))

            batch = prefills + decodes
            if batch:
                tokens = self.sampler(
                    torch.cat(logits_parts, dim=0),
                    [s.request.sampling for s in batch],
                    [s.generator for s in batch],
                    [s.all_token_ids for s in batch],
                )
                # The sampler's host transfer synchronised the device, so the
                # tokens genuinely exist now.
                timestamp = now()
                for seq, token_id in zip(batch, tokens, strict=True):
                    output.events.append(self._append_token(seq, token_id, timestamp, output))

            output.num_prefill_seqs = len(prefills)
            output.num_prefill_tokens = sum(s.num_tokens - 1 for s in prefills)
            output.num_decode_seqs = len(decodes)
            output.duration_s = now() - started
            return output

    def _append_token(
        self, seq: SequenceState, token_id: int, timestamp: float, output: StepOutput
    ) -> TokenEvent:
        previous_text = seq.text
        # Incremental decode with a short lookback so multi-byte tokens stay
        # intact without re-decoding the whole output on every step. This must
        # run before the append: decode_delta wants the ids *without* the new
        # token, and output_token_ids is one live list, not a snapshot.
        delta = self.model.decode_delta(seq.output_token_ids, token_id, previous_text)
        seq.output_token_ids.append(token_id)
        seq.token_times.append(timestamp)
        if seq.first_token_time is None:
            seq.first_token_time = timestamp

        seq.text = previous_text + delta

        sampling = seq.request.sampling
        reason: FinishReason | None = None
        if token_id in self.eos_token_ids and not sampling.ignore_eos:
            reason = "eos"
        elif any(s and s in seq.text for s in sampling.stop):
            reason = "stop"
        elif (
            len(seq.output_token_ids) >= sampling.max_tokens
            or seq.num_tokens >= self.kv_cache.max_model_len
        ):
            reason = "length"

        if reason is not None:
            self.scheduler.finish(seq, reason)
            output.finished.append(seq)

        return TokenEvent(
            request_id=seq.request_id,
            index=len(seq.output_token_ids) - 1,
            token_id=token_id,
            text=delta,
            timestamp=timestamp,
            finish_reason=reason,
        )

    def fail_all(self) -> list[SequenceState]:
        """Finish every in-flight sequence with ``error`` after a failed step.

        A step that raised may have left cache lengths half-updated, so the
        only safe recovery is to drop every sequence and free every slot.
        """
        with self._step_lock:
            return self.scheduler.fail_all("error")

    # -- synchronous convenience ---------------------------------------

    def generate_sync(self, requests: Iterable[GenerationRequest]) -> dict[str, list[TokenEvent]]:
        """Run requests to completion on the calling thread. For warmup and tests."""
        streams: dict[str, list[TokenEvent]] = {}
        for request in requests:
            self.add_request(request)
            streams[request.request_id] = []
        while self.has_work():
            for event in self.step().events:
                streams[event.request_id].append(event)
        return streams


class AsyncLLMEngine:
    """Runs :meth:`LLMEngine.step` in a worker thread and streams per-request events.

    The background task and the per-request queues belong to the event loop
    that created them. A backend may outlive a loop (a test suite with one
    loop per module, a restarted server), so the task is re-created lazily
    whenever it is used from a different loop.
    """

    def __init__(self, engine: LLMEngine) -> None:
        self.engine = engine
        self._streams: dict[str, asyncio.Queue[TokenEvent | BaseException]] = {}
        self._task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None

    def _ensure_running(self) -> asyncio.Event:
        loop = asyncio.get_running_loop()
        if self._task is None or self._task.done() or self._loop is not loop or self._wake is None:
            self._loop = loop
            self._wake = asyncio.Event()
            self._task = loop.create_task(self._run(), name="inferboost-engine-loop")
        return self._wake

    async def _run(self) -> None:
        wake = self._wake
        assert wake is not None
        while True:
            if not self.engine.has_work():
                wake.clear()
                if not self.engine.has_work():
                    await wake.wait()
                continue
            try:
                output = await asyncio.to_thread(self.engine.step)
            except Exception as exc:
                logger.exception("engine step failed; failing all in-flight requests")
                for seq in await asyncio.to_thread(self.engine.fail_all):
                    self._deliver(seq.request_id, exc)
                continue
            for event in output.events:
                self._deliver(event.request_id, event)

    def _deliver(self, request_id: str, item: TokenEvent | BaseException) -> None:
        queue = self._streams.get(request_id)
        # A missing queue means the consumer already left; the abort it
        # issued on the way out will reach the engine on the next step.
        if queue is not None:
            queue.put_nowait(item)

    async def generate(self, request: GenerationRequest) -> AsyncIterator[TokenEvent]:
        wake = self._ensure_running()
        queue: asyncio.Queue[TokenEvent | BaseException] = asyncio.Queue()
        if request.request_id in self._streams:
            raise ValueError(f"request id {request.request_id!r} is already streaming")
        seq = self.engine.add_request(request)
        self._streams[request.request_id] = queue
        wake.set()

        try:
            while True:
                item = await queue.get()
                if isinstance(item, BaseException):
                    raise item
                yield item
                if item.finish_reason is not None:
                    return
        finally:
            self._streams.pop(request.request_id, None)
            if not seq.is_finished:
                # The consumer left early (disconnect, aclose, cancellation):
                # free the slot rather than generating into the void.
                self.engine.abort(request.request_id)
                wake.set()

    async def shutdown(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            if task.get_loop() is asyncio.get_running_loop():
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        # A step may still be running in its worker thread; wait it out so
        # the caller can safely drop the model afterwards.
        cancelled = await asyncio.to_thread(self.engine.fail_all)
        for seq in cancelled:
            self._deliver(seq.request_id, RuntimeError("engine shut down"))
