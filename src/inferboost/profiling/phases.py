"""Named engine phases, added from the outside.

The engine files carry no profiling code. :class:`ProfiledLLMEngine` is a
subclass that, once the base constructor has built the scheduler, runner,
sampler and KV cache, swaps each for a thin subclass (or, for the cache, a
forwarding proxy) whose methods run inside a named range. Unprofiled runs
therefore execute exactly the code they always did, and a profile measures
the same code path plus the cost of the ranges themselves (a few
microseconds each; the per-layer cache ranges are the densest).

Ranges nest. ``ib.step`` covers one :meth:`LLMEngine.step`; inside it
``ib.schedule``, ``ib.prefill`` (once per admitted sequence, or once per
batched-prefill forward), ``ib.decode``
(one per step), ``ib.sample`` and ``ib.postprocess`` (one per emitted token:
detokenise, stop checks, finish). Inside prefill/decode, ``ib.forward`` is
the model call and ``ib.cache_write`` / ``ib.cache_gather`` are the per-layer
KV scatter and history gather that :class:`SlotCacheView` routes to our
cache; ``prefill`` or ``decode`` minus ``forward`` is host-side input prep.

Every range is a ``torch.profiler.record_function`` and, when NVTX is on
(CUDA only, for Nsight Systems), also an NVTX range with the same name.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, cast

import torch

from inferboost.config import AppConfig, SchedulerConfig
from inferboost.engine.engine import LLMEngine
from inferboost.engine.runner import KVStore, ModelRunner
from inferboost.engine.sampler import Sampler
from inferboost.engine.scheduler import SchedulableCache, Scheduler, SchedulerOutput
from inferboost.engine.types import SequenceState, StepOutput
from inferboost.models.loader import LoadedModel
from inferboost.types import TokenEvent

STEP = "ib.step"
SCHEDULE = "ib.schedule"
PREFILL = "ib.prefill"
DECODE = "ib.decode"
FORWARD = "ib.forward"
CACHE_WRITE = "ib.cache_write"
CACHE_GATHER = "ib.cache_gather"
SAMPLE = "ib.sample"
POSTPROCESS = "ib.postprocess"
#: One ``generate()`` call on the HF reference backend (the contrast profile).
HF_GENERATE = "ib.hf_generate"

#: Direct children of ``ib.step``; their shares of step time are disjoint.
TOP_LEVEL_PHASES: tuple[str, ...] = (SCHEDULE, PREFILL, DECODE, SAMPLE, POSTPROCESS)
#: Nested inside prefill/decode; shares overlap with their parent.
NESTED_PHASES: tuple[str, ...] = (FORWARD, CACHE_WRITE, CACHE_GATHER)
ENGINE_PHASES: tuple[str, ...] = (STEP, *TOP_LEVEL_PHASES, *NESTED_PHASES)
PHASE_PARENT: dict[str, str] = {
    **dict.fromkeys(TOP_LEVEL_PHASES, STEP),
    **dict.fromkeys(NESTED_PHASES, f"{PREFILL}|{DECODE}"),
}


class PhaseRecorder:
    """Context-manager factory for one named range."""

    def __init__(self, *, nvtx: bool = False) -> None:
        self.nvtx = nvtx

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        with torch.profiler.record_function(name):
            if not self.nvtx:
                yield
                return
            torch.cuda.nvtx.range_push(name)
            try:
                yield
            finally:
                torch.cuda.nvtx.range_pop()


class _ProfiledScheduler(Scheduler):
    def __init__(
        self, config: SchedulerConfig, cache: SchedulableCache, phases: PhaseRecorder
    ) -> None:
        super().__init__(config, cache)
        self._phases = phases

    def schedule(self) -> SchedulerOutput:
        with self._phases(SCHEDULE):
            return super().schedule()


class _ProfiledKVCache:
    """Forwards every attribute to the real cache; times the three hot methods.

    A proxy rather than a subclass so there is exactly one set of buffers and
    one ``lengths`` list, shared with the scheduler that holds the real cache.
    """

    def __init__(self, inner: KVStore, phases: PhaseRecorder) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_phases", phases)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._inner, name, value)

    def write_prefill(self, *args: Any, **kwargs: Any) -> None:
        with self._phases(CACHE_WRITE):
            self._inner.write_prefill(*args, **kwargs)

    def write_decode(self, *args: Any, **kwargs: Any) -> None:
        with self._phases(CACHE_WRITE):
            self._inner.write_decode(*args, **kwargs)

    def read(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        with self._phases(CACHE_GATHER):
            return self._inner.read(*args, **kwargs)


class _ProfiledRunner(ModelRunner):
    def __init__(
        self,
        model: LoadedModel,
        kv_cache: KVStore,
        phases: PhaseRecorder,
        *,
        cuda_graphs: bool = False,
        inplace_kv: bool = False,
    ) -> None:
        super().__init__(
            model,
            cast(KVStore, _ProfiledKVCache(kv_cache, phases)),
            cuda_graphs=cuda_graphs,
            inplace_kv=inplace_kv,
        )
        self._phases = phases

    def _forward(self, **kwargs: Any) -> torch.Tensor:
        with self._phases(FORWARD):
            return super()._forward(**kwargs)

    def prefill(self, slot: int, token_ids: Sequence[int]) -> torch.Tensor:
        with self._phases(PREFILL):
            return super().prefill(slot, token_ids)

    def decode(self, slots: Sequence[int], token_ids: Sequence[int]) -> torch.Tensor:
        with self._phases(DECODE):
            return super().decode(slots, token_ids)

    def prefill_batch(
        self, slots: Sequence[int], token_ids_list: Sequence[Sequence[int]]
    ) -> torch.Tensor:
        with self._phases(PREFILL):
            return super().prefill_batch(slots, token_ids_list)


class _ProfiledSampler(Sampler):
    def __init__(self, phases: PhaseRecorder) -> None:
        super().__init__()
        self._phases = phases

    def __call__(self, *args: Any, **kwargs: Any) -> list[int]:
        with self._phases(SAMPLE):
            return super().__call__(*args, **kwargs)


class ProfiledLLMEngine(LLMEngine):
    """:class:`LLMEngine` with every phase inside a named range."""

    def __init__(
        self, config: AppConfig, model: LoadedModel, phases: PhaseRecorder | None = None
    ) -> None:
        super().__init__(config, model)
        self.phases = phases or PhaseRecorder()
        # The base constructor has only built these; nothing is queued yet,
        # so replacing them loses no state. The real cache stays the one the
        # scheduler and engine see; the runner gets the timing proxy.
        self.scheduler = _ProfiledScheduler(config.scheduler, self.kv_cache, self.phases)
        # Graphs and the profiler both want exclusive control of the decode
        # forward; a profile always measures the eager path.
        self.runner = _ProfiledRunner(
            model,
            cast(KVStore, self.kv_cache),
            self.phases,
            cuda_graphs=False,
            inplace_kv=config.optim.inplace_kv,
        )
        self.sampler = _ProfiledSampler(self.phases)

    def step(self) -> StepOutput:
        with self.phases(STEP):
            return super().step()

    def _append_token(
        self, seq: SequenceState, token_id: int, timestamp: float, output: StepOutput
    ) -> TokenEvent:
        with self.phases(POSTPROCESS):
            return super()._append_token(seq, token_id, timestamp, output)
