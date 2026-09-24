"""Public request and response types.

Every backend speaks these types, which is what makes the HF reference, our
own engine and vLLM interchangeable under one benchmark harness. Engine
internals (sequence state, batches) live in :mod:`inferboost.engine.types`
instead; nothing here knows how a token is produced.

Timing convention: all timestamps come from :func:`now`, a monotonic clock.
They are only ever compared within a process, never serialised as wall time.
"""

from __future__ import annotations

import itertools
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

FinishReason = Literal["length", "stop", "eos", "cancelled", "error"]


def now() -> float:
    """Monotonic timestamp in seconds.

    ``perf_counter`` rather than ``time.time`` because latency measurements
    must not be perturbed by NTP adjustments mid-benchmark.
    """
    return time.perf_counter()


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass(frozen=True)
class SamplingParams:
    """How to turn logits into a token.

    Defaults are greedy. Benchmarks compare token streams between engine
    configurations, and that comparison is only meaningful when decoding is
    deterministic unless a test explicitly asks for sampling.
    """

    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    seed: int | None = None
    stop: tuple[str, ...] = ()
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens}")
        if self.temperature < 0:
            raise ValueError(f"temperature must be non-negative, got {self.temperature}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be non-negative, got {self.top_k}")
        if not self.repetition_penalty > 0:
            raise ValueError(f"repetition_penalty must be positive, got {self.repetition_penalty}")

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0.0


@dataclass(frozen=True)
class GenerationRequest:
    """One unit of work.

    Carries either a prompt string or pre-tokenised ids. The engine prefers
    ids when present so that a benchmark can hold prompt length exactly fixed
    rather than approximately fixed, which matters when the axis under test
    *is* prompt length.
    """

    prompt: str
    sampling: SamplingParams = field(default_factory=SamplingParams)
    request_id: str = field(default_factory=new_request_id)
    prompt_token_ids: tuple[int, ...] | None = None
    arrival_time: float = field(default_factory=now)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TokenEvent:
    """A single generated token, timestamped at the moment it became available.

    The final event of a stream carries ``finish_reason``. Attaching it to the
    token rather than returning it separately means a consumer that only sees
    the stream -- the SSE client, for instance -- still learns why generation
    stopped, and every backend reports it the same way.
    """

    request_id: str
    index: int
    token_id: int
    text: str
    timestamp: float = field(default_factory=now)
    finish_reason: FinishReason | None = None


@dataclass
class RequestMetrics:
    """Per-request timing, in the vocabulary the PRD's benchmark plan uses."""

    arrival_time: float
    prompt_tokens: int = 0
    output_tokens: int = 0
    schedule_time: float | None = None
    first_token_time: float | None = None
    finish_time: float | None = None
    token_timestamps: list[float] = field(default_factory=list)

    @property
    def ttft_s(self) -> float | None:
        """Time to first token: what a user perceives as responsiveness."""
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrival_time

    @property
    def queue_s(self) -> float | None:
        """Time spent waiting for admission, before any compute happened."""
        if self.schedule_time is None:
            return None
        return self.schedule_time - self.arrival_time

    @property
    def e2e_s(self) -> float | None:
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrival_time

    @property
    def tpot_s(self) -> float | None:
        """Time per output token, excluding the first.

        Measured from the first token rather than from arrival, so that
        queueing and prefill cost are attributed to TTFT and not smeared
        across the decode rate.
        """
        if self.first_token_time is None or self.finish_time is None:
            return None
        if self.output_tokens < 2:
            return None
        return (self.finish_time - self.first_token_time) / (self.output_tokens - 1)

    @property
    def output_tps(self) -> float | None:
        """Output tokens per second for this request alone."""
        e2e = self.e2e_s
        if e2e is None or e2e <= 0 or self.output_tokens == 0:
            return None
        return self.output_tokens / e2e

    @property
    def inter_token_latencies(self) -> list[float]:
        """Gaps between consecutive tokens, for tail-latency histograms."""
        return [b - a for a, b in itertools.pairwise(self.token_timestamps)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "ttft_s": self.ttft_s,
            "tpot_s": self.tpot_s,
            "e2e_s": self.e2e_s,
            "queue_s": self.queue_s,
            "output_tps": self.output_tps,
        }


@dataclass
class GenerationResult:
    """The completed response, plus everything needed to explain its latency."""

    request_id: str
    prompt: str
    text: str
    token_ids: list[int]
    finish_reason: FinishReason
    metrics: RequestMetrics
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.finish_reason not in {"error", "cancelled"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "finish_reason": self.finish_reason,
            "succeeded": self.succeeded,
            "error": self.error,
            "text_len": len(self.text),
            **self.metrics.to_dict(),
            **self.metadata,
        }
