"""Engine-internal state.

These types never cross the backend boundary; callers only ever see
:class:`~inferboost.types.TokenEvent`. Keeping them separate means the
scheduler can change what it tracks per sequence without touching the public
protocol that the benchmark harness and the HTTP server depend on.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import torch

from inferboost.types import FinishReason, GenerationRequest, TokenEvent


class SequenceStatus(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass(eq=False)
class SequenceState:
    """Everything the engine knows about one in-flight request.

    ``eq=False`` gives identity semantics: two requests with identical prompts
    are still different sequences, and the scheduler removes them from lists
    by identity.
    """

    request: GenerationRequest
    prompt_token_ids: list[int]
    output_token_ids: list[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    slot: int | None = None
    finish_reason: FinishReason | None = None
    #: Full decoded output so far; stream deltas are computed against it.
    text: str = ""
    generator: torch.Generator | None = None
    num_preemptions: int = 0

    schedule_time: float | None = None
    first_token_time: float | None = None
    token_times: list[float] = field(default_factory=list)

    @property
    def request_id(self) -> str:
        return self.request.request_id

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def last_token_id(self) -> int:
        return self.output_token_ids[-1] if self.output_token_ids else self.prompt_token_ids[-1]

    @property
    def is_finished(self) -> bool:
        return self.status is SequenceStatus.FINISHED


@dataclass
class StepOutput:
    """What one engine iteration produced."""

    events: list[TokenEvent] = field(default_factory=list)
    finished: list[SequenceState] = field(default_factory=list)
    num_prefill_seqs: int = 0
    num_prefill_tokens: int = 0
    num_decode_seqs: int = 0
    num_preempted: int = 0
    duration_s: float = 0.0
