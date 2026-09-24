"""Wire format of the HTTP API.

Every sampling field is optional on the wire and falls back to the server's
``sampling`` config section, so a benchmark client can send only what it
varies while the server config stays the single record of the defaults.

Unknown fields are rejected: a client that misspells ``max_tokens`` would
otherwise get the default silently and benchmark the wrong thing.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from inferboost.config import SamplingConfig
from inferboost.types import SamplingParams


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str | None = None
    prompt_token_ids: list[int] | None = Field(
        default=None,
        description="Pre-tokenised prompt; lets a benchmark fix prompt length exactly",
    )
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0)
    repetition_penalty: float | None = Field(default=None, gt=0.0)
    seed: int | None = None
    stop: list[str] | str | None = None
    ignore_eos: bool = False
    stream: bool = False

    @model_validator(mode="after")
    def _exactly_one_prompt(self) -> GenerateRequest:
        if (self.prompt is None) == (self.prompt_token_ids is None):
            raise ValueError("provide exactly one of 'prompt' or 'prompt_token_ids'")
        if self.prompt_token_ids is not None and not self.prompt_token_ids:
            raise ValueError("prompt_token_ids must not be empty")
        return self

    def sampling_params(self, defaults: SamplingConfig) -> SamplingParams:
        stop = (self.stop,) if isinstance(self.stop, str) else tuple(self.stop or ())
        return SamplingParams(
            max_tokens=self.max_tokens if self.max_tokens is not None else defaults.max_tokens,
            temperature=self.temperature if self.temperature is not None else defaults.temperature,
            top_p=self.top_p if self.top_p is not None else defaults.top_p,
            top_k=self.top_k if self.top_k is not None else defaults.top_k,
            repetition_penalty=(
                self.repetition_penalty
                if self.repetition_penalty is not None
                else defaults.repetition_penalty
            ),
            seed=self.seed if self.seed is not None else defaults.seed,
            stop=stop,
            ignore_eos=self.ignore_eos,
        )


class LatencyMetrics(BaseModel):
    """Server-side timings in seconds, measured from when the API accepted the request."""

    ttft_s: float | None = None
    tpot_s: float | None = None
    e2e_s: float | None = None
    queue_s: float | None = None


class GenerateResponse(BaseModel):
    request_id: str
    text: str
    token_ids: list[int]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    metrics: LatencyMetrics


class TokenFrame(BaseModel):
    """Payload of one ``event: token`` SSE frame."""

    index: int
    token_id: int
    text: str
    #: Seconds since the server accepted the request, when the token became available.
    t: float
    finish_reason: str | None = None


class FinishFrame(BaseModel):
    """Payload of the ``event: finish`` SSE frame that follows the last token."""

    request_id: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    metrics: LatencyMetrics


class ErrorResponse(BaseModel):
    detail: str
