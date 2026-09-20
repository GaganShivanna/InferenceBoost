"""Reproducible request sets.

Two properties make a workload usable for before/after comparison.

*Exact lengths.* Prompt length is an axis of the benchmark matrix, so it has
to be controlled exactly rather than approximately. Requests therefore carry
pre-tokenised ids: asking for 512 tokens yields 512 tokens, not "whatever
that paragraph tokenised to on this model".

*Exact output lengths.* Decode cost dominates throughput, so a configuration
that happens to emit shorter answers would look faster for a reason that has
nothing to do with the optimisation under test. Synthetic workloads set
``ignore_eos`` and a fixed ``max_tokens`` so every configuration decodes the
same number of tokens.

The cost is that random-token prompts are meaningless text. That is fine for
latency and throughput, and it is why output *quality* is measured separately
by :mod:`eval.quality` on real prompts.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator
from transformers import PreTrainedTokenizerBase

from inferboost.config import StrictModel, load_yaml
from inferboost.types import GenerationRequest, SamplingParams

LengthKind = Literal["fixed", "uniform", "lognormal"]


class LengthSpec(StrictModel):
    """How to draw a token count."""

    kind: LengthKind = "fixed"
    value: int = Field(default=128, gt=0, description="The length, or the mean for lognormal")
    low: int | None = Field(default=None, gt=0)
    high: int | None = Field(default=None, gt=0)
    sigma: float = Field(default=0.5, gt=0, description="Lognormal shape parameter")

    @model_validator(mode="after")
    def _check_bounds(self) -> LengthSpec:
        if self.kind == "uniform":
            if self.low is None or self.high is None:
                raise ValueError("uniform length requires both low and high")
            if self.low > self.high:
                raise ValueError(f"low ({self.low}) must not exceed high ({self.high})")
        return self

    def sample(self, rng: np.random.Generator, size: int) -> list[int]:
        if self.kind == "fixed":
            return [self.value] * size
        if self.kind == "uniform":
            assert self.low is not None and self.high is not None  # enforced above
            return [int(v) for v in rng.integers(self.low, self.high + 1, size=size)]

        # Lognormal, parameterised so that the *mean* is `value` rather than
        # the log-mean, which is what someone writing a config expects.
        mu = np.log(self.value) - 0.5 * self.sigma**2
        draws = rng.lognormal(mean=mu, sigma=self.sigma, size=size)
        clipped = np.clip(np.round(draws), 1, self.high or 10 * self.value)
        return [int(v) for v in clipped]


class WorkloadSpec(StrictModel):
    """A named, reproducible set of requests."""

    name: str
    num_requests: int = Field(default=64, gt=0)
    warmup_requests: int = Field(
        default=4,
        ge=0,
        description="Issued first and excluded from the summary",
    )
    input_len: LengthSpec = Field(default_factory=LengthSpec)
    output_len: LengthSpec = Field(default_factory=lambda: LengthSpec(value=128))
    ignore_eos: bool = Field(
        default=True,
        description="Forces every configuration to decode the same token count",
    )
    temperature: float = Field(default=0.0, ge=0.0)
    seed: int = 0
    description: str = ""

    @classmethod
    def load(cls, name: str) -> WorkloadSpec:
        data = load_yaml(name, category="workload")
        data.setdefault("name", str(name))
        return cls(**data)


def safe_token_pool(tokenizer: PreTrainedTokenizerBase, limit: int = 8192) -> np.ndarray:
    """Token ids usable as filler in a synthetic prompt.

    Special tokens are excluded because a stray EOS or padding token inside a
    prompt changes attention masking and, for some models, truncates the
    prompt outright -- which would silently break the exact-length guarantee.
    """
    special = set(tokenizer.all_special_ids or [])
    vocab_size = int(getattr(tokenizer, "vocab_size", 0)) or len(tokenizer)

    # Low ids are disproportionately special or reserved across tokenizers;
    # starting above them avoids most of the resampling.
    start = min(1000, max(1, vocab_size // 10))
    stop = min(vocab_size, start + limit * 2)
    candidates = [i for i in range(start, stop) if i not in special]
    if not candidates:
        raise ValueError(f"no usable tokens in vocabulary of size {vocab_size}")
    return np.array(candidates[:limit], dtype=np.int64)


def build_requests(
    spec: WorkloadSpec,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[list[GenerationRequest], list[GenerationRequest]]:
    """Materialise a workload.

    Returns ``(warmup, measured)``. Warmup requests are generated from the
    same distribution so they exercise the same code paths, but their results
    never reach the summary: the first requests of a run pay for lazy CUDA
    context setup, allocator growth and ``torch.compile``, and leaving them in
    would dominate the p99.
    """
    rng = np.random.default_rng(spec.seed)
    total = spec.num_requests + spec.warmup_requests

    input_lens = spec.input_len.sample(rng, total)
    output_lens = spec.output_len.sample(rng, total)
    pool = safe_token_pool(tokenizer)

    bos = tokenizer.bos_token_id
    requests: list[GenerationRequest] = []

    for index in range(total):
        length = input_lens[index]
        filler = rng.choice(pool, size=length, replace=True)
        token_ids = [int(t) for t in filler]
        # Count BOS within the requested length so "512 tokens" means 512
        # positions of attention work, not 513.
        if bos is not None and length > 0:
            token_ids[0] = int(bos)

        requests.append(
            GenerationRequest(
                prompt="",
                prompt_token_ids=tuple(token_ids),
                sampling=SamplingParams(
                    max_tokens=output_lens[index],
                    temperature=spec.temperature,
                    ignore_eos=spec.ignore_eos,
                    seed=spec.seed + index if spec.temperature > 0 else None,
                ),
                metadata={
                    "workload": spec.name,
                    "input_len": length,
                    "target_output_len": output_lens[index],
                    "warmup": index < spec.warmup_requests,
                },
            )
        )

    return requests[: spec.warmup_requests], requests[spec.warmup_requests :]
