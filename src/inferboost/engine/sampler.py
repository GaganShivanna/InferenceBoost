"""Logits to tokens.

Two properties matter.

*Greedy must match HuggingFace exactly*, because it is the basis of every
parity test. So logits are upcast to float32 before ``argmax`` (as
``generate()`` does) and ties resolve to the lowest index, which is what
``torch.argmax`` guarantees.

*Sampling must not depend on batch composition.* A single shared RNG would
make a request's tokens depend on how many other requests happened to be
sampled before it in the same step. Each sequence therefore carries its own
``torch.Generator``, and rows are drawn one at a time from their own stream.
The filtering order -- temperature, then top-k, then top-p -- follows HF's
logits warpers so that the knobs mean the same thing on both backends.

*Repetition penalty is a logits processor, not a warper.* HF applies it
before any warper and under greedy decoding too, so it runs here before the
greedy/sampled split. It needs each row's token history (prompt plus output),
which is why the sampler takes it alongside the logits.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from inferboost.types import SamplingParams


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def apply_repetition_penalty(
    logits: torch.Tensor, token_ids: Sequence[int], penalty: float
) -> torch.Tensor:
    """HF's ``RepetitionPenaltyLogitsProcessor`` on one 1-D row.

    Every id already in the context is penalised once, however often it
    occurs: negative logits are multiplied by ``penalty``, the rest divided,
    so a penalty above 1 always makes the token less likely.
    """
    if penalty == 1.0 or not token_ids:
        return logits
    ids = torch.tensor(token_ids, dtype=torch.long, device=logits.device)
    score = logits.gather(0, ids)
    score = torch.where(score < 0, score * penalty, score / penalty)
    return logits.scatter(0, ids, score)


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Mask everything below the k-th largest logit. ``logits`` is 1-D."""
    if top_k <= 0 or top_k >= logits.shape[-1]:
        return logits
    threshold = torch.topk(logits, top_k).values[-1]
    return logits.masked_fill(logits < threshold, float("-inf"))


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Keep the smallest set of tokens whose probability mass reaches ``top_p``.

    A token is dropped when the mass strictly before it already reaches
    ``top_p``, so the most likely token always survives.
    """
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    mass_before = torch.cumsum(probs, dim=-1) - probs
    drop_sorted = mass_before >= top_p
    drop = torch.zeros_like(drop_sorted).scatter(0, sorted_idx, drop_sorted)
    return logits.masked_fill(drop, float("-inf"))


def sample_row(
    logits: torch.Tensor, params: SamplingParams, generator: torch.Generator | None
) -> torch.Tensor:
    """Draw one token id (as a 1-element tensor) from a 1-D float32 logits row."""
    scaled = logits / params.temperature
    scaled = apply_top_k(scaled, params.top_k)
    scaled = apply_top_p(scaled, params.top_p)
    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, 1, generator=generator)


class Sampler:
    def __call__(
        self,
        logits: torch.Tensor,
        params: Sequence[SamplingParams],
        generators: Sequence[torch.Generator | None],
        token_ids: Sequence[Sequence[int]] | None = None,
    ) -> list[int]:
        """Pick one token per row of ``logits`` (``[batch, vocab]``).

        ``token_ids`` is each row's context (prompt plus output so far). It is
        only read for rows with a repetition penalty, and required if any
        row has one.

        Returns host ints. The ``tolist()`` is the step's device
        synchronisation point, so token timestamps are taken after it.
        """
        if logits.shape[0] != len(params) or len(params) != len(generators):
            raise ValueError(
                f"batch mismatch: {logits.shape[0]} rows, {len(params)} params, "
                f"{len(generators)} generators"
            )
        if token_ids is not None and len(token_ids) != len(params):
            raise ValueError(
                f"batch mismatch: {len(params)} params, {len(token_ids)} token histories"
            )
        penalised = [i for i, p in enumerate(params) if p.repetition_penalty != 1.0]
        if penalised and token_ids is None:
            raise ValueError("repetition_penalty needs each row's token_ids")

        # copy=True: the penalty writes rows in place and must not touch the
        # caller's tensor.
        logits = logits.to(torch.float32, copy=bool(penalised))
        for i in penalised:
            assert token_ids is not None
            logits[i] = apply_repetition_penalty(
                logits[i], token_ids[i], params[i].repetition_penalty
            )
        chosen = torch.argmax(logits, dim=-1)
        for i, (p, g) in enumerate(zip(params, generators, strict=True)):
            if not p.is_greedy:
                chosen[i] = sample_row(logits[i], p, g)[0]
        return [int(t) for t in chosen.tolist()]
