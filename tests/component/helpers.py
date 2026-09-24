"""Shared helpers for component tests."""

from __future__ import annotations

import torch

from inferboost.models.loader import LoadedModel

#: Prompts for which :func:`repeat_prone_ids` makes a repetition penalty of
#: 1.3 change the tiny model's greedy output from the first token on.
REPEAT_PRONE_PROMPTS = [
    "Hello world",
    "The quick brown fox jumps over the lazy dog",
    "In a distant galaxy, far far away",
    "1 2 3 4 5 6 7 8 9 10",
]


def repeat_prone_ids(model: LoadedModel, prompt: str, continuation: int = 24) -> tuple[int, ...]:
    """Prompt ids after which the tiny model wants to repeat tokens from its context.

    The random-weight model almost never emits a token already in context, so
    a repetition penalty on a plain prompt changes nothing and a test of it
    passes vacuously. Laying out prompt, its own greedy continuation, then
    the prompt again makes the model reach for that continuation's tokens,
    which are now penalised.
    """
    ids = model.encode(prompt)
    input_ids = torch.tensor([ids], device=model.device)
    output = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        **model.plain_generation_kwargs(max_new_tokens=continuation),
    )
    return (*ids, *output[0, len(ids) :].tolist(), *ids)
