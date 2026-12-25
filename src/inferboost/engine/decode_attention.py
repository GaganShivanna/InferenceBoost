"""Decode attention that reads grouped keys/values without expanding them.

Models with grouped-query attention store one key/value head per group of query
heads. When a mask is present, transformers copies each key/value head once per
query head (``repeat_kv``) before calling SDPA. On Llama-3.1-8B that rewrites
the whole gathered KV history at 4x its size, in every layer, for every token.

A decode step has exactly one query position, which leaves that dimension free.
Attention treats query positions independently, so the ``n`` query heads of a
group can be passed as ``n`` query *positions* of one head:

    query  [batch, heads, 1, dim]  ->  [batch, kv_heads, heads / kv_heads, dim]

Every one of them attends to the group's keys under the same mask, which is the
same arithmetic with nothing copied.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import sdpa_mask

GROUPED_DECODE = "inferboost_grouped_decode"


def grouped_decode_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """SDPA for single-token queries; the mask must broadcast over heads and queries."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    if q_len != 1:
        raise ValueError(f"grouped decode attention takes one query position, got {q_len}")
    out = torch.nn.functional.scaled_dot_product_attention(
        query.reshape(batch, kv_heads, heads // kv_heads, dim),
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        scale=scaling,
    )
    return out.reshape(batch, 1, heads, dim), None


AttentionInterface.register(GROUPED_DECODE, grouped_decode_attention)
# Our 4-D decode mask passes through, exactly as it does for "sdpa".
AttentionMaskInterface.register(GROUPED_DECODE, sdpa_mask)


@contextmanager
def use_grouped_decode(config: Any) -> Iterator[None]:
    """Route a model's attention here for one forward.

    Scoped to the decode forward so prefill keeps the path that is numerically
    identical to ``generate()``.
    """
    previous = config._attn_implementation
    config._attn_implementation = GROUPED_DECODE
    try:
        yield
    finally:
        config._attn_implementation = previous
