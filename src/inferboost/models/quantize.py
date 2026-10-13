"""Weight-only post-training quantisation.

INT8/INT4 here means: store Linear weights as integers with a per-output-channel
scale, dequantise into the activation dtype on each forward. Compute stays in
the model's floating dtype; the experiment is memory (and, on a bandwidth-bound
decode, time) versus quality, which :mod:`eval.quality` measures.

The ``lm_head`` is left in floating point. Quantising it is a different
accuracy/speed trade and would mix two effects in one M8 cell.
"""

from __future__ import annotations

import logging
from typing import cast

import torch
import torch.nn.functional as functional
from torch import nn

from inferboost.config import QuantMode

logger = logging.getLogger(__name__)


class WeightOnlyQuantLinear(nn.Module):
    """``nn.Linear`` whose weight is stored as int8 and dequantised on the fly."""

    def __init__(
        self,
        weight_q: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor | None,
        bits: int,
    ) -> None:
        super().__init__()
        self.register_buffer("weight_q", weight_q)
        self.register_buffer("scale", scale)
        if bias is not None:
            self.bias: torch.Tensor | None = nn.Parameter(
                bias.detach().clone(), requires_grad=False
            )
        else:
            self.bias = None
        self.bits = bits

    @classmethod
    def from_linear(cls, linear: nn.Linear, bits: int) -> WeightOnlyQuantLinear:
        if bits not in {4, 8}:
            raise ValueError(f"bits must be 4 or 8, got {bits}")
        weight = linear.weight.detach()
        max_q = float((1 << (bits - 1)) - 1)
        # Per-output-channel absmax. A single tensor scale would let one large
        # row destroy the precision of every other.
        scale = weight.abs().amax(dim=1).clamp(min=1e-8) / max_q
        quantised = (weight / scale.unsqueeze(1)).round().clamp(-max_q, max_q).to(torch.int8)
        bias = None if linear.bias is None else linear.bias.detach()
        return cls(quantised, scale, bias, bits)

    def extra_repr(self) -> str:
        weight_q = cast(torch.Tensor, self.weight_q)
        out, inn = weight_q.shape
        return f"in_features={inn}, out_features={out}, bits={self.bits}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantise in the GEMM output, not by materialising a full fp weight.
        # ``W_fp = W_q * scale`` would write an [out, in] activation-sized
        # tensor every decode step; ``y = x @ W_q^T; y * scale`` keeps the
        # extra work to a vector of length ``out``.
        weight_q = cast(torch.Tensor, self.weight_q)
        scale = cast(torch.Tensor, self.scale).to(dtype=x.dtype)
        y = functional.linear(x, weight_q.to(dtype=x.dtype), None)
        y = y * scale
        if self.bias is not None:
            y = y + self.bias.to(dtype=x.dtype)
        return y


def apply_quantization(module: nn.Module, mode: QuantMode) -> nn.Module:
    """Replace ``nn.Linear`` children (except ``lm_head``) in-place. Returns ``module``."""
    if mode == "none":
        return module
    bits = 8 if mode == "int8" else 4
    replaced = _replace_linears(module, bits, skip_names={"lm_head"})
    logger.info("weight-only %s: replaced %d Linear layers", mode, replaced)
    return module


def _replace_linears(module: nn.Module, bits: int, skip_names: set[str]) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if name in skip_names:
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, WeightOnlyQuantLinear.from_linear(child, bits))
            replaced += 1
        else:
            replaced += _replace_linears(child, bits, skip_names)
    return replaced
