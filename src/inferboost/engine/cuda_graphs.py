"""CUDA-graph capture for the batched decode forward.

Decode is the hot path under continuous batching: one token per sequence, the
same kernel sequence every step, and (on a T4) enough launches that the GPU
can sit idle waiting for Python. A CUDA graph records those launches once per
``(batch size, padded kv length)`` and replays them.

Prefill is not graphed. Prompt lengths vary, and capturing them would freeze
the wrong shape. Paged KV is not graphed either: its gather is a Python loop
over block tables, which CUDA graphs cannot replay.

Capture only *records* kernels, it does not run them, so the step that captures
also replays once before its logits are read. Later steps copy new slot /
position / token ids into the captured addresses and ``replay()``. All graphs
share one memory pool, which is safe because logits are cloned out before any
other graph can run. Failure to capture (unsupported op, allocator growth) disables
graphs for the rest of the process and falls back to eager decode.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from inferboost.engine.runner import ModelRunner

logger = logging.getLogger(__name__)

#: Pad the attention length up to the next of these so a 129-token decode
#: reuses the 256-token graph instead of capturing a new one every step.
KV_BUCKETS: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048)


def kv_bucket(kv_len: int, max_model_len: int) -> int:
    """Smallest bucket that can hold ``kv_len``, clamped to ``max_model_len``."""
    for size in KV_BUCKETS:
        if kv_len <= size:
            return min(size, max_model_len)
    return max_model_len


#: In-place decode needs only a few batch sizes (see :func:`row_bucket`), which
#: leaves room for finer lengths. A 1,030-token batch then reads 1,152 positions
#: rather than 2,048.
INPLACE_KV_STEP = 128


def inplace_kv_bucket(kv_len: int, max_model_len: int) -> int:
    return min(-(-kv_len // INPLACE_KV_STEP) * INPLACE_KV_STEP, max_model_len)


def row_bucket(rows: int, num_slots: int) -> int:
    """Round a row count up to 1, 2, 4, or a multiple of 8, within ``num_slots``."""
    for size in (1, 2, 4):
        if rows <= size:
            return min(size, num_slots)
    return min(-(-rows // 8) * 8, num_slots)


@dataclass
class CapturedDecode:
    graph: torch.cuda.CUDAGraph
    slots: torch.Tensor
    positions: torch.Tensor
    input_ids: torch.Tensor
    mask: torch.Tensor
    logits: torch.Tensor
    kv_len: int


class DecodeGraphPool:
    """One captured graph per ``(batch, kv_bucket)`` seen at runtime."""

    def __init__(self, runner: ModelRunner) -> None:
        self._runner = runner
        self._graphs: dict[tuple[int, int], CapturedDecode] = {}
        self._memory_pool: Any | None = None
        self.disabled = False

    def precapture(self, max_batch: int) -> None:
        """Capture every ``(batch, bucket)`` shape before serving starts.

        Capturing lazily costs several forwards the first time each shape
        appears, which lands on real requests. The cache must be empty: capture
        writes dummy tokens at position 0, which the next prefill overwrites.
        """
        runner = self._runner
        limit = runner.kv_cache.max_model_len
        if runner.inplace_kv:
            lengths = {inplace_kv_bucket(n, limit) for n in range(1, limit + 1)}
            batches = {row_bucket(n, max_batch) for n in range(1, max_batch + 1)}
        else:
            lengths = {min(size, limit) for size in KV_BUCKETS} | {limit}
            batches = set(range(1, max_batch + 1))
        # Largest first, so smaller graphs reuse the memory of bigger ones.
        for bucket in sorted(lengths, reverse=True):
            for batch in sorted(batches, reverse=True):
                if self.disabled:
                    return
                slots = torch.arange(batch, device=runner.device)
                positions = torch.zeros(batch, dtype=torch.long, device=runner.device)
                input_ids = torch.zeros(batch, 1, dtype=torch.long, device=runner.device)
                mask = runner.decode_mask(positions, bucket)
                self._capture((batch, bucket), slots, positions, input_ids, mask, bucket)
        logger.info("captured %d decode graphs", len(self._graphs))

    def decode(
        self,
        slots: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
        kv_len: int,
    ) -> torch.Tensor:
        if self.disabled:
            return self._runner.run_decode_forward(slots, positions, input_ids, mask, kv_len)

        batch = int(slots.shape[0])
        to_bucket = inplace_kv_bucket if self._runner.inplace_kv else kv_bucket
        bucket = to_bucket(kv_len, self._runner.kv_cache.max_model_len)
        if bucket != kv_len:
            mask = _pad_mask(mask, bucket, self._runner)
        key = (batch, bucket)
        captured = self._graphs.get(key)
        if captured is None:
            captured = self._capture(key, slots, positions, input_ids, mask, bucket)
            if captured is None:
                return self._runner.run_decode_forward(slots, positions, input_ids, mask, bucket)
            # Nothing executed during capture: the output buffer is still
            # uninitialised until the first replay.
            captured.graph.replay()
            return captured.logits[:batch].clone()

        captured.slots.copy_(slots)
        captured.positions.copy_(positions)
        captured.input_ids.copy_(input_ids)
        captured.mask.copy_(mask)
        captured.graph.replay()
        return captured.logits[:batch].clone()

    def _capture(
        self,
        key: tuple[int, int],
        slots: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
        kv_len: int,
    ) -> CapturedDecode | None:
        static_slots = slots.clone()
        static_pos = positions.clone()
        static_ids = input_ids.clone()
        static_mask = mask.clone()
        # Warmup so the caching allocator is done growing before capture.
        for _ in range(3):
            logits = self._runner.run_decode_forward(
                static_slots, static_pos, static_ids, static_mask, kv_len
            )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        try:
            if self._memory_pool is None:
                self._memory_pool = torch.cuda.graph_pool_handle()
            with torch.cuda.graph(graph, pool=self._memory_pool):
                logits = self._runner.run_decode_forward(
                    static_slots, static_pos, static_ids, static_mask, kv_len
                )
        except RuntimeError as exc:
            logger.warning("CUDA graph capture failed for %s (%s); using eager decode", key, exc)
            self.disabled = True
            return None
        captured = CapturedDecode(
            graph=graph,
            slots=static_slots,
            positions=static_pos,
            input_ids=static_ids,
            mask=static_mask,
            logits=logits,
            kv_len=kv_len,
        )
        self._graphs[key] = captured
        logger.debug("captured CUDA graph for decode batch=%d kv_len=%d", key[0], key[1])
        return captured


def _pad_mask(mask: torch.Tensor, kv_len: int, runner: ModelRunner) -> torch.Tensor:
    """Extend a ``[batch, 1, 1, current]`` decode mask to ``kv_len`` with blocked pad."""
    current = mask.shape[-1]
    if current == kv_len:
        return mask
    if current > kv_len:
        return mask[..., :kv_len]
    pad = kv_len - current
    if runner.uses_additive_mask:
        extra = torch.full(
            (*mask.shape[:-1], pad),
            torch.finfo(mask.dtype).min,
            dtype=mask.dtype,
            device=mask.device,
        )
    else:
        extra = torch.zeros(*mask.shape[:-1], pad, dtype=mask.dtype, device=mask.device)
    return torch.cat([mask, extra], dim=-1)
