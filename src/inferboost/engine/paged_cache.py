"""Block-paged KV cache.

The contiguous cache reserves ``max_model_len`` tokens for every resident
sequence. This one shares a pool of fixed-size blocks, so a short sequence
only occupies the blocks it has actually filled. The scheduler already
preempts by recompute when ``can_append`` fails; paging is what makes that
path fire under real memory pressure rather than only in tests.

Reads still gather into a dense ``[batch, heads, kv_len, head_dim]`` tensor
and attention still runs through HuggingFace. That is deliberate: the M8
measurement is "does paging the storage help", not "did we write a paged
attention kernel" (M11, and only if a profile says the gather is the cost).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from inferboost.config import AppConfig
from inferboost.device import DeviceCapabilities
from inferboost.engine.kv_cache import CacheExhaustedError, SlotAllocator
from inferboost.models.loader import ModelArchitecture

logger = logging.getLogger(__name__)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass(frozen=True)
class PagedGeometry:
    num_layers: int
    num_slots: int
    num_blocks: int
    block_size: int
    num_kv_heads: int
    max_model_len: int
    head_dim: int

    @property
    def block_shape(self) -> tuple[int, int, int, int]:
        return (self.num_blocks, self.num_kv_heads, self.block_size, self.head_dim)

    def total_bytes(self, dtype: torch.dtype) -> int:
        element_size = torch.empty(0, dtype=dtype).element_size()
        per_buffer = self.num_blocks * self.num_kv_heads * self.block_size * self.head_dim
        return 2 * self.num_layers * per_buffer * element_size


class PagedKVCache:
    """Block pool plus a per-slot block table."""

    def __init__(
        self, geometry: PagedGeometry, dtype: torch.dtype, device: torch.device | str
    ) -> None:
        self.geometry = geometry
        self.dtype = dtype
        self.device = torch.device(device)
        self.block_size = geometry.block_size
        self.keys: list[torch.Tensor] = [
            torch.zeros(geometry.block_shape, dtype=dtype, device=self.device)
            for _ in range(geometry.num_layers)
        ]
        self.values: list[torch.Tensor] = [
            torch.zeros(geometry.block_shape, dtype=dtype, device=self.device)
            for _ in range(geometry.num_layers)
        ]
        self.allocator = SlotAllocator(geometry.num_slots)
        self._blocks = SlotAllocator(geometry.num_blocks)
        self._tables: list[list[int]] = [[] for _ in range(geometry.num_slots)]
        self.lengths: list[int] = [0] * geometry.num_slots
        #: Slots that reserved a fresh block during the current schedule step
        #: so admission cannot steal it before decode actually allocates.
        self._growth_slots: set[int] = set()

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        architecture: ModelArchitecture,
        dtype: torch.dtype,
        caps: DeviceCapabilities,
        max_model_len: int,
    ) -> PagedKVCache:
        num_slots = config.scheduler.max_num_seqs
        block_size = config.cache.block_size
        per_block = architecture.kv_bytes_per_token(dtype) * block_size
        min_blocks = num_slots  # at least one block per resident sequence
        full_seq_blocks = num_slots * ceil_div(max_model_len, block_size)

        if config.cache.max_num_blocks is not None:
            num_blocks = config.cache.max_num_blocks
        elif caps.kind == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info()
            budget = int(free_bytes * config.cache.memory_fraction)
            fits = budget // per_block
            if fits < min_blocks:
                raise MemoryError(
                    f"one KV block needs {per_block / 2**20:.1f} MiB but only "
                    f"{budget / 2**20:.1f} MiB is budgeted; lower model.max_model_len "
                    "or cache.block_size"
                )
            num_blocks = int(fits)
        else:
            num_blocks = full_seq_blocks

        if num_blocks < min_blocks:
            raise MemoryError(
                f"paged cache needs at least {min_blocks} blocks "
                f"(one per max_num_seqs), got {num_blocks}"
            )

        geometry = PagedGeometry(
            num_layers=architecture.num_layers,
            num_slots=num_slots,
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=architecture.num_kv_heads,
            max_model_len=max_model_len,
            head_dim=architecture.head_dim,
        )
        logger.info(
            "paged KV cache: %d slots, %d blocks x %d tokens = %.1f MiB",
            num_slots,
            num_blocks,
            block_size,
            geometry.total_bytes(dtype) / 2**20,
        )
        return cls(geometry, dtype, caps.torch_device)

    @property
    def num_slots(self) -> int:
        return self.geometry.num_slots

    @property
    def max_model_len(self) -> int:
        return self.geometry.max_model_len

    @property
    def num_free_slots(self) -> int:
        return self.allocator.num_free

    @property
    def num_free_blocks(self) -> int:
        return self._blocks.num_free

    def begin_schedule(self) -> None:
        self._growth_slots.clear()

    def _blocks_needed(self, num_tokens: int) -> int:
        return ceil_div(max(num_tokens, 0), self.block_size)

    def can_allocate(self, num_tokens: int) -> bool:
        if self.allocator.num_free <= 0 or num_tokens > self.max_model_len:
            return False
        needed = self._blocks_needed(num_tokens)
        return needed <= self._blocks.num_free - len(self._growth_slots)

    def allocate(self, num_tokens: int = 0) -> int:
        if num_tokens > self.max_model_len:
            raise ValueError(f"{num_tokens} tokens exceed max_model_len={self.max_model_len}")
        needed = self._blocks_needed(num_tokens)
        if self._blocks.num_free - len(self._growth_slots) < needed:
            raise CacheExhaustedError(
                f"need {needed} KV blocks for {num_tokens} tokens; "
                f"{self._blocks.num_free} free ({len(self._growth_slots)} reserved)"
            )
        slot = self.allocator.allocate()
        self._tables[slot] = [self._blocks.allocate() for _ in range(needed)]
        self.lengths[slot] = 0
        return slot

    def can_append(self, slot: int) -> bool:
        length = self.lengths[slot]
        if length >= self.max_model_len:
            return False
        if length % self.block_size != 0:
            return True
        if slot in self._growth_slots:
            return True
        if self._blocks.num_free - len(self._growth_slots) <= 0:
            return False
        self._growth_slots.add(slot)
        return True

    def free(self, slot: int) -> None:
        self._growth_slots.discard(slot)
        for block in self._tables[slot]:
            self._blocks.free(block)
        self._tables[slot] = []
        self.allocator.free(slot)
        self.lengths[slot] = 0

    def _ensure_block(self, slot: int, position: int) -> int:
        """Return the physical block covering ``position``, allocating if needed."""
        table = self._tables[slot]
        index = position // self.block_size
        while len(table) <= index:
            table.append(self._blocks.allocate())
        return table[index]

    def write_prefill(
        self, layer: int, slot: int, keys: torch.Tensor, values: torch.Tensor
    ) -> None:
        n = keys.shape[2]
        if n > self.max_model_len:
            raise ValueError(f"{n} tokens exceed the slot capacity of {self.max_model_len}")
        needed = self._blocks_needed(n)
        table = self._tables[slot]
        if len(table) < needed:
            raise ValueError(
                f"prefill of {n} tokens needs {needed} blocks; slot {slot} has {len(table)}"
            )
        block_size = self.block_size
        for i, block in enumerate(table[:needed]):
            start = i * block_size
            end = min(start + block_size, n)
            span = end - start
            self.keys[layer][block, :, :span] = keys[0, :, start:end]
            self.values[layer][block, :, :span] = values[0, :, start:end]

    def write_decode(
        self,
        layer: int,
        slots: torch.Tensor,
        positions: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        for i, slot in enumerate(slots.tolist()):
            pos = int(positions[i])
            block = self._ensure_block(slot, pos)
            offset = pos % self.block_size
            self.keys[layer][block, :, offset] = keys[i, :, 0]
            self.values[layer][block, :, offset] = values[i, :, 0]

    def read(
        self, layer: int, slots: torch.Tensor, kv_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = int(slots.shape[0])
        heads = self.geometry.num_kv_heads
        dim = self.geometry.head_dim
        out_k = torch.zeros(batch, heads, kv_len, dim, dtype=self.dtype, device=self.device)
        out_v = torch.zeros_like(out_k)
        block_size = self.block_size
        for i, slot in enumerate(slots.tolist()):
            table = self._tables[slot]
            copied = 0
            for block in table:
                if copied >= kv_len:
                    break
                take = min(block_size, kv_len - copied)
                out_k[i, :, copied : copied + take] = self.keys[layer][block, :, :take]
                out_v[i, :, copied : copied + take] = self.values[layer][block, :, :take]
                copied += take
        return out_k, out_v
