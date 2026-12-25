"""Contiguous per-sequence KV cache.

Each sequence owns one *slot*: a region of shape
``[num_kv_heads, max_model_len, head_dim]`` in every layer's key and value
buffer. The buffers are allocated once, up front, as

    keys[layer]   : [num_slots, num_kv_heads, max_model_len, head_dim]
    values[layer] : [num_slots, num_kv_heads, max_model_len, head_dim]

so steady-state serving never touches the allocator.

This is deliberately the naive design. A slot reserves ``max_model_len``
tokens whether the sequence uses 20 of them or 2000, so concurrency is capped
by the worst case rather than the typical case. The paged cache (M8) exists to
remove exactly that waste, and this file is the baseline it is measured
against. Keep it simple enough that the comparison stays honest.
"""

from __future__ import annotations

import heapq
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from inferboost.config import AppConfig
from inferboost.device import DeviceCapabilities
from inferboost.models.loader import ModelArchitecture

if TYPE_CHECKING:
    from inferboost.engine.paged_cache import PagedKVCache

logger = logging.getLogger(__name__)


class CacheExhaustedError(RuntimeError):
    """No free slot. The scheduler checks capacity first, so this signals a bug."""


class SlotAllocator:
    """Hands out integer slot ids, lowest first.

    Lowest-first rather than LIFO so that allocation is deterministic for a
    given request order, which keeps test failures reproducible.
    """

    def __init__(self, num_slots: int) -> None:
        if num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {num_slots}")
        self.num_slots = num_slots
        self._free: list[int] = list(range(num_slots))
        heapq.heapify(self._free)
        self._allocated: set[int] = set()

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_allocated(self) -> int:
        return len(self._allocated)

    def is_allocated(self, slot: int) -> bool:
        return slot in self._allocated

    def allocate(self) -> int:
        if not self._free:
            raise CacheExhaustedError(f"all {self.num_slots} KV cache slots are in use")
        slot = heapq.heappop(self._free)
        self._allocated.add(slot)
        return slot

    def free(self, slot: int) -> None:
        if slot not in self._allocated:
            # A double free would put the slot on the free list twice and let
            # two live sequences share one cache region: silent corruption.
            raise ValueError(f"slot {slot} is not allocated")
        self._allocated.remove(slot)
        heapq.heappush(self._free, slot)


@dataclass(frozen=True)
class CacheGeometry:
    num_layers: int
    num_slots: int
    num_kv_heads: int
    max_model_len: int
    head_dim: int

    @property
    def slot_shape(self) -> tuple[int, int, int, int]:
        return (self.num_slots, self.num_kv_heads, self.max_model_len, self.head_dim)

    def total_bytes(self, dtype: torch.dtype) -> int:
        element_size = torch.empty(0, dtype=dtype).element_size()
        per_buffer = self.num_slots * self.num_kv_heads * self.max_model_len * self.head_dim
        return 2 * self.num_layers * per_buffer * element_size


class ContiguousKVCache:
    """Preallocated slot buffers plus the bookkeeping of how full each slot is."""

    def __init__(
        self, geometry: CacheGeometry, dtype: torch.dtype, device: torch.device | str
    ) -> None:
        self.geometry = geometry
        self.dtype = dtype
        self.device = torch.device(device)
        self.keys: list[torch.Tensor] = [
            torch.zeros(geometry.slot_shape, dtype=dtype, device=self.device)
            for _ in range(geometry.num_layers)
        ]
        self.values: list[torch.Tensor] = [
            torch.zeros(geometry.slot_shape, dtype=dtype, device=self.device)
            for _ in range(geometry.num_layers)
        ]
        self.allocator = SlotAllocator(geometry.num_slots)
        #: Tokens resident in each slot. Host-side, because every consumer
        #: (mask construction, position ids, scheduling) needs it on the host
        #: and a device copy would force a sync per step.
        self.lengths: list[int] = [0] * geometry.num_slots

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        architecture: ModelArchitecture,
        dtype: torch.dtype,
        caps: DeviceCapabilities,
        max_model_len: int,
    ) -> ContiguousKVCache:
        """Size the cache from the model geometry and the scheduler limits.

        One slot per ``max_num_seqs``, clamped on CUDA so the cache fits in
        ``memory_fraction`` of the memory left after loading the weights.
        """
        num_slots = config.scheduler.max_num_seqs
        per_slot = architecture.kv_bytes_per_token(dtype) * max_model_len

        if caps.kind == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info()
            budget = int(free_bytes * config.cache.memory_fraction)
            fits = budget // per_slot
            if fits < 1:
                raise MemoryError(
                    f"one KV slot needs {per_slot / 2**20:.1f} MiB but only "
                    f"{budget / 2**20:.1f} MiB is budgeted; lower model.max_model_len"
                )
            if fits < num_slots:
                logger.warning(
                    "KV cache clamped from %d to %d slots to fit %.0f%% of free memory",
                    num_slots,
                    fits,
                    100 * config.cache.memory_fraction,
                )
                num_slots = int(fits)

        geometry = CacheGeometry(
            num_layers=architecture.num_layers,
            num_slots=num_slots,
            num_kv_heads=architecture.num_kv_heads,
            max_model_len=max_model_len,
            head_dim=architecture.head_dim,
        )
        logger.info(
            "contiguous KV cache: %d slots x %d tokens = %.1f MiB",
            num_slots,
            max_model_len,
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

    def begin_schedule(self) -> None:
        """No-op: a slot always has room up to ``max_model_len``."""

    def can_allocate(self, num_tokens: int) -> bool:
        return self.allocator.num_free > 0 and num_tokens <= self.max_model_len

    def allocate(self, num_tokens: int = 0) -> int:
        """Claim a slot for a sequence that will start with ``num_tokens`` tokens.

        Every slot has the same capacity, so ``num_tokens`` is only checked;
        a paged cache would size the allocation from it.
        """
        if num_tokens > self.max_model_len:
            raise ValueError(f"{num_tokens} tokens exceed the slot capacity {self.max_model_len}")
        slot = self.allocator.allocate()
        self.lengths[slot] = 0
        return slot

    def can_append(self, slot: int) -> bool:
        """Whether the sequence in ``slot`` has room for one more token."""
        return self.lengths[slot] < self.max_model_len

    def free(self, slot: int) -> None:
        self.allocator.free(slot)
        # The stale entries stay in the buffer; resetting the length is what
        # makes them unreachable, since reads never go past it.
        self.lengths[slot] = 0

    def write_prefill(
        self, layer: int, slot: int, keys: torch.Tensor, values: torch.Tensor
    ) -> None:
        """Store a prompt's keys/values, shape ``[1, heads, n, head_dim]``, from position 0."""
        n = keys.shape[2]
        if n > self.max_model_len:
            raise ValueError(f"{n} tokens exceed the slot capacity of {self.max_model_len}")
        self.keys[layer][slot, :, :n] = keys[0]
        self.values[layer][slot, :, :n] = values[0]

    def write_decode(
        self,
        layer: int,
        slots: torch.Tensor,
        positions: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Store one new token per sequence; ``keys`` is ``[batch, heads, 1, head_dim]``.

        Advanced indexing on dims 0 and 2 with a slice between selects a
        ``[batch, heads, head_dim]`` region, one token per (slot, position) pair.
        """
        self.keys[layer][slots, :, positions] = keys[:, :, 0]
        self.values[layer][slots, :, positions] = values[:, :, 0]

    def read(
        self, layer: int, slots: torch.Tensor, kv_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather ``[batch, heads, kv_len, head_dim]`` for the given slots.

        Slicing to ``kv_len`` before ``index_select`` copies only the live
        prefix, and the result is contiguous, like the concatenation HF's own
        cache returns. Sequences shorter than ``kv_len`` bring along stale or
        zero entries past their length; the attention mask excludes them.
        """
        keys = self.keys[layer][:, :, :kv_len].index_select(0, slots)
        values = self.values[layer][:, :, :kv_len].index_select(0, slots)
        return keys, values

    def view(self, layer: int, rows: int, kv_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The first ``rows`` slots up to ``kv_len``, as views: nothing is copied."""
        return self.keys[layer][:rows, :, :kv_len], self.values[layer][:rows, :, :kv_len]


def build_kv_cache(
    config: AppConfig,
    architecture: ModelArchitecture,
    dtype: torch.dtype,
    caps: DeviceCapabilities,
    max_model_len: int,
) -> ContiguousKVCache | PagedKVCache:
    """Construct the KV cache named by ``config.cache.kind``."""
    if config.cache.kind == "paged":
        from inferboost.engine.paged_cache import PagedKVCache

        return PagedKVCache.from_config(config, architecture, dtype, caps, max_model_len)
    return ContiguousKVCache.from_config(config, architecture, dtype, caps, max_model_len)
