"""The contiguous KV cache and its slot allocator.

The allocator is the one piece of the engine where a bug corrupts output
silently instead of crashing: two live sequences sharing a slot overwrite each
other's keys and both keep generating plausible-looking tokens. Hence the
property test rather than a handful of examples.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from inferboost.engine.kv_cache import (
    CacheExhaustedError,
    CacheGeometry,
    ContiguousKVCache,
    SlotAllocator,
)


def make_cache(num_slots: int = 3, max_len: int = 10) -> ContiguousKVCache:
    geometry = CacheGeometry(
        num_layers=2, num_slots=num_slots, num_kv_heads=2, max_model_len=max_len, head_dim=4
    )
    return ContiguousKVCache(geometry, torch.float32, "cpu")


class TestSlotAllocator:
    @settings(max_examples=200, deadline=None)
    @given(
        num_slots=st.integers(min_value=1, max_value=16),
        ops=st.lists(st.tuples(st.booleans(), st.integers(min_value=0, max_value=1000))),
    )
    def test_never_double_allocates_and_frees_everything(
        self, num_slots: int, ops: list[tuple[bool, int]]
    ) -> None:
        alloc = SlotAllocator(num_slots)
        live: set[int] = set()

        for is_alloc, pick in ops:
            if is_alloc:
                if len(live) == num_slots:
                    with pytest.raises(CacheExhaustedError):
                        alloc.allocate()
                    continue
                slot = alloc.allocate()
                assert slot not in live, "slot handed out twice"
                assert 0 <= slot < num_slots
                live.add(slot)
            elif live:
                slot = sorted(live)[pick % len(live)]
                alloc.free(slot)
                live.remove(slot)
            assert alloc.num_free + alloc.num_allocated == num_slots
            assert alloc.num_allocated == len(live)

        for slot in list(live):
            alloc.free(slot)
        assert alloc.num_free == num_slots
        assert sorted(alloc.allocate() for _ in range(num_slots)) == list(range(num_slots))

    def test_double_free_is_rejected(self) -> None:
        alloc = SlotAllocator(2)
        slot = alloc.allocate()
        alloc.free(slot)
        with pytest.raises(ValueError, match="not allocated"):
            alloc.free(slot)

    def test_lowest_free_slot_first(self) -> None:
        # Deterministic placement keeps engine test failures reproducible.
        alloc = SlotAllocator(4)
        assert [alloc.allocate() for _ in range(3)] == [0, 1, 2]
        alloc.free(1)
        assert alloc.allocate() == 1

    def test_zero_slots_is_a_config_error(self) -> None:
        with pytest.raises(ValueError):
            SlotAllocator(0)


class TestContiguousKVCache:
    def test_buffers_are_preallocated_per_layer(self) -> None:
        cache = make_cache(num_slots=3, max_len=10)
        assert len(cache.keys) == len(cache.values) == 2
        for buf in [*cache.keys, *cache.values]:
            assert buf.shape == (3, 2, 10, 4)

    def test_total_bytes_matches_the_buffers(self) -> None:
        cache = make_cache()
        actual = sum(b.numel() * b.element_size() for b in [*cache.keys, *cache.values])
        assert cache.geometry.total_bytes(torch.float32) == actual

    def test_prefill_then_decode_round_trips(self) -> None:
        cache = make_cache()
        a, b = cache.allocate(), cache.allocate()
        ka = torch.randn(1, 2, 3, 4)
        kb = torch.randn(1, 2, 5, 4)
        cache.write_prefill(0, a, ka, ka * 2)
        cache.write_prefill(0, b, kb, kb * 2)

        new = torch.randn(2, 2, 1, 4)
        slots = torch.tensor([a, b])
        cache.write_decode(0, slots, torch.tensor([3, 5]), new, new * 2)
        keys, values = cache.read(0, slots, kv_len=6)

        assert keys.shape == (2, 2, 6, 4)
        torch.testing.assert_close(keys[0, :, :3], ka[0])
        torch.testing.assert_close(keys[0, :, 3], new[0, :, 0])
        torch.testing.assert_close(keys[1, :, :5], kb[0])
        torch.testing.assert_close(keys[1, :, 5], new[1, :, 0])
        torch.testing.assert_close(values, keys * 2)

    def test_sequences_do_not_see_each_others_slots(self) -> None:
        cache = make_cache()
        a, b = cache.allocate(), cache.allocate()
        cache.write_prefill(1, a, torch.ones(1, 2, 4, 4), torch.ones(1, 2, 4, 4))
        keys, _ = cache.read(1, torch.tensor([b]), kv_len=4)
        assert torch.count_nonzero(keys) == 0

    def test_free_resets_the_length(self) -> None:
        cache = make_cache()
        slot = cache.allocate()
        cache.lengths[slot] = 7
        cache.free(slot)
        assert cache.lengths[slot] == 0
        assert cache.num_free_slots == cache.num_slots

    def test_prefill_longer_than_a_slot_is_rejected(self) -> None:
        cache = make_cache(max_len=4)
        slot = cache.allocate()
        with pytest.raises(ValueError, match="capacity"):
            cache.write_prefill(0, slot, torch.zeros(1, 2, 5, 4), torch.zeros(1, 2, 5, 4))
