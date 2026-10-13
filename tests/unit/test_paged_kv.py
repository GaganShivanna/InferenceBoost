"""The paged KV cache: block tables, not slots of max_model_len."""

from __future__ import annotations

import pytest
import torch

from inferboost.engine.kv_cache import CacheExhaustedError
from inferboost.engine.paged_cache import PagedGeometry, PagedKVCache, ceil_div


def make_cache(
    num_slots: int = 3, max_len: int = 10, block_size: int = 4, num_blocks: int = 16
) -> PagedKVCache:
    geometry = PagedGeometry(
        num_layers=2,
        num_slots=num_slots,
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=2,
        max_model_len=max_len,
        head_dim=4,
    )
    return PagedKVCache(geometry, torch.float32, "cpu")


class TestCeilDiv:
    def test_exact(self) -> None:
        assert ceil_div(8, 4) == 2

    def test_rounds_up(self) -> None:
        assert ceil_div(9, 4) == 3

    def test_zero(self) -> None:
        assert ceil_div(0, 4) == 0


class TestPagedKVCache:
    def test_buffers_are_preallocated_per_layer(self) -> None:
        cache = make_cache(num_blocks=8, block_size=4)
        assert len(cache.keys) == len(cache.values) == 2
        for buf in [*cache.keys, *cache.values]:
            assert buf.shape == (8, 2, 4, 4)

    def test_allocate_claims_blocks_for_the_prompt(self) -> None:
        cache = make_cache(block_size=4, num_blocks=8)
        slot = cache.allocate(9)
        assert len(cache._tables[slot]) == 3
        assert cache.num_free_blocks == 5

    def test_prefill_then_decode_round_trips(self) -> None:
        cache = make_cache(block_size=4, max_len=16, num_blocks=16)
        a, b = cache.allocate(3), cache.allocate(5)
        ka = torch.randn(1, 2, 3, 4)
        kb = torch.randn(1, 2, 5, 4)
        cache.write_prefill(0, a, ka, ka * 2)
        cache.write_prefill(0, b, kb, kb * 2)
        cache.lengths[a] = 3
        cache.lengths[b] = 5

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

    def test_sequences_do_not_see_each_others_blocks(self) -> None:
        cache = make_cache()
        a, b = cache.allocate(4), cache.allocate(4)
        cache.write_prefill(1, a, torch.ones(1, 2, 4, 4), torch.ones(1, 2, 4, 4))
        cache.lengths[a] = 4
        keys, _ = cache.read(1, torch.tensor([b]), kv_len=4)
        assert torch.count_nonzero(keys) == 0

    def test_free_returns_blocks_and_resets_length(self) -> None:
        cache = make_cache(num_blocks=8, block_size=4)
        slot = cache.allocate(8)
        cache.lengths[slot] = 8
        cache.free(slot)
        assert cache.lengths[slot] == 0
        assert cache.num_free_slots == cache.num_slots
        assert cache.num_free_blocks == cache.geometry.num_blocks

    def test_can_append_reserves_a_block_at_a_boundary(self) -> None:
        cache = make_cache(num_slots=2, block_size=4, num_blocks=3)
        a = cache.allocate(4)
        cache.lengths[a] = 4
        cache.begin_schedule()
        assert cache.can_append(a)
        b_tokens = 4
        # One block left after the reservation; a 4-token admit needs one block.
        assert cache.can_allocate(b_tokens)

    def test_can_append_fails_when_the_pool_is_empty(self) -> None:
        cache = make_cache(num_slots=2, block_size=4, num_blocks=1)
        a = cache.allocate(4)
        cache.lengths[a] = 4
        cache.begin_schedule()
        assert not cache.can_append(a)

    def test_growth_reservation_is_released_on_free(self) -> None:
        cache = make_cache(num_slots=2, block_size=4, num_blocks=2)
        a = cache.allocate(4)
        cache.lengths[a] = 4
        cache.begin_schedule()
        assert cache.can_append(a)
        cache.free(a)
        b = cache.allocate(4)
        cache.lengths[b] = 4
        cache.begin_schedule()
        assert cache.can_append(b)

    def test_exhausted_block_pool_raises(self) -> None:
        cache = make_cache(num_slots=2, block_size=4, num_blocks=1)
        cache.allocate(4)
        with pytest.raises(CacheExhaustedError):
            cache.allocate(4)

    def test_prefill_longer_than_capacity_is_rejected(self) -> None:
        cache = make_cache(max_len=4, block_size=4, num_blocks=4)
        slot = cache.allocate(4)
        with pytest.raises(ValueError, match="capacity"):
            cache.write_prefill(0, slot, torch.zeros(1, 2, 5, 4), torch.zeros(1, 2, 5, 4))
