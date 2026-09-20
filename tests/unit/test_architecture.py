"""Attention geometry extraction.

M4 sizes the KV cache from these numbers. Getting ``num_kv_heads`` wrong on a
grouped-query model over-allocates the cache by the GQA ratio -- 7x on
Qwen2.5-0.5B -- which does not crash, it just silently caps concurrency at a
fraction of what the GPU could hold. So the config-shape edge cases are
tested directly rather than through a downloaded model.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from inferboost.models.loader import ModelArchitecture


def hf_config(**overrides: object) -> SimpleNamespace:
    base: dict[str, object] = {
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "hidden_size": 896,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class TestExtraction:
    def test_reads_the_obvious_fields(self) -> None:
        arch = ModelArchitecture.from_hf_config(hf_config())
        assert arch.num_layers == 24
        assert arch.num_attention_heads == 14
        assert arch.vocab_size == 151936

    def test_grouped_query_attention_is_detected(self) -> None:
        arch = ModelArchitecture.from_hf_config(hf_config(num_key_value_heads=2))
        assert arch.num_kv_heads == 2
        assert arch.uses_grouped_query_attention

    def test_missing_kv_heads_means_multi_head_attention(self) -> None:
        arch = ModelArchitecture.from_hf_config(hf_config())
        assert arch.num_kv_heads == arch.num_attention_heads
        assert not arch.uses_grouped_query_attention

    def test_null_kv_heads_is_treated_as_missing(self) -> None:
        # Some configs serialise the field as null rather than omitting it.
        arch = ModelArchitecture.from_hf_config(hf_config(num_key_value_heads=None))
        assert arch.num_kv_heads == 14

    def test_head_dim_defaults_to_hidden_over_heads(self) -> None:
        assert ModelArchitecture.from_hf_config(hf_config()).head_dim == 64

    def test_explicit_head_dim_wins_over_division(self) -> None:
        # Qwen3 and Gemma state head_dim explicitly and it does not equal
        # hidden_size // num_attention_heads.
        arch = ModelArchitecture.from_hf_config(hf_config(head_dim=128))
        assert arch.head_dim == 128

    def test_missing_position_embeddings_falls_back(self) -> None:
        config = hf_config()
        del config.max_position_embeddings
        assert ModelArchitecture.from_hf_config(config).max_position_embeddings == 2048


class TestCacheSizing:
    def test_counts_keys_and_values_across_layers(self) -> None:
        arch = ModelArchitecture.from_hf_config(hf_config(num_key_value_heads=2))
        # 2 (K and V) * 24 layers * 2 kv heads * 64 dim * 2 bytes
        assert arch.kv_bytes_per_token(torch.float16) == 2 * 24 * 2 * 64 * 2

    def test_fp32_costs_twice_fp16(self) -> None:
        arch = ModelArchitecture.from_hf_config(hf_config())
        assert arch.kv_bytes_per_token(torch.float32) == 2 * arch.kv_bytes_per_token(torch.float16)

    def test_gqa_shrinks_the_cache_proportionally(self) -> None:
        mha = ModelArchitecture.from_hf_config(hf_config(num_key_value_heads=14))
        gqa = ModelArchitecture.from_hf_config(hf_config(num_key_value_heads=2))
        assert mha.kv_bytes_per_token(torch.float16) == 7 * gqa.kv_bytes_per_token(torch.float16)

    def test_sizing_is_plausible_for_a_real_model(self) -> None:
        # Qwen2.5-0.5B geometry: a 2048-token sequence should cost a few MiB
        # of fp16 cache, not a few hundred.
        arch = ModelArchitecture.from_hf_config(hf_config(num_key_value_heads=2))
        mib = arch.kv_bytes_per_token(torch.float16) * 2048 / 1024**2
        assert 1 < mib < 100


class TestArchitectureIsFrozen:
    def test_cannot_be_mutated(self) -> None:
        import dataclasses

        arch = ModelArchitecture.from_hf_config(hf_config())
        with pytest.raises(dataclasses.FrozenInstanceError):
            arch.num_layers = 1  # type: ignore[misc]
