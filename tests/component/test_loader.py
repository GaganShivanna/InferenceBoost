"""Model loading against a real (tiny) checkpoint."""

from __future__ import annotations

from typing import Any

import torch

from inferboost.models.loader import load_model


class TestLoading:
    def test_weights_land_on_the_resolved_device(self, tiny_model: Any) -> None:
        assert next(tiny_model.model.parameters()).device.type == tiny_model.device.type

    def test_dtype_matches_what_was_requested(self, tiny_model: Any) -> None:
        assert tiny_model.dtype is torch.float32
        assert next(tiny_model.model.parameters()).dtype is torch.float32

    def test_model_is_in_eval_mode(self, tiny_model: Any) -> None:
        # Dropout during inference would make the parity tests flaky in a way
        # that looks like a scheduler bug.
        assert not tiny_model.model.training

    def test_architecture_is_read_from_the_checkpoint(self, tiny_model: Any) -> None:
        arch = tiny_model.architecture
        assert arch.num_layers > 0
        assert arch.num_kv_heads > 0
        assert arch.head_dim > 0


class TestTokenizer:
    def test_pad_token_is_always_available(self, tiny_model: Any) -> None:
        # Batched generation needs one; most causal LMs ship without it.
        assert tiny_model.tokenizer.pad_token_id is not None

    def test_padding_is_on_the_left(self, tiny_model: Any) -> None:
        # Right padding makes a decoder-only model continue from pad tokens.
        assert tiny_model.tokenizer.padding_side == "left"

    def test_encode_decode_round_trips(self, tiny_model: Any) -> None:
        text = "The quick brown fox"
        assert tiny_model.decode(tiny_model.encode(text)).strip() == text

    def test_eos_ids_are_collected(self, tiny_model: Any) -> None:
        assert tiny_model.eos_token_ids
        assert all(isinstance(i, int) for i in tiny_model.eos_token_ids)

    def test_decode_delta_matches_full_decode(self, tiny_model: Any) -> None:
        ids = tiny_model.encode("Hello world")
        text = ""
        so_far: list[int] = []
        for token_id in ids:
            text += tiny_model.decode_delta(so_far, token_id, text)
            so_far.append(token_id)
        assert text == tiny_model.decode(ids)


class TestLengthClamping:
    def test_max_model_len_is_capped_by_position_embeddings(self, tiny_config: Any) -> None:
        # Asking for more context than the model has embeddings for should
        # clamp rather than produce garbage at long prompt lengths.
        arch_limit = load_model(tiny_config).architecture.max_position_embeddings
        greedy = tiny_config.model_copy(
            update={"model": tiny_config.model.model_copy(update={"max_model_len": 999_999})}
        )
        assert load_model(greedy).max_model_len == arch_limit


class TestDescription:
    def test_describe_names_the_model_and_dtype(self, tiny_model: Any) -> None:
        text = tiny_model.describe()
        assert "float32" in text and "layers=" in text
