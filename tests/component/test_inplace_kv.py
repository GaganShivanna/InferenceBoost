"""In-place decode must change where keys are read from, never what comes out."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from inferboost.engine.cuda_graphs import inplace_kv_bucket, row_bucket
from inferboost.engine.decode_attention import grouped_decode_attention
from inferboost.engine.engine import LLMEngine
from inferboost.engine.kv_cache import ContiguousKVCache
from inferboost.engine.paged_cache import PagedKVCache
from inferboost.engine.runner import ModelRunner
from inferboost.models.loader import ModelArchitecture
from inferboost.types import GenerationRequest, SamplingParams


def _with_optim(config: Any, **optim: Any) -> Any:
    return config.model_copy(update={"optim": config.optim.model_copy(update=optim)})


def _grouped(tiny_model: Any, device: str = "cpu") -> Any:
    """The tiny model rebuilt with 4 query heads per key/value head, like Llama 3.1."""
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=tiny_model.architecture.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        attn_implementation="sdpa",
    )
    return dataclasses.replace(
        tiny_model,
        model=LlamaForCausalLM(config).to(device).eval(),
        architecture=ModelArchitecture.from_hf_config(config),
        device=torch.device(device),
    )


def _requests() -> list[GenerationRequest]:
    # Staggered lengths and more requests than slots: slots are freed out of
    # order and refilled mid-run, so idle and just-prefilled rows both occur.
    return [
        GenerationRequest(
            prompt="Hello world " * (1 + (5 * i) % 7),
            sampling=SamplingParams(max_tokens=3 + (7 * i) % 19, ignore_eos=True),
        )
        for i in range(14)
    ]


def _tokens(engine: LLMEngine) -> list[list[int]]:
    requests = _requests()
    streams = engine.generate_sync(requests)
    return [[e.token_id for e in streams[r.request_id]] for r in requests]


def test_grouped_attention_equals_expanding_the_heads() -> None:
    torch.manual_seed(0)
    query = torch.randn(3, 8, 1, 16)
    key, value = torch.randn(3, 2, 11, 16), torch.randn(3, 2, 11, 16)
    mask = (torch.arange(11) <= torch.tensor([[10], [4], [0]]))[:, None, None, :]
    module = torch.nn.Module()
    module.num_key_value_groups = 4  # type: ignore[assignment]
    expected, _ = sdpa_attention_forward(module, query, key, value, mask, scaling=0.25)
    actual, _ = grouped_decode_attention(module, query, key, value, mask, scaling=0.25)
    torch.testing.assert_close(actual, expected)


def test_grouped_attention_refuses_prefill() -> None:
    kv = torch.zeros(1, 2, 4, 8)
    with pytest.raises(ValueError, match="one query position"):
        grouped_decode_attention(torch.nn.Module(), torch.zeros(1, 4, 3, 8), kv, kv, None)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("batched_prefill", [False, True])
def test_engine_tokens_are_unchanged(
    tiny_config: Any, tiny_model: Any, grouped: bool, batched_prefill: bool
) -> None:
    model = _grouped(tiny_model) if grouped else tiny_model
    config = _with_optim(tiny_config, batched_prefill=batched_prefill)
    inplace = LLMEngine(_with_optim(config, inplace_kv=True), model)
    assert inplace.runner.inplace_kv
    assert _tokens(inplace) == _tokens(LLMEngine(config, model))
    assert model.model.config._attn_implementation == "sdpa"


def test_idle_slots_keep_their_history(tiny_config: Any, tiny_model: Any) -> None:
    # Slot 0 is live but sits out several steps while slot 2 decodes above it.
    model = _grouped(tiny_model)

    def run(inplace: bool) -> torch.Tensor:
        cache = ContiguousKVCache.from_config(
            tiny_config, model.architecture, model.dtype, model.caps, 32
        )
        runner = ModelRunner(model, cache, inplace_kv=inplace)
        for slot, ids in enumerate(([3, 4, 5], [6, 7], [8, 9, 10, 11])):
            assert cache.allocate() == slot
            runner.prefill(slot, ids)
        cache.free(1)
        alone = [runner.decode([2], [t]) for t in (1, 2, 3)]
        assert cache.lengths[:3] == [3, 0, 7]
        return torch.cat([*alone, runner.decode([2, 0], [4, 5])])

    torch.testing.assert_close(run(True), run(False), rtol=1e-4, atol=1e-5)


def test_view_shares_the_cache_memory(tiny_config: Any, tiny_model: Any) -> None:
    cache = ContiguousKVCache.from_config(
        tiny_config, tiny_model.architecture, tiny_model.dtype, tiny_model.caps, 32
    )
    keys, values = cache.view(0, 3, 7)
    assert keys.shape[0] == 3 and keys.shape[2] == 7
    assert keys.data_ptr() == cache.keys[0].data_ptr()
    assert values.data_ptr() == cache.values[0].data_ptr()


def test_paged_cache_ignores_the_flag(tiny_config: Any, tiny_model: Any) -> None:
    cache = PagedKVCache.from_config(
        tiny_config, tiny_model.architecture, tiny_model.dtype, tiny_model.caps, 64
    )
    assert ModelRunner(tiny_model, cache, inplace_kv=True).inplace_kv is False


def test_buckets_cover_every_shape_within_limits() -> None:
    assert [row_bucket(n, 32) for n in (1, 2, 3, 5, 9, 17, 32)] == [1, 2, 4, 8, 16, 24, 32]
    assert row_bucket(5, 6) == 6
    assert inplace_kv_bucket(1, 2048) == 128
    assert inplace_kv_bucket(1031, 2048) == 1152
    assert inplace_kv_bucket(200, 200) == 200
    for n in range(1, 2049):
        assert n <= inplace_kv_bucket(n, 2048) <= 2048


@pytest.mark.gpu
def test_graphed_inplace_decode_matches_on_cuda(tiny_config: Any) -> None:
    from inferboost.device import detect
    from inferboost.models.loader import load_model

    config = tiny_config.model_copy(update={"device": "cuda"})
    model = _grouped(load_model(config, detect("cuda")), "cuda")
    expected = _tokens(LLMEngine(config, model))
    assert _tokens(LLMEngine(_with_optim(config, inplace_kv=True), model)) == expected

    engine = LLMEngine(_with_optim(config, inplace_kv=True, cuda_graphs=True), model)
    engine.runner.precapture_graphs(engine.kv_cache.num_slots)
    pool = engine.runner._graph_pool
    assert pool is not None and pool._graphs and not pool.disabled
    captured = len(pool._graphs)
    assert _tokens(engine) == expected
    assert len(pool._graphs) == captured
