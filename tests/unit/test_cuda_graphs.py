"""CUDA-graph decode is CUDA-only; CPU keeps the eager path."""

from __future__ import annotations

from typing import Any

from inferboost.engine.cuda_graphs import kv_bucket
from inferboost.engine.engine import LLMEngine
from inferboost.engine.kv_cache import ContiguousKVCache
from inferboost.engine.paged_cache import PagedKVCache
from inferboost.engine.runner import ModelRunner
from inferboost.types import GenerationRequest, SamplingParams


def test_kv_bucket_picks_the_next_size() -> None:
    assert kv_bucket(1, 2048) == 64
    assert kv_bucket(64, 2048) == 64
    assert kv_bucket(65, 2048) == 128
    assert kv_bucket(2000, 2048) == 2048
    assert kv_bucket(129, 128) == 128


def test_graphs_are_skipped_on_cpu(tiny_config: Any, tiny_model: Any) -> None:
    cache = ContiguousKVCache.from_config(
        tiny_config, tiny_model.architecture, tiny_model.dtype, tiny_model.caps, 64
    )
    runner = ModelRunner(tiny_model, cache, cuda_graphs=True)
    assert runner.cuda_graphs is False


def test_graphs_are_skipped_for_paged_cache(tiny_config: Any, tiny_model: Any) -> None:
    cfg = tiny_config.model_copy(
        update={"cache": tiny_config.cache.model_copy(update={"kind": "paged"})}
    )
    cache = PagedKVCache.from_config(
        cfg, tiny_model.architecture, tiny_model.dtype, tiny_model.caps, 64
    )
    runner = ModelRunner(tiny_model, cache, cuda_graphs=True)
    assert runner.cuda_graphs is False


def test_cuda_graphs_flag_does_not_change_greedy_tokens(
    tiny_config: Any, tiny_model: Any
) -> None:
    cfg = tiny_config.model_copy(
        update={"optim": tiny_config.optim.model_copy(update={"cuda_graphs": True})}
    )
    eager = LLMEngine(tiny_config, tiny_model)
    graphed = LLMEngine(cfg, tiny_model)
    prompts = ["Hello world", "a"]
    reqs = [GenerationRequest(prompt=p, sampling=SamplingParams(max_tokens=6)) for p in prompts]
    left = eager.generate_sync(reqs)
    right = graphed.generate_sync(
        [
            GenerationRequest(
                prompt=p, request_id=r.request_id, sampling=SamplingParams(max_tokens=6)
            )
            for p, r in zip(prompts, reqs, strict=True)
        ]
    )
    for req in reqs:
        assert [e.token_id for e in left[req.request_id]] == [
            e.token_id for e in right[req.request_id]
        ]
