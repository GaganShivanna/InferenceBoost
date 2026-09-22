"""Workload construction.

The exact-length guarantee is the reason these exist. If "512 tokens" meant
"roughly 512 tokens", prompt length would stop being a controlled axis and
every prefill measurement would carry unexplained variance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from bench.workloads import LengthSpec, WorkloadSpec, build_requests, safe_token_pool


class TestLengthSpec:
    def test_fixed_returns_the_same_value(self) -> None:
        rng = np.random.default_rng(0)
        assert LengthSpec(kind="fixed", value=42).sample(rng, 5) == [42] * 5

    def test_uniform_stays_within_bounds(self) -> None:
        rng = np.random.default_rng(0)
        draws = LengthSpec(kind="uniform", value=10, low=8, high=12).sample(rng, 200)
        assert min(draws) >= 8 and max(draws) <= 12

    def test_uniform_is_inclusive_of_both_bounds(self) -> None:
        rng = np.random.default_rng(0)
        draws = set(LengthSpec(kind="uniform", value=3, low=2, high=4).sample(rng, 500))
        assert draws == {2, 3, 4}

    def test_uniform_requires_bounds(self) -> None:
        with pytest.raises(ValidationError, match="low and high"):
            LengthSpec(kind="uniform", value=10)

    def test_uniform_rejects_inverted_bounds(self) -> None:
        with pytest.raises(ValidationError, match="must not exceed"):
            LengthSpec(kind="uniform", value=10, low=20, high=5)

    def test_lognormal_mean_matches_the_configured_value(self) -> None:
        # Parameterised so `value` is the arithmetic mean, which is what
        # someone writing a config expects, not the log-mean.
        rng = np.random.default_rng(0)
        draws = LengthSpec(kind="lognormal", value=256, sigma=0.5, high=100_000).sample(rng, 20_000)
        assert float(np.mean(draws)) == pytest.approx(256, rel=0.05)

    def test_lognormal_never_returns_zero_length(self) -> None:
        rng = np.random.default_rng(0)
        assert min(LengthSpec(kind="lognormal", value=2, sigma=2.0).sample(rng, 2000)) >= 1

    def test_lognormal_respects_the_cap(self) -> None:
        rng = np.random.default_rng(0)
        draws = LengthSpec(kind="lognormal", value=100, sigma=1.5, high=200).sample(rng, 2000)
        assert max(draws) <= 200

    def test_sampling_is_reproducible(self) -> None:
        spec = LengthSpec(kind="lognormal", value=64)
        first = spec.sample(np.random.default_rng(5), 50)
        assert first == spec.sample(np.random.default_rng(5), 50)


class TestTokenPool:
    def test_excludes_special_tokens(self, tiny_model: Any) -> None:
        # A stray EOS inside a prompt would truncate it and silently break
        # the exact-length guarantee.
        pool = {int(t) for t in safe_token_pool(tiny_model.tokenizer)}
        assert not pool & set(tiny_model.tokenizer.all_special_ids or [])

    def test_pool_is_non_empty(self, tiny_model: Any) -> None:
        assert len(safe_token_pool(tiny_model.tokenizer)) > 0

    def test_ids_are_within_the_vocabulary(self, tiny_model: Any) -> None:
        pool = safe_token_pool(tiny_model.tokenizer)
        assert int(pool.max()) < tiny_model.architecture.vocab_size


class TestBuildRequests:
    def test_prompt_lengths_are_exact(self, tiny_model: Any) -> None:
        spec = WorkloadSpec(
            name="t",
            num_requests=8,
            warmup_requests=0,
            input_len=LengthSpec(value=37),
        )
        _, measured = build_requests(spec, tiny_model.tokenizer)
        assert all(len(r.prompt_token_ids or ()) == 37 for r in measured)

    def test_output_lengths_are_exact(self, tiny_model: Any) -> None:
        spec = WorkloadSpec(
            name="t", num_requests=4, warmup_requests=0, output_len=LengthSpec(value=23)
        )
        _, measured = build_requests(spec, tiny_model.tokenizer)
        assert all(r.sampling.max_tokens == 23 for r in measured)

    def test_eos_is_ignored_so_every_config_decodes_equally(self, tiny_model: Any) -> None:
        spec = WorkloadSpec(name="t", num_requests=2, warmup_requests=0, ignore_eos=True)
        _, measured = build_requests(spec, tiny_model.tokenizer)
        assert all(r.sampling.ignore_eos for r in measured)

    def test_warmup_requests_are_returned_separately(self, tiny_model: Any) -> None:
        spec = WorkloadSpec(name="t", num_requests=6, warmup_requests=3)
        warm, measured = build_requests(spec, tiny_model.tokenizer)
        assert len(warm) == 3 and len(measured) == 6

    def test_warmup_requests_are_tagged(self, tiny_model: Any) -> None:
        spec = WorkloadSpec(name="t", num_requests=2, warmup_requests=2)
        warm, measured = build_requests(spec, tiny_model.tokenizer)
        assert all(r.metadata["warmup"] for r in warm)
        assert not any(r.metadata["warmup"] for r in measured)

    def test_warmup_draws_from_the_same_distribution(self, tiny_model: Any) -> None:
        # Warmup must exercise the same shapes, or it fails to trigger the
        # compilation and allocation it exists to absorb.
        spec = WorkloadSpec(
            name="t", num_requests=4, warmup_requests=2, input_len=LengthSpec(value=19)
        )
        warm, measured = build_requests(spec, tiny_model.tokenizer)
        assert {len(r.prompt_token_ids or ()) for r in warm + measured} == {19}

    def test_the_same_seed_produces_identical_requests(self, tiny_model: Any) -> None:
        spec = WorkloadSpec(name="t", num_requests=5, warmup_requests=0, seed=11)
        _, first = build_requests(spec, tiny_model.tokenizer)
        _, second = build_requests(spec, tiny_model.tokenizer)
        assert [r.prompt_token_ids for r in first] == [r.prompt_token_ids for r in second]

    def test_different_seeds_produce_different_prompts(self, tiny_model: Any) -> None:
        a = WorkloadSpec(name="t", num_requests=5, warmup_requests=0, seed=1)
        b = WorkloadSpec(name="t", num_requests=5, warmup_requests=0, seed=2)
        _, first = build_requests(a, tiny_model.tokenizer)
        _, second = build_requests(b, tiny_model.tokenizer)
        assert [r.prompt_token_ids for r in first] != [r.prompt_token_ids for r in second]

    def test_prompts_start_with_bos_when_the_model_uses_one(self, tiny_model: Any) -> None:
        bos = tiny_model.tokenizer.bos_token_id
        if bos is None:
            pytest.skip("tokenizer has no BOS token")
        spec = WorkloadSpec(name="t", num_requests=3, warmup_requests=0)
        _, measured = build_requests(spec, tiny_model.tokenizer)
        assert all((r.prompt_token_ids or ())[0] == bos for r in measured)

    def test_metadata_records_the_intended_lengths(self, tiny_model: Any) -> None:
        spec = WorkloadSpec(
            name="probe",
            num_requests=2,
            warmup_requests=0,
            input_len=LengthSpec(value=12),
            output_len=LengthSpec(value=5),
        )
        _, measured = build_requests(spec, tiny_model.tokenizer)
        assert measured[0].metadata == {
            "workload": "probe",
            "input_len": 12,
            "target_output_len": 5,
            "warmup": False,
        }

    def test_greedy_workloads_leave_the_seed_unset(self, tiny_model: Any) -> None:
        spec = WorkloadSpec(name="t", num_requests=2, warmup_requests=0, temperature=0.0)
        _, measured = build_requests(spec, tiny_model.tokenizer)
        assert all(r.sampling.seed is None for r in measured)

    def test_sampled_workloads_seed_each_request_distinctly(self, tiny_model: Any) -> None:
        spec = WorkloadSpec(name="t", num_requests=4, warmup_requests=0, temperature=0.8)
        _, measured = build_requests(spec, tiny_model.tokenizer)
        seeds = [r.sampling.seed for r in measured]
        assert len(set(seeds)) == 4


class TestShippedWorkloads:
    @pytest.mark.parametrize("name", ["short", "long", "mixed", "smoke"])
    def test_they_all_load(self, name: str) -> None:
        assert WorkloadSpec.load(name).name == name

    def test_long_is_prefill_heavy(self) -> None:
        spec = WorkloadSpec.load("long")
        assert spec.input_len.value > spec.output_len.value

    def test_short_is_decode_heavy_relative_to_long(self) -> None:
        short, long = WorkloadSpec.load("short"), WorkloadSpec.load("long")
        assert short.output_len.value > long.output_len.value
