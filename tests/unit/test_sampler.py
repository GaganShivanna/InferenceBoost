"""Logits-to-token selection.

Greedy is what parity rests on; the seeded paths are what make sampled runs
reproducible and independent of which other requests share a batch.
"""

from __future__ import annotations

import pytest
import torch

from inferboost.engine.sampler import Sampler, apply_top_k, apply_top_p, make_generator
from inferboost.types import SamplingParams

CPU = torch.device("cpu")
GREEDY = SamplingParams()
HOT = SamplingParams(temperature=1.0)


def gen(seed: int) -> torch.Generator:
    return make_generator(seed, CPU)


class TestGreedy:
    def test_picks_the_argmax_per_row(self) -> None:
        logits = torch.tensor([[0.1, 3.0, 0.2], [5.0, 0.0, 1.0]])
        assert Sampler()(logits, [GREEDY, GREEDY], [None, None]) == [1, 0]

    def test_ties_resolve_to_the_lowest_index(self) -> None:
        # Same rule as torch.argmax inside generate(); otherwise parity would
        # break on exact ties.
        logits = torch.tensor([[1.0, 2.0, 2.0]])
        assert Sampler()(logits, [GREEDY], [None]) == [1]

    def test_half_precision_logits_are_accepted(self) -> None:
        logits = torch.tensor([[0.0, 1.0]], dtype=torch.float16)
        assert Sampler()(logits, [GREEDY], [None]) == [1]


class TestFiltering:
    def test_top_k_keeps_exactly_k(self) -> None:
        logits = torch.tensor([1.0, 4.0, 3.0, 2.0])
        kept = torch.isfinite(apply_top_k(logits, 2))
        assert kept.tolist() == [False, True, True, False]

    def test_top_k_zero_disables_it(self) -> None:
        logits = torch.randn(10)
        assert torch.equal(apply_top_k(logits, 0), logits)

    def test_top_p_keeps_the_smallest_set_reaching_the_mass(self) -> None:
        probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
        kept = torch.isfinite(apply_top_p(probs.log(), 0.75))
        assert kept.tolist() == [True, True, False, False]

    def test_top_p_always_keeps_the_most_likely_token(self) -> None:
        probs = torch.tensor([0.9, 0.1])
        kept = torch.isfinite(apply_top_p(probs.log(), 0.01))
        assert kept.tolist() == [True, False]

    def test_filtered_tokens_are_never_sampled(self) -> None:
        logits = torch.tensor([[0.0, 0.1, 0.2, 5.0, 0.3]]).repeat(200, 1)
        params = [SamplingParams(temperature=5.0, top_k=1)] * 200
        tokens = Sampler()(logits, params, [gen(i) for i in range(200)])
        assert set(tokens) == {3}


class TestSeeding:
    def test_same_seed_same_tokens(self) -> None:
        logits = torch.randn(1, 1000)
        runs = [[Sampler()(logits, [HOT], [g])[0] for _ in range(20)] for g in (gen(7), gen(7))]
        assert runs[0] == runs[1]

    def test_different_seeds_diverge(self) -> None:
        logits = torch.zeros(1, 1000)
        a = [Sampler()(logits, [HOT], [g])[0] for g in [gen(1)] * 20]
        b = [Sampler()(logits, [HOT], [g])[0] for g in [gen(2)] * 20]
        assert a != b

    def test_a_row_does_not_depend_on_its_batch_neighbours(self) -> None:
        # With one shared RNG, adding a request ahead of this one would shift
        # its random stream and change its output.
        target = torch.randn(1000)
        alone = Sampler()(target.unsqueeze(0), [HOT], [gen(42)])
        noise = torch.randn(3, 1000)
        batch = torch.cat([noise, target.unsqueeze(0)])
        together = Sampler()(batch, [HOT] * 4, [gen(1), gen(2), gen(3), gen(42)])
        assert together[3] == alone[0]

    def test_mixed_greedy_and_sampled_rows(self) -> None:
        logits = torch.tensor([[0.0, 9.0], [0.0, 9.0]])
        tokens = Sampler()(logits, [GREEDY, HOT], [None, gen(0)])
        assert tokens[0] == 1


def test_batch_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="mismatch"):
        Sampler()(torch.zeros(2, 4), [GREEDY], [None])
