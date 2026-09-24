"""Logits-to-token selection.

Greedy is what parity rests on; the seeded paths are what make sampled runs
reproducible and independent of which other requests share a batch.
"""

from __future__ import annotations

import pytest
import torch
from transformers import RepetitionPenaltyLogitsProcessor

from inferboost.engine.sampler import (
    Sampler,
    apply_repetition_penalty,
    apply_top_k,
    apply_top_p,
    make_generator,
)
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


class TestRepetitionPenalty:
    @pytest.mark.parametrize("penalty", [1.3, 0.7, 2.0])
    @pytest.mark.parametrize("seed", range(5))
    def test_matches_huggingface(self, penalty: float, seed: int) -> None:
        # Random logits straddle zero, and ids repeat, which exercises both
        # branches and the "penalised once, however often" rule.
        torch.manual_seed(seed)
        logits = torch.randn(4, 50) * 3
        history = torch.randint(0, 50, (4, 30))
        expected = RepetitionPenaltyLogitsProcessor(penalty)(history, logits.clone())
        for row in range(4):
            ours = apply_repetition_penalty(logits[row], history[row].tolist(), penalty)
            assert torch.equal(ours, expected[row])

    def test_repeated_ids_are_penalised_once(self) -> None:
        logits = torch.tensor([2.0, -2.0, 1.0])
        out = apply_repetition_penalty(logits, [0, 0, 0, 1, 1], 2.0)
        assert out.tolist() == [1.0, -4.0, 1.0]

    def test_one_is_a_no_op(self) -> None:
        logits = torch.randn(1, 20)
        params = SamplingParams(repetition_penalty=1.0)
        assert Sampler()(logits, [params], [None]) == Sampler()(logits, [GREEDY], [None])
        assert torch.equal(apply_repetition_penalty(logits[0], [1, 2, 3], 1.0), logits[0])

    def test_applies_under_greedy(self) -> None:
        # Token 1 leads, but it is already in context and the penalty drops
        # it below token 2 -- exactly what HF's greedy generate() does.
        logits = torch.tensor([[0.0, 3.0, 2.5]])
        penalised = SamplingParams(repetition_penalty=1.3)
        assert Sampler()(logits, [GREEDY], [None]) == [1]
        assert Sampler()(logits, [penalised], [None], [[1]]) == [2]

    def test_negative_logits_are_pushed_further_down(self) -> None:
        # Dividing a negative logit would *raise* it; HF multiplies instead.
        logits = torch.tensor([[-1.0, -1.2]])
        assert Sampler()(logits, [SamplingParams(repetition_penalty=1.5)], [None], [[0]]) == [1]

    def test_is_per_row(self) -> None:
        logits = torch.tensor([[0.0, 3.0, 2.5], [0.0, 3.0, 2.5]])
        params = [SamplingParams(repetition_penalty=1.3), GREEDY]
        assert Sampler()(logits, params, [None, None], [[1], [1]]) == [2, 1]
        other_history = Sampler()(logits, params[:1] * 2, [None, None], [[1], [2]])
        assert other_history == [2, 1]

    def test_does_not_modify_the_callers_logits(self) -> None:
        logits = torch.tensor([[0.0, 3.0, 2.5]])
        before = logits.clone()
        Sampler()(logits, [SamplingParams(repetition_penalty=1.3)], [None], [[1]])
        assert torch.equal(logits, before)

    def test_runs_before_sampling(self) -> None:
        # top_k=1 keeps whatever leads *after* the penalty.
        logits = torch.tensor([[0.0, 3.0, 2.5]]).repeat(50, 1)
        params = [SamplingParams(temperature=1.0, top_k=1, repetition_penalty=1.3)] * 50
        tokens = Sampler()(logits, params, [gen(i) for i in range(50)], [[1]] * 50)
        assert set(tokens) == {2}

    def test_missing_history_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="token_ids"):
            Sampler()(torch.zeros(1, 4), [SamplingParams(repetition_penalty=1.2)], [None])


def test_batch_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="mismatch"):
        Sampler()(torch.zeros(2, 4), [GREEDY], [None])
    with pytest.raises(ValueError, match="mismatch"):
        Sampler()(torch.zeros(1, 4), [GREEDY], [None], [[1], [2]])
