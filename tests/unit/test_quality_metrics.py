"""Agreement arithmetic.

Pure comparison logic, tested without a model. The three metrics disagree by
design, and the cases below are the ones where they disagree most: that is
exactly when a quantization result gets misreported.
"""

from __future__ import annotations

import pytest

from eval.quality import AgreementReport, QualityReport, compare_token_ids


class TestCompareTokenIds:
    def test_identical_sequences_score_perfectly(self) -> None:
        exact, positional, prefix = compare_token_ids([1, 2, 3], [1, 2, 3])
        assert exact and positional == 1.0 and prefix == 1.0

    def test_completely_different_sequences_score_zero(self) -> None:
        exact, positional, prefix = compare_token_ids([9, 8, 7], [1, 2, 3])
        assert not exact and positional == 0.0 and prefix == 0.0

    def test_prefix_match_measures_where_divergence_starts(self) -> None:
        _, _, prefix = compare_token_ids([1, 2, 9, 9], [1, 2, 3, 4])
        assert prefix == pytest.approx(0.5)

    def test_positional_agreement_can_flatter_a_bad_generation(self) -> None:
        # Diverges immediately, then realigns by coincidence. Positional
        # agreement says 75%; prefix match correctly says 0%. This is why
        # prefix match is the headline number.
        _, positional, prefix = compare_token_ids([9, 2, 3, 4], [1, 2, 3, 4])
        assert positional == pytest.approx(0.75)
        assert prefix == 0.0

    def test_a_truncated_generation_is_not_exact(self) -> None:
        exact, _, prefix = compare_token_ids([1, 2], [1, 2, 3, 4])
        assert not exact
        # It reproduced the first half before stopping early.
        assert prefix == pytest.approx(0.5)

    def test_an_overlong_generation_is_not_exact(self) -> None:
        exact, _, prefix = compare_token_ids([1, 2, 3, 4, 5], [1, 2, 3, 4])
        assert not exact
        assert prefix == pytest.approx(1.0)

    def test_empty_reference_is_handled(self) -> None:
        assert compare_token_ids([], []) == (True, 1.0, 1.0)

    def test_divergence_on_the_final_token(self) -> None:
        _, _, prefix = compare_token_ids([1, 2, 3, 9], [1, 2, 3, 4])
        assert prefix == pytest.approx(0.75)


class TestAgreementReport:
    def test_full_agreement_is_lossless(self) -> None:
        report = AgreementReport(
            num_prompts=4, exact_match_rate=1.0, token_agreement=1.0, mean_prefix_match=1.0
        )
        assert report.is_lossless

    def test_any_divergence_is_not_lossless(self) -> None:
        report = AgreementReport(
            num_prompts=4, exact_match_rate=0.75, token_agreement=0.99, mean_prefix_match=0.98
        )
        assert not report.is_lossless

    def test_dict_export_counts_divergences(self) -> None:
        report = AgreementReport(
            num_prompts=4,
            exact_match_rate=0.5,
            token_agreement=0.9,
            mean_prefix_match=0.8,
            diverged=["a", "b"],
        )
        assert report.to_dict()["num_diverged"] == 2


class TestQualityReport:
    def test_perplexity_delta_is_relative_and_signed(self) -> None:
        # Positive means worse, which is the direction a reader expects.
        report = QualityReport(model="m", dtype="int8", perplexity=11.0, reference_perplexity=10.0)
        assert report.perplexity_delta == pytest.approx(0.1)

    def test_an_improvement_is_negative(self) -> None:
        report = QualityReport(model="m", dtype="fp16", perplexity=9.0, reference_perplexity=10.0)
        assert report.perplexity_delta == pytest.approx(-0.1)

    def test_delta_is_none_without_a_reference(self) -> None:
        assert QualityReport(model="m", dtype="fp16", perplexity=9.0).perplexity_delta is None

    def test_zero_reference_does_not_divide_by_zero(self) -> None:
        report = QualityReport(model="m", dtype="fp16", perplexity=9.0, reference_perplexity=0.0)
        assert report.perplexity_delta is None

    def test_report_is_json_serialisable(self) -> None:
        import json

        json.dumps(QualityReport(model="m", dtype="fp16", perplexity=9.0).to_dict())
