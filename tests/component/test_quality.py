"""Quality gates against a real (tiny) model.

The two tests that matter are the ones the plan names: an identical model
must score 100% agreement, and a deliberately damaged model must score
lower. Everything else here protects those two from being accidentally
trivially satisfiable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from eval.datasets import EvalPrompt, load_corpus, load_prompts
from eval.quality import (
    AgreementReport,
    QualityReport,
    ReferenceSet,
    build_reference,
    compute_perplexity,
    evaluate,
    evaluate_agreement,
    gate_failures,
    greedy_generate,
    serve_greedy,
)
from tests.component.helpers import REPEAT_PRONE_PROMPTS, repeat_prone_ids


@pytest.fixture(scope="module")
def prompts() -> list[EvalPrompt]:
    return load_prompts()[:4]


@pytest.fixture(scope="module")
def reference(tiny_model: Any, prompts: list[EvalPrompt]) -> ReferenceSet:
    return build_reference(tiny_model, prompts, max_tokens=8)


class TestDatasets:
    def test_prompt_set_loads(self) -> None:
        assert len(load_prompts()) >= 20

    def test_prompt_ids_are_unique(self) -> None:
        ids = [p.id for p in load_prompts()]
        assert len(ids) == len(set(ids))

    def test_prompts_span_several_categories(self) -> None:
        # Quantization damage is not uniform across task types; a set of only
        # factual one-liners would miss degradation in longer generations.
        assert len({p.category for p in load_prompts()}) >= 5

    def test_corpus_loads(self) -> None:
        assert len(load_corpus()) > 1000

    def test_missing_prompt_file_is_a_clear_error(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="prompt set"):
            load_prompts(tmp_path / "nope.jsonl")

    def test_empty_corpus_is_rejected(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.txt"
        empty.write_text("   \n", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            load_corpus(empty)


class TestPerplexity:
    def test_a_random_model_scores_about_the_vocabulary_size(self, tiny_model: Any) -> None:
        # A uniform distribution over V tokens has perplexity exactly V.
        # Landing near it on random weights is strong evidence the sliding
        # window and label masking are right.
        ppl = compute_perplexity(tiny_model, window=128, stride=64)
        vocab = tiny_model.architecture.vocab_size
        assert 0.5 * vocab < ppl < 2.0 * vocab

    def test_perplexity_is_deterministic(self, tiny_model: Any) -> None:
        first = compute_perplexity(tiny_model, window=128, stride=64)
        assert compute_perplexity(tiny_model, window=128, stride=64) == pytest.approx(first)

    def test_window_and_stride_give_similar_answers(self, tiny_model: Any) -> None:
        # If they disagreed wildly, perplexity would be a property of the
        # window size rather than of the model.
        a = compute_perplexity(tiny_model, window=128, stride=64)
        b = compute_perplexity(tiny_model, window=128, stride=32)
        assert b == pytest.approx(a, rel=0.25)

    def test_stride_larger_than_window_is_rejected(self, tiny_model: Any) -> None:
        with pytest.raises(ValueError, match="stride"):
            compute_perplexity(tiny_model, window=64, stride=128)

    def test_a_too_short_corpus_is_rejected(self, tiny_model: Any) -> None:
        with pytest.raises(ValueError, match="at least two tokens"):
            compute_perplexity(tiny_model, "")

    def test_custom_text_is_used(self, tiny_model: Any) -> None:
        text = "the harbour woke slowly " * 40
        assert compute_perplexity(tiny_model, text, window=64, stride=32) > 0


class TestGreedyGeneration:
    def test_generation_is_deterministic(self, tiny_model: Any) -> None:
        # The whole reference mechanism rests on this.
        first, _ = greedy_generate(tiny_model, "Hello", 8)
        second, _ = greedy_generate(tiny_model, "Hello", 8)
        assert first == second

    def test_respects_the_token_budget(self, tiny_model: Any) -> None:
        ids, _ = greedy_generate(tiny_model, "Hello", 6)
        assert len(ids) <= 6

    def test_returns_decoded_text(self, tiny_model: Any) -> None:
        ids, text = greedy_generate(tiny_model, "Hello", 8)
        assert text == tiny_model.decode(ids)

    def test_ignores_a_checkpoint_repetition_penalty(
        self, tiny_model: Any, monkeypatch: Any
    ) -> None:
        # Qwen2.5-Instruct ships repetition_penalty=1.1. Inheriting it would
        # bake a penalty into the reference that no engine config applies.
        prompts = [
            tiny_model.decode(list(repeat_prone_ids(tiny_model, p))) for p in REPEAT_PRONE_PROMPTS
        ]
        clean = [greedy_generate(tiny_model, p, 16, use_chat_template=False)[0] for p in prompts]

        monkeypatch.setattr(tiny_model.model.generation_config, "repetition_penalty", 1.3)
        raw = []
        for p in prompts:
            inputs = tiny_model.tokenizer(p, return_tensors="pt")
            out = tiny_model.generate(
                **inputs, max_new_tokens=16, pad_token_id=tiny_model.tokenizer.pad_token_id
            )
            raw.append(out[0, inputs["input_ids"].shape[1] :].tolist())
        assert raw != clean

        assert [
            greedy_generate(tiny_model, p, 16, use_chat_template=False)[0] for p in prompts
        ] == (clean)


class TestReferenceSet:
    def test_covers_every_prompt(self, reference: ReferenceSet, prompts: list[EvalPrompt]) -> None:
        assert set(reference.by_id()) == {p.id for p in prompts}

    def test_records_the_model_and_dtype(self, reference: ReferenceSet, tiny_model: Any) -> None:
        assert reference.model == tiny_model.name
        assert reference.dtype == "float32"

    def test_round_trips_through_disk(self, reference: ReferenceSet, tmp_path: Path) -> None:
        path = reference.save(tmp_path / "ref.json")
        assert ReferenceSet.load(path) == reference

    def test_default_path_is_filesystem_safe(self) -> None:
        assert "/" not in ReferenceSet.default_path("Qwen/Qwen2.5-0.5B-Instruct", "cpu").name

    def test_default_path_is_per_device(self) -> None:
        # CPU and CUDA reduce in different orders, so a reference from one
        # must never be silently picked up on the other.
        name = "Qwen/Qwen2.5-0.5B-Instruct"
        assert ReferenceSet.default_path(name, "cpu") != ReferenceSet.default_path(name, "cuda")


class TestAgreement:
    def test_an_identical_model_scores_perfectly(
        self, tiny_model: Any, reference: ReferenceSet, prompts: list[EvalPrompt]
    ) -> None:
        report = evaluate_agreement(tiny_model, reference, prompts)
        assert report.exact_match_rate == 1.0
        assert report.token_agreement == 1.0
        assert report.mean_prefix_match == 1.0
        assert report.is_lossless
        assert report.diverged == []

    def test_a_damaged_model_scores_lower(
        self, tiny_config: Any, reference: ReferenceSet, prompts: list[EvalPrompt]
    ) -> None:
        # Loaded fresh and perturbed, so the shared session model is left
        # intact for other tests.
        from inferboost.models.loader import load_model

        damaged = load_model(tiny_config)
        with torch.no_grad():
            for parameter in damaged.model.parameters():
                parameter.add_(torch.randn_like(parameter) * 0.3)

        report = evaluate_agreement(damaged, reference, prompts)
        assert report.exact_match_rate < 1.0
        assert not report.is_lossless
        assert report.diverged

    def test_prompts_missing_from_the_reference_are_skipped(
        self, tiny_model: Any, reference: ReferenceSet, prompts: list[EvalPrompt]
    ) -> None:
        extra = [*prompts, EvalPrompt(id="not-in-reference", text="Hello")]
        assert evaluate_agreement(tiny_model, reference, extra).num_prompts == len(prompts)

    def test_no_overlap_at_all_is_an_error(self, tiny_model: Any, reference: ReferenceSet) -> None:
        with pytest.raises(ValueError, match="no prompts overlapped"):
            evaluate_agreement(tiny_model, reference, [EvalPrompt(id="ghost", text="Hi")])


class TestEvaluate:
    def test_reports_both_gates_together(self, tiny_model: Any, reference: ReferenceSet) -> None:
        # An optimisation is only accepted when speed and quality are
        # reported side by side.
        report = evaluate(tiny_model, reference, corpus="the harbour woke slowly " * 40)
        assert report.perplexity is not None
        assert report.agreement is not None

    def test_perplexity_delta_against_a_supplied_reference(self, tiny_model: Any) -> None:
        corpus = "the harbour woke slowly " * 40
        baseline = compute_perplexity(tiny_model, corpus)
        report = evaluate(tiny_model, corpus=corpus, reference_perplexity=baseline)
        assert report.perplexity_delta == pytest.approx(0.0, abs=1e-6)


class TestGate:
    """The gate has to be able to say no, and has to test the engine."""

    async def test_the_serving_engine_is_what_gets_scored(
        self, tiny_config: Any, tiny_model: Any, reference: ReferenceSet, prompts: list[EvalPrompt]
    ) -> None:
        outputs = await serve_greedy(tiny_config, tiny_model, prompts, reference.max_tokens)
        report = evaluate_agreement(tiny_model, reference, prompts, outputs=outputs)
        assert report.is_lossless

    async def test_an_engine_bug_is_caught(
        self,
        tiny_config: Any,
        tiny_model: Any,
        reference: ReferenceSet,
        prompts: list[EvalPrompt],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Break decode only. Weights and HF generate() stay perfect, which is
        # exactly the bug the old check could not see.
        from inferboost.engine.runner import ModelRunner

        real = ModelRunner.decode
        monkeypatch.setattr(ModelRunner, "decode", lambda self, s, t: -real(self, s, t))
        outputs = await serve_greedy(tiny_config, tiny_model, prompts, reference.max_tokens)
        control = evaluate_agreement(tiny_model, reference, prompts)
        broken = evaluate_agreement(tiny_model, reference, prompts, outputs=outputs)
        report = QualityReport("m", "float32", 10.0, 10.0, broken)
        limits = {"max_agreement_drop": 0.1, "max_perplexity_increase": 0.02}
        assert gate_failures(report, control, **limits)
        report.agreement = control
        assert gate_failures(report, control, **limits) == []

    @pytest.mark.parametrize("perplexity", [10.5, float("nan"), None])
    def test_bad_perplexity_fails(self, perplexity: float | None) -> None:
        perfect = AgreementReport(1, 1.0, 1.0, 1.0)
        report = QualityReport("m", "float16", perplexity, 10.0, perfect)
        assert gate_failures(report, perfect, max_agreement_drop=0.1, max_perplexity_increase=0.02)
