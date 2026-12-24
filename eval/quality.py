"""Quality gates for optimisation work.

Two measurements, answering different questions.

**Perplexity** asks whether the model's probability distribution is still
roughly right. It is cheap, it needs no generation, and it is sensitive to
small numerical damage. It is also a weak signal on its own: a model can hold
perplexity almost constant and still produce visibly worse text.

**Greedy output agreement** asks whether the model still says the same thing.
With temperature at zero, generation is a deterministic function of the
weights, so any divergence from the reference is caused by the change under
test. This catches damage perplexity misses, and it is the metric that makes
"INT8 is free" a checkable claim rather than an assertion.

Both are reported as deltas against a stored fp32 reference. Absolute values
are close to meaningless across models and corpora; the delta is the result.

Divergence is reported three ways because they fail differently. Positional
agreement alone is misleading: two generations that diverge at token 3 and
then coincidentally realign score well despite being different answers. Mean
prefix match -- how far in the first difference appears -- is usually the most
honest single number.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import typer

from eval.datasets import EvalPrompt, load_corpus, load_prompts
from inferboost.config import AppConfig
from inferboost.device import detect, dtype_name
from inferboost.models.loader import LoadedModel
from inferboost.types import GenerationRequest, SamplingParams

logger = logging.getLogger(__name__)

REFERENCE_DIR = Path(__file__).resolve().parent / "references"


@dataclass
class ReferenceOutput:
    """What the reference model produced for one prompt."""

    id: str
    prompt: str
    token_ids: list[int]
    text: str


@dataclass
class ReferenceSet:
    """Stored fp32 outputs that later configurations are compared against.

    Committed to the repository. Regenerating it invalidates every historical
    quality comparison, so it should change only when the model or the prompt
    set does.

    A reference is tied to the device that produced it. CPU and CUDA do not
    reduce in the same order, so the same fp32 weights give slightly different
    logits and greedy decoding eventually picks a different token. Comparing
    across devices produces divergence that looks like quantization damage and
    is not. :func:`evaluate_agreement` warns when that happens.
    """

    model: str
    dtype: str
    max_tokens: int
    created_at: str
    device: str = "unknown"
    outputs: list[ReferenceOutput] = field(default_factory=list)

    def by_id(self) -> dict[str, ReferenceOutput]:
        return {o.id: o for o in self.outputs}

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "model": self.model,
                    "dtype": self.dtype,
                    "device": self.device,
                    "max_tokens": self.max_tokens,
                    "created_at": self.created_at,
                    "outputs": [asdict(o) for o in self.outputs],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> ReferenceSet:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            model=data["model"],
            dtype=data["dtype"],
            device=data.get("device", "unknown"),
            max_tokens=data["max_tokens"],
            created_at=data["created_at"],
            outputs=[ReferenceOutput(**o) for o in data["outputs"]],
        )

    @classmethod
    def default_path(cls, model: str, device: str) -> Path:
        safe_model = model.replace("/", "__")
        return REFERENCE_DIR / f"{safe_model}.{device}.json"


@dataclass
class AgreementReport:
    """How closely a configuration reproduces the reference outputs."""

    num_prompts: int
    exact_match_rate: float
    token_agreement: float
    mean_prefix_match: float
    diverged: list[str] = field(default_factory=list)

    @property
    def is_lossless(self) -> bool:
        return self.exact_match_rate == 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_prompts": self.num_prompts,
            "exact_match_rate": self.exact_match_rate,
            "token_agreement": self.token_agreement,
            "mean_prefix_match": self.mean_prefix_match,
            "num_diverged": len(self.diverged),
            "diverged": self.diverged,
        }


@dataclass
class QualityReport:
    """The quality half of an optimisation result."""

    model: str
    dtype: str
    perplexity: float | None = None
    reference_perplexity: float | None = None
    agreement: AgreementReport | None = None

    @property
    def perplexity_delta(self) -> float | None:
        """Relative change against the reference. Positive is worse."""
        if self.perplexity is None or not self.reference_perplexity:
            return None
        return (self.perplexity - self.reference_perplexity) / self.reference_perplexity

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "dtype": self.dtype,
            "perplexity": self.perplexity,
            "reference_perplexity": self.reference_perplexity,
            "perplexity_delta": self.perplexity_delta,
            "agreement": self.agreement.to_dict() if self.agreement else None,
        }


@torch.inference_mode()
def compute_perplexity(
    loaded: LoadedModel,
    text: str | None = None,
    *,
    window: int | None = None,
    stride: int | None = None,
) -> float:
    """Sliding-window perplexity over a corpus.

    The window slides by ``stride`` and only the newly revealed tokens are
    scored. Scoring the whole window each time would count early tokens
    repeatedly and, worse, would score tokens that have almost no left
    context, inflating perplexity in a way that depends on the window size
    rather than on the model.
    """
    text = text if text is not None else load_corpus()
    window = window or min(512, loaded.max_model_len)
    stride = stride or max(1, window // 2)

    if stride > window:
        raise ValueError(f"stride ({stride}) cannot exceed window ({window})")

    encoded = loaded.tokenizer(text, return_tensors="pt")["input_ids"].to(loaded.device)
    total_tokens = encoded.size(1)
    if total_tokens < 2:
        raise ValueError("corpus must contain at least two tokens")

    nll_total = 0.0
    counted = 0
    previous_end = 0

    for begin in range(0, total_tokens, stride):
        end = min(begin + window, total_tokens)
        target_len = end - previous_end
        if target_len <= 0:
            continue

        chunk = encoded[:, begin:end]
        labels = chunk.clone()
        # Mask everything already scored by an earlier window; -100 is the
        # ignore index for cross entropy.
        labels[:, :-target_len] = -100

        outputs = loaded.model(chunk, labels=labels)

        # HF averages over the tokens it actually scored, which is one fewer
        # than target_len because the first label has no prediction.
        scored = max(1, min(target_len, chunk.size(1) - 1))
        nll_total += float(outputs.loss) * scored
        counted += scored

        previous_end = end
        if end == total_tokens:
            break

    if counted == 0:
        raise ValueError("no tokens were scored; check window and stride")

    return math.exp(nll_total / counted)


@torch.inference_mode()
def greedy_generate(
    loaded: LoadedModel,
    prompt: str,
    max_tokens: int,
    *,
    use_chat_template: bool = True,
) -> tuple[list[int], str]:
    """Deterministic generation, used for both reference and comparison.

    Goes through ``generate()`` rather than our engine on purpose: the
    reference must be independent of the code being tested, or a bug in the
    engine would be baked into the thing that validates it.

    Plain greedy, whatever the checkpoint's generation_config says: a
    repetition penalty baked into the reference would make every
    configuration without one look like quality damage.
    """
    text = _apply_chat_template(loaded, prompt) if use_chat_template else prompt
    inputs = loaded.tokenizer(text, return_tensors="pt").to(loaded.device)

    output = loaded.generate(**inputs, **loaded.plain_generation_kwargs(max_new_tokens=max_tokens))
    generated = output[0][inputs["input_ids"].size(1) :].tolist()
    return [int(t) for t in generated], loaded.decode(generated)


def _apply_chat_template(loaded: LoadedModel, prompt: str) -> str:
    template = getattr(loaded.tokenizer, "chat_template", None)
    if not template:
        return prompt
    return str(
        loaded.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def build_reference(
    loaded: LoadedModel,
    prompts: list[EvalPrompt] | None = None,
    *,
    max_tokens: int = 64,
) -> ReferenceSet:
    """Generate the outputs that later configurations are measured against."""
    prompts = prompts if prompts is not None else load_prompts()
    outputs: list[ReferenceOutput] = []

    for prompt in prompts:
        token_ids, text = greedy_generate(loaded, prompt.text, max_tokens)
        outputs.append(
            ReferenceOutput(id=prompt.id, prompt=prompt.text, token_ids=token_ids, text=text)
        )

    logger.info("built reference from %d prompts on %s", len(outputs), loaded.describe())
    return ReferenceSet(
        model=loaded.name,
        dtype=dtype_name(loaded.dtype),
        device=loaded.caps.kind,
        max_tokens=max_tokens,
        created_at=datetime.now(UTC).isoformat(),
        outputs=outputs,
    )


def compare_token_ids(candidate: list[int], reference: list[int]) -> tuple[bool, float, float]:
    """Compare one generation against its reference.

    Returns ``(exact, positional_agreement, prefix_match)`` where prefix match
    is the fraction of the reference reproduced before the first difference.
    """
    if not reference:
        return candidate == reference, 1.0, 1.0

    overlap = min(len(candidate), len(reference))
    matching = sum(
        1 for a, b in zip(candidate[:overlap], reference[:overlap], strict=True) if a == b
    )
    positional = matching / len(reference)

    first_difference = overlap
    for index in range(overlap):
        if candidate[index] != reference[index]:
            first_difference = index
            break
    else:
        # Identical over the overlap; a length mismatch is still a divergence
        # at the point where the shorter one stopped.
        first_difference = overlap if len(candidate) != len(reference) else len(reference)

    return (
        candidate == reference,
        positional,
        first_difference / len(reference),
    )


def evaluate_agreement(
    loaded: LoadedModel,
    reference: ReferenceSet,
    prompts: list[EvalPrompt] | None = None,
    *,
    outputs: dict[str, list[int]] | None = None,
) -> AgreementReport:
    """Measure how closely a configuration reproduces the reference outputs.

    With ``outputs`` (prompt id to token ids, see :func:`serve_greedy`) those
    are scored and ``loaded`` only says which device they came from. Without it
    the model answers through HF ``generate()``, which tests the weights and
    dtype but *not* the serving engine.
    """
    prompts = prompts if prompts is not None else load_prompts()
    lookup = reference.by_id()

    if reference.device not in {loaded.caps.kind, "unknown"}:
        logger.warning(
            "reference was generated on %s but this model is on %s; floating-point "
            "reductions differ between devices, so some divergence here is an artifact "
            "of the comparison rather than damage from the change under test. "
            "Regenerate the reference on %s.",
            reference.device,
            loaded.caps.kind,
            loaded.caps.kind,
        )

    exact_count = 0
    positional_scores: list[float] = []
    prefix_scores: list[float] = []
    diverged: list[str] = []
    evaluated = 0

    for prompt in prompts:
        expected = lookup.get(prompt.id)
        if expected is None:
            logger.warning("prompt %s is missing from the reference set; skipping", prompt.id)
            continue

        if outputs is None:
            token_ids, _ = greedy_generate(loaded, prompt.text, reference.max_tokens)
        else:
            token_ids = outputs[prompt.id]
        exact, positional, prefix = compare_token_ids(token_ids, expected.token_ids)

        evaluated += 1
        exact_count += int(exact)
        positional_scores.append(positional)
        prefix_scores.append(prefix)
        if not exact:
            diverged.append(prompt.id)

    if evaluated == 0:
        raise ValueError("no prompts overlapped with the reference set")

    return AgreementReport(
        num_prompts=evaluated,
        exact_match_rate=exact_count / evaluated,
        token_agreement=sum(positional_scores) / evaluated,
        mean_prefix_match=sum(prefix_scores) / evaluated,
        diverged=diverged,
    )


async def serve_greedy(
    config: AppConfig,
    loaded: LoadedModel,
    prompts: list[EvalPrompt],
    max_tokens: int,
) -> dict[str, list[int]]:
    """Answer every prompt through the configured backend, all at once.

    This is the path a real request takes: admission, batched prefill, batched
    decode, the KV cache. Requests are sent concurrently on purpose, since a
    batching bug is invisible one request at a time.
    """
    from inferboost.backends import create_backend

    requests = [
        GenerationRequest(
            prompt="",
            prompt_token_ids=tuple(
                loaded.tokenizer(_apply_chat_template(loaded, p.text))["input_ids"]
            ),
            sampling=SamplingParams(max_tokens=max_tokens, temperature=0.0),
        )
        for p in prompts
    ]
    backend = create_backend(config)
    await backend.start()
    try:
        results = await asyncio.gather(*(backend.generate(r) for r in requests))
    finally:
        await backend.stop()
    failed = [p.id for p, r in zip(prompts, results, strict=True) if not r.succeeded]
    if failed:
        raise RuntimeError(f"backend {config.backend!r} failed on prompts: {', '.join(failed)}")
    return {p.id: list(r.token_ids) for p, r in zip(prompts, results, strict=True)}


def gate_failures(
    candidate: QualityReport,
    control: AgreementReport,
    *,
    max_agreement_drop: float,
    max_perplexity_increase: float,
) -> list[str]:
    """Why this configuration should be rejected; empty means it passes.

    Agreement is judged against ``control`` (stock HF at the same dtype), not
    against 100%: fp16 and bf16 round differently from the fp32 reference, and
    that loss is not the engine's doing.
    """
    failures: list[str] = []
    if candidate.agreement is None:
        failures.append("no agreement was measured")
    else:
        drop = control.mean_prefix_match - candidate.agreement.mean_prefix_match
        if drop > max_agreement_drop:
            failures.append(
                f"prefix agreement {candidate.agreement.mean_prefix_match:.3f} is {drop:.3f} below "
                f"stock HF at the same dtype ({control.mean_prefix_match:.3f}); "
                f"allowed {max_agreement_drop:.3f}"
            )
    delta = candidate.perplexity_delta
    # `not (delta <= limit)` rather than `delta > limit`, so NaN fails.
    if delta is None or not delta <= max_perplexity_increase:
        failures.append(f"perplexity change vs fp32 is {delta}; allowed {max_perplexity_increase}")
    return failures


def evaluate(
    loaded: LoadedModel,
    reference: ReferenceSet | None = None,
    *,
    corpus: str | None = None,
    reference_perplexity: float | None = None,
) -> QualityReport:
    """Run both gates and return a single report."""
    report = QualityReport(model=loaded.name, dtype=dtype_name(loaded.dtype))
    report.perplexity = compute_perplexity(loaded, corpus)
    report.reference_perplexity = reference_perplexity

    if reference is not None:
        report.agreement = evaluate_agreement(loaded, reference)

    return report


def _release_gpu_memory() -> None:
    # Collect first: HF models contain reference cycles, so `del` alone leaves
    # the weights allocated.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = typer.Typer(add_completion=False, help="Generate and check quality references.")


@app.command()
def build(
    config: list[str] = typer.Option(["base"], "--config", "-c", help="Engine config layers"),
    max_tokens: int = typer.Option(64, help="Tokens generated per reference prompt"),
    output: str | None = typer.Option(None, "--output", "-o", help="Override the output path"),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Generate the reference outputs later configurations are measured against."""
    logging.basicConfig(level=log_level.upper(), format="%(levelname)-7s %(name)s: %(message)s")

    from inferboost.config import load_config
    from inferboost.models.loader import load_model

    loaded = load_model(load_config(*config))
    reference = build_reference(loaded, max_tokens=max_tokens)

    path = Path(output) if output else ReferenceSet.default_path(loaded.name, loaded.caps.kind)
    reference.save(path)
    typer.echo(
        f"wrote {path} ({len(reference.outputs)} prompts, {reference.device}/{reference.dtype})"
    )


@app.command()
def check(
    config: list[str] = typer.Option(["base"], "--config", "-c", help="Engine config layers"),
    reference_path: str | None = typer.Option(None, "--reference", "-r"),
    max_agreement_drop: float = typer.Option(
        0.10, help="Allowed loss of prefix agreement against stock HF at the same dtype"
    ),
    max_perplexity_increase: float = typer.Option(
        0.02, help="Allowed relative perplexity increase over fp32"
    ),
    output: str | None = typer.Option(None, "--output", "-o", help="Also write the JSON here"),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Gate a configuration on quality. Exits 1 when it fails.

    Generation goes through the configured backend, so this tests the serving
    engine and not only the weights.
    """
    logging.basicConfig(level=log_level.upper(), format="%(levelname)-7s %(name)s: %(message)s")

    from inferboost.config import load_config
    from inferboost.models.loader import load_model

    cfg = load_config(*config)
    plain = cfg.model_copy(
        update={"optim": cfg.optim.model_copy(update={"quantization": "none", "compile": False})}
    )
    path = (
        Path(reference_path)
        if reference_path
        else ReferenceSet.default_path(plain.model.name, detect(plain.device).kind)
    )
    if not path.exists():
        raise typer.BadParameter(f"no reference at {path}; run `build` first")

    reference = ReferenceSet.load(path)
    if reference.model != plain.model.name:
        raise typer.BadParameter(
            f"reference is for {reference.model}, config is {plain.model.name}"
        )
    known = reference.by_id()
    prompts = [p for p in load_prompts() if p.id in known]

    # One copy of the weights on the GPU at a time. An 8B model is 32 GB in fp32,
    # so holding a second copy next to it does not fit a 40 GB card.
    fp32 = load_model(
        plain.model_copy(update={"model": plain.model.model_copy(update={"dtype": "float32"})})
    )
    fp32_perplexity = compute_perplexity(fp32)
    del fp32
    _release_gpu_memory()

    loaded = load_model(plain)
    control = evaluate_agreement(loaded, reference, prompts)

    if cfg.optim.quantization == "none":
        report = evaluate(loaded, reference_perplexity=fp32_perplexity)
    else:
        loaded.model.to("cpu")
        _release_gpu_memory()
        candidate = load_model(cfg)
        report = evaluate(candidate, reference_perplexity=fp32_perplexity)
        del candidate
    # Weights off the GPU before the backend loads its own copy; vLLM in
    # particular sizes itself from the memory it finds free.
    loaded.model.to("cpu")
    _release_gpu_memory()

    outputs = asyncio.run(serve_greedy(cfg, loaded, prompts, reference.max_tokens))
    report.agreement = evaluate_agreement(loaded, reference, prompts, outputs=outputs)

    failures = gate_failures(
        report,
        control,
        max_agreement_drop=max_agreement_drop,
        max_perplexity_increase=max_perplexity_increase,
    )
    payload = {
        "config": config,
        "backend": cfg.backend,
        **report.to_dict(),
        "hf_same_dtype_agreement": control.to_dict(),
        "limits": {
            "max_agreement_drop": max_agreement_drop,
            "max_perplexity_increase": max_perplexity_increase,
        },
        "passed": not failures,
        "failures": failures,
    }
    text = json.dumps(payload, indent=2)
    typer.echo(text)
    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    if failures:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
