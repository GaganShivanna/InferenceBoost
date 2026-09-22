"""Evaluation data.

Bundled in the repository rather than downloaded, because quality gates run
on cluster nodes that often have no outbound network, and because a gate whose
inputs can change underneath it is not a gate. The corpus and prompt set are
versioned with the code, so a perplexity number from six months ago is
comparable with one from today.

The bundled corpus is deliberately small. It supports *relative* comparison --
fp16 against int8 on identical text -- and is not a substitute for a standard
benchmark suite if an absolute perplexity is ever needed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class EvalPrompt:
    """One prompt used for output-agreement testing."""

    id: str
    text: str
    category: str = "general"


def load_prompts(source: str | Path = "default") -> list[EvalPrompt]:
    """Load the prompt set used for greedy-agreement comparison.

    The prompts span factual recall, explanation, code, reasoning and free
    writing. Breadth matters here: quantization damage is not uniform, and a
    set of only factual one-liners would miss degradation that shows up first
    in longer generations.
    """
    path = DATA_DIR / "prompts.jsonl" if source == "default" else Path(source)
    if not path.exists():
        raise FileNotFoundError(f"prompt set not found: {path}")

    prompts: list[EvalPrompt] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        prompts.append(
            EvalPrompt(
                id=record["id"],
                text=record["text"],
                category=record.get("category", "general"),
            )
        )

    if not prompts:
        raise ValueError(f"prompt set {path} is empty")
    return prompts


def load_corpus(source: str | Path = "default") -> str:
    """Load the text used for perplexity.

    Any plain-text file works. Passing an explicit path is how you would swap
    in wikitext or a domain corpus without changing code.
    """
    path = DATA_DIR / "corpus.txt" if source == "default" else Path(source)
    if not path.exists():
        raise FileNotFoundError(f"corpus not found: {path}")

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"corpus {path} is empty")
    return text
