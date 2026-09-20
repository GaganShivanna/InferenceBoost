"""Shared fixtures.

Two rules govern the suite:

* Nothing outside ``tests/gpu`` may require CUDA. The whole engine is
  developed on a laptop, so the suite has to be meaningful there.
* Tests that need a model use the tiny random-weight checkpoint, which loads
  in well under a second and exercises identical control flow.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

# Keep environment-driven config out of the tests unless a test sets it
# explicitly; a stray INFERBOOST_* in the developer's shell would otherwise
# change results.
for _key in [k for k in os.environ if k.startswith("INFERBOOST_")]:
    del os.environ[_key]

TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "gpu: requires a CUDA device")
    config.addinivalue_line("markers", "slow: takes more than a few seconds")
    config.addinivalue_line("markers", "parity: correctness comparison against HF reference")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip GPU-marked tests when there is no CUDA device, rather than failing."""
    import torch

    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="no CUDA device available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Remove every INFERBOOST_* variable for the duration of a test."""
    for key in list(os.environ):
        if key.startswith("INFERBOOST_"):
            monkeypatch.delenv(key, raising=False)
    yield


@pytest.fixture
def write_yaml(tmp_path: Path) -> Any:
    import yaml

    def _write(name: str, data: dict[str, Any]) -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return path

    return _write


@pytest.fixture(scope="session")
def tiny_config() -> Any:
    """Config for the tiny random-weight model, forced onto CPU.

    CPU rather than MPS even on a Mac: correctness tests must produce the same
    answer on a laptop and in CI, and MPS reduction ordering differs from CPU
    by enough to break exact token comparisons.
    """
    from inferboost.config import load_config

    return load_config("tiny")


@pytest.fixture(scope="session")
def tiny_model(tiny_config: Any) -> Any:
    """The tiny model, loaded once for the whole session."""
    from inferboost.models.loader import load_model

    return load_model(tiny_config)
