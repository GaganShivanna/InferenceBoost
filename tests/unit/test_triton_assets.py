"""Triton assets are valid Python even when Triton itself is not installed."""

from __future__ import annotations

import ast
from pathlib import Path


def test_triton_python_backend_parses() -> None:
    path = Path(__file__).resolve().parents[2] / "deploy/triton/models/inferboost/1/model.py"
    ast.parse(path.read_text(encoding="utf-8"))


def test_triton_model_config_exists() -> None:
    path = Path(__file__).resolve().parents[2] / "deploy/triton/models/inferboost/config.pbtxt"
    text = path.read_text(encoding="utf-8")
    assert 'name: "inferboost"' in text
    assert "python" in text
