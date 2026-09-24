"""The ``inferboost`` command line.

The Makefile and the Docker image both start the server through this entry
point, so a broken import or a renamed option takes deployment down with it.
"""

from __future__ import annotations

import re
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from inferboost.cli import app

runner = CliRunner()

# Typer forces Rich into terminal mode when GITHUB_ACTIONS is set, and the
# escape codes land inside strings like `--config`, so assertions run on
# stripped output.
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


@pytest.mark.parametrize("args", [["--help"], ["serve", "--help"], ["generate", "--help"]])
def test_help(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "Usage" in ANSI_ESCAPE.sub("", result.output)


def test_serve_exposes_the_documented_options() -> None:
    output = ANSI_ESCAPE.sub("", runner.invoke(app, ["serve", "--help"]).output)
    for option in ("--config", "--host", "--port", "--backend"):
        assert option in output


def test_module_entry_point_matches_the_makefile() -> None:
    """``make serve`` runs ``python -m inferboost.cli``; that form must work too."""
    result = subprocess.run(
        [sys.executable, "-m", "inferboost.cli", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "serve" in result.stdout


def test_generate_runs_the_tiny_model_in_process() -> None:
    result = runner.invoke(app, ["generate", "Hello", "--config", "tiny", "--max-tokens", "4"])
    assert result.exit_code == 0, result.output
    output = ANSI_ESCAPE.sub("", result.output)
    assert "tokens, finish=" in output
    assert "ttft=" in output
