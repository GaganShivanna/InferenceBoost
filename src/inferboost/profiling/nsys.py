"""Nsight Systems: the whole-system timeline ``torch.profiler`` cannot give.

``torch.profiler`` sees operators and kernels; ``nsys`` also sees the CUDA
driver, OS runtime calls and gaps between launches at full resolution, which
is what settles "is the GPU starved by Python?" beyond doubt. It is optional:
nothing in M7 requires it, and Colab does not ship it.

The target process is the profiling harness in ``mode="nvtx"``: the same
phase names as NVTX ranges, and ``cudaProfilerStart/Stop`` around the active
window, so ``--capture-range=cudaProfilerApi`` records exactly the steps the
``torch.profiler`` summary describes and nothing of model loading.

Getting ``nsys``
----------------
* **CARC / an HPC cluster:** usually a module: ``module spider nsight`` then
  e.g. ``module load nsight-systems`` (some sites bundle it with ``cuda``).
* **Colab / Ubuntu:** from NVIDIA's devtools apt repository (see
  :data:`NSYS_INSTALL_HINT`). Best effort: Colab images change, and the
  install adds a few minutes and ~1 GB.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import typer

NSYS_INSTALL_HINT = """\
nsys (NVIDIA Nsight Systems CLI) was not found; skipping the nsys capture.
The torch.profiler summary does not need it.

To install it on Colab / Ubuntu 22.04 (as root; best effort, images change):
  # NVIDIA's CUDA archive key (Colab usually has it already)
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
  dpkg -i cuda-keyring_1.1-1_all.deb
  # the devtools repository, signed with the same key
  echo "deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] \\
    https://developer.download.nvidia.com/devtools/repos/ubuntu2204/amd64/ /" \\
    > /etc/apt/sources.list.d/nvidia-devtools.list
  apt-get update && apt-get install -y nsight-systems-cli
If that package is not found, `apt-cache search nsight-systems` lists the
versioned packages the CUDA repository carries (nsight-systems-20XX.Y.Z).
On CARC or another cluster: `module spider nsight`, then `module load nsight-systems`.
"""

#: Where installers put nsys when it is not on PATH.
_CANDIDATE_GLOBS = (
    "/usr/local/cuda/bin/nsys",
    "/usr/local/cuda-*/bin/nsys",
    "/opt/nvidia/nsight-systems/*/bin/nsys",
    "/opt/nvidia/nsight-systems-cli/*/bin/nsys",
)


def find_nsys() -> str | None:
    """Path to ``nsys``, or None. ``$NSYS`` wins, then PATH, then known install dirs."""
    explicit = os.environ.get("NSYS")
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("nsys")
    if found:
        return found
    for pattern in _CANDIDATE_GLOBS:
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[-1]
    return None


def profiling_target(
    experiment: str,
    *,
    scenarios: Sequence[str] = (),
    out: str | Path | None = None,
    python: str | None = None,
) -> list[str]:
    """argv of the harness in NVTX mode: the process ``nsys`` launches."""
    argv = [python or sys.executable, "-m", "inferboost.profiling.torch_profiler"]
    argv += ["--experiment", experiment, "--mode", "nvtx"]
    for name in scenarios:
        argv += ["--scenario", name]
    if out is not None:
        argv += ["--out", str(out)]
    return argv


def build_nsys_command(
    target: Sequence[str],
    output: str | Path,
    *,
    nsys: str = "nsys",
    trace: Sequence[str] = ("cuda", "nvtx", "osrt", "cublas", "cudnn"),
    capture_range: bool = True,
    cuda_memory_usage: bool = False,
    stats: bool = True,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """The ``nsys profile`` argv that runs ``target``.

    ``capture_range`` limits recording to the ``cudaProfilerStart/Stop`` window
    the NVTX-mode harness opens around its active steps. CPU sampling and
    context-switch tracing are off: they bloat the report and the question
    here is launch gaps, not where Python spends its cycles.
    """
    if not target:
        raise ValueError("target command is empty")
    argv = [
        nsys,
        "profile",
        "--output",
        str(output),
        "--force-overwrite=true",
        f"--trace={','.join(trace)}",
        "--sample=none",
        "--cpuctxsw=none",
    ]
    if capture_range:
        argv += ["--capture-range=cudaProfilerApi", "--capture-range-end=stop"]
    if cuda_memory_usage:
        argv.append("--cuda-memory-usage=true")
    if stats:
        argv.append("--stats=true")
    argv += list(extra_args)
    argv += list(target)
    return argv


def main(
    experiment: str = typer.Option("m7_profile", "--experiment", "-e", help="Profile spec"),
    scenario: list[str] = typer.Option([], "--scenario", "-s", help="Only these scenarios"),
    out: str = typer.Option("results", "--out", help="Results root; report goes to <out>/nsys/"),
    dry_run: bool = typer.Option(False, help="Print the command instead of running it"),
    strict: bool = typer.Option(False, help="Exit non-zero when nsys is missing"),
) -> None:
    """Run the NVTX-mode profiling harness under ``nsys profile``."""
    nsys = find_nsys()
    target = profiling_target(experiment, scenarios=scenario, out=out)
    label = "-".join([experiment, *scenario]) if scenario else experiment
    report = Path(out) / "nsys" / label
    argv = build_nsys_command(target, report, nsys=nsys or "nsys")
    if nsys is None:
        typer.echo(NSYS_INSTALL_HINT, err=True)
        typer.echo("would run: " + " ".join(argv), err=True)
        raise typer.Exit(1 if strict else 0)
    if dry_run:
        typer.echo(" ".join(argv))
        return
    report.parent.mkdir(parents=True, exist_ok=True)
    typer.echo("$ " + " ".join(argv))
    code = subprocess.run(argv, check=False).returncode
    if code == 0:
        typer.echo(f"nsys report: {report}.nsys-rep")
    raise typer.Exit(code)


if __name__ == "__main__":
    typer.run(main)
