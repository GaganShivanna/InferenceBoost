"""Slide-ready comparison charts from a benchmark run directory.

Used after the vLLM comparisons (``m9_vllm_colab``, ``m9_vllm_a100``) and from
the Colab notebooks. Does not invent numbers: a missing cell is left blank, and
the GPU, model and workload in the title come from the run itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bench.report import CellGroup, group_cells

DISPLAY_NAME = {
    "hf-baseline": "HF generate()",
    "torch-engine": "Ours",
    "torch-cuda-graphs": "Ours +\nCUDA graphs",
    "torch-batched-prefill": "Ours +\nbatched prefill",
    "torch-optimized": "Ours +\nboth",
    "torch-inplace-kv": "Ours + both +\nin-place KV",
    "vllm": "vLLM",
    "vllm-matched": "vLLM\n(matched limits)",
    "vllm-tuned": "vLLM\n(its defaults)",
    "tensorrt-llm": "TensorRT-LLM",
}


def engine_color(engine: str) -> str:
    if engine.startswith("vllm"):
        return "#f47230"
    if engine.startswith("torch"):
        return "#257de0"
    return "#64748b"


def display_name(engine: str, run_dir: Path) -> str:
    """Axis label, saying so when vLLM had to run without its CUDA graphs."""
    name = DISPLAY_NAME.get(engine, engine)
    manifest_path = run_dir / "manifest.json"
    if engine.startswith("vllm") and manifest_path.exists():
        hardware = json.loads(manifest_path.read_text(encoding="utf-8"))["hardware"]
        capability = hardware.get("compute_capability")
        # Mirrors vllm_backend.engine_kwargs, which forces eager before Ampere.
        if capability is not None and float(capability) < 8.0:
            name += "\nCUDA graphs OFF"
    return name


def chart_title(summary_path: str | Path) -> str:
    """Model, GPU and workload, as recorded in the run's manifest."""
    path = Path(summary_path)
    summary = json.loads(path.read_text(encoding="utf-8"))
    workloads = sorted({c["labels"]["workload"] for c in summary.get("cells", [])})
    model = gpu = "unknown"
    manifest_path = path.with_name("manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        gpu = manifest["hardware"]["device_name"]
        model = manifest["config"]["model"]["name"].split("/")[-1]
    return f"{model} on {gpu}, workload {', '.join(workloads) or 'none'}"


def plot_torch_vs_vllm(
    summary_path: str | Path,
    out: str | Path | None = None,
    *,
    show: bool = True,
) -> Path | None:
    """Two panels: saturating tok/s, and TTFT p95 at the lowest finite load.

    Bars are medians across repeats; whiskers are the observed min and max.
    """
    import matplotlib.pyplot as plt

    groups = group_cells(json.loads(Path(summary_path).read_text(encoding="utf-8")))
    if not groups:
        print("no cells in", summary_path)
        return None

    engines = list(dict.fromkeys(g.engine for g in groups))
    by_cell = {(g.engine, str(g.load_level)): g for g in groups}
    finite = sorted({float(g.load_level) for g in groups if str(g.load_level) != "inf"})

    panels: list[tuple[str, str, str, str | None]] = []
    if any(str(g.load_level) == "inf" for g in groups):
        panels.append(("inf", "Saturating throughput (all at once)", "output_throughput", None))
    if finite:
        panels.append((str(finite[0]), f"TTFT p95 at {finite[0]:g} req/s", "ttft_ms", "p95"))

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(max(5.6, 1.15 * len(engines)) * len(panels), 4.4),
        constrained_layout=True,
        squeeze=False,
    )
    fig.suptitle(chart_title(summary_path), fontsize=11)
    for ax, (load, title, metric, sub) in zip(axes[0], panels, strict=True):
        cells = [by_cell.get((e, load)) for e in engines]
        _bars(ax, engines, cells, metric, sub)
        labels = [display_name(e, Path(summary_path).parent) for e in engines]
        ax.set_xticks(range(len(engines)), labels, fontsize=7)
        ax.set_title(title)
        ax.set_ylabel("output tokens / s" if sub is None else "milliseconds (lower is better)")

    target = Path(out) if out is not None else Path(summary_path).with_name("torch_vs_vllm.png")
    fig.savefig(target, dpi=160)
    if show:
        plt.show()
    plt.close(fig)
    print("wrote", target)
    return target


def _bars(
    ax: Any,
    engines: list[str],
    cells: list[CellGroup | None],
    metric: str,
    sub: str | None,
) -> None:
    for x, (engine, cell) in enumerate(zip(engines, cells, strict=True)):
        values = cell.values(metric, sub) if cell is not None else []
        median = cell.median(metric, sub) if cell is not None else None
        if median is None:
            continue
        whisker = [[median - min(values)], [max(values) - median]]
        ax.bar(x, median, width=0.62, color=engine_color(engine), yerr=whisker, capsize=4)
        ax.annotate(
            f"{median:,.0f}",
            (x, max(values)),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    ax.margins(y=0.12)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
