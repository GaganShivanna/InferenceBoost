"""GPU activity over time, one row per engine, from a run's ``gpu_trace.jsonl``.

Three separate panels rather than two scales on one axis: how busy the GPU was,
how hard it worked (power), and what came out (tokens per second). All rows
share a time axis, so an engine that finishes sooner visibly stops sooner.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from bench.plot_compare import chart_title, display_name, engine_color

_PANELS = (
    ("util_pct", "GPU busy (%)"),
    ("power_w", "Power (W)"),
    ("tokens", "Output tokens / s"),
)


def load_traces(run_dir: str | Path, load: str = "inf") -> list[dict[str, Any]]:
    """One trace per engine: the repeat whose duration is the median."""
    path = Path(run_dir) / "gpu_trace.jsonl"
    if not path.exists():
        return []
    by_engine: dict[str, list[dict[str, Any]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cell = json.loads(line)
        if str(cell["labels"]["load_level"]) == load:
            by_engine.setdefault(cell["labels"]["engine"], []).append(cell)
    return [
        sorted(cells, key=lambda c: c["duration_s"])[(len(cells) - 1) // 2]
        for cells in by_engine.values()
    ]


def plot_gpu_trace(
    run_dir: str | Path, out: str | Path | None = None, *, load: str = "inf"
) -> Path | None:
    """Draw the figure. Returns ``None`` when the run has no GPU samples."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(run_dir)
    traces = [t for t in load_traces(root, load) if t["gpu"]]
    if not traces:
        print("no GPU samples in", root)
        return None

    fig, axes = plt.subplots(
        len(traces),
        len(_PANELS),
        figsize=(12, 1.5 * len(traces) + 1.2),
        sharex=True,
        sharey="col",
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle(f"{chart_title(root / 'summary.json')}, load = {load}", fontsize=11)
    peaks = [0.0] * len(_PANELS)
    for index, (row, trace) in enumerate(zip(axes, traces, strict=True)):
        engine = trace["labels"]["engine"]
        for column, (ax, (key, title)) in enumerate(zip(row, _PANELS, strict=True)):
            if key == "tokens":
                ys = trace["tokens_per_s"]
                xs = [(i + 0.5) * trace["token_bin_s"] for i in range(len(ys))]
                # Total over wall time, not the mean of bins: this must equal
                # the throughput in the report.
                mean = _total_tokens(root, trace) / trace["duration_s"]
            else:
                xs = [s["t"] for s in trace["gpu"]]
                ys = [s[key] for s in trace["gpu"]]
                mean = statistics.fmean(ys)
            ax.fill_between(xs, ys, color=engine_color(engine), alpha=0.2, linewidth=0)
            ax.plot(xs, ys, color=engine_color(engine), linewidth=1.2)
            peaks[column] = max(peaks[column], *ys)
            ax.set_title(f"mean {mean:,.0f}", loc="right", fontsize=8, color="#52514e")
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            if index == 0:
                ax.set_title(title, loc="left", fontsize=10)
        row[0].set_ylabel(
            display_name(engine, root), rotation=0, ha="right", va="center", fontsize=9
        )
    # Shared per column, so set once every row's peak is known.
    peaks[0] = 100.0
    for ax, peak in zip(axes[0], peaks, strict=True):
        ax.set_ylim(0, (peak or 1.0) * 1.08)
    for ax in axes[-1]:
        ax.set_xlabel("seconds", fontsize=9)

    target = Path(out) if out is not None else root / "gpu_trace.png"
    fig.savefig(target, dpi=160)
    plt.close(fig)
    print("wrote", target)
    return target


def _total_tokens(root: Path, trace: dict[str, Any]) -> float:
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    for cell in summary["cells"]:
        if cell["labels"] == trace["labels"]:
            return float(cell["summary"]["total_output_tokens"])
    raise ValueError(f"no summary cell for {trace['labels']}")
