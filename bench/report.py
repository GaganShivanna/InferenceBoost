"""Turns a run directory into a committed markdown report.

Three things this refuses to do, because each of them produces a number that
looks meaningful and is not:

* summarise a run with no manifest -- without the hardware and git state, the
  numbers cannot be reproduced or trusted later;
* compare runs measured on different GPUs;
* hide the spread across repeats. Every cell reports median and range, so a
  2% "improvement" that sits inside run-to-run noise is visible as such.

Plots are static PNGs rather than an interactive format so they commit to git
and render in a pull request.
"""

from __future__ import annotations

import json
import logging
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inferboost.manifest import RunManifest, comparable

logger = logging.getLogger(__name__)

#: Metrics shown in the headline table, as (json key, sub-key, column label).
_HEADLINE = [
    ("ttft_ms", "p50", "TTFT p50"),
    ("ttft_ms", "p95", "TTFT p95"),
    ("ttft_ms", "p99", "TTFT p99"),
    ("tpot_ms", "p50", "TPOT p50"),
    ("e2e_ms", "p95", "E2E p95"),
]


@dataclass(frozen=True)
class CellGroup:
    """All repeats of one (engine, workload, load level) combination."""

    engine: str
    workload: str
    load_level: Any
    summaries: list[dict[str, Any]]

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.engine, self.workload, str(self.load_level))

    def values(self, metric: str, sub: str | None = None) -> list[float]:
        out: list[float] = []
        for summary in self.summaries:
            value = summary.get(metric)
            if isinstance(value, dict) and sub is not None:
                value = value.get(sub)
            if isinstance(value, int | float):
                out.append(float(value))
        return out

    def median(self, metric: str, sub: str | None = None) -> float | None:
        values = self.values(metric, sub)
        return statistics.median(values) if values else None

    def spread(self, metric: str, sub: str | None = None) -> float | None:
        """Max minus min across repeats: the honest error bar for n=3."""
        values = self.values(metric, sub)
        return max(values) - min(values) if len(values) > 1 else None


def load_run(run_dir: str | Path) -> tuple[RunManifest, dict[str, Any]]:
    root = Path(run_dir)
    manifest_path = root / "manifest.json"
    summary_path = root / "summary.json"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{root} has no manifest.json; a result without provenance cannot be reported"
        )
    if not summary_path.exists():
        raise FileNotFoundError(f"{root} has no summary.json")

    return RunManifest.load(manifest_path), json.loads(summary_path.read_text(encoding="utf-8"))


def group_cells(summary: dict[str, Any]) -> list[CellGroup]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    order: list[tuple[str, str, str]] = []

    for cell in summary.get("cells", []):
        labels = cell["labels"]
        key = (labels["engine"], labels["workload"], str(labels["load_level"]))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(cell["summary"])

    return [
        CellGroup(engine=k[0], workload=k[1], load_level=k[2], summaries=grouped[k]) for k in order
    ]


def _fmt(value: float | None, spread: float | None = None, digits: int = 1) -> str:
    if value is None:
        return "-"
    text = f"{value:,.{digits}f}"
    if spread is not None and spread > 0:
        text += f" ±{spread / 2:,.{digits}f}"
    return text


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}%"


def _gib(value: float | None) -> float | None:
    return None if value is None else value / 1024**3


def render_matrix_table(groups: list[CellGroup]) -> str:
    """The configuration matrix the PRD asks for, as a markdown table."""
    header = ["Engine", "Workload", "Load", "Req/s", "Tok/s", *[label for _, _, label in _HEADLINE]]
    header += ["Goodput", "Peak conc.", "GPU GiB", "GPU util", "J/tok", "Fail"]

    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join("---" for _ in header) + " |")

    for group in groups:
        goodput = group.median("goodput_ratio")
        failed = sum(int(s.get("num_failed", 0)) for s in group.summaries)
        row = [
            group.engine,
            group.workload,
            str(group.load_level),
            _fmt(group.median("request_throughput"), group.spread("request_throughput"), 2),
            _fmt(group.median("output_throughput"), group.spread("output_throughput")),
            *[
                _fmt(group.median(metric, sub), group.spread(metric, sub))
                for metric, sub, _ in _HEADLINE
            ],
            f"{goodput:.0%}" if goodput is not None else "-",
            _fmt(group.median("max_concurrent_requests"), None, 0),
            _fmt(_gib(group.median("gpu_memory", "device_used_bytes"))),
            _percent(group.median("gpu_activity", "mean_util_pct")),
            _fmt(group.median("gpu_activity", "joules_per_token"), None, 3),
            str(failed),
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def render_comparison(groups: list[CellGroup], baseline_engine: str) -> str:
    """Speedup of each engine against the baseline, per workload and load level."""
    baselines = {(g.workload, str(g.load_level)): g for g in groups if g.engine == baseline_engine}
    if not baselines:
        return f"_No cells for baseline engine `{baseline_engine}`._"

    header = ["Engine", "Workload", "Load", "Throughput vs baseline", "TTFT p95 vs baseline"]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    rows = 0

    for group in groups:
        if group.engine == baseline_engine:
            continue
        base = baselines.get((group.workload, str(group.load_level)))
        if base is None:
            continue

        rows += 1
        lines.append(
            "| "
            + " | ".join(
                [
                    group.engine,
                    group.workload,
                    str(group.load_level),
                    _ratio(group.median("output_throughput"), base.median("output_throughput")),
                    _ratio(
                        base.median("ttft_ms", "p95"),
                        group.median("ttft_ms", "p95"),
                    ),
                ]
            )
            + " |"
        )

    if rows == 0:
        return (
            f"_This run contains only the baseline engine `{baseline_engine}`, "
            "so there is nothing to compare against yet._"
        )
    return "\n".join(lines)


def _ratio(value: float | None, reference: float | None) -> str:
    """Format a ratio where above 1.0 means better."""
    if value is None or reference is None or reference == 0:
        return "-"
    ratio = value / reference
    marker = "faster" if ratio >= 1 else "slower"
    return f"{ratio:.2f}x {marker}"


def render_provenance(manifest: RunManifest) -> str:
    packages = ", ".join(f"{k} {v}" for k, v in sorted(manifest.packages.items()) if v)
    dirty = " (dirty tree)" if manifest.git.dirty else ""
    hw = manifest.hardware
    return "\n".join(
        [
            "## Provenance",
            "",
            f"- Run: `{manifest.run_id}`, {manifest.created_at}",
            f"- Hardware: {hw.device_name} ({hw.device_kind}), {hw.platform}",
            f"- Commit: `{(manifest.git.sha or 'unknown')[:12]}`{dirty} on `{manifest.git.branch}`",
            f"- Resolved dtype: `{manifest.resolved_dtype or 'n/a'}`",
            f"- Python {manifest.python_version}; {packages}",
        ]
    )


def write_report(
    run_dir: str | Path,
    output: str | Path | None = None,
    baseline_dir: str | Path | None = None,
) -> Path:
    """Render a run into markdown. Returns the path written."""
    root = Path(run_dir)
    manifest, summary = load_run(root)
    groups = group_cells(summary)

    if baseline_dir is not None:
        baseline_manifest, _ = load_run(baseline_dir)
        # Raises rather than silently publishing a cross-hardware speedup.
        comparable(manifest, baseline_manifest)

    title = summary.get("experiment", manifest.label)
    repeats = max((len(g.summaries) for g in groups), default=0)

    sections = [
        f"# Benchmark: {title}",
        "",
        summary.get("description", "") or "_No description._",
        "",
        f"Mode: **{summary.get('mode', 'unknown')}**. "
        f"Each cell is the median of {repeats} repeat(s); `±` is half the observed range.",
        "",
        "## Configuration matrix",
        "",
        render_matrix_table(groups),
        "",
    ]

    baseline_engine = summary.get("baseline_engine")
    if baseline_engine:
        sections += [
            "## Against the baseline",
            "",
            f"Baseline engine: `{baseline_engine}`.",
            "",
            render_comparison(groups, baseline_engine),
            "",
        ]

    warnings = _warnings(groups, summary)
    if warnings:
        sections += ["## Warnings", "", *[f"- {w}" for w in warnings], ""]

    plot = _plot(groups, root)
    if plot is not None:
        sections += ["## Plots", "", f"![latency vs load]({plot.name})", ""]

    sections.append(render_provenance(manifest))

    target = Path(output) if output else root / "report.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(sections) + "\n", encoding="utf-8")
    logger.info("wrote report %s", target)
    return target


def _warnings(groups: list[CellGroup], summary: dict[str, Any]) -> list[str]:
    """Surface conditions that make a number untrustworthy."""
    out: list[str] = []

    for cell in summary.get("cells", []):
        if cell["labels"].get("harness_kept_up") is False:
            out.append(
                f"Load generator fell behind schedule in `{cell['labels']['engine']}` at load "
                f"`{cell['labels']['load_level']}`; that cell may measure harness overhead."
            )
            break

    for skip in summary.get("skipped_engines", []):
        out.append(f"`{skip['engine']}` produced no cells: {skip['reason']}")

    # Same workload means same token count. An engine that emitted fewer did
    # less work, and its throughput is not comparable.
    expected: dict[str, float] = {}
    for group in groups:
        tokens = group.median("total_output_tokens")
        if tokens is not None and tokens != expected.setdefault(group.workload, tokens):
            out.append(
                f"`{group.engine}` / `{group.workload}` at load `{group.load_level}` emitted "
                f"{tokens:,.0f} tokens where the first engine emitted "
                f"{expected[group.workload]:,.0f}; do not compare them."
            )

    for group in groups:
        drift = group.median("drift_ratio")
        if drift is not None and not 0.7 <= drift <= 1.4:
            direction = "slower" if drift > 1 else "faster"
            out.append(
                f"`{group.engine}` / `{group.workload}` at load `{group.load_level}` got "
                f"{drift:.1f}x {direction} per token between the start and end of the cell. "
                "The machine changed underneath the measurement (thermal throttling, GPU "
                "contention); this cell measures the environment, not the engine."
            )

        failed = sum(int(s.get("num_failed", 0)) for s in group.summaries)
        if failed:
            out.append(
                f"`{group.engine}` / `{group.workload}` at load `{group.load_level}` had "
                f"{failed} failed request(s); latency statistics exclude them."
            )
        if len(group.summaries) < 2:
            continue
        median = group.median("output_throughput")
        spread = group.spread("output_throughput")
        if median and spread and spread / median > 0.2:
            out.append(
                f"`{group.engine}` / `{group.workload}` at load `{group.load_level}` varied by "
                f"{spread / median:.0%} across repeats; treat small differences as noise."
            )

    return out


def _plot(groups: list[CellGroup], root: Path) -> Path | None:
    """TTFT p95 and output throughput against load, per engine."""
    if not groups:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless: this runs on SLURM nodes and in CI
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - matplotlib is a hard dependency
        logger.warning("matplotlib unavailable; skipping plots")
        return None

    engines = sorted({g.engine for g in groups})
    fig, (ax_lat, ax_tps) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

    for engine in engines:
        cells = [g for g in groups if g.engine == engine]
        loads = [_load_value(g.load_level) for g in cells]
        order = sorted(range(len(loads)), key=lambda i: loads[i])

        xs = [loads[i] for i in order]
        ttft = [cells[i].median("ttft_ms", "p95") for i in order]
        tps = [cells[i].median("output_throughput") for i in order]

        ax_lat.plot(xs, ttft, marker="o", label=engine)
        ax_tps.plot(xs, tps, marker="o", label=engine)

    ax_lat.set_xlabel("load level")
    ax_lat.set_ylabel("TTFT p95 (ms)")
    ax_lat.set_title("Tail latency vs load")
    ax_tps.set_xlabel("load level")
    ax_tps.set_ylabel("output tokens/s")
    ax_tps.set_title("Throughput vs load")
    for ax in (ax_lat, ax_tps):
        ax.grid(alpha=0.3)
        ax.legend()

    target = root / "latency_vs_load.png"
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return target


def _load_value(label: Any) -> float:
    """Sort key for a load level; 'inf' sorts last."""
    text = str(label)
    if text == "inf":
        return float("inf")
    try:
        return float(text)
    except ValueError:
        return 0.0
