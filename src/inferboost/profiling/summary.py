"""Turns a profile into the few numbers that decide what M8 optimises.

Two inputs, both plain data so the summariser is deterministic and testable
without a profiler:

* :class:`OpStat` rows, one per operator, as ``prof.key_averages()`` reports
  them (self/total time on host and device, call counts). Top-N ops, sync
  points and kernel launches come from here.
* the exported Chrome trace's ``traceEvents``. Phase ranges, memcpy bytes
  (only the trace carries them), GPU busy intervals and memory high-water
  marks come from here.

Timing caveat for reading the output: on CUDA, host ranges measure *host*
time. Kernels are queued asynchronously, so ``ib.decode`` on the host is
mostly launch overhead, and the device work it queued is waited for inside
``ib.sample``, whose ``tolist()`` is the step's synchronisation point. The
``gpu_span_us`` field (the range projected onto the GPU timeline) and the
GPU idle fraction are what say whether the device, not Python, is the
bottleneck.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from inferboost.profiling.phases import (
    ENGINE_PHASES,
    PHASE_PARENT,
    STEP,
    TOP_LEVEL_PHASES,
)

SCHEMA_VERSION = 1

#: Calls that block the host until the device catches up.
DEVICE_SYNC_CALLS: tuple[str, ...] = (
    "cudaStreamSynchronize",
    "cudaDeviceSynchronize",
    "cudaEventSynchronize",
    "cudaMemcpy",
)
#: Host reads of a device scalar (``.item()``, ``int(t)``) and ops whose
#: output shape depends on data; each one implies a device sync on CUDA.
HOST_SYNC_OPS: tuple[str, ...] = (
    "aten::item",
    "aten::_local_scalar_dense",
    "aten::nonzero",
    "aten::is_nonzero",
)
SYNC_NAMES: tuple[str, ...] = (*DEVICE_SYNC_CALLS, *HOST_SYNC_OPS)
LAUNCH_CALLS: tuple[str, ...] = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel")
MEMCPY_CALLS: tuple[str, ...] = ("cudaMemcpyAsync", "cudaMemcpy")
#: Trace categories that occupy the GPU.
GPU_BUSY_CATEGORIES: frozenset[str] = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})

_MEMCPY_DIRECTION = re.compile(r"Memcpy\s+(HtoD|DtoH|DtoD|HtoH|PtoP)")
_PROFILER_STEP = re.compile(r"^ProfilerStep#\d+$")


@dataclass(frozen=True)
class OpStat:
    """One row of ``key_averages()``. Times in microseconds."""

    name: str
    count: int
    cpu_total_us: float = 0.0
    self_cpu_us: float = 0.0
    device_total_us: float = 0.0
    self_device_us: float = 0.0
    is_annotation: bool = False


def op_stats_from_key_averages(averages: Iterable[Any]) -> list[OpStat]:
    """Adapt ``prof.key_averages()`` rows, tolerating the cuda->device renames."""

    def pick(row: Any, *names: str) -> float:
        for name in names:
            value = getattr(row, name, None)
            if value is not None:
                return float(value)
        return 0.0

    stats: list[OpStat] = []
    for row in averages:
        name = str(row.key)
        stats.append(
            OpStat(
                name=name,
                count=int(row.count),
                cpu_total_us=pick(row, "cpu_time_total"),
                self_cpu_us=pick(row, "self_cpu_time_total"),
                device_total_us=pick(row, "device_time_total", "cuda_time_total"),
                self_device_us=pick(row, "self_device_time_total", "self_cuda_time_total"),
                is_annotation=bool(getattr(row, "is_user_annotation", False))
                or _is_annotation_name(name),
            )
        )
    return stats


def _is_annotation_name(name: str) -> bool:
    return name.startswith("ib.") or name.startswith("ProfilerStep")


# -- trace helpers ------------------------------------------------------


def _complete_events(events: Iterable[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    for ev in events:
        if ev.get("ph") == "X" and "ts" in ev and "dur" in ev:
            yield ev


def _union_length(intervals: Sequence[tuple[float, float]]) -> float:
    total = 0.0
    cur_start: float | None = None
    cur_end = 0.0
    for start, end in sorted(intervals):
        if cur_start is None or start > cur_end:
            if cur_start is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_start is not None:
        total += cur_end - cur_start
    return total


def profiled_window(events: Sequence[Mapping[str, Any]]) -> tuple[float, float] | None:
    """``(start, end)`` of the active profiler steps, in trace microseconds.

    Falls back to the span of ``ib.step`` ranges when the trace has no
    ``ProfilerStep#`` annotations (a profile taken without a schedule).
    """
    spans = [
        (float(ev["ts"]), float(ev["ts"]) + float(ev["dur"]))
        for ev in _complete_events(events)
        if ev.get("cat") == "user_annotation" and _PROFILER_STEP.match(str(ev.get("name", "")))
    ]
    if not spans:
        spans = [
            (float(ev["ts"]), float(ev["ts"]) + float(ev["dur"]))
            for ev in _complete_events(events)
            if ev.get("cat") == "user_annotation" and ev.get("name") == STEP
        ]
    if not spans:
        return None
    return min(s for s, _ in spans), max(e for _, e in spans)


def phase_stats(
    events: Sequence[Mapping[str, Any]],
    phase_names: Sequence[str] = ENGINE_PHASES,
    step_phase: str = STEP,
) -> dict[str, dict[str, Any]]:
    """Per-phase count, host total/avg, GPU-projected span and share of step time."""
    host: dict[str, list[float]] = {name: [] for name in phase_names}
    gpu: dict[str, float] = {}
    for ev in _complete_events(events):
        name = str(ev.get("name", ""))
        if name not in host:
            continue
        cat = ev.get("cat")
        if cat == "user_annotation":
            host[name].append(float(ev["dur"]))
        elif cat == "gpu_user_annotation":
            gpu[name] = gpu.get(name, 0.0) + float(ev["dur"])

    step_total = sum(host.get(step_phase, []))
    out: dict[str, dict[str, Any]] = {}
    for name in phase_names:
        durs = host[name]
        total = sum(durs)
        out[name] = {
            "count": len(durs),
            "cpu_total_us": total,
            "cpu_avg_us": total / len(durs) if durs else 0.0,
            "gpu_span_us": gpu.get(name),
            "fraction_of_step": (total / step_total) if step_total > 0 else None,
            "parent": None if name == step_phase else PHASE_PARENT.get(name, step_phase),
        }
    return out


def memcpy_stats(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Device-side copies by direction: count and bytes (from ``gpu_memcpy`` events)."""
    by_dir: dict[str, dict[str, float]] = {}
    for ev in _complete_events(events):
        if ev.get("cat") != "gpu_memcpy":
            continue
        match = _MEMCPY_DIRECTION.search(str(ev.get("name", "")))
        direction = match.group(1) if match else "other"
        entry = by_dir.setdefault(direction, {"count": 0, "bytes": 0, "time_us": 0.0})
        entry["count"] += 1
        entry["bytes"] += int((ev.get("args") or {}).get("bytes", 0) or 0)
        entry["time_us"] += float(ev["dur"])
    out: dict[str, Any] = {"available": bool(by_dir)}
    for direction in ("HtoD", "DtoH", "DtoD"):
        out[direction] = by_dir.pop(direction, {"count": 0, "bytes": 0, "time_us": 0.0})
    out["other"] = by_dir
    return out


def gpu_stats(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Kernel time and an idle estimate over the profiled window.

    ``idle_fraction = 1 - busy / wall`` where ``busy`` is the union of kernel,
    memcpy and memset intervals clipped to the window. ``None`` without CUDA.
    """
    window = profiled_window(events)
    busy: list[tuple[float, float]] = []
    kernel_time = 0.0
    kernel_count = 0
    for ev in _complete_events(events):
        cat = ev.get("cat")
        if cat not in GPU_BUSY_CATEGORIES:
            continue
        start, end = float(ev["ts"]), float(ev["ts"]) + float(ev["dur"])
        if cat == "kernel":
            kernel_time += end - start
            kernel_count += 1
        if window is not None:
            start, end = max(start, window[0]), min(end, window[1])
        if end > start:
            busy.append((start, end))
    if not kernel_count or window is None:
        return {
            "available": False,
            "kernel_count": kernel_count,
            "kernel_time_us": kernel_time,
            "busy_time_us": None,
            "wall_time_us": None if window is None else window[1] - window[0],
            "idle_fraction": None,
        }
    wall = window[1] - window[0]
    busy_time = _union_length(busy)
    return {
        "available": True,
        "kernel_count": kernel_count,
        "kernel_time_us": kernel_time,
        "busy_time_us": busy_time,
        "wall_time_us": wall,
        "idle_fraction": max(0.0, 1.0 - busy_time / wall) if wall > 0 else None,
    }


def memory_stats(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """High-water mark of ``Total Allocated`` per device type from ``[memory]`` events."""
    peak: dict[str, int] = {}
    for ev in events:
        if ev.get("name") != "[memory]":
            continue
        args = ev.get("args") or {}
        device = {0: "cpu", 1: "cuda"}.get(int(args.get("Device Type", -1)), "other")
        allocated = int(args.get("Total Allocated", 0) or 0)
        peak[device] = max(peak.get(device, 0), allocated)
    return {"peak_allocated_bytes": peak}


# -- key_averages helpers ----------------------------------------------


def top_ops(ops: Sequence[OpStat], n: int, key: str) -> list[dict[str, Any]]:
    rows = [op for op in ops if not op.is_annotation and getattr(op, key) > 0]
    rows.sort(key=lambda op: (-getattr(op, key), op.name))
    return [{k: v for k, v in asdict(op).items() if k != "is_annotation"} for op in rows[:n]]


def count_calls(ops: Sequence[OpStat], names: Sequence[str]) -> dict[str, int]:
    wanted = set(names)
    counts = dict.fromkeys(names, 0)
    for op in ops:
        if op.name in wanted:
            counts[op.name] += op.count
    return counts


def sync_stats(ops: Sequence[OpStat], steps: int) -> dict[str, Any]:
    """CPU-GPU sync points.

    ``device_syncs`` counts runtime calls that block the host (this is where a
    ``tolist()`` shows up on CUDA); ``host_scalar_reads`` counts
    ``_local_scalar_dense`` (every ``.item()``), which syncs on CUDA and is
    the only visible trace of a scalar read on CPU. ``aten::item`` wraps
    ``_local_scalar_dense``, so the two are not added together.
    """
    by_name = count_calls(ops, SYNC_NAMES)
    device_syncs = sum(by_name[n] for n in DEVICE_SYNC_CALLS)
    scalar_reads = by_name["aten::_local_scalar_dense"]
    data_dependent = by_name["aten::nonzero"] + by_name["aten::is_nonzero"]
    total = device_syncs if device_syncs else scalar_reads + data_dependent
    return {
        "total": total,
        "per_step": total / steps if steps else None,
        "device_syncs": device_syncs,
        "host_scalar_reads": scalar_reads,
        "data_dependent_ops": data_dependent,
        "by_name": by_name,
    }


def summarize(
    ops: Sequence[OpStat],
    events: Sequence[Mapping[str, Any]],
    *,
    top_n: int = 25,
    phase_names: Sequence[str] = ENGINE_PHASES,
    step_phase: str = STEP,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The machine-readable profile summary for one scenario."""
    phases = phase_stats(events, phase_names, step_phase)
    steps = int(phases[step_phase]["count"]) if step_phase in phases else 0
    top_level = [p for p in TOP_LEVEL_PHASES if p in phases]
    fractions = [phases[p]["fraction_of_step"] for p in top_level]
    covered = sum(f for f in fractions if f is not None) if top_level else None

    launches = count_calls(ops, LAUNCH_CALLS)
    num_launches = sum(launches.values())
    memcpy = memcpy_stats(events)
    memcpy["runtime_calls"] = count_calls(ops, MEMCPY_CALLS)

    return {
        "schema_version": SCHEMA_VERSION,
        "steps": {
            "profiled": sum(
                1
                for ev in _complete_events(events)
                if ev.get("cat") == "user_annotation"
                and _PROFILER_STEP.match(str(ev.get("name", "")))
            ),
            "engine_steps": steps,
            "step_phase": step_phase,
        },
        "phases": phases,
        "step_breakdown": {
            "step_cpu_total_us": phases[step_phase]["cpu_total_us"] if steps else 0.0,
            "step_cpu_avg_us": phases[step_phase]["cpu_avg_us"] if steps else 0.0,
            "top_level_phases": top_level,
            "covered_fraction": covered,
            "other_fraction": None if covered is None or not steps else max(0.0, 1.0 - covered),
        },
        "top_ops": {
            "by_self_cpu": top_ops(ops, top_n, "self_cpu_us"),
            "by_self_device": top_ops(ops, top_n, "self_device_us"),
        },
        "sync_points": sync_stats(ops, steps),
        "kernel_launches": {
            "total": num_launches,
            "per_step": num_launches / steps if steps else None,
            "by_name": launches,
        },
        "memcpy": memcpy,
        "memory": memory_stats(events),
        "gpu": gpu_stats(events),
        **dict(extra or {}),
    }


# -- markdown ------------------------------------------------------------


def _us(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 1000:
        return f"{value / 1000:,.2f} ms"
    return f"{value:,.1f} us"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def _bytes(value: float | None) -> str:
    if not value:
        return "0 B"
    scaled = float(value)
    for unit in ("B", "KiB", "MiB"):
        if abs(scaled) < 1024:
            return f"{scaled:,.0f} B" if unit == "B" else f"{scaled:,.1f} {unit}"
        scaled /= 1024
    return f"{scaled:,.1f} GiB"


def render_scenario(name: str, summary: Mapping[str, Any], top_n: int = 10) -> str:
    lines = [f"### `{name}`", ""]
    context = summary.get("scenario") or {}
    if context:
        described = ", ".join(f"{k}={v}" for k, v in context.items())
        lines += [described, ""]
    workload = summary.get("workload_stats") or {}
    if workload:
        lines += [", ".join(f"{k}={v}" for k, v in workload.items()), ""]

    lines += [
        "| Phase | Calls | Host total | Host avg | GPU span | Share of step |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for phase, stats in summary["phases"].items():
        if not stats["count"]:
            continue
        lines.append(
            f"| `{phase}` | {stats['count']} | {_us(stats['cpu_total_us'])} | "
            f"{_us(stats['cpu_avg_us'])} | {_us(stats['gpu_span_us'])} | "
            f"{_pct(stats['fraction_of_step'])} |"
        )
    breakdown = summary["step_breakdown"]
    gpu = summary["gpu"]
    sync = summary["sync_points"]
    launches = summary["kernel_launches"]
    memcpy = summary["memcpy"]
    peak = summary["memory"]["peak_allocated_bytes"]
    lines += [
        "",
        f"- Step time outside the named top-level phases: {_pct(breakdown['other_fraction'])}",
        f"- GPU idle fraction (1 - busy/wall): {_pct(gpu['idle_fraction'])}"
        + ("" if gpu["available"] else " (no CUDA kernels in this profile)"),
        f"- Sync points: {sync['total']} ({sync['per_step'] or 0:.1f}/step; "
        f"device syncs {sync['device_syncs']}, scalar reads {sync['host_scalar_reads']})",
        f"- Kernel launches: {launches['total']} ({launches['per_step'] or 0:.1f}/step)",
        f"- Memcpy HtoD: {memcpy['HtoD']['count']} ({_bytes(memcpy['HtoD']['bytes'])}), "
        f"DtoH: {memcpy['DtoH']['count']} ({_bytes(memcpy['DtoH']['bytes'])}), "
        f"DtoD: {memcpy['DtoD']['count']} ({_bytes(memcpy['DtoD']['bytes'])})",
        "- Peak allocated: " + (", ".join(f"{k} {_bytes(v)}" for k, v in peak.items()) or "-"),
    ]
    for label, key in (("self device", "by_self_device"), ("self CPU", "by_self_cpu")):
        rows = summary["top_ops"][key][:top_n]
        if not rows:
            continue
        lines += [
            "",
            f"Top ops by {label} time:",
            "",
            "| Op | Calls | Self CPU | Self device |",
            "| --- | --- | --- | --- |",
        ]
        lines += [
            f"| `{r['name']}` | {r['count']} | {_us(r['self_cpu_us'])} | "
            f"{_us(r['self_device_us'])} |"
            for r in rows
        ]
    return "\n".join(lines)


def render_markdown(combined: Mapping[str, Any]) -> str:
    """A report for the whole profile run (all scenarios)."""
    lines = [f"# Profile: {combined.get('profile', '?')}", ""]
    lines.append(
        f"Run `{combined.get('run_id')}` on `{combined.get('device_name')}` "
        f"({combined.get('device')}, {combined.get('dtype')})."
    )
    if not combined.get("measurement_valid"):
        lines += [
            "",
            "**Not a measurement:** this profile ran without CUDA. It checks the "
            "profiling plumbing only; do not quote its timings.",
        ]
    for name, summary in (combined.get("scenarios") or {}).items():
        lines += ["", render_scenario(name, summary)]
    return "\n".join(lines) + "\n"
