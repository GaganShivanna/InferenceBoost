# ADR 0001: Apple MPS is a development target, not a measurement target

Status: accepted, 2026-09-20

## Context

Development happens on an Apple Silicon laptop with no CUDA device. MPS is
roughly 5x faster than CPU for Qwen2.5-0.5B, so it was the obvious candidate
for the local development baseline that M2 requires.

It does not hold up. Measurements taken on the same machine, with the same
code and the same workload:

| Probe | TPOT (s) |
| --- | --- |
| Single stream, machine quiet | 0.025 |
| Single stream, immediately after other GPU work | 0.080 |
| Burst of 8, first repetition | 0.074 |
| Burst of 8, fifth repetition | 0.027 |

A full four-rate matrix run overnight produced TPOT between 0.069 and 0.103
and took 104 minutes for work that should have taken about 10. Individual
cells that should have been comparable differed by 25x in wall time.

Two hypotheses were tested and rejected:

* **A leak in our code.** Five identical bursts held MPS allocated memory at
  exactly 1006.8 MB with flat wall time. Not a leak.
* **A blocking cleanup path.** The HF backend did busy-wait on the event loop
  in 50 ms slices after each request. This was a genuine defect and was fixed,
  but removing it did not change the variance.

What remains is the environment. MPS shares unified memory and GPU scheduling
with the window server and every other application; there is no equivalent of
exclusive device access, and no counterpart to `nvidia-smi` for attributing
contention. The variance is not noise around a stable mean, it is the mean
moving.

## Decision

MPS is supported for correctness work -- running the engine, exercising fp16
paths, debugging -- and is never used for a number that appears in a report.

The committed development baseline runs on CPU. Over the same probe CPU held
to 1.04x drift and 1.21x spread, against 3x for MPS. It is about 5x slower,
which only means the laptop workload is smaller.

Reported GPU results come from Colab or CARC via `m1_baseline.yaml`.

## Consequences

* Laptop experiments pin `device: cpu` explicitly rather than using `auto`,
  so a development baseline cannot silently land on MPS.
* Laptop workloads are sized for CPU throughput and are not comparable to GPU
  runs. `RunManifest.comparable` already refuses to line them up.
* `BenchmarkSummary.drift_ratio` was added as a direct result of this
  investigation. It compares per-token cost between the first and last third
  of a cell and flags a run whose machine changed underneath it. The existing
  repeat-spread warning caught this too, but only after a cell had been run
  more than once; drift catches it within a single cell.
