# M1 baseline: stock HuggingFace `generate()`

Status: **protocol fixed, measurement pending GPU access.**

This is the "before" number every later milestone is judged against. It is
recorded here as a protocol rather than as results, because the only hardware
available during M0-M2 was an Apple Silicon laptop, and that machine was shown
to be unable to produce a trustworthy latency measurement
(see [ADR 0001](../adr/0001-mps-not-a-benchmark-target.md)).

Fixing the protocol before the numbers exist is deliberate. The baseline loses
its value the moment it can be renegotiated after seeing a result.

## What is measured

Stock `model.generate()` on `Qwen/Qwen2.5-0.5B-Instruct`, one request at a
time. The serialisation is the point: `generate()` has no continuous batching,
so concurrent load turns into queueing delay rather than throughput. The
expected shape is TTFT growing without bound past the saturation point while
output tokens per second stays flat.

| Axis | Value |
| --- | --- |
| Config | [`configs/experiment/m1_baseline.yaml`](../../configs/experiment/m1_baseline.yaml) |
| Workload | `short`: 128 prompt tokens, 128 output tokens, fixed |
| Load mode | Open loop, Poisson arrivals |
| Arrival rates | 1, 2, 4, 8 req/s, and `inf` (whole workload at once) |
| Repeats | 3, reported as median with observed range |
| Decoding | Greedy, `ignore_eos` set so every configuration decodes 128 tokens |
| SLA for goodput | TTFT p95 under 1000 ms, TPOT under 100 ms |

Primary metrics are TTFT p50/p95/p99, TPOT, output tokens per second, and peak
concurrent sequences. Secondary are queue depth, peak VRAM and GPU utilisation.

## How to produce it

Open [`deploy/colab/inferboost_colab.ipynb`](../../deploy/colab/inferboost_colab.ipynb)
in Colab on a T4 runtime and use **Runtime > Run all** (one-time setup in
[`deploy/colab/README.md`](../../deploy/colab/README.md)). The notebook runs
the GPU tests, builds the fp32 CUDA quality reference, runs the benchmark,
inserts the generated report into this file under "Results (Colab T4)", and
pushes everything to a `colab-results/<run_id>` branch to merge locally.

On a free T4 the notebook runs
[`m1_baseline_colab`](../../configs/experiment/m1_baseline_colab.yaml)
rather than `m1_baseline`: the same 128-in/128-out request shape with 32
requests instead of 64, and arrival rates of 0.15, 0.3, 1 req/s and `inf`
around the estimated single-stream capacity instead of 1-8 req/s. The full
matrix would take 45-75 minutes, which risks the session limit, and every
one of its finite rates is past saturation. On a machine without a session
limit, run the full protocol with the GPU otherwise idle:

```bash
uv pip install -e ".[dev,cuda]"
python -m bench.runner --experiment m1_baseline
```

Either way the run writes `results/<run_id>/` containing `manifest.json`,
`requests.jsonl`, `summary.json`, a generated `report.md` and
`latency_vs_load.png`.

## Before trusting the output

The harness flags its own failure modes; check the report's Warnings section
before quoting any number from it.

- **Drift.** `drift_ratio` compares per-token cost between the first and last
  third of each cell. Anything outside 0.7-1.4 means the machine changed
  underneath the measurement. On a shared cluster this usually means another
  job landed on the GPU.
- **Repeat spread.** Cells varying more than 20% across repeats are called out
  as noise. Differences smaller than the spread are not results.
- **Harness lag.** If the load generator cannot keep to its own Poisson
  schedule, the cell measures the harness rather than the server.
- **Exclusive access.** Every one of these warnings fired during development
  because multiple benchmark processes were running at once. Confirm the GPU
  is idle first; on SLURM request the whole device.

## Why this matters for M5

M5's acceptance criterion is at least 3x the throughput of this baseline at
concurrency 16, with unchanged output quality. That claim is only meaningful
if both runs use the same hardware, the same workload and the same decoding
settings. `RunManifest.comparable` enforces the hardware half automatically and
refuses to render a comparison across different GPUs.
