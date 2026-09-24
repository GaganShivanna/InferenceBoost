# M5: continuous batching vs. the serialised baseline

Status: **protocol fixed, measurement pending (Colab T4).**

The engine from M4/M5 (contiguous slot KV cache, FCFS admission, one batched
decode forward for every running sequence, recompute preemption) against
stock HuggingFace `generate()`, which serialises requests. The baseline's
throughput is flat in load by construction; the engine should turn
saturating load into larger decode batches.

## Acceptance

- **Throughput:** at saturating load (rate `inf`: all 32 requests at once),
  torch-engine output tokens/s is at least **3x** hf-baseline's, same run,
  same GPU.
- **Quality unchanged:** the M3 gates (`python -m eval.quality check`,
  perplexity and greedy agreement) pass for the engine against the fp32 CUDA
  reference. The notebook runs this check and records its outcome below.

At the finite rates throughput is capped by the offered load (rate x 128
tokens/s), so any engine that keeps up scores the same there; those rates
are for TTFT and queueing, not for the 3x claim.

## What is measured

| Axis | Value |
| --- | --- |
| Config | [`configs/experiment/m5_batching_colab.yaml`](../../configs/experiment/m5_batching_colab.yaml) |
| Engines | `hf-baseline` (`base` + `hf_baseline`), `torch-engine` (`base` + `torch`) |
| Workload | `short_colab`: 128 prompt / 128 output tokens, fixed, 32 requests (+4 warmup) |
| Load mode | Open loop, Poisson arrivals |
| Arrival rates | 0.15, 0.3, 1 req/s, and `inf` |
| Repeats | 3, reported as median with observed range |
| Decoding | Greedy, `ignore_eos`, so every configuration decodes 128 tokens |
| SLA for goodput | TTFT p95 under 1000 ms, TPOT under 100 ms |
| Hardware | Colab free T4, fp16 (`dtype: auto`) |

This mirrors [`m1_baseline_colab`](../../configs/experiment/m1_baseline_colab.yaml)
exactly, so the hf-baseline column is a same-session re-run of M1 and the
two engines are compared on identical hardware, workload and decoding.
[`m5_batching.yaml`](../../configs/experiment/m5_batching.yaml) (the full
`short` workload at 1-8 req/s) is the same protocol for a machine without a
session limit.

## How to produce it

Open [`deploy/colab/inferboost_colab.ipynb`](../../deploy/colab/inferboost_colab.ipynb)
on a T4 runtime and **Run all**. The M5 cell runs the matrix and the quality
check; a later cell writes the generated report under "Results (Colab T4)"
and pushes to a `colab-results/<run_id>` branch. Elsewhere:

```bash
python -m bench.runner --experiment m5_batching_colab
python -m eval.quality check -c base -c torch -r eval/references/<model>.cuda.json
```

The report's "Against the baseline" table gives throughput and TTFT ratios
per load level. Check its Warnings section (drift, repeat spread, harness
lag) before quoting a number.

## Results (Colab T4)

_Pending: filled in by the Colab notebook._
