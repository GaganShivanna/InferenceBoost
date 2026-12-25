# M5: continuous batching vs. the serialised baseline

Status: **measured on Colab T4** (`m5_batching_colab-20261013-055600-2c6834`) and
repeated [on an A100](#results-a100) with a second, 8B model.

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

Tesla T4, fp16, `short_colab` (32 requests × 128/128), 3 repeats, median
output tokens/s. **0 failed requests. Drift ≈ 1.0.**

| Load | HF `generate()` tok/s | Torch engine tok/s | Ratio |
| --- | ---: | ---: | ---: |
| `inf` | 31.8 | **756** | **23.8×** (gate ≥3×: pass) |
| 1 req/s | 32.2 | 103 | 3.2× |
| 0.3 req/s | 29.2 | 33.3 | arrival-capped |
| 0.15 req/s | 16.6 | 16.9 | arrival-capped |

At 0.15–1 req/s, engine TTFT p95 is 98–128 ms vs seconds to tens of seconds
for serial HF. TPOT stays ~30 ms on both (0.5B decode on a T4). At `inf`,
engine TTFT p50 is 1095 ms and goodput against the 1 s SLA is 0 — every
request arrives at once; quote **throughput at `inf`**, SLA at **1 req/s**.

This is the PyTorch baseline later M8 columns (paged KV, batched prefill,
CUDA graphs, INT8) are judged against. Do not mix laptop MPS/CPU timings.

## Results (A100)

A100-SXM4-40GB, bf16, `short_colab`, all requests at once. Median of 3 repeats
(Qwen) and 2 (Nemotron). 0 failed requests.

| Model | HF `generate()` tok/s | Torch engine tok/s | Ratio | HF GPU busy | Engine GPU busy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B | 36.9 | 778 | **21.1x** | 23% | 27% |
| Nemotron 8B | 27.1 | 571 | **21.0x** | 47% | 53% |

GPU busy barely moves while throughput rises 21x: batching puts more requests
into each kernel instead of running more kernels. Raw data:
[Qwen](../../results/m5_batching_a100-20261225-004510-130608/report.md), [Nemotron](../../results/m5_batching_a100_8b-20261225-020456-9637f2/report.md).
