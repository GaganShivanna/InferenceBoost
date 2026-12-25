# Benchmark: m5_batching_a100

Continuous batching against serialised HuggingFace generate() on an A100, at saturating load on the workload used for the T4 result.


Mode: **open_loop**. Each cell is the median of 3 repeat(s); `±` is half the observed range.

## Configuration matrix

| Engine | Workload | Load | Req/s | Tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | E2E p95 | Goodput | Peak conc. | GPU GiB | GPU util | J/tok | Fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hf-baseline | short_colab | inf | 0.29 ±0.00 | 36.9 ±0.1 | 53,847.8 ±63.5 | 102,257.5 ±339.4 | 106,583.8 ±354.0 | 27.1 ±0.1 | 105,716.7 ±346.6 | 3% | 32 | 1.5 | 23% | 1.628 | 0 |
| torch-engine | short_colab | inf | 6.08 ±0.02 | 778.4 ±2.4 | 888.5 ±6.8 | 888.5 ±6.8 | 888.5 ±6.8 | 34.4 ±0.1 | 5,262.0 ±15.9 | 100% | 32 | 2.3 | 27% | 0.079 | 0 |

## Against the baseline

Baseline engine: `hf-baseline`.

| Engine | Workload | Load | Throughput vs baseline | TTFT p95 vs baseline |
| --- | --- | --- | --- | --- |
| torch-engine | short_colab | inf | 21.11x faster | 115.10x faster |

## Plots

![latency vs load](latency_vs_load.png)

## Provenance

- Run: `m5_batching_a100-20261225-004510-130608`, 2026-12-25T00:52:48.797225+00:00
- Hardware: NVIDIA A100-SXM4-40GB (cuda), Linux-6.6.159+-x86_64-with-glibc2.39
- Commit: `8f4390a559c7` on `colab-results/vllm-20261225-003524`
- Resolved dtype: `bfloat16`
- Python 3.12.3; accelerate 1.16.0, numpy 2.4.6, tokenizers 0.23.3, torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0
