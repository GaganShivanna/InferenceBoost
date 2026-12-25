# Benchmark: m9_vllm_a100_8b

The m9_vllm_a100 engine matrix on an 8B model, at saturating load.


Mode: **open_loop**. Each cell is the median of 3 repeat(s); `±` is half the observed range.

## Configuration matrix

| Engine | Workload | Load | Req/s | Tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | E2E p95 | Goodput | Peak conc. | GPU GiB | GPU util | J/tok | Fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch-engine | mixed_a100 | inf | 4.31 ±0.01 | 503.5 ±0.6 | 52,757.3 ±118.9 | 100,009.3 ±226.8 | 104,294.1 ±214.3 | 58.0 ±0.2 | 106,156.8 ±212.2 | 0% | 512 | 27.1 | 77% | 0.433 | 0 |
| torch-batched-prefill | mixed_a100 | inf | 4.35 ±0.00 | 507.9 ±0.4 | 52,406.9 ±208.7 | 99,318.4 ±139.0 | 103,561.8 ±116.8 | 57.5 ±0.0 | 105,430.3 ±116.7 | 0% | 512 | 26.5 | 79% | 0.441 | 0 |
| torch-cuda-graphs | mixed_a100 | inf | 5.03 ±0.01 | 587.1 ±1.0 | 44,882.0 ±65.3 | 89,038.8 ±145.3 | 93,036.2 ±143.4 | 52.8 ±0.1 | 94,690.0 ±148.8 | 0% | 512 | 27.1 | 90% | 0.409 | 0 |
| torch-optimized | mixed_a100 | inf | 5.04 ±0.01 | 588.5 ±1.1 | 44,820.4 ±103.3 | 88,750.5 ±183.2 | 92,716.5 ±188.0 | 52.7 ±0.1 | 94,417.6 ±189.9 | 0% | 512 | 29.7 | 91% | 0.416 | 0 |
| vllm-matched | mixed_a100 | inf | 12.93 ±0.01 | 1,511.2 ±0.7 | 17,962.3 ±20.7 | 33,717.4 ±17.3 | 35,153.6 ±17.1 | 19.2 ±0.0 | 35,837.9 ±17.5 | 6% | 512 | 34.2 | 99% | 0.209 | 0 |
| vllm-tuned | mixed_a100 | inf | 21.46 ±0.29 | 2,507.1 ±34.5 | 7,563.8 ±288.5 | 16,291.4 ±322.1 | 17,167.5 ±326.5 | 39.1 ±0.6 | 19,732.2 ±335.1 | 8% | 512 | 33.7 | 98% | 0.144 | 0 |

## Against the baseline

Baseline engine: `torch-engine`.

| Engine | Workload | Load | Throughput vs baseline | TTFT p95 vs baseline |
| --- | --- | --- | --- | --- |
| torch-batched-prefill | mixed_a100 | inf | 1.01x faster | 1.01x faster |
| torch-cuda-graphs | mixed_a100 | inf | 1.17x faster | 1.12x faster |
| torch-optimized | mixed_a100 | inf | 1.17x faster | 1.13x faster |
| vllm-matched | mixed_a100 | inf | 3.00x faster | 2.97x faster |
| vllm-tuned | mixed_a100 | inf | 4.98x faster | 6.14x faster |

## Plots

![latency vs load](latency_vs_load.png)

## Provenance

- Run: `m9_vllm_a100_8b-20261225-021213-a8e041`, 2026-12-25T02:50:12.988158+00:00
- Hardware: NVIDIA A100-SXM4-40GB (cuda), Linux-6.6.159+-x86_64-with-glibc2.39
- Commit: `b7b736ca8985` on `colab-results/vllm-20261225-003524`
- Resolved dtype: `bfloat16`
- Python 3.12.3; accelerate 1.16.0, numpy 2.4.6, tokenizers 0.23.3, torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0
