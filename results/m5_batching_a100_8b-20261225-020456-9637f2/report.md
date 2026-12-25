# Benchmark: m5_batching_a100_8b

Continuous batching against serialised HuggingFace generate() on an 8B model.


Mode: **open_loop**. Each cell is the median of 2 repeat(s); `±` is half the observed range.

## Configuration matrix

| Engine | Workload | Load | Req/s | Tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | E2E p95 | Goodput | Peak conc. | GPU GiB | GPU util | J/tok | Fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hf-baseline | short_colab | inf | 0.21 ±0.00 | 27.1 ±0.0 | 73,074.4 ±217.0 | 138,900.8 ±168.3 | 144,774.0 ±173.8 | 36.8 ±0.0 | 143,591.7 ±171.5 | 3% | 32 | 15.7 | 47% | 5.034 | 0 |
| torch-engine | short_colab | inf | 4.46 ±0.04 | 571.1 ±4.9 | 1,239.2 ±4.8 | 1,239.2 ±4.8 | 1,239.2 ±4.8 | 46.7 ±0.4 | 7,172.2 ±61.2 | 0% | 32 | 23.7 | 53% | 0.269 | 0 |

## Against the baseline

Baseline engine: `hf-baseline`.

| Engine | Workload | Load | Throughput vs baseline | TTFT p95 vs baseline |
| --- | --- | --- | --- | --- |
| torch-engine | short_colab | inf | 21.05x faster | 112.09x faster |

## Plots

![latency vs load](latency_vs_load.png)

## Provenance

- Run: `m5_batching_a100_8b-20261225-020456-9637f2`, 2026-12-25T02:12:03.003580+00:00
- Hardware: NVIDIA A100-SXM4-40GB (cuda), Linux-6.6.159+-x86_64-with-glibc2.39
- Commit: `4a83c42d3c14` on `colab-results/vllm-20261225-003524`
- Resolved dtype: `bfloat16`
- Python 3.12.3; accelerate 1.16.0, numpy 2.4.6, tokenizers 0.23.3, torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0
