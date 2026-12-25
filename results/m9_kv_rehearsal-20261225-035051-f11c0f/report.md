# Benchmark: m9_kv_rehearsal

Rehearsal only, not a result. One repeat of the m9_kv engines on the 32-request workload.


Mode: **open_loop**. Each cell is the median of 1 repeat(s); `±` is half the observed range.

## Configuration matrix

| Engine | Workload | Load | Req/s | Tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | E2E p95 | Goodput | Peak conc. | GPU GiB | GPU util | J/tok | Fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch-optimized | short_colab | 1.0 | 0.86 | 110.7 | 43.0 | 70.5 | 79.3 | 9.6 | 1,328.7 | 100% | 4 | 4.6 | 56% | 0.507 | 0 |
| torch-optimized | short_colab | inf | 16.00 | 2,048.5 | 215.4 | 215.4 | 215.4 | 14.0 | 1,999.4 | 100% | 32 | 4.8 | 89% | 0.033 | 0 |
| torch-inplace-kv | short_colab | 1.0 | 0.86 | 110.7 | 41.9 | 80.6 | 102.1 | 9.8 | 1,405.0 | 100% | 4 | 3.3 | 55% | 0.515 | 0 |
| torch-inplace-kv | short_colab | inf | 17.22 | 2,203.8 | 223.4 | 223.4 | 223.4 | 12.9 | 1,858.5 | 100% | 32 | 3.5 | 87% | 0.030 | 0 |
| vllm-matched | short_colab | 1.0 | 0.77 | 98.8 | 111.5 | 144.6 | 178.5 | 44.2 | 6,160.9 | 100% | 8 | 12.2 | 24% | 0.356 | 0 |
| vllm-matched | short_colab | inf | 5.53 | 707.8 | 379.7 | 379.9 | 379.9 | 42.6 | 5,786.9 | 100% | 32 | 12.4 | 32% | 0.057 | 0 |

## Against the baseline

Baseline engine: `torch-optimized`.

| Engine | Workload | Load | Throughput vs baseline | TTFT p95 vs baseline |
| --- | --- | --- | --- | --- |
| torch-inplace-kv | short_colab | 1.0 | 1.00x faster | 0.87x slower |
| torch-inplace-kv | short_colab | inf | 1.08x faster | 0.96x slower |
| vllm-matched | short_colab | 1.0 | 0.89x slower | 0.49x slower |
| vllm-matched | short_colab | inf | 0.35x slower | 0.57x slower |

## Plots

![latency vs load](latency_vs_load.png)

## Provenance

- Run: `m9_kv_rehearsal-20261225-035051-f11c0f`, 2026-12-25T03:55:51.571733+00:00
- Hardware: Tesla T4 (cuda), Linux-6.6.159+-x86_64-with-glibc2.39
- Commit: `d5ed84f21332` on `colab-results/vllm-20261225-034331`
- Resolved dtype: `float16`
- Python 3.12.3; accelerate 1.16.0, numpy 2.4.6, tokenizers 0.23.3, torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0
