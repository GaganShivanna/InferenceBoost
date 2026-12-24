# Benchmark: m9_vllm_rehearsal

Rehearsal only, not a result. One repeat of the A100 engine matrix on the 32-request workload.


Mode: **open_loop**. Each cell is the median of 1 repeat(s); `±` is half the observed range.

## Configuration matrix

| Engine | Workload | Load | Req/s | Tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | E2E p95 | Goodput | Peak conc. | GPU GiB | Fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch-engine | short_colab | 1.0 | 0.80 | 102.3 | 76.4 | 142.6 | 157.5 | 32.9 | 4,995.3 | 100% | 8 | 2.0 | 0 |
| torch-engine | short_colab | inf | 6.28 | 804.3 | 846.5 | 846.5 | 846.5 | 33.4 | 5,092.5 | 100% | 32 | 2.0 | 0 |
| torch-cuda-graphs | short_colab | 1.0 | 0.86 | 110.7 | 43.9 | 81.3 | 105.8 | 9.9 | 1,903.4 | 100% | 5 | 2.1 | 0 |
| torch-cuda-graphs | short_colab | inf | 10.95 | 1,401.4 | 950.0 | 950.0 | 950.0 | 15.5 | 2,922.7 | 100% | 32 | 2.1 | 0 |
| vllm-matched | short_colab | 1.0 | 0.78 | 99.7 | 102.1 | 132.3 | 151.1 | 41.3 | 5,885.9 | 100% | 8 | 12.2 | 0 |
| vllm-matched | short_colab | inf | 5.49 | 702.4 | 408.3 | 408.6 | 408.6 | 42.7 | 5,831.2 | 100% | 32 | 12.4 | 0 |
| vllm-tuned | short_colab | 1.0 | 0.77 | 98.8 | 104.1 | 142.6 | 159.7 | 39.4 | 5,731.8 | 100% | 8 | 12.2 | 0 |
| vllm-tuned | short_colab | inf | 5.30 | 678.8 | 254.7 | 254.9 | 255.0 | 45.5 | 6,034.1 | 100% | 32 | 12.3 | 0 |

## Against the baseline

Baseline engine: `torch-engine`.

| Engine | Workload | Load | Throughput vs baseline | TTFT p95 vs baseline |
| --- | --- | --- | --- | --- |
| torch-cuda-graphs | short_colab | 1.0 | 1.08x faster | 1.75x faster |
| torch-cuda-graphs | short_colab | inf | 1.74x faster | 0.89x slower |
| vllm-matched | short_colab | 1.0 | 0.97x slower | 1.08x faster |
| vllm-matched | short_colab | inf | 0.87x slower | 2.07x faster |
| vllm-tuned | short_colab | 1.0 | 0.97x slower | 1.00x faster |
| vllm-tuned | short_colab | inf | 0.84x slower | 3.32x faster |

## Plots

![latency vs load](latency_vs_load.png)

## Provenance

- Run: `m9_vllm_rehearsal-20261224-172630-117dcf`, 2026-12-24T17:33:40.797545+00:00
- Hardware: Tesla T4 (cuda), Linux-6.6.159+-x86_64-with-glibc2.39
- Commit: `15699918c83c` on `colab-results/vllm-20261224-165753`
- Resolved dtype: `float16`
- Python 3.12.3; accelerate 1.16.0, numpy 2.4.6, tokenizers 0.23.3, torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0
