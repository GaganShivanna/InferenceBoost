# Benchmark: m9_vllm_rehearsal

Rehearsal only, not a result. One repeat of the A100 engine matrix on the 32-request workload.


Mode: **open_loop**. Each cell is the median of 1 repeat(s); `±` is half the observed range.

## Configuration matrix

| Engine | Workload | Load | Req/s | Tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | E2E p95 | Goodput | Peak conc. | GPU GiB | GPU util | J/tok | Fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch-engine | short_colab | 1.0 | 0.80 | 102.6 | 80.7 | 142.9 | 144.7 | 36.2 | 5,391.7 | 100% | 8 | 2.0 | 35% | 0.382 | 0 |
| torch-engine | short_colab | inf | 6.00 | 768.1 | 910.3 | 910.3 | 910.3 | 34.8 | 5,332.8 | 100% | 32 | 2.0 | 38% | 0.063 | 0 |
| torch-batched-prefill | short_colab | 1.0 | 0.80 | 102.6 | 84.7 | 127.9 | 130.4 | 36.7 | 5,171.9 | 100% | 8 | 2.0 | 35% | 0.376 | 0 |
| torch-batched-prefill | short_colab | inf | 6.43 | 822.5 | 259.8 | 259.8 | 259.8 | 37.2 | 4,979.7 | 100% | 32 | 2.1 | 35% | 0.064 | 0 |
| torch-cuda-graphs | short_colab | 1.0 | 0.86 | 110.7 | 43.7 | 94.6 | 113.9 | 9.9 | 1,408.2 | 100% | 4 | 4.6 | 57% | 0.520 | 0 |
| torch-cuda-graphs | short_colab | inf | 11.10 | 1,421.1 | 1,042.3 | 1,042.3 | 1,042.3 | 14.5 | 2,882.1 | 0% | 32 | 4.7 | 69% | 0.047 | 0 |
| torch-optimized | short_colab | 1.0 | 0.86 | 110.6 | 41.0 | 63.4 | 73.7 | 9.9 | 1,359.8 | 100% | 4 | 4.6 | 57% | 0.519 | 0 |
| torch-optimized | short_colab | inf | 15.44 | 1,976.7 | 238.5 | 238.5 | 238.5 | 14.4 | 2,072.1 | 100% | 32 | 4.8 | 88% | 0.033 | 0 |
| vllm-matched | short_colab | 1.0 | 0.79 | 100.5 | 93.0 | 139.1 | 143.8 | 42.1 | 5,968.6 | 100% | 9 | 12.2 | 25% | 0.354 | 0 |
| vllm-matched | short_colab | inf | 5.96 | 762.7 | 327.4 | 327.6 | 327.6 | 39.7 | 5,370.1 | 100% | 32 | 12.4 | 32% | 0.059 | 0 |
| vllm-tuned | short_colab | 1.0 | 0.78 | 99.4 | 104.9 | 161.0 | 174.6 | 39.7 | 5,848.3 | 100% | 9 | 12.2 | 25% | 0.357 | 0 |
| vllm-tuned | short_colab | inf | 5.45 | 698.2 | 296.2 | 296.4 | 296.4 | 43.9 | 5,866.3 | 100% | 32 | 12.3 | 31% | 0.056 | 0 |

## Against the baseline

Baseline engine: `torch-engine`.

| Engine | Workload | Load | Throughput vs baseline | TTFT p95 vs baseline |
| --- | --- | --- | --- | --- |
| torch-batched-prefill | short_colab | 1.0 | 1.00x faster | 1.12x faster |
| torch-batched-prefill | short_colab | inf | 1.07x faster | 3.50x faster |
| torch-cuda-graphs | short_colab | 1.0 | 1.08x faster | 1.51x faster |
| torch-cuda-graphs | short_colab | inf | 1.85x faster | 0.87x slower |
| torch-optimized | short_colab | 1.0 | 1.08x faster | 2.25x faster |
| torch-optimized | short_colab | inf | 2.57x faster | 3.82x faster |
| vllm-matched | short_colab | 1.0 | 0.98x slower | 1.03x faster |
| vllm-matched | short_colab | inf | 0.99x slower | 2.78x faster |
| vllm-tuned | short_colab | 1.0 | 0.97x slower | 0.89x slower |
| vllm-tuned | short_colab | inf | 0.91x slower | 3.07x faster |

## Plots

![latency vs load](latency_vs_load.png)

## Provenance

- Run: `m9_vllm_rehearsal-20261224-190957-8c7341`, 2026-12-24T19:20:22.194078+00:00
- Hardware: Tesla T4 (cuda), Linux-6.6.159+-x86_64-with-glibc2.39
- Commit: `fc3874b56489` on `colab-results/vllm-20261224-185947`
- Resolved dtype: `float16`
- Python 3.12.3; accelerate 1.16.0, numpy 2.4.6, tokenizers 0.23.3, torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0
