# Benchmark: m9_vllm_a100

Our engine, each optimisation alone, both together, and vLLM as the reference. GPU utilisation, power and token rate are traced for every cell.


Mode: **open_loop**. Each cell is the median of 3 repeat(s); `±` is half the observed range.

## Configuration matrix

| Engine | Workload | Load | Req/s | Tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | E2E p95 | Goodput | Peak conc. | GPU GiB | GPU util | J/tok | Fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch-engine | mixed_a100 | 4.0 | 3.80 ±0.32 | 444.1 ±37.4 | 84.7 ±1.3 | 126.4 ±4.5 | 151.6 ±14.0 | 38.5 ±0.4 | 10,231.2 ±238.8 | 100% | 32 | 2.4 | 33% | 0.143 | 0 |
| torch-engine | mixed_a100 | inf | 5.79 ±0.07 | 676.7 ±7.7 | 39,134.7 ±496.4 | 74,361.3 ±884.7 | 77,570.0 ±912.3 | 43.3 ±0.5 | 78,944.5 ±934.4 | 6% | 512 | 2.6 | 33% | 0.098 | 0 |
| torch-batched-prefill | mixed_a100 | 4.0 | 3.80 ±0.32 | 443.6 ±37.2 | 82.2 ±0.9 | 118.5 ±4.3 | 130.8 ±29.6 | 38.7 ±0.6 | 10,261.1 ±236.2 | 100% | 32 | 2.5 | 32% | 0.143 | 0 |
| torch-batched-prefill | mixed_a100 | inf | 6.01 ±0.02 | 702.1 ±2.7 | 37,401.7 ±145.1 | 71,471.5 ±291.9 | 74,608.9 ±276.5 | 42.0 ±0.2 | 75,944.2 ±277.7 | 6% | 512 | 3.7 | 34% | 0.096 | 0 |
| torch-cuda-graphs | mixed_a100 | 4.0 | 4.04 ±0.36 | 472.5 ±42.3 | 38.9 ±0.4 | 67.2 ±0.5 | 87.6 ±3.8 | 7.7 ±0.2 | 2,244.0 ±70.9 | 100% | 13 | 5.3 | 75% | 0.220 | 0 |
| torch-cuda-graphs | mixed_a100 | inf | 14.36 ±0.06 | 1,678.4 ±7.6 | 16,130.0 ±133.5 | 31,579.2 ±135.4 | 32,965.5 ±139.9 | 18.1 ±0.0 | 33,482.6 ±143.0 | 6% | 512 | 5.3 | 58% | 0.067 | 0 |
| torch-optimized | mixed_a100 | 4.0 | 4.04 ±0.36 | 472.5 ±42.3 | 38.9 ±0.4 | 59.2 ±1.9 | 70.7 ±2.6 | 7.7 ±0.2 | 2,232.9 ±90.7 | 100% | 13 | 5.4 | 75% | 0.220 | 0 |
| torch-optimized | mixed_a100 | inf | 15.31 ±0.10 | 1,789.0 ±12.1 | 14,553.4 ±191.6 | 29,463.4 ±227.9 | 30,781.7 ±228.7 | 17.4 ±0.1 | 31,278.8 ±226.7 | 7% | 512 | 6.4 | 61% | 0.065 | 0 |
| vllm-matched | mixed_a100 | 4.0 | 4.08 ±0.37 | 476.4 ±42.9 | 24.9 ±0.1 | 40.0 ±0.4 | 42.0 ±0.4 | 2.2 ±0.0 | 638.9 ±16.4 | 100% | 6 | 34.2 | 57% | 0.255 | 0 |
| vllm-matched | mixed_a100 | inf | 38.28 ±0.49 | 4,472.9 ±57.7 | 6,304.7 ±226.7 | 12,019.8 ±168.2 | 12,561.0 ±162.7 | 6.6 ±0.1 | 12,746.4 ±166.4 | 10% | 512 | 34.4 | 45% | 0.028 | 0 |
| vllm-tuned | mixed_a100 | 4.0 | 4.08 ±0.37 | 476.5 ±42.9 | 17.3 ±0.4 | 21.5 ±3.4 | 25.9 ±7.0 | 2.2 ±0.0 | 622.8 ±4.3 | 100% | 6 | 34.2 | 57% | 0.255 | 0 |
| vllm-tuned | mixed_a100 | inf | 83.60 ±3.97 | 9,767.5 ±464.2 | 2,085.6 ±258.1 | 4,562.4 ±293.1 | 4,845.3 ±299.9 | 11.4 ±0.2 | 5,383.0 ±314.0 | 31% | 512 | 34.2 | 49% | 0.015 | 0 |

## Against the baseline

Baseline engine: `torch-engine`.

| Engine | Workload | Load | Throughput vs baseline | TTFT p95 vs baseline |
| --- | --- | --- | --- | --- |
| torch-batched-prefill | mixed_a100 | 4.0 | 1.00x slower | 1.07x faster |
| torch-batched-prefill | mixed_a100 | inf | 1.04x faster | 1.04x faster |
| torch-cuda-graphs | mixed_a100 | 4.0 | 1.06x faster | 1.88x faster |
| torch-cuda-graphs | mixed_a100 | inf | 2.48x faster | 2.35x faster |
| torch-optimized | mixed_a100 | 4.0 | 1.06x faster | 2.13x faster |
| torch-optimized | mixed_a100 | inf | 2.64x faster | 2.52x faster |
| vllm-matched | mixed_a100 | 4.0 | 1.07x faster | 3.16x faster |
| vllm-matched | mixed_a100 | inf | 6.61x faster | 6.19x faster |
| vllm-tuned | mixed_a100 | 4.0 | 1.07x faster | 5.89x faster |
| vllm-tuned | mixed_a100 | inf | 14.43x faster | 16.30x faster |

## Warnings

- Load generator fell behind schedule in `torch-cuda-graphs` at load `inf`; that cell may measure harness overhead.

## Plots

![latency vs load](latency_vs_load.png)

## Provenance

- Run: `m9_vllm_a100-20261225-005300-fe26e7`, 2026-12-25T01:57:31.483393+00:00
- Hardware: NVIDIA A100-SXM4-40GB (cuda), Linux-6.6.159+-x86_64-with-glibc2.39
- Commit: `2c4da5843596` on `colab-results/vllm-20261225-003524`
- Resolved dtype: `bfloat16`
- Python 3.12.3; accelerate 1.16.0, numpy 2.4.6, tokenizers 0.23.3, torch 2.14.0+cu132, transformers 5.25.1, vllm 0.35.0
