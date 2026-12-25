# M9: vLLM vs the PyTorch engine

Status: **measured on an A100** with Qwen2.5 0.5B and Nemotron 8B. vLLM is about
2.5x faster at the same limits ([results](#results)).

vLLM is the production server this project is willing to lose to. The
PyTorch column is the engine measured in [M5](m5-batching.md).
Within a run, all columns use the same model, the same requests, greedy decoding with
`ignore_eos`, and the same open-loop harness. Each engine gets its own process.

| Column | What the gap to it means |
| --- | --- |
| `torch-engine` | the baseline: our engine, eager |
| `torch-batched-prefill` | what packing prompts into one forward buys |
| `torch-cuda-graphs` | what removing kernel-launch overhead buys |
| `torch-optimized` | both together |
| `vllm-matched` | the serving stack alone, at our limits |
| `vllm-tuned` | what a user would really see: vLLM's own batch limits and prefix cache |

## What is matched

| Knob | Torch engine | vLLM |
| --- | --- | --- |
| Checkpoint | `model.name` | same |
| Context | `max_model_len` 2048 | same |
| In-flight batch | `max_num_seqs` 32 | same |
| GPU memory fraction | 0.85 | `gpu_memory_utilization` 0.85 |
| Decoding | greedy, `ignore_eos` | `temperature=0`, `ignore_eos`. No `min_tokens`: it adds a logit mask every step |
| T4 | fp16 via `dtype: auto` | fp16; `enforce_eager` on sm_75 |

The matched column turns prefix caching off. Chunked prefill stays at vLLM's
default in both: vLLM warns that disabling it can crash or corrupt output.

GPU memory is the driver's figure for the whole device, because vLLM's engine
is a separate process that torch's counters cannot see. vLLM reserves its
memory fraction up front, so its figure is a reservation, not a need.

Every cell also traces the GPU (`gpu_trace.jsonl`, drawn as `gpu_trace.png`).
NVML utilisation is the share of time *any* kernel ran, not how much of the GPU
it used, so read it with power and tokens per second. The same matrix runs on
Nemotron 8B ([`m9_vllm_a100_8b`](../../configs/experiment/m9_vllm_a100_8b.yaml));
a bigger model raises utilisation by itself, so compare engines within a run.

On a T4, vLLM runs without CUDA graphs while ours can use them. A T4 result is
therefore not a fair comparison with vLLM.

## How to run

Open [`inferboost_vs_vllm.ipynb`](../../deploy/colab/inferboost_vs_vllm.ipynb) on
an A100, set `SUITE = "optimisations"` in the first cell, and Run all. On a T4 the same notebook does a small rehearsal instead.
vLLM pins its own torch, so the notebook installs both engines in one separate
environment.

## Results

A100-SXM4-40GB, bf16, torch 2.14.0, vLLM 0.35.0. Workload
[`mixed_a100`](../../configs/workload/mixed_a100.yaml): 512 requests, 126,173
prompt and 59,823 output tokens, the same for every engine. Median of 3 repeats.
No request failed.

### Qwen2.5 0.5B, all requests at once

| Engine | Tok/s | vs ours | GPU busy | Power | J/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| `torch-engine` | 677 | 1.00x | 33% | 66 W | 0.098 |
| `torch-batched-prefill` | 702 | 1.04x | 34% | 68 W | 0.096 |
| `torch-cuda-graphs` | 1,678 | 2.48x | 58% | 112 W | 0.067 |
| `torch-optimized` | 1,789 | 2.64x | 61% | 117 W | 0.065 |
| `vllm-matched` | 4,473 | 6.61x | 45% | 129 W | 0.028 |
| `vllm-tuned` | 9,767 | 14.43x | 49% | 153 W | 0.015 |

![GPU trace, Qwen 0.5B](../../results/m9_vllm_a100-20261225-005300-fe26e7/gpu_trace.png)

### Qwen2.5 0.5B at 4 req/s

Every engine keeps up here, so compare latency, not throughput.

| Engine | TTFT p95 | TPOT p50 |
| --- | ---: | ---: |
| `torch-engine` | 126 ms | 38.5 ms |
| `torch-batched-prefill` | 119 ms | 38.7 ms |
| `torch-cuda-graphs` | 67 ms | 7.7 ms |
| `torch-optimized` | 59 ms | 7.7 ms |
| `vllm-matched` | 40 ms | 2.2 ms |
| `vllm-tuned` | 21 ms | 2.2 ms |

### Nemotron 8B, all requests at once

| Engine | Tok/s | vs ours | TPOT p50 | GPU busy | Power | J/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `torch-engine` | 504 | 1.00x | 58.0 ms | 77% | 218 W | 0.433 |
| `torch-batched-prefill` | 508 | 1.01x | 57.5 ms | 79% | 224 W | 0.441 |
| `torch-cuda-graphs` | 587 | 1.17x | 52.8 ms | 90% | 239 W | 0.409 |
| `torch-optimized` | 589 | 1.17x | 52.7 ms | 91% | 244 W | 0.416 |
| `vllm-matched` | 1,511 | 3.00x | 19.2 ms | 99% | 315 W | 0.209 |
| `vllm-tuned` | 2,507 | 4.98x | 39.1 ms | 98% | 361 W | 0.144 |

![GPU trace, Nemotron 8B](../../results/m9_vllm_a100_8b-20261225-021213-a8e041/gpu_trace.png)

`vllm-tuned` has a higher TPOT than `vllm-matched` because it runs far more
requests at a time: each one is slower, the total is faster.

### Reading the results

- **CUDA graphs do most of the work on the small model.** Eager decode leaves the
  GPU idle about two thirds of the time while Python launches kernels.
- **Batched prefill adds little (1-7%).** It helps only when several prompts are
  waiting at once. With mixed lengths, slots free up a few at a time.
- **The 8B model needs a different fix.** Each step has enough GPU work to hide
  most of the launch overhead, so graphs gain 1.17x instead of 2.48x.

### Why vLLM is faster

On the 8B, our best decode step takes 52.7 ms against 19.2 ms for vLLM at the same
limits, with the GPU busy in both. So the difference is mostly work done on the
GPU. **The explanation below is an estimate from the code and the workload, not a
profile.** For every layer, on every token, our engine:

1. copies the KV cache of all running requests out of their slots
   (`ContiguousKVCache.read`);
2. copies it again, 4x larger, because Llama shares each key/value head between
   four query heads and transformers expands them before masked attention;
3. attends over the longest request's length for every request: about 1,030
   positions, when the average request has about 360.

That is roughly 43 GB of memory traffic per step, or about 28 ms at the A100's
1.55 TB/s. The measured gap is 33 ms. CUDA graphs add to it by rounding the
length up to a power of two.

On Qwen the cache is about a tenth of the size per token, and the GPU is still
idle 39% of the time, so CPU overhead between steps remains part of that gap.

M7 judged the gather too small to fix, on a 0.5B model. The 8B run reopens that.

**In-place KV decode** ([`inplace_kv`](../../configs/engine/inplace_kv.yaml)) is
built to remove all three: it attends to the cache buffers directly, never expands
the grouped heads, and rounds graph lengths to 128 rather than a power of two. It
is off by default and **not yet measured on a GPU**. `SUITE = "kv_cache"` in the
notebook profiles it and benchmarks it before and after.

### Quality

Each engine's greedy output is compared with an fp32 reference, with stock
HuggingFace at bf16 as the control. bf16 alone changes some tokens, so the
control is the fair yardstick. An engine passes if it is at most 0.10 below it.

| Model | Engine | Matching prefix | HF control | Verdict |
| --- | --- | ---: | ---: | --- |
| Qwen 0.5B | `torch-engine` | 0.742 | 0.758 | pass |
| Qwen 0.5B | `torch-batched-prefill` | 0.692 | 0.758 | pass |
| Qwen 0.5B | `torch-cuda-graphs` | 0.742 | 0.758 | pass |
| Qwen 0.5B | `torch-optimized` | 0.692 | 0.758 | pass |
| Qwen 0.5B | `vllm-matched` | 0.795 | 0.758 | pass |
| Qwen 0.5B | `vllm-tuned` | 0.823 | 0.758 | pass |
| Nemotron 8B | `torch-optimized` | 0.853 | 0.801 | pass |
| Nemotron 8B | `vllm-tuned` | 0.825 | 0.801 | pass |

The other Nemotron columns were not checked.

### Caveats

- One A100 session on Colab, 3 repeats. Throughput varied by about 1% between
  repeats, except `vllm-tuned` on Qwen (about 5%).
- One of the three `torch-cuda-graphs` repeats on Qwen was flagged because the
  load generator fell behind. Its throughput is within 1% of the other two.
- With all requests sent at once, TTFT is mostly queueing. Do not quote it.

### Raw data

[Qwen run](../../results/m9_vllm_a100-20261225-005300-fe26e7/report.md), [Nemotron run](../../results/m9_vllm_a100_8b-20261225-021213-a8e041/report.md),
[Qwen quality](../../results/quality-qwen-0.5b-vllm-20261225-003524), [Nemotron quality](../../results/quality-nemotron-8b-vllm-20261225-003524).
