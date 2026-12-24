# M9: vLLM vs the PyTorch engine

Status: **ready to measure, no vLLM numbers yet.** Headline run:
[`m9_vllm_a100`](../../configs/experiment/m9_vllm_a100.yaml) on an A100.

vLLM is the production server this project is willing to lose to. The
PyTorch column is the same engine that posted **756 tok/s at `inf`** in M5.
All columns use Qwen2.5-0.5B-Instruct, the same requests, greedy decoding with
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
an A100 and Run all. On a T4 the same notebook does a small rehearsal instead.
vLLM pins its own torch, so the notebook installs both engines in one separate
environment.

## Results

_Pending: filled in by the notebook. Quote torch vs vLLM from that table only._
