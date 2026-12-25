# InferenceBoost report (M12)

Status: **M5 and M9 measured.** On an A100, batched prefill and CUDA graphs give
2.64x on Qwen 0.5B and 1.17x on Nemotron 8B; vLLM is about 2.5x faster than that
at the same limits ([m9-vllm.md](m9-vllm.md)). Paged KV and INT8 are still
unmeasured on a GPU.

This is the one-page map of what the engine does, how to reproduce a number,
and which numbers do not exist yet. The M5 saturating ratio lives in
[m5-batching.md](m5-batching.md), and the optimisation and vLLM numbers in
[m9-vllm.md](m9-vllm.md). Do not quote paged KV or INT8 until
[m8-optim.md](m8-optim.md) has a `## Results (Colab T4)` section.

## What it is

A from-scratch PyTorch LLM serving engine: contiguous or paged KV cache,
continuous batching (FCFS, recompute preemption), optional batched prefill,
CUDA-graph decode, weight-only INT8/INT4, optional `torch.compile`, FastAPI +
SSE, Prometheus / Grafana. HuggingFace `generate()` is the correctness oracle
and the "before" baseline. vLLM is the production reference on the same harness.
TensorRT-LLM is compared when a built engine exists; otherwise the column skips.
Triton serves our torch engine.

Default model: `Qwen/Qwen2.5-0.5B-Instruct`. Laptop = correctness. Colab T4 or
A100 = every performance number ([ADR 0001](../adr/0001-mps-not-a-benchmark-target.md)).

## Milestones

| Milestone | Code | GPU number |
| --- | --- | --- |
| M0 foundation | yes | n/a |
| M1 HF baseline | yes | pending Colab |
| M2 bench harness | yes | n/a |
| M3 quality gates | yes | pending CUDA reference |
| M4 engine + contiguous KV | yes | greedy match in tests |
| M5 continuous batching | yes | **23.8×** vs HF at `inf` on T4 (756 vs 32 tok/s); 21× on A100, 0.5B and 8B |
| M6 FastAPI / Prometheus | yes | n/a |
| M7 profiler | yes | decode_heavy + hf_contrast on T4; prefill_heavy OOM'd, YAML lightened |
| M8 paged / compile / PTQ / batched prefill / CUDA graphs | yes | A100, in M9: batched prefill + CUDA graphs **2.64x** (0.5B), 1.17x (8B). Paged, compile, INT8/INT4 pending |
| M9 vLLM | yes — same model/len/batch vs torch engine | A100: vLLM **2.5x** (0.5B) and **2.6x** (8B) our best at the same limits |
| M10 Triton / TRT-LLM | Triton yes; `LLM` API + in-notebook build | Colab `RUN_M10` on; skip only if wheel/build fails |
| M11 custom CUDA | graphs in PyTorch; `.cu` dropped | graphs alone: 2.48x (0.5B), 1.17x (8B) on A100 |
| M12 this report + one-command repro | yes | n/a |

## One-command reproduce

**A100 results (optimisations, Nemotron 8B, vLLM):** Run all in
[`inferboost_vs_vllm.ipynb`](../../deploy/colab/inferboost_vs_vllm.ipynb) on an A100.

**Colab T4 results (HF baseline, profiles):**

1. Open [`deploy/colab/inferboost_colab.ipynb`](../../deploy/colab/inferboost_colab.ipynb).
2. Runtime > T4 GPU. Runtime > Run all.
3. Merge the `colab-results/<run_id>` branch it pushes.

Flags in the configuration cell: `RUN_M5`, `RUN_M7`, `RUN_M8`, `RUN_M9`,
`RUN_M10`, `RUN_NSYS`. M9 installs vLLM and is off by default.

**SLURM (whole GPU, no session limit):**

```bash
sbatch deploy/slurm/inferboost.sbatch
```

**Laptop (correctness only):**

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
make test
inferboost generate "Hello" -c tiny --max-tokens 8
```

## Quality

Greedy output of the torch engine matches HuggingFace token-for-token on the
tiny model, alone and batched, contiguous or paged, serial or batched
prefill. INT8/INT4 are scored as perplexity and greedy-agreement *deltas*
against the fp32 CUDA reference (`python -m eval.quality check`).
