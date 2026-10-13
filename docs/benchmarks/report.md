# InferenceBoost report (M12)

Status: **code complete through M11; GPU headline numbers pending Colab T4.**

This is the one-page map of what the engine does, how to reproduce a number,
and which numbers do not exist yet. Do not quote a throughput ratio from this
file until [m5-batching.md](m5-batching.md) and [m8-optim.md](m8-optim.md)
have a `## Results (Colab T4)` section filled by the notebook.

## What it is

A from-scratch PyTorch LLM serving engine: contiguous or paged KV cache,
continuous batching (FCFS, recompute preemption), optional batched prefill,
weight-only INT8/INT4, optional `torch.compile`, FastAPI + SSE, Prometheus /
Grafana. HuggingFace `generate()` is the correctness oracle and the "before"
baseline. vLLM is the production reference on the same harness. TensorRT-LLM
is an optional skip on Colab T4; Triton serves our torch engine.

Default model: `Qwen/Qwen2.5-0.5B-Instruct`. Laptop = correctness. Colab T4 =
every performance number ([ADR 0001](../adr/0001-mps-not-a-benchmark-target.md)).

## Milestones

| Milestone | Code | GPU number |
| --- | --- | --- |
| M0 foundation | yes | n/a |
| M1 HF baseline | yes | pending Colab |
| M2 bench harness | yes | n/a |
| M3 quality gates | yes | pending CUDA reference |
| M4 engine + contiguous KV | yes | greedy match in tests |
| M5 continuous batching | yes | pending Colab; gate ≥3× vs HF at `inf` |
| M6 FastAPI / Prometheus | yes | n/a |
| M7 profiler | yes | pending Colab |
| M8 paged / compile / PTQ / batched prefill | yes | pending Colab |
| M9 vLLM | yes (optional extra) | pending Colab + `.[vllm]` |
| M10 Triton / TRT-LLM | Triton yes; TRT skip | skip on T4 |
| M11 custom CUDA | dropped, no M7 evidence | — |
| M12 this report + one-command repro | yes | headlines wait on Colab |

## One-command reproduce

**Colab T4 (the only source of reported GPU numbers):**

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
