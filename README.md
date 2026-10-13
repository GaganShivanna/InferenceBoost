# InferenceBoost

A from-scratch PyTorch LLM serving engine: continuous batching, explicit KV-cache
management (contiguous or paged), and a benchmark harness that makes every
performance claim reproducible.

The point of this repository is not to beat vLLM. It is to build the serving
machinery from first principles, measure every change against a fixed baseline,
and keep the results that went the wrong way alongside the ones that went the
right way.

## Status

Code complete through M10. CUDA-graph decode is an opt-in engine knob;
custom `.cu` (M11) stays dropped. **Colab T4 M5:** the contiguous PyTorch
engine is **23.8×** HuggingFace `generate()` at saturation (756 vs 32 tok/s).
M8 overlay numbers (paged KV, batched prefill, CUDA graphs, INT8) wait on
`m8_optim_colab`. See [`docs/benchmarks/report.md`](docs/benchmarks/report.md).

Laptop = correctness. Colab T4 (or SLURM with the whole GPU) = every latency
and throughput number ([ADR 0001](docs/adr/0001-mps-not-a-benchmark-target.md)).

## Layout

| Path | What lives there |
| --- | --- |
| `src/inferboost/engine/` | Scheduler, KV cache (contiguous + paged), model runner, sampler |
| `src/inferboost/backends/` | HF reference, our engine, vLLM, TensorRT-LLM (Colab tries install+build) |
| `src/inferboost/api/` | FastAPI service with SSE token streaming |
| `bench/` | Load generator, metrics, matrix runner, report generator |
| `eval/` | Quality gates: perplexity and greedy-output agreement |
| `configs/` | Engine, workload and experiment configurations |
| `deploy/` | Docker, Prometheus/Grafana, Triton, SLURM, Colab |

## Reproduce

**Correctness (laptop):**

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
make test
inferboost generate "Hello" -c tiny --max-tokens 8
```

**GPU numbers (the only numbers this repo will quote):**

1. Open [`deploy/colab/inferboost_colab.ipynb`](deploy/colab/inferboost_colab.ipynb) on a T4.
2. Runtime > Run all. Setup: [`deploy/colab/README.md`](deploy/colab/README.md).
3. Merge the `colab-results/<run_id>` branch it pushes.

On a cluster with exclusive GPU access:

```bash
sbatch deploy/slurm/inferboost.sbatch
```

## Development

```bash
make lint     # ruff + mypy
make test     # everything except GPU-marked tests
make test-gpu # CUDA-only tests, run on a GPU box
make bench EXP=m8_optim_colab
```
