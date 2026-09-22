# InferenceBoost

A production-oriented LLM inference engine built on PyTorch: continuous batching, explicit
KV-cache management, and a benchmark harness that makes every performance claim reproducible.

The point of this repository is not to beat vLLM. It is to build the serving machinery from
first principles, measure every change against a fixed baseline, and keep the results that
went the wrong way alongside the ones that went the right way.

## Status

Under active construction. See `docs/benchmarks/` for measured results and
`docs/adr/` for the decisions behind the design.

## Layout

| Path | What lives there |
| --- | --- |
| `src/inferboost/engine/` | Scheduler, KV cache, model runner, sampler |
| `src/inferboost/backends/` | Pluggable backends behind one protocol (HF reference, our engine, vLLM) |
| `src/inferboost/api/` | FastAPI service with SSE token streaming |
| `bench/` | Load generator, metrics, matrix runner, report generator |
| `eval/` | Quality gates: perplexity and greedy-output agreement |
| `configs/` | Engine, workload and experiment configurations |
| `deploy/` | Docker, Prometheus/Grafana, SLURM and Colab runners |

## Getting started

Requires Python 3.12 (3.13 is also accepted, for Colab). Development happens on
CPU or Apple MPS; GPU benchmarks run on Colab or a SLURM cluster. For Colab, open
[`deploy/colab/inferboost_colab.ipynb`](deploy/colab/inferboost_colab.ipynb) and
use Run all; setup is in [`deploy/colab/README.md`](deploy/colab/README.md).

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
make test
```

## Development

```bash
make lint     # ruff + mypy
make test     # everything except GPU-marked tests
make test-gpu # CUDA-only tests, run on a GPU box
```
