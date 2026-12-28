# InferenceBoost

A from-scratch PyTorch LLM serving engine: continuous batching, explicit KV-cache
management (contiguous or paged), and a benchmark harness that makes every
performance claim reproducible.

The point of this repository is not to beat vLLM. It is to build the serving
machinery from first principles, measure every change against a fixed baseline,
and keep the results that went the wrong way alongside the ones that went the
right way.

## Architecture

```mermaid
flowchart TB
    client["Client"] --> api["FastAPI service<br/>JSON or SSE streaming<br/>429 when the queue is full"]
    harness["Benchmark harness"]
    api -.->|"/metrics"| monitoring["Prometheus<br/>and Grafana"]
    api --> protocol{{"InferenceBackend<br/>protocol"}}
    harness --> protocol
    protocol --> refs["Reference engines<br/>HuggingFace, vLLM,<br/>TensorRT-LLM (optional)"]
    protocol --> loop

    subgraph engine["This engine"]
        loop["Step loop<br/>in a worker thread"] --> scheduler["Scheduler<br/>continuous batching"]
        scheduler --> runner["Model runner<br/>prefill and batched decode"]
        runner --> sampler["Sampler<br/>next tokens"]
        scheduler <-->|"slots"| cache[("KV cache<br/>contiguous or paged")]
        runner <-->|"keys, values"| cache
    end

    classDef own fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef other fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class loop,scheduler,runner,cache,sampler own
    class client,api,harness,monitoring,protocol,refs other
    style engine fill:transparent,stroke:#2563eb
```

Blue is the engine built here. Every engine sits behind the same protocol, so the
harness drives them all with the same requests. The model's layers come from
HuggingFace; the scheduling, batching, KV storage and sampling do not.

### One engine step

The batch is re-planned for every token, so a new request joins as soon as a slot
frees up instead of waiting for the whole batch to finish.

```mermaid
flowchart TB
    aborts["Drop cancelled requests"] --> room{"Room for one<br/>more token each?"}
    room -->|"yes"| admit["Admit waiting requests<br/>in arrival order"]
    room -->|"no"| preempt["Preempt the youngest,<br/>recompute it later"]
    admit --> prefill["Prefill the new requests"]
    prefill --> decode["Decode all other running<br/>requests in one pass"]
    preempt --> decode
    decode --> sample["Sample one token per request"]
    sample --> finish["Stream tokens,<br/>free finished slots"]
    finish -->|"next step"| aborts

    classDef own fill:#dbeafe,stroke:#2563eb,color:#0f172a
    class aborts,room,admit,preempt,prefill,decode,sample,finish own
```

Preemption only happens with the paged cache. A contiguous slot always has room
up to the context limit.

## Results

**The question: while the server is busy, what is the GPU doing?** I traced GPU
activity, power and tokens per second while serving, attacked the bottleneck the
trace showed, then repeated it on a model with 16x the parameters. vLLM runs the
same requests as the production reference.

NVIDIA A100 40GB, 512 mixed-length requests sent at once, median of 3 runs:

| Engine | Qwen 0.5B: GPU busy | Qwen 0.5B: tok/s | Nemotron 8B: GPU busy | Nemotron 8B: tok/s |
| --- | ---: | ---: | ---: | ---: |
| This engine | 33% | 677 | 77% | 504 |
| + batched prefill | 34% | 702 | 79% | 508 |
| + CUDA graphs | 58% | 1,678 | 90% | 587 |
| **+ both** | **61%** | **1,789 (2.64x)** | **91%** | **589 (1.17x)** |
| vLLM, same limits | 45% | 4,473 | 99% | 1,511 |
| vLLM, its defaults | 49% | 9,767 | 98% | 2,507 |

![GPU busy, power and tokens per second over time for each engine, Qwen 0.5B on an A100](results/m9_vllm_a100-20261225-005300-fe26e7/gpu_trace.png)

What the runs show:

- **On the small model the GPU was waiting for the CPU.** It was busy a third of
  the time. CUDA graphs replay a whole decode step with one launch, and account
  for nearly all of the 2.64x gain. Energy per token fell by a third.
- **On the 8B model the bottleneck moves.** The GPU is already 77% busy, so
  removing CPU overhead gains only 1.17x.
- **A busy GPU is not a fast one.** On Qwen, vLLM is *less* busy than this
  engine and 2.5x faster. Read "busy" only next to tokens per second.
- **vLLM wins**, by about 2.5x at the same limits on both models. The leading
  suspect on the 8B is this engine copying and padding its KV cache on every
  token ([analysis](docs/benchmarks/m9-vllm.md#why-vllm-is-faster)). An
  [in-place KV decode](configs/engine/inplace_kv.yaml) that avoids those copies is
  built, but off by default and not yet measured on a GPU.

Against HuggingFace `generate()`, which serves one request at a time, the plain
engine is **21x** faster on both models (A100, 32 requests of 128 in / 128 out),
and 23.8x on a free Colab T4. That is a different workload from the table above,
so the ratios do not multiply.

All engines passed the output-quality check on Qwen, as did the two checked on
Nemotron, and no request failed. Full numbers, method and caveats:
[`docs/benchmarks/m9-vllm.md`](docs/benchmarks/m9-vllm.md). Status of every
milestone: [`docs/benchmarks/report.md`](docs/benchmarks/report.md).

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

Every benchmark leaves a trail from its configuration to its report:

```mermaid
flowchart TB
    configs["configs/<br/>engines, workloads, loads"] --> runner["bench.runner<br/>warm up, then repeat"]
    runner --> raw["requests.jsonl<br/>every request"]
    runner --> manifest["manifest.json<br/>hardware, git state"]
    runner --> summary["summary.json<br/>one entry per repeat"]
    runner --> trace["gpu_trace.jsonl<br/>GPU busy, power"]
    manifest --> report["report.md"]
    summary --> report
    trace --> plot["gpu_trace.png"]

    classDef step fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef file fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class runner step
    class configs,raw,manifest,summary,trace,report,plot file
```

**Correctness (laptop):**

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
make test
inferboost generate "Hello" -c tiny --max-tokens 8
```

**GPU numbers (the only numbers this repo will quote):**

| Notebook | GPU | Produces |
| --- | --- | --- |
| [`inferboost_vs_vllm.ipynb`](deploy/colab/inferboost_vs_vllm.ipynb) | A100 | the results above, with `SUITE = "optimisations"` in its first cell; on a T4 it runs a short rehearsal |
| [`inferboost_colab.ipynb`](deploy/colab/inferboost_colab.ipynb) | T4 | the HuggingFace baseline and profiles |

Open one in Colab, choose the GPU, then Runtime > Run all, and merge the
`colab-results/...` branch it pushes. Setup:
[`deploy/colab/README.md`](deploy/colab/README.md).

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
