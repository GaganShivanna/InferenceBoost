# M8: one optimisation at a time

Status: **implemented; T4 measurement still from Colab `m8_optim_colab`.**

M7 decides which of these get a GPU number; this milestone is the code those
numbers will be attached to. Each column of the matrix changes one knob
against the contiguous fp16 PyTorch engine (the M5 baseline: **756 tok/s at
`inf` on a T4**, 23.8× HF `generate()`).

Quality for paged KV, batched prefill and CUDA-graph decode must stay
token-identical to the contiguous engine (and therefore to HuggingFace
greedy). INT8/INT4 are allowed to move quality; that movement is the result,
measured by `eval.quality check`.

## What shipped

| Knob | Config | What it does | Quality rule |
| --- | --- | --- | --- |
| fp16 on T4 | `model.dtype: auto` | Already the default on sm_75 | n/a |
| Paged KV | `cache.kind: paged` (`configs/engine/paged.yaml`) | Block pool instead of `max_model_len` per slot | greedy match vs contiguous |
| Batched prefill | `optim.batched_prefill` (`configs/engine/batched_prefill.yaml`) | Several prefills share one forward | greedy match vs serial prefill |
| CUDA-graph decode | `optim.cuda_graphs` (`configs/engine/cuda_graphs.yaml`) | Capture batched decode per `(batch, kv_bucket)`; CUDA + contiguous only | greedy match vs eager (CPU skips capture) |
| `torch.compile` | `optim.compile` (`configs/engine/compile.yaml`) | `torch.compile` the HF module (CUDA, or `INFERBOOST_FORCE_COMPILE=1`) | record; do not require greedy match |
| INT8 / INT4 PTQ | `optim.quantization` (`int8.yaml` / `int4.yaml`) | Weight-only per-out-channel absmax; GEMM output is scaled (no full fp weight) | `eval.quality` deltas vs fp32 CUDA reference |

A paged-attention kernel is still **not** in this milestone; it needs
`ib.cache_gather` above 15% of decode device time. See
[m11-cuda.md](m11-cuda.md). Incremental detokenisation is on for every engine
run (lookback decode in `LoadedModel.decode_delta`).

Every benchmark cell now records `gpu_memory`
(`allocated` / `reserved` / `max_allocated` bytes) next to throughput.

## Experiments

| File | Columns | Load |
| --- | --- | --- |
| [`m8_optim_colab.yaml`](../../configs/experiment/m8_optim_colab.yaml) | contiguous, paged, batched prefill, CUDA graphs, INT8 | `short_colab` at `inf`, 1 repeat |
| [`m8_compile.yaml`](../../configs/experiment/m8_compile.yaml) | contiguous vs compile | same cell; off the default Colab Run-all |
| [`m8_quant.yaml`](../../configs/experiment/m8_quant.yaml) | contiguous vs INT8 vs INT4 | 3 repeats; quality gates required |

```bash
python -m bench.runner --experiment m8_optim_colab
```

Paged, batched-prefill and CUDA-graph greedy match is
`tests/component/test_m8_engine.py` plus `tests/unit/test_cuda_graphs.py`
(CPU, tiny model). INT8/INT4 quality is `eval.quality check` against the fp32
CUDA reference.

The notebook cell is gated by `RUN_M8` in
[`deploy/colab/inferboost_colab.ipynb`](../../deploy/colab/inferboost_colab.ipynb).

## Results (Colab T4)

_Pending: filled in by the Colab notebook. Do not quote an M8 ratio until
that section is replaced. The M5 contiguous engine (756 tok/s at `inf`) is
the baseline those columns must beat or justify on memory._
