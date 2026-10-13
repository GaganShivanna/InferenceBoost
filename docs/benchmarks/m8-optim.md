# M8: one optimisation at a time

Status: **implemented, measurement pending (Colab T4).**

M7 decides which of these get a GPU number; this milestone is the code those
numbers will be attached to. Each column of the matrix changes one knob.
Quality for paged KV and batched prefill must stay token-identical to the
contiguous engine (and therefore to HuggingFace greedy). INT8/INT4 are
allowed to move quality; that movement is the result, measured by
`eval.quality check`.

## What shipped

| Knob | Config | What it does | Quality rule |
| --- | --- | --- | --- |
| fp16 on T4 | `model.dtype: auto` | Already the default on sm_75 | n/a |
| Paged KV | `cache.kind: paged` (`configs/engine/paged.yaml`) | Block pool instead of `max_model_len` per slot | greedy match vs contiguous |
| Batched prefill | `optim.batched_prefill` (`configs/engine/batched_prefill.yaml`) | Several prefills share one forward | greedy match vs serial prefill |
| `torch.compile` | `optim.compile` (`configs/engine/compile.yaml`) | `torch.compile` the HF module (CUDA, or `INFERBOOST_FORCE_COMPILE=1`) | record; do not require greedy match |
| INT8 / INT4 PTQ | `optim.quantization` (`int8.yaml` / `int4.yaml`) | Weight-only per-out-channel absmax, `lm_head` left in fp | `eval.quality` deltas vs fp32 CUDA reference |

CUDA graphs, a paged-attention kernel, and incremental detokenisation are
**not** in this milestone. They need a number in [m7-profile.md](m7-profile.md)
first; without it they are dropped, not deferred. See
[m11-cuda.md](m11-cuda.md).

## Experiments

| File | Columns | Load |
| --- | --- | --- |
| [`m8_optim_colab.yaml`](../../configs/experiment/m8_optim_colab.yaml) | contiguous, paged, batched prefill | `short_colab` at `inf`, 3 repeats |
| [`m8_compile.yaml`](../../configs/experiment/m8_compile.yaml) | contiguous vs compile | same cell; off the default Colab Run-all |
| [`m8_quant.yaml`](../../configs/experiment/m8_quant.yaml) | contiguous vs INT8 vs INT4 | same cell; quality gates required |

```bash
python -m bench.runner --experiment m8_optim_colab
```

Paged and batched-prefill greedy match is `tests/component/test_m8_engine.py` (CPU, tiny model, token-for-token vs the contiguous engine). INT8/INT4 quality is `eval.quality check` against the fp32 CUDA reference.

The notebook cell is gated by `RUN_M8` in
[`deploy/colab/inferboost_colab.ipynb`](../../deploy/colab/inferboost_colab.ipynb).

## Results (Colab T4)

_Pending: filled in by the Colab notebook._
