# M9: vLLM on the same workload

Status: **implemented, measurement pending (Colab T4 + `inferboost[vllm]`).**

vLLM is the production engine this project is willing to lose to. The
comparison is only valid on the same GPU, the same `short_colab` prompts, the
same greedy / `ignore_eos` decoding, and the same open-loop saturating load
as M5's `inf` cell.

## What shipped

[`inferboost.backends.vllm_backend.VLLMBackend`](../../src/inferboost/backends/vllm_backend.py)
behind the common streaming protocol. It is an extra:

```bash
uv pip install -e ".[vllm]"   # CUDA machine only
python -m bench.runner --experiment m9_vllm_colab
```

[`configs/experiment/m9_vllm_colab.yaml`](../../configs/experiment/m9_vllm_colab.yaml)
marks the vLLM column `optional: true`. Without the extra, or on CPU, the
harness records a skip rather than failing the matrix.

The notebook cell is gated by `RUN_M9` (off by default: installing vLLM and
running the cell is another ~20 minutes on a T4).

## Results (Colab T4)

_Pending: filled in by the Colab notebook, or recorded as a skip._
