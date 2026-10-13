# M9: vLLM on the same workload

Status: **backend implemented; Colab `RUN_M9` is on. Numbers wait on a T4 run.**

vLLM is the production engine this project is willing to lose to. The
comparison is only valid on the same GPU, the same `short_colab` prompts, the
same greedy / `ignore_eos` decoding, and the same open-loop saturating load
as M5's `inf` cell (the 756 tok/s PyTorch figure).

## What shipped

[`inferboost.backends.vllm_backend.VLLMBackend`](../../src/inferboost/backends/vllm_backend.py)
behind the common streaming protocol. It starts vLLM's `AsyncLLMEngine`,
passes through `ignore_eos` / max tokens, and uses `enforce_eager` on
pre-Ampere GPUs (T4) so CUDA-graph capture does not OOM a 16 GB card.

```bash
uv pip install -e ".[vllm]"   # CUDA machine only
python -m bench.runner --experiment m9_vllm_colab
```

[`configs/experiment/m9_vllm_colab.yaml`](../../configs/experiment/m9_vllm_colab.yaml)
marks the vLLM column `optional: true`. Without the extra, or on CPU, the
harness records a skip rather than failing the matrix. One repeat, `inf` only.

The notebook cell is gated by `RUN_M9` (**on** by default).

## Results (Colab T4)

_Pending: filled in by the Colab notebook, or recorded as a skip if the vLLM
wheel does not install on that Python/CUDA._
