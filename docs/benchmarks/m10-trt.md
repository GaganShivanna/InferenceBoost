# M10: TensorRT-LLM / Triton

Status: **`LLM` API implemented; Colab attempts install + in-notebook build.
A skip is recorded only if the wheel or compile fails — not by default.**

TensorRT-LLM needs an engine for the GPU it will run on. Qwen2.5-0.5B is small
enough that `INFERBOOST_TRT_BUILD=1` can compile it on a T4 inside the
notebook. Completing M10 therefore means:

1. A `trt` backend that loads TensorRT-LLM's high-level `LLM` API
   ([`trt_backend.py`](../../src/inferboost/backends/trt_backend.py)) when
   `tensorrt-llm` is installed **and** either `INFERBOOST_TRT_ENGINE` points at
   a built engine **or** `INFERBOOST_TRT_BUILD=1`. Streaming uses
   `generate_async(..., streaming=True)` when the wheel provides it, otherwise
   a blocking `generate()` (throughput at `inf` is still comparable; TTFT is
   not). Constructor kwargs are filtered per the installed signature.
2. A **Triton Inference Server** path that always runs: a Python backend
   wrapping our torch engine, under `deploy/triton`.

```bash
# Triton (serves the torch engine)
docker compose -f deploy/compose/docker-compose.triton.yml up --build

# TRT-LLM column (Colab sets INFERBOOST_TRT_BUILD=1 after pip install)
python -m bench.runner --experiment m10_trt
```

[`m10_trt.yaml`](../../configs/experiment/m10_trt.yaml) marks TensorRT-LLM
optional so a missing wheel still writes the torch column.

## Results (Colab T4)

_Pending: filled in by the Colab notebook. Do not quote a TensorRT-LLM ratio
until this section is replaced. A skip with the import/build error in
`skipped_engines` is a valid outcome if NVIDIA publishes no wheel for that
Colab Python/CUDA._
