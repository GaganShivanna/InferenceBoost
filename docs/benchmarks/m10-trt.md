# M10: TensorRT-LLM / Triton

Status: **Triton path shipped; TensorRT-LLM column records a skip on Colab T4.**

TensorRT-LLM needs an engine built for the GPU it will run on. A free-tier
T4 is not a measurement target for that build in this project (long compile,
architecture-specific artefacts, no wheel we can pin in CI). Completing M10
therefore means two things, not a fake TRT-LLM number:

1. A `trt` backend that raises
   [`BackendUnavailableError`](../../src/inferboost/backends/base.py) unless
   `tensorrt-llm` is installed **and** `INFERBOOST_TRT_ENGINE` points at a
   built engine. [`m10_trt.yaml`](../../configs/experiment/m10_trt.yaml) marks
   that column optional, so the matrix records the skip.
2. A **Triton Inference Server** path that actually runs: a Python backend
   wrapping our torch engine, under `deploy/triton`.

```bash
# Triton (serves the torch engine)
docker compose -f deploy/compose/docker-compose.triton.yml up --build

# TRT-LLM column (skip unless the extra and engine dir exist)
python -m bench.runner --experiment m10_trt
```

## Results (Colab T4)

_Pending: expected skip for `tensorrt-llm`; Triton is not started from the notebook._
