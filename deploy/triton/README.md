# Triton Python backend for InferenceBoost (M10).
#
# Serves the torch engine, not a TensorRT-LLM engine. TensorRT-LLM is the
# optional `trt` backend and is skipped on Colab T4; this is the path that
# actually runs.

The model repository is `deploy/triton/models/inferboost`. Start it with:

```bash
docker compose -f deploy/compose/docker-compose.triton.yml up --build
```

Config layers come from `INFERBOOST_TRITON_CONFIGS` (default `base,torch`).
The container image is NVIDIA's Triton server; install `inferboost` into that
image (or bind-mount the repo and `pip install -e .`) before the Python
backend can import it. A production image should copy the wheel in; this
compose file is the protocol, not a fully baked artefact.
