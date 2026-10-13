"""Optional backends fail cleanly when the extra is missing or the device is wrong."""

from __future__ import annotations

from typing import Any

import pytest

from inferboost.backends import create_backend
from inferboost.backends.base import BackendUnavailableError
from inferboost.backends.trt_backend import TensorRTLLMBackend
from inferboost.backends.vllm_backend import VLLMBackend


class TestVLLMBackend:
    def test_registers_by_name(self, tiny_config: Any) -> None:
        cfg = tiny_config.model_copy(update={"backend": "vllm"})
        backend = create_backend(cfg)
        assert isinstance(backend, VLLMBackend)

    async def test_start_on_cpu_is_unavailable(self, tiny_config: Any) -> None:
        cfg = tiny_config.model_copy(update={"backend": "vllm", "device": "cpu"})
        backend = create_backend(cfg)
        with pytest.raises(BackendUnavailableError, match="CUDA"):
            await backend.start()


class TestTRTBackend:
    def test_registers_by_name(self, tiny_config: Any) -> None:
        cfg = tiny_config.model_copy(update={"backend": "trt"})
        backend = create_backend(cfg)
        assert isinstance(backend, TensorRTLLMBackend)

    async def test_start_is_unavailable_without_the_extra(self, tiny_config: Any) -> None:
        cfg = tiny_config.model_copy(update={"backend": "trt"})
        backend = create_backend(cfg)
        with pytest.raises(BackendUnavailableError, match="TensorRT-LLM"):
            await backend.start()


async def test_optional_vllm_column_is_skipped(tmp_path: Any, write_yaml: Any) -> None:
    import json

    from bench.runner import ExperimentSpec, run_experiment

    path = write_yaml(
        "skip.yaml",
        {
            "name": "skip-vllm",
            "engines": [
                {"name": "tiny-torch", "configs": ["tiny"]},
                {
                    "name": "vllm",
                    "configs": ["tiny"],
                    "overrides": {"backend": "vllm", "device": "cpu"},
                    "optional": True,
                },
            ],
            "workloads": ["smoke"],
            "request_rates": ["inf"],
            "repeats": 1,
        },
    )
    root = await run_experiment(ExperimentSpec.load(path), tmp_path)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert summary["skipped_engines"][0]["engine"] == "vllm"
    assert all(c["labels"]["engine"] == "tiny-torch" for c in summary["cells"])
