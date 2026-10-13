"""Optional backends fail cleanly when the extra is missing or the device is wrong."""

from __future__ import annotations

from typing import Any

import pytest

from inferboost.backends import create_backend
from inferboost.backends.base import BackendUnavailableError, filter_callable_kwargs
from inferboost.backends.trt_backend import TensorRTLLMBackend
from inferboost.backends.vllm_backend import VLLMBackend


def test_filter_callable_kwargs_drops_unknown_names() -> None:
    def fn(model: str, dtype: str = "auto") -> None:
        return None

    assert filter_callable_kwargs(fn, {"model": "qwen", "dtype": "float16", "nope": 1}) == {
        "model": "qwen",
        "dtype": "float16",
    }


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

    async def test_installed_without_engine_dir_does_not_compile(
        self, tiny_config: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys
        from types import ModuleType

        from inferboost.device import DeviceCapabilities

        llmapi = ModuleType("tensorrt_llm.llmapi")

        class LLM:
            def __init__(self, *args: object, **kwargs: object) -> None:
                raise AssertionError("must not build without INFERBOOST_TRT_ENGINE or _BUILD")

        llmapi.LLM = LLM  # type: ignore[attr-defined]
        llmapi.SamplingParams = object  # type: ignore[attr-defined]
        pkg = ModuleType("tensorrt_llm")
        pkg.llmapi = llmapi  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "tensorrt_llm", pkg)
        monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi", llmapi)
        monkeypatch.delenv("INFERBOOST_TRT_ENGINE", raising=False)
        monkeypatch.delenv("INFERBOOST_TRT_BUILD", raising=False)
        caps = DeviceCapabilities(
            kind="cuda",
            torch_device="cuda:0",
            name="fake",
            supports_fp16=True,
            supports_bf16=False,
            supports_pinned_memory=True,
            supports_cuda_graphs=True,
        )
        backend = TensorRTLLMBackend(tiny_config.model_copy(update={"backend": "trt"}))
        backend.caps = caps
        with pytest.raises(BackendUnavailableError, match="INFERBOOST_TRT_ENGINE"):
            await backend.start()

    async def test_build_flag_constructs_the_llm(
        self, tiny_config: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys
        from types import ModuleType, SimpleNamespace

        from inferboost.device import DeviceCapabilities

        seen: dict[str, object] = {}
        llmapi = ModuleType("tensorrt_llm.llmapi")

        class LLM:
            def __init__(self, **kwargs: object) -> None:
                seen.update(kwargs)

        class SamplingParams:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        llmapi.LLM = LLM  # type: ignore[attr-defined]
        llmapi.SamplingParams = SamplingParams  # type: ignore[attr-defined]
        pkg = ModuleType("tensorrt_llm")
        pkg.llmapi = llmapi  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "tensorrt_llm", pkg)
        monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi", llmapi)
        monkeypatch.setenv("INFERBOOST_TRT_BUILD", "1")
        caps = DeviceCapabilities(
            kind="cuda",
            torch_device="cuda:0",
            name="fake",
            supports_fp16=True,
            supports_bf16=False,
            supports_pinned_memory=True,
            supports_cuda_graphs=True,
            compute_capability=(7, 5),
        )
        backend = TensorRTLLMBackend(tiny_config.model_copy(update={"backend": "trt"}))
        backend.caps = caps
        monkeypatch.setattr(
            TensorRTLLMBackend,
            "_load_tokenizer",
            lambda self: SimpleNamespace(pad_token_id=0, eos_token="</s>"),
        )
        await backend.start()
        assert seen["model"] == tiny_config.model.name
        await backend.stop()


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
