"""Optional backends fail cleanly when the extra is missing or the device is wrong."""

from __future__ import annotations

from typing import Any

import pytest

from inferboost.backends import create_backend
from inferboost.backends.base import BackendUnavailableError, filter_callable_kwargs
from inferboost.backends.trt_backend import TensorRTLLMBackend
from inferboost.backends.vllm_backend import VLLMBackend, engine_kwargs, sampling_kwargs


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

    def test_engine_kwargs_match_the_torch_column(
        self, tiny_config: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from inferboost.device import DeviceCapabilities

        caps = DeviceCapabilities(
            kind="cuda",
            torch_device="cuda:0",
            name="Tesla T4",
            supports_fp16=True,
            supports_bf16=False,
            supports_pinned_memory=True,
            supports_cuda_graphs=True,
            compute_capability=(7, 5),
        )
        kwargs = engine_kwargs(tiny_config, caps)
        assert kwargs["model"] == tiny_config.model.name
        assert kwargs["max_model_len"] == tiny_config.model.max_model_len
        assert kwargs["max_num_seqs"] == tiny_config.scheduler.max_num_seqs
        assert kwargs["gpu_memory_utilization"] == tiny_config.cache.memory_fraction
        assert kwargs["enforce_eager"] is True
        assert kwargs["enable_prefix_caching"] is False

    def test_tuned_mode_leaves_batching_to_vllm(self, tiny_config: Any) -> None:
        from inferboost.config import VLLMConfig
        from inferboost.device import detect

        matched = engine_kwargs(tiny_config, detect("cpu"))
        tuned = engine_kwargs(
            tiny_config.model_copy(update={"vllm": VLLMConfig(tuned=True)}), detect("cpu")
        )
        limits = {"max_num_seqs", "max_num_batched_tokens", "enable_prefix_caching"}
        assert limits <= set(matched)
        assert not limits & set(tuned)
        assert "enable_chunked_prefill" not in matched
        # Everything else, including the checkpoint and dtype, stays the same.
        assert tuned == {k: v for k, v in matched.items() if k not in limits}

    def test_ignore_eos_does_not_add_a_logit_mask(self) -> None:
        from inferboost.types import SamplingParams

        kwargs = sampling_kwargs(SamplingParams(max_tokens=128, ignore_eos=True, temperature=0.0))
        assert kwargs["ignore_eos"] is True
        assert kwargs["max_tokens"] == 128
        assert "min_tokens" not in kwargs
        assert kwargs["temperature"] == 0.0

    async def test_start_builds_vllm_when_the_extra_is_mocked(
        self, tiny_config: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys
        from types import ModuleType, SimpleNamespace

        from inferboost.device import DeviceCapabilities

        captured: dict[str, Any] = {}

        class AsyncEngineArgs:
            def __init__(self, **kwargs: Any) -> None:
                captured["args"] = kwargs

        class AsyncLLMEngine:
            @classmethod
            def from_engine_args(cls, args: Any) -> AsyncLLMEngine:
                captured["built"] = True
                return cls()

            def get_tokenizer(self) -> Any:
                return SimpleNamespace(decode=lambda ids, **k: "ok", pad_token_id=0)

            async def generate(self, prompt: Any, sampling: Any, request_id: str) -> Any:
                yield SimpleNamespace(
                    outputs=[SimpleNamespace(token_ids=[1, 2], text="ok", finish_reason="length")]
                )

        sampling_mod = ModuleType("vllm.sampling_params")

        class VLLMSamplingParams:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        sampling_mod.SamplingParams = VLLMSamplingParams  # type: ignore[attr-defined]
        pkg = ModuleType("vllm")
        pkg.AsyncEngineArgs = AsyncEngineArgs  # type: ignore[attr-defined]
        pkg.AsyncLLMEngine = AsyncLLMEngine  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm", pkg)
        monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling_mod)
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
        backend = VLLMBackend(tiny_config.model_copy(update={"backend": "vllm"}))
        backend.caps = caps
        await backend.start()
        assert captured.get("built") is True
        assert captured["args"]["model"] == tiny_config.model.name
        await backend.stop()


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
