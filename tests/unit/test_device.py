"""Device capability detection and dtype resolution.

These tests construct synthetic capability objects rather than depending on
whatever hardware happens to be running them, so the T4 fallback path is
covered on a laptop and the MPS path is covered in CI.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest
import torch

from inferboost.device import (
    DeviceCapabilities,
    detect,
    dtype_name,
    resolve_dtype,
    seed_everything,
    snapshot_cuda_memory,
)


def caps(**overrides: object) -> DeviceCapabilities:
    base: dict[str, object] = {
        "kind": "cuda",
        "torch_device": "cuda:0",
        "name": "synthetic",
        "supports_fp16": True,
        "supports_bf16": True,
        "supports_pinned_memory": True,
        "supports_cuda_graphs": True,
    }
    base.update(overrides)
    return DeviceCapabilities(**base)  # type: ignore[arg-type]


class TestDetect:
    def test_detects_something_valid(self) -> None:
        assert detect().kind in {"cuda", "mps", "cpu"}

    def test_cpu_preference_is_honoured(self) -> None:
        assert detect("cpu").kind == "cpu"

    def test_cuda_memory_snapshot_is_none_without_cuda(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert snapshot_cuda_memory() is None

    def test_cpu_reports_no_accelerator_features(self) -> None:
        cpu = detect("cpu")
        assert not cpu.is_accelerator
        assert not cpu.supports_pinned_memory
        assert not cpu.supports_cuda_graphs

    def test_unavailable_device_falls_back_to_cpu_with_warning(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A config written for a GPU box should still run on a laptop.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with caplog.at_level(logging.WARNING):
            assert detect("cuda").kind == "cpu"
        assert "no CUDA device" in caplog.text


class TestDtypeResolution:
    def test_auto_prefers_bf16_when_supported(self) -> None:
        assert resolve_dtype("auto", caps()) is torch.bfloat16

    def test_auto_picks_fp16_without_bf16(self) -> None:
        # This is the Colab T4 case: sm_75 has fp16 tensor cores but no bf16.
        assert resolve_dtype("auto", caps(supports_bf16=False)) is torch.float16

    def test_auto_picks_fp32_on_cpu(self) -> None:
        assert resolve_dtype("auto", detect("cpu")) is torch.float32

    def test_explicit_dtype_is_respected(self) -> None:
        assert resolve_dtype("float32", caps()) is torch.float32

    def test_bf16_downgrades_to_fp16(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            assert resolve_dtype("bfloat16", caps(supports_bf16=False)) is torch.float16
        assert "bfloat16" in caplog.text

    def test_bf16_downgrades_to_fp32_when_neither_is_available(self) -> None:
        assert resolve_dtype("bfloat16", detect("cpu")) is torch.float32

    def test_fp16_downgrades_on_cpu(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            assert resolve_dtype("float16", detect("cpu")) is torch.float32
        assert "float16" in caplog.text

    def test_downgrade_is_logged_not_raised(self, caplog: pytest.LogCaptureFixture) -> None:
        # A benchmark that refuses to start on Colab is worse than one that
        # runs at a lower precision and records which precision it used.
        with caplog.at_level(logging.WARNING):
            resolve_dtype("bfloat16", detect("cpu"))
        assert caplog.records


class TestDtypeNames:
    @pytest.mark.parametrize("name", ["float32", "float16", "bfloat16"])
    def test_names_round_trip(self, name: str) -> None:
        assert dtype_name(resolve_dtype(name, caps())) == name


class TestCapabilityReporting:
    def test_describe_mentions_device_and_dtypes(self) -> None:
        text = caps(name="A100", total_memory_bytes=40 * 1024**3).describe()
        assert "A100" in text and "bf16" in text and "40.0GiB" in text

    def test_describe_marks_fp32_only_devices(self) -> None:
        assert "fp32-only" in detect("cpu").describe()

    def test_memory_converts_to_gib(self) -> None:
        assert caps(total_memory_bytes=16 * 1024**3).total_memory_gib == pytest.approx(16.0)

    def test_memory_is_none_when_unknown(self) -> None:
        assert caps().total_memory_gib is None

    def test_capabilities_are_immutable(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            caps().kind = "cpu"  # type: ignore[misc]


class TestSeeding:
    def test_seeding_makes_sampling_reproducible(self) -> None:
        seed_everything(1234)
        a = torch.randn(8)
        seed_everything(1234)
        assert torch.equal(a, torch.randn(8))
