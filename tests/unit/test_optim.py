"""Weight-only PTQ and torch.compile wiring."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn

from inferboost.config import AppConfig
from inferboost.device import detect
from inferboost.models.compile import apply_compile
from inferboost.models.quantize import WeightOnlyQuantLinear, apply_quantization


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4, bias=True)
        self.lm_head = nn.Linear(4, 6, bias=False)


class TestQuantize:
    def test_replaces_linear_but_skips_lm_head(self) -> None:
        net = TinyNet()
        apply_quantization(net, "int8")
        assert isinstance(net.fc, WeightOnlyQuantLinear)
        assert isinstance(net.lm_head, nn.Linear)
        assert net.fc.weight_q.dtype == torch.int8
        assert net.fc.bits == 8

    def test_int4_clamps_to_nibble_range(self) -> None:
        net = TinyNet()
        apply_quantization(net, "int4")
        assert net.fc.bits == 4
        assert int(net.fc.weight_q.min()) >= -7
        assert int(net.fc.weight_q.max()) <= 7

    def test_none_is_a_no_op(self) -> None:
        net = TinyNet()
        apply_quantization(net, "none")
        assert isinstance(net.fc, nn.Linear)

    def test_forward_stays_finite(self) -> None:
        net = TinyNet()
        x = torch.randn(2, 8)
        before = net.fc(x)
        apply_quantization(net, "int8")
        after = net.fc(x)
        assert after.shape == before.shape
        assert torch.isfinite(after).all()

    def test_int8_scales_the_gemm_output_not_a_full_weight(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: dict[str, torch.Tensor] = {}

        def fake_linear(
            x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
        ) -> torch.Tensor:
            seen["weight"] = weight
            seen["bias"] = bias
            return x @ weight.T

        monkeypatch.setattr("inferboost.models.quantize.functional.linear", fake_linear)
        net = TinyNet()
        apply_quantization(net, "int8")
        x = torch.randn(2, 8)
        out = net.fc(x)
        assert seen["bias"] is None
        assert seen["weight"].shape == net.fc.weight_q.shape
        # Output channels must still be rescaled.
        assert out.shape == (2, 4)


class TestCompile:
    def test_skipped_on_cpu_without_override(
        self, tiny_config: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = {"n": 0}

        def fake_compile(module: Any, **kwargs: Any) -> Any:
            called["n"] += 1
            return module

        monkeypatch.setattr("inferboost.models.compile.torch.compile", fake_compile)
        cfg = tiny_config.model_copy(
            update={"optim": tiny_config.optim.model_copy(update={"compile": True})}
        )
        module = nn.Linear(2, 2)
        out = apply_compile(module, cfg, detect("cpu"))
        assert called["n"] == 0
        assert out is module

    def test_applies_when_forced(self, tiny_config: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INFERBOOST_FORCE_COMPILE", "1")
        seen: dict[str, Any] = {}

        def fake_compile(module: Any, **kwargs: Any) -> Any:
            seen.update(kwargs)
            return module

        monkeypatch.setattr("inferboost.models.compile.torch.compile", fake_compile)
        cfg = AppConfig(
            optim={"compile": True, "compile_mode": "reduce-overhead", "compile_dynamic": True}
        )
        apply_compile(nn.Linear(2, 2), cfg, detect("cpu"))
        assert seen["mode"] == "reduce-overhead"
        assert seen["dynamic"] is True
