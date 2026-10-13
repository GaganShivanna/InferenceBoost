"""Optional ``torch.compile`` wrapping.

CUDA only, unless ``INFERBOOST_FORCE_COMPILE=1``. Compiling the tiny CPU model
in the test suite takes minutes and is not what the flag is for; the wiring
is tested by mocking ``torch.compile``.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
from torch import nn

from inferboost.config import AppConfig
from inferboost.device import DeviceCapabilities

logger = logging.getLogger(__name__)


def apply_compile(module: nn.Module, config: AppConfig, caps: DeviceCapabilities) -> Any:
    """Wrap ``module`` in ``torch.compile`` when configured. May return a CompiledModule."""
    if not config.optim.compile:
        return module
    if caps.kind != "cuda" and not os.environ.get("INFERBOOST_FORCE_COMPILE"):
        logger.warning(
            "torch.compile skipped on %s; set INFERBOOST_FORCE_COMPILE=1 to override",
            caps.kind,
        )
        return module
    logger.info(
        "torch.compile mode=%s dynamic=%s",
        config.optim.compile_mode,
        config.optim.compile_dynamic,
    )
    return torch.compile(
        module,
        mode=config.optim.compile_mode,
        dynamic=config.optim.compile_dynamic,
    )
