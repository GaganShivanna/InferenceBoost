"""Backends shared by every test in a module.

Each app under test is cheap and built per test, with its own metrics
registry; the model behind it is loaded once per module. Injected backends are
not stopped by the app's lifespan, which is what makes that sharing safe.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from inferboost.backends.hf_baseline import HFBaselineBackend
from inferboost.backends.torch_backend import TorchEngineBackend
from tests.integration.helpers import serving_config


@pytest.fixture(scope="module")
async def torch_backend() -> AsyncIterator[TorchEngineBackend]:
    backend = TorchEngineBackend(serving_config("torch"))
    await backend.start()
    yield backend
    await backend.stop()


@pytest.fixture(scope="module")
async def hf_backend() -> AsyncIterator[HFBaselineBackend]:
    backend = HFBaselineBackend(serving_config("hf"))
    await backend.start()
    yield backend
    await backend.stop()
