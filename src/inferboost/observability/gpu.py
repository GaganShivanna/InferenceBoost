"""Background GPU utilisation and memory sampling.

NVML calls block, so sampling runs on a daemon thread rather than the event
loop: a slow driver call must never add latency to a token. Values land in
gauges that the ``/metrics`` scrape reads, which decouples the sampling rate
(``observability.gpu_sample_interval_s``) from the scrape interval.

``nvidia-ml-py`` lives in the ``cuda`` extra and is never installed on a Mac.
Without it, or without a device, the sampler is a no-op that says so once in
the log, so a missing GPU panel on a dashboard has an explanation.

``torch.cuda.max_memory_allocated`` is exported next to NVML's view because
they answer different questions: NVML sees everything the process reserved,
including the caching allocator's slack; torch sees the peak actually held
by tensors, which is the number the KV cache sizing is reasoned about in.
"""

from __future__ import annotations

import importlib
import logging
import threading
from collections.abc import Callable
from typing import Any

from prometheus_client import CollectorRegistry, Gauge

logger = logging.getLogger(__name__)


def _load_nvml() -> tuple[Any | None, str | None]:
    """Import and initialise NVML; returns ``(module, None)`` or ``(None, reason)``."""
    try:
        nvml = importlib.import_module("pynvml")
    except ImportError:
        return None, "nvidia-ml-py is not installed (install the 'cuda' extra)"
    try:
        nvml.nvmlInit()
    except Exception as exc:
        return None, f"NVML init failed: {exc}"
    return nvml, None


def _torch_max_allocated() -> dict[int, int]:
    import torch

    if not torch.cuda.is_available():
        return {}
    return {i: int(torch.cuda.max_memory_allocated(i)) for i in range(torch.cuda.device_count())}


class GpuSampler:
    """Polls NVML every ``interval_s`` seconds into Prometheus gauges."""

    def __init__(
        self,
        registry: CollectorRegistry,
        interval_s: float = 0.5,
        *,
        nvml_loader: Callable[[], tuple[Any | None, str | None]] = _load_nvml,
        torch_memory: Callable[[], dict[int, int]] = _torch_max_allocated,
    ) -> None:
        self.interval_s = interval_s
        self._nvml_loader = nvml_loader
        self._torch_memory = torch_memory
        self._nvml: Any | None = None
        self._handles: list[Any] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        #: Why sampling is off, or ``None`` while it is running.
        self.disabled_reason: str | None = "not started"

        self.utilization = Gauge(
            "inferboost_gpu_utilization_percent",
            "GPU compute utilisation over the last NVML sample period",
            ["gpu"],
            registry=registry,
        )
        self.memory_used = Gauge(
            "inferboost_gpu_memory_used_bytes",
            "Device memory in use, as NVML reports it",
            ["gpu"],
            registry=registry,
        )
        self.memory_total = Gauge(
            "inferboost_gpu_memory_total_bytes",
            "Total device memory",
            ["gpu"],
            registry=registry,
        )
        self.torch_max_allocated = Gauge(
            "inferboost_torch_max_memory_allocated_bytes",
            "Peak memory held by torch tensors since startup",
            ["gpu"],
            registry=registry,
        )

    @property
    def enabled(self) -> bool:
        return self._thread is not None

    def start(self) -> None:
        if self._thread is not None:
            return
        nvml, reason = self._nvml_loader()
        if nvml is None:
            self.disabled_reason = reason
            logger.info("GPU sampling disabled: %s", reason)
            return
        count = nvml.nvmlDeviceGetCount()
        if count == 0:
            self.disabled_reason = "NVML reports no devices"
            logger.info("GPU sampling disabled: %s", self.disabled_reason)
            nvml.nvmlShutdown()
            return
        self._nvml = nvml
        self._handles = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(count)]
        self.disabled_reason = None
        self.sample_once()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="inferboost-gpu-sampler", daemon=True
        )
        self._thread.start()
        logger.info("GPU sampling %d device(s) every %.2fs", count, self.interval_s)

    def sample_once(self) -> None:
        nvml = self._nvml
        if nvml is not None:
            for index, handle in enumerate(self._handles):
                label = str(index)
                self.utilization.labels(gpu=label).set(
                    nvml.nvmlDeviceGetUtilizationRates(handle).gpu
                )
                memory = nvml.nvmlDeviceGetMemoryInfo(handle)
                self.memory_used.labels(gpu=label).set(memory.used)
                self.memory_total.labels(gpu=label).set(memory.total)
        for index, peak in self._torch_memory().items():
            self.torch_max_allocated.labels(gpu=str(index)).set(peak)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.sample_once()
            except Exception:
                # A transient driver error should cost one sample, not the thread.
                logger.warning("GPU sample failed", exc_info=True)

    def stop(self) -> None:
        thread, self._thread = self._thread, None
        if thread is None:
            return
        self._stop.set()
        thread.join(timeout=max(1.0, 2 * self.interval_s))
        nvml, self._nvml = self._nvml, None
        if nvml is not None:
            try:
                nvml.nvmlShutdown()
            except Exception:
                logger.debug("nvmlShutdown failed", exc_info=True)
        self.disabled_reason = "stopped"
