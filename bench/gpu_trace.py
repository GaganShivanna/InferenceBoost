"""What the GPU was doing during a benchmark cell.

Samples the driver (NVML) on a background thread while requests run, and bins
token timestamps from the same clock, so "how busy" and "how productive" can be
plotted on one time axis.

Read utilisation with care. NVML's number is the share of time *any* kernel was
running, averaged over a driver window of up to a second. It says nothing about
how much of the GPU that kernel used, so an engine can show 100% and still be
slow. Power and tokens per second are recorded next to it for that reason:
improvement means they rise together.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from typing import Any

from inferboost.observability.gpu import _load_nvml
from inferboost.types import GenerationResult, now

logger = logging.getLogger(__name__)

#: Fine enough to see gaps, coarse enough not to steal time from the engine.
SAMPLE_INTERVAL_S = 0.1
TOKEN_BIN_S = 0.25


class GpuTrace:
    """Context manager recording utilisation, power, memory and energy.

    Without NVML (a laptop) it records nothing and :attr:`available` is False.
    """

    def __init__(
        self,
        interval_s: float = SAMPLE_INTERVAL_S,
        nvml_loader: Callable[[], tuple[Any | None, str | None]] = _load_nvml,
    ) -> None:
        self.interval_s = interval_s
        self.samples: list[dict[str, float]] = []
        self.energy_j: float | None = None
        self._loader = nvml_loader
        self._nvml: Any | None = None
        self._handle: Any = None
        self._start_mj: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def available(self) -> bool:
        return bool(self.samples)

    def __enter__(self) -> GpuTrace:
        self._nvml, reason = self._loader()
        if self._nvml is None:
            logger.debug("no GPU trace: %s", reason)
            return self
        try:
            self._handle = self._nvml.nvmlDeviceGetHandleByIndex(0)
            self._sample()
        except Exception as exc:
            logger.warning("no GPU trace: %s", exc)
            self._nvml = None
            return self
        self._start_mj = self._energy_mj()
        self._thread = threading.Thread(target=self._run, name="gpu-trace", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._thread is None or self._nvml is None:
            return
        self._stop.set()
        self._thread.join()
        end_mj = self._energy_mj()
        if self._start_mj is not None and end_mj is not None:
            self.energy_j = (end_mj - self._start_mj) / 1000
        self._nvml.nvmlShutdown()

    def _energy_mj(self) -> int | None:
        assert self._nvml is not None
        try:
            return int(self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
        except Exception:
            return None  # not every GPU has the counter

    def _sample(self) -> None:
        assert self._nvml is not None
        self.samples.append(
            {
                "t": now(),
                "util_pct": float(self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu),
                "power_w": self._nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000,
                "memory_bytes": float(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used),
            }
        )

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self._sample()
            except Exception:
                logger.debug("GPU sample failed", exc_info=True)

    def activity(self, output_tokens: int) -> dict[str, float | None] | None:
        """Cell-level averages, or ``None`` when nothing was recorded."""
        if not self.samples:
            return None
        count = len(self.samples)
        return {
            "samples": count,
            "mean_util_pct": sum(s["util_pct"] for s in self.samples) / count,
            "mean_power_w": sum(s["power_w"] for s in self.samples) / count,
            "energy_j": self.energy_j,
            "joules_per_token": (
                self.energy_j / output_tokens
                if self.energy_j is not None and output_tokens
                else None
            ),
        }

    def timeline(self, started_at: float) -> list[dict[str, float]]:
        """Samples with time measured from the start of the cell."""
        return [{**s, "t": round(s["t"] - started_at, 4)} for s in self.samples]


def token_rate(
    results: Sequence[GenerationResult],
    started_at: float,
    finished_at: float,
    bin_s: float = TOKEN_BIN_S,
) -> list[float]:
    """Output tokens per second in consecutive ``bin_s`` windows."""
    span = finished_at - started_at
    if span <= 0:
        return []
    counts = [0] * (int(span / bin_s) + 1)
    for result in results:
        for stamp in result.metrics.token_timestamps:
            index = int((stamp - started_at) / bin_s)
            counts[min(max(index, 0), len(counts) - 1)] += 1
    # The last window is cut short by the end of the run.
    widths = [bin_s] * (len(counts) - 1) + [max(span - bin_s * (len(counts) - 1), 1e-9)]
    if widths[-1] < bin_s / 2 and len(counts) > 1:
        # Pop first: `x[-2] += x.pop()` would store into the shortened list.
        extra, width = counts.pop(), widths.pop()
        counts[-1] += extra
        widths[-1] += width
    return [c / w for c, w in zip(counts, widths, strict=True)]
