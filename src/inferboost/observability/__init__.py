"""Metrics, GPU sampling and request traces for the serving layer.

Nothing here knows about HTTP. The API feeds finished requests in; these
modules turn them into Prometheus series and trace lines, so the same
vocabulary (TTFT, TPOT, queue time) means the same thing on a dashboard as it
does in a benchmark report.
"""

from inferboost.observability.gpu import GpuSampler
from inferboost.observability.metrics import EngineSnapshot, ServingMetrics
from inferboost.observability.trace import TraceWriter

__all__ = ["EngineSnapshot", "GpuSampler", "ServingMetrics", "TraceWriter"]
