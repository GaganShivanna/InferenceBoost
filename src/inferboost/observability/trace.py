"""Per-request JSONL traces.

Prometheus histograms answer "what is p99 right now"; they cannot answer
"which request was the p99, and was it queued or slow to decode". A trace line
per request keeps that detail so a latency spike seen on the dashboard can be
explained afterwards, with the same fields the benchmark harness records.

Lines are written and flushed as each request finishes, so a server killed
mid-run still leaves every completed request on disk. Each record carries a
wall-clock timestamp purely for correlating with other logs; every duration
comes from the monotonic clock.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

logger = logging.getLogger(__name__)


class TraceWriter:
    """Appends one JSON object per finished request to a file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._handle: TextIO | None = None

    @classmethod
    def for_run(cls, directory: str | Path) -> TraceWriter:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        return cls(Path(directory) / f"serve-{stamp}.jsonl")

    def open(self) -> None:
        with self._lock:
            if self._handle is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._handle = self.path.open("a", encoding="utf-8")
                logger.info("writing request traces to %s", self.path)

    def write(self, record: dict[str, Any]) -> None:
        line = json.dumps({"time": datetime.now(UTC).isoformat(), **record}, default=str)
        with self._lock:
            if self._handle is None:
                return
            self._handle.write(line + "\n")
            self._handle.flush()

    def close(self) -> None:
        with self._lock:
            handle, self._handle = self._handle, None
        if handle is not None:
            handle.close()
