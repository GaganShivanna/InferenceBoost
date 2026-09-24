"""Benchmark client that goes through the HTTP API.

Satisfies :class:`~bench.loadgen.BenchClient`, so the open- and closed-loop
generators drive a remote server exactly as they drive
:class:`~bench.loadgen.InProcessClient`. The difference between the two runs
is what the serving layer costs.

Every timestamp is taken on the *client's* clock, when a token frame arrives,
and latencies are measured from ``request.arrival_time`` -- the instant the
load generator scheduled the request, not when it got round to sending it.
That keeps coordinated-omission semantics intact: time a request spends in
the client or on the wire before the server sees it counts against it, just
as it would for a real user. The server's own timings, measured from when it
accepted the request, ride along in ``result.metadata`` for comparison.

A 429 is a failed request with ``error="429"``, never a retry: retrying would
turn an overload into a quietly longer latency, which is the thing an
open-loop benchmark exists to expose.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from inferboost.types import FinishReason, GenerationRequest, GenerationResult, RequestMetrics, now

_FINISH_REASONS: frozenset[str] = frozenset({"length", "stop", "eos", "cancelled", "error"})


class HttpClient:
    """Streams ``POST /v1/generate/stream`` over SSE with httpx."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        timeout_s: float = 600.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            # Open-loop bursts open many streams at once; httpx's default pool
            # of 100 would silently turn a burst into a client-side queue.
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=64),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> HttpClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    @staticmethod
    def payload(request: GenerationRequest) -> dict[str, Any]:
        s = request.sampling
        body: dict[str, Any] = {
            "max_tokens": s.max_tokens,
            "temperature": s.temperature,
            "top_p": s.top_p,
            "top_k": s.top_k,
            "repetition_penalty": s.repetition_penalty,
            "ignore_eos": s.ignore_eos,
            "stop": list(s.stop),
            "stream": True,
        }
        if s.seed is not None:
            body["seed"] = s.seed
        if request.prompt_token_ids is not None:
            body["prompt_token_ids"] = list(request.prompt_token_ids)
        else:
            body["prompt"] = request.prompt
        return body

    async def run(self, request: GenerationRequest) -> GenerationResult:
        metrics = RequestMetrics(arrival_time=request.arrival_time)
        token_ids: list[int] = []
        pieces: list[str] = []
        finish_reason: FinishReason = "error"
        error: str | None = None
        metadata: dict[str, Any] = {}

        try:
            async with self._client.stream(
                "POST", "/v1/generate/stream", json=self.payload(request)
            ) as response:
                if response.status_code != 200:
                    await response.aread()
                    error = str(response.status_code)
                else:
                    async for event, data in _sse_events(response):
                        if data == "[DONE]":
                            break
                        frame = json.loads(data)
                        if event == "token":
                            arrived = now()
                            if metrics.first_token_time is None:
                                metrics.first_token_time = arrived
                            metrics.token_timestamps.append(arrived)
                            token_ids.append(int(frame["token_id"]))
                            pieces.append(frame["text"])
                        elif event == "finish":
                            finish_reason = _finish_reason(frame["finish_reason"])
                            metrics.prompt_tokens = int(frame.get("prompt_tokens", 0))
                            server = frame.get("metrics") or {}
                            metadata.update(
                                {f"server_{k}": v for k, v in server.items() if v is not None}
                            )
                        elif event == "error":
                            error = str(frame.get("error", "server error"))
                    else:
                        error = error or "stream ended without [DONE]"
        except httpx.HTTPError as exc:
            error = f"{type(exc).__name__}: {exc}"

        metrics.finish_time = now()
        metrics.output_tokens = len(token_ids)
        if error is not None:
            finish_reason = "error"
        return GenerationResult(
            request_id=request.request_id,
            prompt=request.prompt,
            text="".join(pieces),
            token_ids=token_ids,
            finish_reason=finish_reason,
            metrics=metrics,
            error=error,
            metadata=metadata,
        )


def _finish_reason(value: str) -> FinishReason:
    return value if value in _FINISH_REASONS else "error"  # type: ignore[return-value]


async def _sse_events(response: httpx.Response) -> AsyncIterator[tuple[str, str]]:
    """Yield ``(event, data)`` per SSE frame; comments (keep-alive pings) are skipped."""
    event = "message"
    data: list[str] = []
    async for line in response.aiter_lines():
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = "message", []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        yield event, "\n".join(data)
