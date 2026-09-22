"""One request's life inside the server, independent of how it is delivered.

The backend stream is driven by a dedicated *pump* task that pushes events
into a queue; the HTTP handler (JSON or SSE) only consumes. Splitting them is
what makes cancellation dependable. Starlette does not cancel a handler when
the client goes away, and an SSE body generator that is suspended at a
``yield`` is not closed until garbage collection -- either way a backend
stream consumed directly by the handler could keep a KV slot busy long after
anyone is listening. With a pump, "stop this request" is one
``task.cancel()``: the cancellation lands inside the backend generator, whose
``finally`` aborts the sequence in the engine, and the pump's own ``finally``
returns the admission ticket.

Server-side latency is measured from :attr:`GenerationRequest.arrival_time`,
stamped when the handler starts, with token times taken from the backend's
own events (same process, same monotonic clock).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable
from typing import Any

from fastapi import Request

from inferboost.api.admission import Ticket
from inferboost.api.schemas import LatencyMetrics
from inferboost.api.state import ServerState
from inferboost.types import GenerationRequest, RequestMetrics, TokenEvent, now

_END = object()


class ClientDisconnectedError(Exception):
    """The client closed the connection before the response was complete."""


class RequestRun:
    def __init__(
        self,
        state: ServerState,
        request: GenerationRequest,
        ticket: Ticket,
        *,
        stream: bool,
    ) -> None:
        self.state = state
        self.request = request
        self.stream = stream
        self.metrics = RequestMetrics(
            arrival_time=request.arrival_time,
            prompt_tokens=len(request.prompt_token_ids or ()),
        )
        self.token_ids: list[int] = []
        self.pieces: list[str] = []
        self.finish_reason: str | None = None
        self.deadline = request.arrival_time + state.config.server.request_timeout_s
        self.finalized = False
        self._ticket = ticket
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._task = asyncio.create_task(self._pump(), name=f"inferboost-req-{request.request_id}")

    @property
    def request_id(self) -> str:
        return self.request.request_id

    @property
    def text(self) -> str:
        return "".join(self.pieces)

    async def _pump(self) -> None:
        try:
            async for event in self.state.backend.generate_stream(self.request):
                self._queue.put_nowait(event)
            self._queue.put_nowait(_END)
        except Exception as exc:
            self._queue.put_nowait(exc)
        finally:
            self._ticket.release()

    async def next_event(self) -> TokenEvent | None:
        """The next token, or ``None`` once the stream has ended.

        Re-raises whatever the backend raised (``QueueFullError`` and
        ``ValueError`` surface here, on the first call) and raises
        ``TimeoutError`` once ``server.request_timeout_s`` has elapsed.
        """
        remaining = self.deadline - now()
        if remaining <= 0:
            raise TimeoutError(f"request exceeded {self.state.config.server.request_timeout_s}s")
        try:
            item = await asyncio.wait_for(self._queue.get(), remaining)
        except TimeoutError:
            raise TimeoutError(
                f"request exceeded {self.state.config.server.request_timeout_s}s"
            ) from None
        if item is _END:
            return None
        if isinstance(item, BaseException):
            raise item
        self._record(item)
        return item  # type: ignore[no-any-return]

    async def collect(self) -> None:
        while await self.next_event() is not None:
            pass

    def _record(self, event: TokenEvent) -> None:
        if self.metrics.first_token_time is None:
            self.metrics.first_token_time = event.timestamp
            self.metrics.schedule_time = self.state.admission.schedule_time(self.request_id)
        self.metrics.token_timestamps.append(event.timestamp)
        self.token_ids.append(event.token_id)
        self.pieces.append(event.text)
        if event.finish_reason is not None:
            self.finish_reason = event.finish_reason
        self.state.metrics.observe_token()

    def offset(self, event: TokenEvent) -> float:
        return event.timestamp - self.request.arrival_time

    def cancel(self) -> None:
        """Stop generating. The engine frees the slot at its next step."""
        if not self._task.done():
            self._task.cancel()

    def latency(self) -> LatencyMetrics:
        m = self.metrics
        return LatencyMetrics(ttft_s=m.ttft_s, tpot_s=m.tpot_s, e2e_s=m.e2e_s, queue_s=m.queue_s)

    def finalize(
        self, status: int, finish_reason: str | None = None, error: str | None = None
    ) -> None:
        """Record the request exactly once, however it ended."""
        if self.finalized:
            return
        self.finalized = True
        reason = finish_reason or self.finish_reason or "error"
        self.finish_reason = reason
        self.metrics.finish_time = now()
        self.metrics.output_tokens = len(self.token_ids)
        self.state.metrics.observe_request(self.metrics, status=status, finish_reason=reason)
        if self.state.tracer is not None:
            self.state.tracer.write(
                {
                    "request_id": self.request_id,
                    "backend": self.state.backend.name,
                    "stream": self.stream,
                    "status": status,
                    "finish_reason": reason,
                    "error": error,
                    **self.metrics.to_dict(),
                }
            )


async def _wait_for_disconnect(request: Request) -> None:
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return


async def until_disconnect[T](request: Request, awaitable: Awaitable[T]) -> T:
    """Await ``awaitable`` unless the client disconnects first.

    On disconnect the work is cancelled and :class:`ClientDisconnectedError`
    raised. Used for everything that happens before the response starts,
    which is when Starlette itself would not notice the client leaving.
    """
    work = asyncio.ensure_future(awaitable)
    watcher = asyncio.ensure_future(_wait_for_disconnect(request))
    try:
        await asyncio.wait({work, watcher}, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        work.cancel()
        raise
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await watcher
    if work.done():
        return work.result()
    work.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await work
    raise ClientDisconnectedError
