"""``POST /v1/generate`` and its SSE twin.

Both paths pull the *first* event before committing to a response. That is
the only point at which admission is decided -- the engine raises
``QueueFullError`` or a prompt ``ValueError`` from inside the stream, on its
first step -- and once a 200 and SSE headers have gone out there is no way to
turn the request into a 429. The cost is that SSE headers arrive together
with the first token rather than before it, which changes nothing a client
measures: TTFT is defined by the first token either way.

SSE framing, one frame per generated token::

    event: token
    id: <index>
    data: {"index", "token_id", "text", "t", "finish_reason"}

then ``event: finish`` (finish reason, token counts, server latency), or
``event: error`` if the request failed mid-stream, and finally
``data: [DONE]``. ``t`` is seconds since the server accepted the request.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from sse_starlette import EventSourceResponse, ServerSentEvent
from starlette.background import BackgroundTask

from inferboost.api.runtime import ClientDisconnectedError, RequestRun, until_disconnect
from inferboost.api.schemas import (
    ErrorResponse,
    FinishFrame,
    GenerateRequest,
    GenerateResponse,
    TokenFrame,
)
from inferboost.api.state import ServerState, get_state
from inferboost.engine.scheduler import QueueFullError
from inferboost.types import GenerationRequest, TokenEvent, now

logger = logging.getLogger(__name__)

router = APIRouter()

#: Seconds a rejected client should wait. A request at the head of a full
#: queue typically clears within one decode of the running batch; a second
#: is long enough to matter and short enough not to idle the server.
RETRY_AFTER_S = 1

#: Status recorded for requests whose client went away (nginx's convention).
#: Never sent: there is no one left to send it to.
CLIENT_CLOSED = 499

_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    400: {"model": ErrorResponse, "description": "Invalid prompt"},
    429: {"model": ErrorResponse, "description": "Admission queue full; honour Retry-After"},
    503: {"model": ErrorResponse, "description": "Model not loaded yet"},
    504: {"model": ErrorResponse, "description": "server.request_timeout_s exceeded"},
}


def _error(status: int, detail: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status, headers=headers)


class _BadRequestError(ValueError):
    pass


def _build_request(state: ServerState, body: GenerateRequest, arrival: float) -> GenerationRequest:
    """Tokenise once, here, so the prompt can be validated before it reaches the engine.

    An out-of-vocabulary id would raise inside the engine's batched forward
    pass and take every co-scheduled request down with it, so it is refused
    at the door instead.
    """
    tokenizer = state.backend.tokenizer
    if body.prompt_token_ids is not None:
        ids = tuple(body.prompt_token_ids)
        vocab = len(tokenizer)
        if any(i < 0 or i >= vocab for i in ids):
            raise _BadRequestError(f"prompt_token_ids must be in [0, {vocab})")
        prompt = ""
    else:
        assert body.prompt is not None
        ids = tuple(tokenizer(body.prompt, add_special_tokens=True)["input_ids"])
        prompt = body.prompt
    if not ids:
        raise _BadRequestError("prompt is empty after tokenisation")
    max_len = state.config.model.max_model_len
    if len(ids) >= max_len:
        raise _BadRequestError(
            f"prompt has {len(ids)} tokens; max_model_len is {max_len} "
            "and at least one must remain for output"
        )
    try:
        sampling = body.sampling_params(state.config.sampling)
    except ValueError as exc:
        raise _BadRequestError(str(exc)) from exc
    return GenerationRequest(
        prompt=prompt, sampling=sampling, prompt_token_ids=ids, arrival_time=arrival
    )


async def _start(
    state: ServerState, body: GenerateRequest, request: Request, *, stream: bool
) -> tuple[RequestRun, TokenEvent | None] | Response:
    """Admit the request and wait for its first event, or return the error response."""
    arrival = now()
    if not state.ready:
        return _error(503, "model is not loaded yet")
    try:
        gen_request = _build_request(state, body, arrival)
    except _BadRequestError as exc:
        return _error(400, str(exc))

    try:
        ticket = state.admission.acquire()
    except QueueFullError as exc:
        return _reject(state, exc)

    run = RequestRun(state, gen_request, ticket, stream=stream)
    try:
        first = await until_disconnect(request, run.next_event())
    except QueueFullError as exc:
        # Never admitted, so never counted as a finished request.
        run.finalized = True
        return _reject(state, exc)
    except ValueError as exc:
        run.finalize(400, "error", str(exc))
        return _error(400, str(exc))
    except ClientDisconnectedError:
        run.cancel()
        run.finalize(CLIENT_CLOSED, "cancelled")
        return Response(status_code=CLIENT_CLOSED)
    except TimeoutError as exc:
        run.cancel()
        run.finalize(504, "error", str(exc))
        return _error(504, str(exc))
    except Exception as exc:
        logger.exception("request %s failed before its first token", run.request_id)
        run.finalize(500, "error", f"{type(exc).__name__}: {exc}")
        return _error(500, f"{type(exc).__name__}: {exc}")
    return run, first


def _reject(state: ServerState, exc: QueueFullError) -> JSONResponse:
    state.metrics.observe_rejection("queue_full")
    return _error(429, str(exc), headers={"Retry-After": str(RETRY_AFTER_S)})


async def _complete(run: RequestRun, request: Request) -> Response:
    try:
        await until_disconnect(request, run.collect())
    except ClientDisconnectedError:
        run.cancel()
        run.finalize(CLIENT_CLOSED, "cancelled")
        return Response(status_code=CLIENT_CLOSED)
    except TimeoutError as exc:
        run.cancel()
        run.finalize(504, "error", str(exc))
        return _error(504, str(exc))
    except Exception as exc:
        logger.exception("request %s failed mid-generation", run.request_id)
        run.finalize(500, "error", f"{type(exc).__name__}: {exc}")
        return _error(500, f"{type(exc).__name__}: {exc}")

    run.finalize(200)
    response = GenerateResponse(
        request_id=run.request_id,
        text=run.text,
        token_ids=run.token_ids,
        finish_reason=run.finish_reason or "error",
        prompt_tokens=run.metrics.prompt_tokens,
        completion_tokens=len(run.token_ids),
        metrics=run.latency(),
    )
    return JSONResponse(response.model_dump())


def _token_frame(run: RequestRun, event: TokenEvent) -> ServerSentEvent:
    frame = TokenFrame(
        index=event.index,
        token_id=event.token_id,
        text=event.text,
        t=run.offset(event),
        finish_reason=event.finish_reason,
    )
    return ServerSentEvent(data=frame.model_dump_json(), event="token", id=str(event.index))


def _error_frame(run: RequestRun, status: int, message: str) -> ServerSentEvent:
    payload = {"request_id": run.request_id, "finish_reason": "error", "status": status}
    return ServerSentEvent(data=json.dumps({**payload, "error": message}), event="error")


async def _frames(run: RequestRun, first: TokenEvent | None) -> AsyncIterator[ServerSentEvent]:
    event = first
    try:
        while event is not None:
            yield _token_frame(run, event)
            event = await run.next_event()
    except TimeoutError as exc:
        run.cancel()
        run.finalize(504, "error", str(exc))
        yield _error_frame(run, 504, str(exc))
    except Exception as exc:
        logger.exception("request %s failed mid-stream", run.request_id)
        message = f"{type(exc).__name__}: {exc}"
        run.finalize(500, "error", message)
        yield _error_frame(run, 500, message)
    else:
        run.finalize(200)
        finish = FinishFrame(
            request_id=run.request_id,
            finish_reason=run.finish_reason or "error",
            prompt_tokens=run.metrics.prompt_tokens,
            completion_tokens=len(run.token_ids),
            metrics=run.latency(),
        )
        yield ServerSentEvent(data=finish.model_dump_json(), event="finish")
    yield ServerSentEvent(data="[DONE]")


async def _after_stream(run: RequestRun) -> None:
    # Runs once the SSE response ends for any reason, including a client
    # disconnect that cancelled the body mid-yield. If the stream did not
    # finish on its own, the client left: stop the engine working for it.
    if not run.finalized:
        run.cancel()
        run.finalize(CLIENT_CLOSED, "cancelled")


async def _generate(body: GenerateRequest, request: Request, *, stream: bool) -> Response:
    state = get_state(request)
    started = await _start(state, body, request, stream=stream)
    if isinstance(started, Response):
        return started
    run, first = started
    if not stream:
        return await _complete(run, request)
    return EventSourceResponse(
        _frames(run, first),
        headers={"X-Request-Id": run.request_id},
        background=BackgroundTask(_after_stream, run),
    )


@router.post(
    "/v1/generate",
    response_model=GenerateResponse,
    responses={
        **_ERROR_RESPONSES,
        200: {
            "content": {"text/event-stream": {}},
            "description": "JSON result, or an SSE stream when stream=true",
        },
    },
)
async def generate(body: GenerateRequest, request: Request) -> Response:
    """Generate a completion; set ``stream: true`` for server-sent events."""
    return await _generate(body, request, stream=body.stream)


@router.post(
    "/v1/generate/stream",
    responses={**_ERROR_RESPONSES, 200: {"content": {"text/event-stream": {}}}},
)
async def generate_stream(body: GenerateRequest, request: Request) -> Response:
    """Always stream, whatever ``stream`` says in the body."""
    return await _generate(body, request, stream=True)
