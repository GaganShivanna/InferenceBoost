"""Shared plumbing for driving the API in-process.

``httpx.ASGITransport`` runs the app to completion before handing back a
response, so it cannot model a client that walks away mid-stream.
:func:`call_until_disconnect` talks raw ASGI instead, which lets a test decide
exactly when the client leaves.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI

from inferboost.config import AppConfig, load_config


def serving_config(backend: str = "torch", **sections: dict[str, Any]) -> AppConfig:
    """The tiny config with traces off, so tests never write into ``results/``."""
    overrides: dict[str, Any] = {"backend": backend, "observability": {"trace_enabled": False}}
    for name, values in sections.items():
        overrides[name] = {**overrides.get(name, {}), **values}
    return load_config("tiny", overrides=overrides)


@asynccontextmanager
async def serve(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


def parse_sse(text: str) -> list[tuple[str, str]]:
    """``(event, data)`` per frame, in order; comment lines are dropped."""
    frames: list[tuple[str, str]] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        event, data = "message", []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
        if data:
            frames.append((event, "\n".join(data)))
    return frames


def token_frames(frames: list[tuple[str, str]]) -> list[dict[str, Any]]:
    return [json.loads(d) for e, d in frames if e == "token"]


async def call_until_disconnect(
    app: FastAPI,
    path: str,
    body: dict[str, Any],
    disconnect_when: Callable[[list[bytes]], bool],
) -> list[bytes]:
    """POST ``body`` over raw ASGI; the client disconnects once ``disconnect_when(chunks)``.

    The predicate is re-evaluated on every body chunk and every few
    milliseconds, so it may watch either the response or engine state.
    """
    chunks: list[bytes] = []
    gone = asyncio.Event()
    request_sent = False

    async def receive() -> dict[str, Any]:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
        if disconnect_when(chunks):
            gone.set()

    async def poll() -> None:
        while not gone.is_set():
            if disconnect_when(chunks):
                gone.set()
            await asyncio.sleep(0.002)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"test"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("test", 80),
    }
    poller = asyncio.create_task(poll())
    try:
        await asyncio.wait_for(app(scope, receive, send), timeout=30)
    finally:
        gone.set()
        await poller
    return chunks


async def wait_for(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached before timeout")
        await asyncio.sleep(0.005)
