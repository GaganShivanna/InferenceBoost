"""Cancellation, backpressure and timeouts through the API.

These are the properties that decide whether the server survives overload.
A client that disconnects must give its KV slot back, or a burst of
impatient clients leaves the cache full of sequences nobody reads. A full
queue must turn requests away with a 429 rather than let latency grow
without bound. And a request past its deadline must stop consuming compute.

To make queue states deterministic the engine is held still with a gate on
its step function, rather than relying on a tiny model being slow enough.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

from inferboost.api import create_app
from inferboost.backends.hf_baseline import HFBaselineBackend
from inferboost.backends.torch_backend import TorchEngineBackend
from inferboost.types import GenerationRequest, TokenEvent
from tests.integration.helpers import (
    call_until_disconnect,
    serve,
    serving_config,
    wait_for,
)

LONG = {"prompt": "Hello", "max_tokens": 240, "ignore_eos": True}


@pytest.fixture(scope="module")
async def small_queue_backend() -> AsyncIterator[TorchEngineBackend]:
    """An engine whose admission queue holds a single request."""
    backend = TorchEngineBackend(serving_config("torch", scheduler={"max_queue_size": 1}))
    await backend.start()
    yield backend
    await backend.stop()


@pytest.fixture
def engine_gate(
    torch_backend: TorchEngineBackend, monkeypatch: pytest.MonkeyPatch
) -> Iterator[threading.Event]:
    yield from _gate(torch_backend, monkeypatch)


@pytest.fixture
def small_queue_gate(
    small_queue_backend: TorchEngineBackend, monkeypatch: pytest.MonkeyPatch
) -> Iterator[threading.Event]:
    yield from _gate(small_queue_backend, monkeypatch)


def _gate(
    backend: TorchEngineBackend, monkeypatch: pytest.MonkeyPatch
) -> Iterator[threading.Event]:
    """Block every engine step until the test sets the returned event."""
    gate = threading.Event()
    engine = backend.engine
    real_step = engine.step

    def gated_step() -> Any:
        gate.wait(timeout=10)
        return real_step()

    monkeypatch.setattr(engine, "step", gated_step)
    yield gate
    gate.set()


def _all_slots_free(backend: TorchEngineBackend) -> bool:
    cache = backend.engine.kv_cache
    return cache.num_free_slots == cache.num_slots and not backend.engine.has_work()


class TestDisconnect:
    async def test_mid_stream_disconnect_frees_the_kv_slot(
        self, torch_backend: TorchEngineBackend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Leaving after a few tokens must abort the sequence, not let it run to max_tokens."""
        engine = torch_backend.engine
        aborted: list[str] = []
        real_abort = engine.abort

        def spy(request_id: str) -> None:
            aborted.append(request_id)
            real_abort(request_id)

        monkeypatch.setattr(engine, "abort", spy)
        app = create_app(serving_config("torch"), backend=torch_backend)

        async with app.router.lifespan_context(app):
            chunks = await call_until_disconnect(
                app,
                "/v1/generate/stream",
                LONG,
                lambda c: sum(b"event: token" in chunk for chunk in c) >= 3,
            )
            await wait_for(lambda: _all_slots_free(torch_backend))

        streamed = b"".join(chunks)
        assert b"event: token" in streamed
        assert b"event: finish" not in streamed
        assert len(aborted) == 1
        metrics = app.state.inferboost.metrics.render()[0].decode()
        assert 'inferboost_requests_total{finish_reason="cancelled",status="499"} 1.0' in metrics

    async def test_disconnect_before_the_first_token_cancels_too(
        self, torch_backend: TorchEngineBackend, engine_gate: threading.Event
    ) -> None:
        """Before any byte is sent Starlette would not notice; the API must watch itself."""
        app = create_app(serving_config("torch"), backend=torch_backend)
        engine = torch_backend.engine

        async with app.router.lifespan_context(app):
            chunks = await call_until_disconnect(
                app, "/v1/generate", LONG, lambda _: engine.num_waiting == 1
            )
            engine_gate.set()
            await wait_for(lambda: _all_slots_free(torch_backend))
        assert b"token_ids" not in b"".join(chunks)

    async def test_non_streaming_disconnect_mid_generation(
        self, torch_backend: TorchEngineBackend
    ) -> None:
        app = create_app(serving_config("torch"), backend=torch_backend)
        engine = torch_backend.engine
        async with app.router.lifespan_context(app):
            await call_until_disconnect(
                app, "/v1/generate", LONG, lambda _: engine.num_running == 1
            )
            await wait_for(lambda: _all_slots_free(torch_backend))


class TestBackpressureTorch:
    async def test_full_queue_returns_429_with_retry_after(
        self, small_queue_backend: TorchEngineBackend, small_queue_gate: threading.Event
    ) -> None:
        """The engine's bounded queue must surface as 429, for JSON and SSE alike."""
        app = create_app(serving_config("torch"), backend=small_queue_backend)
        engine = small_queue_backend.engine
        async with serve(app) as client:
            first = asyncio.create_task(client.post("/v1/generate", json={**LONG, "max_tokens": 4}))
            await wait_for(lambda: engine.num_waiting == 1)

            rejected = await client.post("/v1/generate", json=LONG)
            rejected_sse = await client.post("/v1/generate/stream", json=LONG)

            small_queue_gate.set()
            accepted = await first
            text = (await client.get("/metrics")).text

        assert rejected.status_code == rejected_sse.status_code == 429
        assert rejected.headers["retry-after"] == "1"
        assert "queue is full" in rejected.json()["detail"]
        assert accepted.status_code == 200
        assert 'inferboost_requests_rejected_total{reason="queue_full"} 2.0' in text
        assert 'inferboost_requests_total{finish_reason="rejected",status="429"} 2.0' in text
        assert _all_slots_free(small_queue_backend)


class TestBackpressureHF:
    async def test_api_enforces_the_queue_bound_for_a_backend_without_one(
        self, hf_backend: HFBaselineBackend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """HF's generate lock would queue forever; the API caps it at 1 running + max_queue_size."""
        release = asyncio.Event()
        real = hf_backend._generate_locked

        async def gated(request: GenerationRequest) -> AsyncIterator[TokenEvent]:
            await release.wait()
            async for event in real(request):
                yield event

        monkeypatch.setattr(hf_backend, "_generate_locked", gated)
        app = create_app(serving_config("hf", scheduler={"max_queue_size": 1}), backend=hf_backend)
        admission = app.state.inferboost.admission
        body = {**LONG, "max_tokens": 4}

        async with serve(app) as client:
            running = asyncio.create_task(client.post("/v1/generate", json=body))
            queued = asyncio.create_task(client.post("/v1/generate", json=body))
            await wait_for(lambda: admission.inflight == 2)
            samples = (await client.get("/metrics")).text

            rejected = await client.post("/v1/generate", json=body)
            release.set()
            results = await asyncio.gather(running, queued)
            after = await client.post("/v1/generate", json=body)

        assert rejected.status_code == 429 and rejected.headers["retry-after"] == "1"
        assert [r.status_code for r in results] == [200, 200]
        assert after.status_code == 200, "tickets must be returned once requests finish"
        assert admission.inflight == 0
        assert "inferboost_queue_depth 1.0" in samples
        assert "inferboost_running_sequences 1.0" in samples


class TestTimeout:
    async def test_request_past_its_deadline_gets_504_and_stops_computing(
        self, torch_backend: TorchEngineBackend, engine_gate: threading.Event
    ) -> None:
        app = create_app(
            serving_config("torch", server={"request_timeout_s": 0.2}), backend=torch_backend
        )
        async with serve(app) as client:
            response = await client.post("/v1/generate", json=LONG)
            engine_gate.set()
            await wait_for(lambda: _all_slots_free(torch_backend))
        assert response.status_code == 504

    async def test_stream_past_its_deadline_ends_with_an_error_frame(
        self, torch_backend: TorchEngineBackend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Once headers are out a 504 is impossible; the stream must still end cleanly."""
        engine = torch_backend.engine
        real_step = engine.step
        calls = 0

        def slow_after_first(*args: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls > 2:
                threading.Event().wait(0.05)
            return real_step()

        monkeypatch.setattr(engine, "step", slow_after_first)
        app = create_app(
            serving_config("torch", server={"request_timeout_s": 0.3}), backend=torch_backend
        )
        async with serve(app) as client:
            response = await client.post("/v1/generate/stream", json=LONG)
            await wait_for(lambda: _all_slots_free(torch_backend))
        assert response.status_code == 200
        assert "event: error" in response.text
        assert response.text.rstrip().endswith("data: [DONE]")
