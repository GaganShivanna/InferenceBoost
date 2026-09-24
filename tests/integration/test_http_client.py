"""The benchmark HTTP client against the real app.

The client is a measuring instrument, so the tests check measurement
semantics rather than just "it returns text": latency is anchored to the
scheduled arrival, overload shows up as failures instead of hidden retries,
and the load generator can drive it unchanged.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from bench.http_client import HttpClient
from bench.loadgen import run_open_loop
from inferboost.api import create_app
from inferboost.backends.hf_baseline import HFBaselineBackend
from inferboost.backends.torch_backend import TorchEngineBackend
from inferboost.types import GenerationRequest, SamplingParams, TokenEvent, now
from tests.integration.helpers import serving_config, wait_for


def request(max_tokens: int = 8, **kwargs: Any) -> GenerationRequest:
    return GenerationRequest(
        prompt="Once upon a time",
        sampling=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        **kwargs,
    )


@asynccontextmanager
async def _client_for(app: Any) -> AsyncIterator[HttpClient]:
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http,
    ):
        yield HttpClient(client=http)


@pytest.fixture
async def client(torch_backend: TorchEngineBackend) -> AsyncIterator[HttpClient]:
    async with _client_for(create_app(serving_config("torch"), backend=torch_backend)) as c:
        yield c


class TestHttpClient:
    async def test_result_matches_in_process_generation(
        self, client: HttpClient, torch_backend: TorchEngineBackend
    ) -> None:
        """Going over HTTP must not change the tokens, only add transport time."""
        over_http = await client.run(request())
        in_process = await torch_backend.generate(request())
        assert over_http.succeeded and over_http.error is None
        assert over_http.finish_reason == "length"
        assert over_http.token_ids == in_process.token_ids
        assert over_http.text == in_process.text

    async def test_metrics_are_sane(self, client: HttpClient) -> None:
        result = await client.run(request())
        m = result.metrics
        assert m.output_tokens == 8 and len(m.token_timestamps) == 8
        assert m.prompt_tokens > 0
        assert m.ttft_s is not None and m.e2e_s is not None and m.tpot_s is not None
        assert 0 < m.ttft_s <= m.e2e_s
        assert m.token_timestamps == sorted(m.token_timestamps)
        assert result.metadata["server_ttft_s"] > 0

    async def test_latency_is_measured_from_the_scheduled_arrival(self, client: HttpClient) -> None:
        """A request the harness sent late must be charged for the delay (coordinated omission)."""
        late = request(arrival_time=now() - 1.0)
        result = await client.run(late)
        assert result.metrics.ttft_s is not None and result.metrics.ttft_s >= 1.0
        assert result.metadata["server_ttft_s"] < 1.0

    async def test_prompt_token_ids_are_sent_verbatim(self, client: HttpClient) -> None:
        result = await client.run(request(prompt_token_ids=(1, 450, 4996, 17354)))
        assert result.succeeded
        assert result.metrics.prompt_tokens == 4

    async def test_drives_the_open_loop_generator(self, client: HttpClient) -> None:
        requests = [request(max_tokens=4) for _ in range(6)]
        outcome = await run_open_loop(client, requests, request_rate=math.inf)
        assert len(outcome.results) == 6
        assert all(r.succeeded and r.metrics.output_tokens == 4 for r in outcome.results)

    async def test_429_is_a_failed_request_not_a_retry(
        self, hf_backend: HFBaselineBackend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Retrying would hide overload inside latency; the harness must count it as a failure."""
        release = asyncio.Event()
        real = hf_backend._generate_locked

        async def gated(req: GenerationRequest) -> AsyncIterator[TokenEvent]:
            await release.wait()
            async for event in real(req):
                yield event

        monkeypatch.setattr(hf_backend, "_generate_locked", gated)
        app = create_app(serving_config("hf", scheduler={"max_queue_size": 1}), backend=hf_backend)
        admission = app.state.inferboost.admission
        async with _client_for(app) as hc:
            held = [asyncio.create_task(hc.run(request(max_tokens=2))) for _ in range(2)]
            await wait_for(lambda: admission.inflight == 2)
            rejected = await hc.run(request())
            release.set()
            finished = await asyncio.gather(*held)

        assert rejected.error == "429"
        assert rejected.finish_reason == "error" and not rejected.succeeded
        assert rejected.metrics.output_tokens == 0
        assert all(r.succeeded for r in finished)

    async def test_transport_errors_become_failed_results(self) -> None:
        """An unreachable server must yield failed results, not crash the whole load test."""
        client = HttpClient("http://127.0.0.1:9", timeout_s=2.0)
        try:
            result = await client.run(request())
        finally:
            await client.aclose()
        assert not result.succeeded and result.error is not None


def test_payload_carries_every_sampling_field() -> None:
    req = dataclasses.replace(
        request(),
        sampling=SamplingParams(
            max_tokens=5,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            repetition_penalty=1.1,
            seed=3,
            stop=("\n",),
        ),
    )
    body = HttpClient.payload(req)
    assert body == {
        "prompt": "Once upon a time",
        "max_tokens": 5,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
        "repetition_penalty": 1.1,
        "seed": 3,
        "stop": ["\n"],
        "ignore_eos": False,
        "stream": True,
    }
