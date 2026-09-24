"""The HTTP API end to end, in-process, on the tiny model.

Both backends are served through the same app. The API's promise is that a
client cannot tell them apart except by speed: same request shape, same SSE
framing, same finish reasons, same metrics. Parametrising over both is what
keeps that promise honest.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from inferboost.api import create_app
from inferboost.api.schemas import GenerateRequest
from inferboost.backends.base import InferenceBackend
from inferboost.config import SamplingConfig
from tests.integration.helpers import parse_sse, serve, serving_config, token_frames

GREEDY = {"prompt": "The quick brown fox", "max_tokens": 8, "ignore_eos": True}


@pytest.fixture(params=["torch", "hf"])
def backend(request: pytest.FixtureRequest) -> InferenceBackend:
    fixture: InferenceBackend = request.getfixturevalue(f"{request.param}_backend")
    return fixture


def app_for(backend: InferenceBackend, **sections: dict[str, Any]) -> Any:
    return create_app(serving_config(backend.name, **sections), backend=backend)


class TestGenerate:
    async def test_non_streaming_returns_tokens_text_and_latency(
        self, backend: InferenceBackend
    ) -> None:
        """The JSON response carries everything a caller needs to check and time it."""
        async with serve(app_for(backend)) as client:
            response = await client.post("/v1/generate", json=GREEDY)
        assert response.status_code == 200
        body = response.json()
        assert len(body["token_ids"]) == body["completion_tokens"] == 8
        assert body["finish_reason"] == "length"
        assert body["text"] == backend.tokenizer.decode(body["token_ids"], skip_special_tokens=True)
        assert body["prompt_tokens"] == len(backend.tokenizer("The quick brown fox")["input_ids"])
        m = body["metrics"]
        assert 0 < m["ttft_s"] <= m["e2e_s"]
        assert m["tpot_s"] > 0

    async def test_prompt_token_ids_are_accepted(self, backend: InferenceBackend) -> None:
        """Benchmarks fix prompt length in tokens, so ids must round-trip unchanged."""
        ids = backend.tokenizer("The quick brown fox")["input_ids"]
        async with serve(app_for(backend)) as client:
            by_ids = await client.post(
                "/v1/generate", json={"prompt_token_ids": ids, "max_tokens": 8, "ignore_eos": True}
            )
            by_text = await client.post("/v1/generate", json=GREEDY)
        assert by_ids.status_code == 200
        assert by_ids.json()["token_ids"] == by_text.json()["token_ids"]
        assert by_ids.json()["prompt_tokens"] == len(ids)

    async def test_server_defaults_fill_omitted_sampling_fields(
        self, backend: InferenceBackend
    ) -> None:
        """An omitted max_tokens must mean the config's value, not some API-local default."""
        async with serve(app_for(backend, sampling={"max_tokens": 5})) as client:
            response = await client.post("/v1/generate", json={"prompt": "Hi", "ignore_eos": True})
        assert response.json()["completion_tokens"] == 5

    def test_repetition_penalty_falls_back_to_the_server_default(self) -> None:
        defaults = SamplingConfig(repetition_penalty=1.2)
        assert GenerateRequest(prompt="a").sampling_params(defaults).repetition_penalty == 1.2
        explicit = GenerateRequest(prompt="a", repetition_penalty=1.0)
        assert explicit.sampling_params(defaults).repetition_penalty == 1.0


class TestStreaming:
    async def test_frames_are_ordered_and_terminated(self, backend: InferenceBackend) -> None:
        """Tokens arrive with contiguous indices, then one finish frame, then [DONE].

        A client reassembles text by appending frames; a gap or reordering
        would corrupt output silently, and a missing terminator would leave
        it waiting for a token that never comes.
        """
        async with serve(app_for(backend)) as client:
            response = await client.post("/v1/generate", json={**GREEDY, "stream": True})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = parse_sse(response.text)
        events = [e for e, _ in frames]
        assert events == ["token"] * 8 + ["finish", "message"]
        assert frames[-1][1] == "[DONE]"

        tokens = token_frames(frames)
        assert [t["index"] for t in tokens] == list(range(8))
        offsets = [t["t"] for t in tokens]
        assert offsets == sorted(offsets) and offsets[0] > 0
        assert [t["finish_reason"] for t in tokens] == [None] * 7 + ["length"]

        finish = json.loads(frames[-2][1])
        assert finish["finish_reason"] == "length"
        assert finish["completion_tokens"] == 8

    async def test_stream_text_matches_non_streaming_for_greedy(
        self, backend: InferenceBackend
    ) -> None:
        """Streaming is a delivery choice; it must not change what is generated."""
        async with serve(app_for(backend)) as client:
            plain = (await client.post("/v1/generate", json=GREEDY)).json()
            streamed = await client.post("/v1/generate/stream", json=GREEDY)
        tokens = token_frames(parse_sse(streamed.text))
        assert "".join(t["text"] for t in tokens) == plain["text"]
        assert [t["token_id"] for t in tokens] == plain["token_ids"]


class TestValidation:
    async def test_prompt_and_ids_are_mutually_exclusive(self, torch_backend: Any) -> None:
        async with serve(app_for(torch_backend)) as client:
            both = await client.post("/v1/generate", json={"prompt": "a", "prompt_token_ids": [1]})
            neither = await client.post("/v1/generate", json={"max_tokens": 3})
        assert both.status_code == neither.status_code == 422

    async def test_unknown_fields_are_rejected(self, torch_backend: Any) -> None:
        """A misspelt knob must fail loudly, not silently fall back to the default."""
        async with serve(app_for(torch_backend)) as client:
            response = await client.post("/v1/generate", json={"prompt": "a", "max_token": 3})
        assert response.status_code == 422

    async def test_out_of_vocab_ids_are_refused_before_the_engine(self, torch_backend: Any) -> None:
        """A bad id would crash the shared forward pass and fail every co-batched request."""
        async with serve(app_for(torch_backend)) as client:
            response = await client.post("/v1/generate", json={"prompt_token_ids": [10**9]})
        assert response.status_code == 400

    async def test_prompt_longer_than_context_is_a_client_error(self, torch_backend: Any) -> None:
        async with serve(app_for(torch_backend)) as client:
            response = await client.post("/v1/generate", json={"prompt_token_ids": [5] * 300})
        assert response.status_code == 400
        assert "max_model_len" in response.json()["detail"]


class TestHealth:
    async def test_health_and_ready(self, torch_backend: Any) -> None:
        async with serve(app_for(torch_backend)) as client:
            health = await client.get("/health")
            ready = await client.get("/ready")
        assert health.status_code == 200 and health.json() == {"status": "ok"}
        assert ready.status_code == 200 and ready.json()["ready"] is True
        assert ready.json()["backend"] == "torch"

    async def test_not_ready_until_the_lifespan_has_loaded_the_model(
        self, torch_backend: Any
    ) -> None:
        """/ready gates traffic while weights load; /health must stay up meanwhile."""
        import httpx

        app = app_for(torch_backend)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/ready")).status_code == 503
            assert (await client.post("/v1/generate", json=GREEDY)).status_code == 503


class TestMetrics:
    async def test_exposition_has_every_series_and_counts_requests(
        self, backend: InferenceBackend
    ) -> None:
        """The dashboard is built from these names; renaming one breaks a panel silently."""
        async with serve(app_for(backend)) as client:
            await client.post("/v1/generate", json=GREEDY)
            await client.post("/v1/generate", json={**GREEDY, "stream": True})
            text = (await client.get("/metrics")).text

        for name in [
            "inferboost_request_ttft_seconds_bucket",
            "inferboost_request_tpot_seconds_bucket",
            "inferboost_request_e2e_seconds_bucket",
            "inferboost_request_queue_seconds_bucket",
            "inferboost_inter_token_latency_seconds_bucket",
            "inferboost_requests_total",
            "inferboost_requests_rejected_total",
            "inferboost_prompt_tokens_total",
            "inferboost_generation_tokens_total",
            "inferboost_queue_depth",
            "inferboost_running_sequences",
            "inferboost_inflight_requests",
        ]:
            assert name in text, name

        samples = _samples(text)
        assert samples['inferboost_requests_total{finish_reason="length",status="200"}'] == 2
        assert samples["inferboost_generation_tokens_total"] == 16
        assert samples["inferboost_request_ttft_seconds_count"] == 2
        assert samples["inferboost_request_tpot_seconds_count"] == 2
        assert samples["inferboost_inter_token_latency_seconds_count"] == 14
        assert samples["inferboost_inflight_requests"] == 0

    async def test_kv_slots_are_reported_only_where_a_cache_exists(
        self, backend: InferenceBackend
    ) -> None:
        """The HF baseline has no slot cache; a flat zero would read as "cache empty"."""
        async with serve(app_for(backend)) as client:
            samples = _samples((await client.get("/metrics")).text)
        if backend.name == "torch":
            assert samples["inferboost_kv_cache_slots_total"] == 8
            assert samples["inferboost_kv_cache_slots_free"] == 8
            assert samples["inferboost_kv_cache_slots_used"] == 0
            assert samples["inferboost_request_queue_seconds_count"] == 0
        else:
            assert not any(k.startswith("inferboost_kv_cache") for k in samples)

    async def test_each_app_has_its_own_registry(self, torch_backend: Any) -> None:
        """Counters from one app must not leak into another in the same process."""
        async with serve(app_for(torch_backend)) as client:
            await client.post("/v1/generate", json=GREEDY)
        async with serve(app_for(torch_backend)) as client:
            samples = _samples((await client.get("/metrics")).text)
        assert samples["inferboost_generation_tokens_total"] == 0

    async def test_metrics_can_be_disabled(self, torch_backend: Any) -> None:
        app = app_for(torch_backend, observability={"metrics_enabled": False})
        async with serve(app) as client:
            assert (await client.get("/metrics")).status_code == 404


class TestTraces:
    async def test_one_trace_line_per_request(self, torch_backend: Any, tmp_path: Any) -> None:
        """Traces explain a p99 after the fact, so every finished request must leave one."""
        config = serving_config("torch", observability={"trace_enabled": True}).model_copy(
            update={"results_dir": str(tmp_path)}
        )
        app = create_app(config, backend=torch_backend)
        async with serve(app) as client:
            await client.post("/v1/generate", json=GREEDY)
            await client.post("/v1/generate", json={**GREEDY, "stream": True})
        (trace,) = (tmp_path / "traces").glob("serve-*.jsonl")
        records = [json.loads(line) for line in trace.read_text().splitlines()]
        assert [r["stream"] for r in records] == [False, True]
        assert all(r["status"] == 200 and r["output_tokens"] == 8 for r in records)
        assert all(r["ttft_s"] > 0 for r in records)


def _samples(text: str) -> dict[str, float]:
    samples: dict[str, float] = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, _, value = line.rpartition(" ")
            samples[name] = float(value)
    return samples
