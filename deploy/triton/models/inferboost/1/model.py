"""Triton Python backend wrapping the InferenceBoost torch engine (M10).

Triton loads this file; the package tests only parse it. `triton_python_backend_utils`
is provided by the Triton container, not by `inferboost`.
"""

from __future__ import annotations

import json
import os
from typing import Any


class TritonPythonModel:
    def initialize(self, args: dict[str, str]) -> None:
        import triton_python_backend_utils as pb_utils
        from inferboost.config import load_config
        from inferboost.engine.engine import LLMEngine
        from inferboost.models.loader import load_model

        self._pb = pb_utils
        layers = os.environ.get("INFERBOOST_TRITON_CONFIGS", "base,torch").split(",")
        self.config = load_config(*[layer.strip() for layer in layers if layer.strip()])
        self.engine = LLMEngine(self.config, load_model(self.config))
        self._max_tokens_default = int(self.config.sampling.max_tokens)

    def execute(self, requests: list[Any]) -> list[Any]:
        from inferboost.types import GenerationRequest, SamplingParams

        responses = []
        pb_utils = self._pb
        for request in requests:
            prompt = pb_utils.get_input_tensor_by_name(request, "prompt").as_numpy()[0]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            max_tokens_in = pb_utils.get_input_tensor_by_name(request, "max_tokens")
            max_tokens = (
                int(max_tokens_in.as_numpy()[0])
                if max_tokens_in is not None
                else self._max_tokens_default
            )
            streams = self.engine.generate_sync(
                [GenerationRequest(prompt=str(prompt), sampling=SamplingParams(max_tokens=max_tokens))]
            )
            events = next(iter(streams.values()))
            text = "".join(e.text for e in events)
            tensor = pb_utils.Tensor.from_npy_object("text", json.dumps(text))
            responses.append(pb_utils.InferenceResponse(output_tensors=[tensor]))
        return responses

    def finalize(self) -> None:
        self.engine.fail_all()
