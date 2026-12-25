"""Layered configuration.

Resolution order, lowest priority first:

1. the defaults declared on the models below,
2. any number of YAML files named on the command line,
3. ``INFERBOOST_*`` environment variables.

Environment variables win because they are how a SLURM script or a Colab cell
overrides one knob without editing a tracked file. Nested fields use a double
underscore: ``INFERBOOST_MODEL__DTYPE=float16``.

A run is always described by one fully resolved :class:`AppConfig`. Nothing
downstream reads loose CLI flags, which is what lets :mod:`inferboost.manifest`
record the complete state of a benchmark in one object.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from inferboost.device import DeviceKind, DtypeName

CacheKind = Literal["contiguous", "paged"]
QuantMode = Literal["none", "int8", "int4"]
BackendName = Literal["hf", "torch", "vllm", "trt"]


def repo_root() -> Path:
    """Locate the repository root so config names resolve without absolute paths."""
    env = os.environ.get("INFERBOOST_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    # src/inferboost/config.py -> src/inferboost -> src -> repo root
    return Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    return repo_root() / "configs"


class StrictModel(BaseModel):
    """Base for config sections.

    ``extra="forbid"`` is deliberate: a typo in a YAML key would otherwise be
    silently ignored and produce a benchmark run that does not test what its
    filename claims.
    """

    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class ModelConfig(StrictModel):
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: str | None = None
    tokenizer: str | None = Field(default=None, description="Defaults to the model repo")
    dtype: DtypeName = "auto"
    trust_remote_code: bool = False
    max_model_len: int = Field(default=2048, gt=0)
    cache_dir: str | None = None


class CacheConfig(StrictModel):
    kind: CacheKind = "contiguous"
    block_size: int = Field(default=16, gt=0, description="Tokens per block; paged cache only")
    max_num_blocks: int | None = Field(default=None, gt=0)
    memory_fraction: float = Field(default=0.85, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_block_size(self) -> CacheConfig:
        if self.kind == "paged" and self.block_size & (self.block_size - 1):
            raise ValueError(
                f"paged cache block_size must be a power of two, got {self.block_size}"
            )
        return self


class SchedulerConfig(StrictModel):
    max_num_seqs: int = Field(
        default=32, gt=0, description="Sequences resident in the decode batch"
    )
    max_num_batched_tokens: int = Field(default=8192, gt=0)
    max_queue_size: int = Field(default=512, gt=0, description="Admission queue depth before 429")
    policy: Literal["fcfs"] = "fcfs"
    preemption: Literal["none", "recompute"] = "recompute"
    watermark: float = Field(
        default=0.01,
        ge=0.0,
        lt=1.0,
        description="Fraction of cache held back so a running sequence can always grow",
    )


class OptimConfig(StrictModel):
    compile: bool = False
    compile_mode: Literal["default", "reduce-overhead", "max-autotune"] = "default"
    compile_dynamic: bool = False
    quantization: QuantMode = "none"
    attention: Literal["auto", "math", "sdpa", "flash", "mem_efficient"] = "auto"
    batched_prefill: bool = False
    cuda_graphs: bool = False
    inplace_kv: bool = Field(
        default=False,
        description=(
            "Decode attends to the contiguous KV buffers directly instead of copying "
            "the running slots out and expanding grouped heads"
        ),
    )


class VLLMConfig(StrictModel):
    """Settings that apply only to the vLLM comparison backend."""

    tuned: bool = Field(
        default=False,
        description=(
            "False matches our engine's limits so the column isolates the serving stack; "
            "True keeps vLLM's own batching and caching defaults"
        ),
    )


class SamplingConfig(StrictModel):
    """Server-side defaults; individual requests may override each field."""

    max_tokens: int = Field(default=128, gt=0)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0, description="0 disables top-k")
    repetition_penalty: float = Field(default=1.0, gt=0.0, description="1.0 disables it")
    seed: int | None = None


class ServerConfig(StrictModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, gt=0, lt=65536)
    request_timeout_s: float = Field(default=300.0, gt=0)


class ObservabilityConfig(StrictModel):
    metrics_enabled: bool = True
    gpu_sample_interval_s: float = Field(default=0.5, gt=0)
    trace_enabled: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class AppConfig(BaseSettings):
    """The complete resolved state of a run."""

    model_config = SettingsConfigDict(
        env_prefix="INFERBOOST_",
        env_nested_delimiter="__",
        extra="forbid",
        protected_namespaces=(),
    )

    device: DeviceKind | Literal["auto"] = "auto"
    seed: int = 0
    backend: BackendName = "torch"
    results_dir: str = "results"

    model: ModelConfig = Field(default_factory=ModelConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    optim: OptimConfig = Field(default_factory=OptimConfig)
    vllm: VLLMConfig = Field(default_factory=VLLMConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Default pydantic-settings order puts init first, which would make
        # YAML beat the environment. Invert it: env, then .env file, then the
        # YAML-derived init values.
        return (env_settings, dotenv_settings, init_settings)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` into ``base``, returning a new dict.

    Nested dicts merge key by key; every other type is replaced outright, so a
    list in a later layer fully replaces the earlier one rather than appending.
    """
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        existing = result.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            result[key] = deep_merge(existing, value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolve_config_path(source: str | Path, category: str | None = None) -> Path:
    """Turn a config reference into a path.

    Accepts a real path, or a bare name like ``fp16`` resolved against
    ``configs/<category>/``, so experiment files can refer to engine configs
    by name without hardcoding a layout.
    """
    path = Path(source)
    if path.suffix in {".yaml", ".yml"} and path.exists():
        return path.resolve()

    candidates: list[Path] = []
    if category:
        candidates += [
            config_dir() / category / f"{path.stem}.yaml",
            config_dir() / category / f"{path.stem}.yml",
        ]
    candidates += [config_dir() / f"{path.stem}.yaml", path]

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"config {source!r} not found; looked in: {searched}")


def load_yaml(path: str | Path, category: str | None = None) -> dict[str, Any]:
    resolved = resolve_config_path(path, category)
    with resolved.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise TypeError(f"{resolved} must contain a YAML mapping, got {type(data).__name__}")
    return data


def load_config(
    *sources: str | Path,
    overrides: dict[str, Any] | None = None,
    category: str | None = "engine",
) -> AppConfig:
    """Build an :class:`AppConfig` from YAML layers plus environment variables.

    Later sources win over earlier ones; ``overrides`` (typically from CLI
    flags) wins over all YAML; environment variables win over everything.
    """
    merged: dict[str, Any] = {}
    for source in sources:
        merged = deep_merge(merged, load_yaml(source, category))
    if overrides:
        merged = deep_merge(merged, overrides)
    return AppConfig(**merged)
