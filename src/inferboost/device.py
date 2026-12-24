"""Device and dtype capability detection.

This is the single place in the codebase that is allowed to branch on which
accelerator is present. Everything else asks for a :class:`DeviceCapabilities`
and reads the flags off it. Keeping that rule means the engine can be developed
on an Apple Silicon laptop and run unchanged on a CUDA box, and it makes the
"why did this run in fp32?" question answerable from a single function.
"""

from __future__ import annotations

import contextlib
import logging
import platform
from dataclasses import dataclass, field
from typing import Literal

import torch

logger = logging.getLogger(__name__)

DeviceKind = Literal["cuda", "mps", "cpu"]
DtypeName = Literal["auto", "float32", "float16", "bfloat16"]

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

_NAME_BY_DTYPE: dict[torch.dtype, str] = {v: k for k, v in _DTYPE_BY_NAME.items()}


@dataclass(frozen=True)
class DeviceCapabilities:
    """What the current machine can actually do.

    ``supports_*`` flags describe *useful* support, not merely whether a cast
    will succeed. CPU tensors accept ``float16`` but compute through it at a
    crawl, so ``supports_fp16`` is False there on purpose: it makes ``auto``
    dtype resolution pick something sensible without extra branching upstream.
    """

    kind: DeviceKind
    torch_device: str
    name: str
    supports_fp16: bool
    supports_bf16: bool
    supports_pinned_memory: bool
    supports_cuda_graphs: bool
    total_memory_bytes: int | None = None
    compute_capability: tuple[int, int] | None = None
    driver_version: str | None = None
    attention_backends: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_accelerator(self) -> bool:
        return self.kind != "cpu"

    @property
    def total_memory_gib(self) -> float | None:
        if self.total_memory_bytes is None:
            return None
        return self.total_memory_bytes / (1024**3)

    def preferred_dtype(self) -> torch.dtype:
        """The dtype ``auto`` resolves to on this device."""
        if self.supports_bf16:
            return torch.bfloat16
        if self.supports_fp16:
            return torch.float16
        return torch.float32

    def describe(self) -> str:
        parts = [f"{self.kind}:{self.name}"]
        if self.total_memory_gib is not None:
            parts.append(f"{self.total_memory_gib:.1f}GiB")
        if self.compute_capability is not None:
            parts.append(f"sm_{self.compute_capability[0]}{self.compute_capability[1]}")
        dtypes = [n for n, ok in (("bf16", self.supports_bf16), ("fp16", self.supports_fp16)) if ok]
        parts.append("dtypes=" + (",".join(dtypes) if dtypes else "fp32-only"))
        return " ".join(parts)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"DeviceCapabilities({self.describe()})"


def _cuda_capabilities(index: int) -> DeviceCapabilities:
    props = torch.cuda.get_device_properties(index)
    capability = (props.major, props.minor)

    # bf16 needs Ampere (sm_80) or newer. Turing T4s (sm_75) on Colab's free
    # tier will silently emulate it at terrible speed, so we report False and
    # let dtype resolution fall back to fp16.
    supports_bf16 = capability >= (8, 0) and torch.cuda.is_bf16_supported()

    backends = ["math", "sdpa"]
    if capability >= (8, 0):
        backends.append("flash")
    if capability >= (7, 5):
        backends.append("mem_efficient")

    driver = None
    with contextlib.suppress(AttributeError):  # pragma: no cover - depends on CUDA build
        driver = torch.version.cuda

    return DeviceCapabilities(
        kind="cuda",
        torch_device=f"cuda:{index}",
        name=props.name,
        supports_fp16=True,
        supports_bf16=supports_bf16,
        supports_pinned_memory=True,
        supports_cuda_graphs=True,
        total_memory_bytes=props.total_memory,
        compute_capability=capability,
        driver_version=driver,
        attention_backends=tuple(backends),
    )


def _mps_capabilities() -> DeviceCapabilities:
    # MPS runs fp16 natively. bf16 support exists in recent PyTorch but a
    # number of ops still fall back to fp32 on the CPU, which turns a dtype
    # experiment into a measurement of host round trips. Treat it as absent.
    return DeviceCapabilities(
        kind="mps",
        torch_device="mps",
        name=f"Apple {platform.machine()} GPU",
        supports_fp16=True,
        supports_bf16=False,
        supports_pinned_memory=False,
        supports_cuda_graphs=False,
        attention_backends=("math", "sdpa"),
    )


def _cpu_capabilities() -> DeviceCapabilities:
    return DeviceCapabilities(
        kind="cpu",
        torch_device="cpu",
        name=platform.processor() or platform.machine() or "cpu",
        supports_fp16=False,
        supports_bf16=False,
        supports_pinned_memory=False,
        supports_cuda_graphs=False,
        attention_backends=("math", "sdpa"),
    )


def detect(preference: DeviceKind | Literal["auto"] = "auto") -> DeviceCapabilities:
    """Detect the device to run on.

    ``preference`` of ``"auto"`` picks the fastest available accelerator. An
    explicit kind is honoured when available and falls back to CPU with a
    warning when not, so a config written for a GPU box still runs on a laptop.
    """
    cuda_available = torch.cuda.is_available()
    mps_available = torch.backends.mps.is_available()

    if preference == "auto":
        if cuda_available:
            return _cuda_capabilities(torch.cuda.current_device())
        if mps_available:
            return _mps_capabilities()
        return _cpu_capabilities()

    if preference == "cuda":
        if cuda_available:
            return _cuda_capabilities(torch.cuda.current_device())
        logger.warning("device=cuda requested but no CUDA device is visible; using cpu")
        return _cpu_capabilities()

    if preference == "mps":
        if mps_available:
            return _mps_capabilities()
        logger.warning("device=mps requested but MPS is unavailable; using cpu")
        return _cpu_capabilities()

    return _cpu_capabilities()


def resolve_dtype(requested: DtypeName, caps: DeviceCapabilities) -> torch.dtype:
    """Turn a configured dtype name into a dtype this device can actually use.

    Downgrades are logged rather than raised: a benchmark that silently refuses
    to start on Colab is worse than one that runs in fp16 and says so. The
    manifest records the resolved dtype, so the report never misattributes a
    result to a precision that was not used.
    """
    if requested == "auto":
        return caps.preferred_dtype()

    dtype = _DTYPE_BY_NAME[requested]

    if dtype is torch.bfloat16 and not caps.supports_bf16:
        fallback = torch.float16 if caps.supports_fp16 else torch.float32
        logger.warning(
            "bfloat16 is not usable on %s; falling back to %s",
            caps.describe(),
            _NAME_BY_DTYPE[fallback],
        )
        return fallback

    if dtype is torch.float16 and not caps.supports_fp16:
        logger.warning("float16 is not usable on %s; falling back to float32", caps.describe())
        return torch.float32

    return dtype


def dtype_name(dtype: torch.dtype) -> str:
    """Inverse of the dtype table, for manifests and log lines."""
    return _NAME_BY_DTYPE.get(dtype, str(dtype).removeprefix("torch."))


def snapshot_cuda_memory() -> dict[str, int] | None:
    """Allocator stats for the current CUDA device, or ``None`` without CUDA.

    ``allocated`` is live tensors; ``reserved`` includes the caching allocator's
    slack; ``max_allocated`` is the high-water mark since the last reset.
    Benchmark cells record this next to throughput so a KV/quant change is
    judged on memory, not only tokens/s.

    Those three only see *this* process. ``device_used_bytes`` is the driver's
    view of the whole GPU, so it also covers vLLM, whose engine lives in a child
    process. It is the only field comparable across serving stacks.
    """
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    return {
        "device_used_bytes": int(total - free),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }


def synchronize(caps: DeviceCapabilities) -> None:
    """Block until queued accelerator work is done.

    Every latency measurement must call this before stopping its timer.
    CUDA and MPS both dispatch asynchronously, so without it the harness
    measures how fast Python can enqueue kernels.
    """
    if caps.kind == "cuda":
        torch.cuda.synchronize()
    elif caps.kind == "mps":
        torch.mps.synchronize()


def seed_everything(seed: int) -> None:
    """Seed the RNGs that affect generation, for reproducible sampling."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
