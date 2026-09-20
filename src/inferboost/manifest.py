"""Run provenance.

Every benchmark run writes a :class:`RunManifest` next to its results. A
result without a manifest is discarded by the report generator, because a
latency number is meaningless without knowing the GPU, the dtype it actually
resolved to, and whether the tree was dirty when it was produced.

The manifest is also what makes cross-run comparison safe: :func:`comparable`
refuses to line up two runs measured on different hardware.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from inferboost.config import AppConfig
from inferboost.device import DeviceCapabilities

# Recorded when present. Absence is itself information (no vllm on the laptop),
# so a missing package is stored as None rather than omitted.
_TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "tokenizers",
    "accelerate",
    "numpy",
    "vllm",
    "tensorrt-llm",
)


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path(__file__).resolve().parent,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def new_run_id(prefix: str = "run") -> str:
    """A sortable, unique run identifier: ``run-20260920-004512-1a2b3c``."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:6]}"


@dataclass(frozen=True)
class GitInfo:
    sha: str | None
    branch: str | None
    dirty: bool
    describe: str | None = None

    @classmethod
    def collect(cls) -> GitInfo:
        sha = _git("rev-parse", "HEAD")
        branch = _git("rev-parse", "--abbrev-ref", "HEAD")
        status = _git("status", "--porcelain")
        return cls(
            sha=sha,
            branch=branch,
            # A failed status call must not be reported as a clean tree; that
            # would let an unreproducible run masquerade as a reproducible one.
            dirty=bool(status) if status is not None else True,
            describe=_git("describe", "--tags", "--always", "--dirty"),
        )


@dataclass(frozen=True)
class HardwareInfo:
    device_kind: str
    device_name: str
    total_memory_bytes: int | None
    compute_capability: str | None
    cuda_version: str | None
    driver_version: str | None
    hostname: str
    platform: str
    cpu_count: int | None

    @classmethod
    def collect(cls, caps: DeviceCapabilities) -> HardwareInfo:
        cc = (
            f"{caps.compute_capability[0]}.{caps.compute_capability[1]}"
            if caps.compute_capability
            else None
        )
        return cls(
            device_kind=caps.kind,
            device_name=caps.name,
            total_memory_bytes=caps.total_memory_bytes,
            compute_capability=cc,
            cuda_version=caps.driver_version,
            driver_version=caps.driver_version,
            hostname=socket.gethostname(),
            platform=platform.platform(),
            cpu_count=os.cpu_count(),
        )

    @property
    def fingerprint(self) -> str:
        """Identity used to decide whether two runs may be compared."""
        return f"{self.device_kind}:{self.device_name}"


@dataclass(frozen=True)
class RunManifest:
    run_id: str
    created_at: str
    label: str
    config: dict[str, Any]
    git: GitInfo
    hardware: HardwareInfo
    packages: dict[str, str | None]
    python_version: str
    resolved_dtype: str | None = None
    baseline_run_id: str | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def collect(
        cls,
        config: AppConfig,
        caps: DeviceCapabilities,
        *,
        label: str,
        run_id: str | None = None,
        resolved_dtype: str | None = None,
        baseline_run_id: str | None = None,
        notes: str = "",
        extra: dict[str, Any] | None = None,
    ) -> RunManifest:
        return cls(
            run_id=run_id or new_run_id(),
            created_at=datetime.now(UTC).isoformat(),
            label=label,
            config=config.to_dict(),
            git=GitInfo.collect(),
            hardware=HardwareInfo.collect(caps),
            packages={name: _package_version(name) for name in _TRACKED_PACKAGES},
            python_version=platform.python_version(),
            resolved_dtype=resolved_dtype,
            baseline_run_id=baseline_run_id,
            notes=notes,
            extra=extra or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        target = path / "manifest.json"
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> RunManifest:
        p = Path(path)
        if p.is_dir():
            p = p / "manifest.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            run_id=data["run_id"],
            created_at=data["created_at"],
            label=data["label"],
            config=data["config"],
            git=GitInfo(**data["git"]),
            hardware=HardwareInfo(**data["hardware"]),
            packages=data["packages"],
            python_version=data["python_version"],
            resolved_dtype=data.get("resolved_dtype"),
            baseline_run_id=data.get("baseline_run_id"),
            notes=data.get("notes", ""),
            extra=data.get("extra", {}),
        )

    def summary_line(self) -> str:
        sha = (self.git.sha or "unknown")[:8]
        dirty = "+dirty" if self.git.dirty else ""
        return (
            f"{self.run_id} [{self.label}] {self.hardware.fingerprint} "
            f"dtype={self.resolved_dtype or 'n/a'} git={sha}{dirty}"
        )


class IncomparableRunsError(RuntimeError):
    """Raised when two runs cannot be honestly compared."""


def comparable(a: RunManifest, b: RunManifest, *, strict: bool = True) -> bool:
    """Whether two runs were measured on the same hardware.

    Comparing a T4 run against an A100 run produces a number that looks like a
    speedup and is not one. With ``strict`` the mismatch raises, so a report
    cannot accidentally publish it.
    """
    same = a.hardware.fingerprint == b.hardware.fingerprint
    if not same and strict:
        raise IncomparableRunsError(
            f"cannot compare {a.run_id} ({a.hardware.fingerprint}) "
            f"with {b.run_id} ({b.hardware.fingerprint}): different hardware"
        )
    return same
