"""Unified RSG §12 run-manifest schema, provenance capture, and validation helpers."""

from __future__ import annotations

import os
import platform
import socket
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal, TypeAlias, TypedDict

from sinitic.data.io import file_hash, write_json
from sinitic.methods.clts_distance import CltsCatalogMetadata, clts_catalog_metadata

# Current schema version for run-manifest.json artifacts.
MANIFEST_SCHEMA_VERSION: int = 1
# Canonical filename emitted inside every run output directory.
MANIFEST_FILENAME: str = "run-manifest.json"
# Key dependencies recorded in every manifest environment section.
DEFAULT_TRACKED_PACKAGES: tuple[str, ...] = (
    "pyclts",
    "torch",
    "lingpy",
    "numpy",
    "lingrex",
    "sinopy",
)
# Documented execution lifecycle states per RSG §12.
RunStatus: TypeAlias = Literal["pending", "running", "completed", "failed"]
VALID_RUN_STATUSES: frozenset[str] = frozenset({"pending", "running", "completed", "failed"})

REQUIRED_MANIFEST_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "run_id",
        "method",
        "variant",
        "stage",
        "split",
        "status",
        "source_revision",
        "command",
        "settings",
        "seeds",
        "environment",
        "compute",
        "clts_catalog",
        "started_at_utc",
        "completed_at_utc",
        "elapsed_seconds",
        "input_sha256",
        "output_sha256",
        "artifacts",
    }
)


class SourceRevision(TypedDict):
    """Identify the git HEAD commit and working-tree cleanliness when available."""

    git_head: str | None
    dirty: bool | None


class EnvironmentInfo(TypedDict):
    """Record runtime interpreter, platform string, and pinned package versions."""

    python: str
    platform: str
    packages: dict[str, str | None]


class ComputeInfo(TypedDict):
    """Capture scheduler job identity and basic CPU/GPU hardware metadata."""

    pbs_job_id: str | None
    hostname: str
    cpu_count: int | None
    cuda_available: bool | None
    gpu_name: str | None


class RunManifest(TypedDict):
    """Unified RSG §12 provenance record written as ``run-manifest.json``."""

    schema_version: int
    run_id: str
    method: str
    variant: str
    stage: str
    split: str
    status: RunStatus
    source_revision: SourceRevision
    command: list[str]
    settings: dict[str, Any]
    seeds: dict[str, int | None]
    environment: EnvironmentInfo
    compute: ComputeInfo
    clts_catalog: CltsCatalogMetadata | None
    started_at_utc: str
    completed_at_utc: str
    elapsed_seconds: float
    input_sha256: dict[str, str]
    output_sha256: dict[str, str]
    artifacts: dict[str, str]


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted in ISO 8601 with trailing ``Z``."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def git_source_revision(repo_root: Path | None = None) -> SourceRevision:
    """Inspect git HEAD and dirty status, returning unknown nulls outside a git checkout."""
    cwd = repo_root or Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {"git_head": None, "dirty": None}
    return {"git_head": head or None, "dirty": bool(status)}


def collect_environment(
    packages: Sequence[str] = DEFAULT_TRACKED_PACKAGES,
) -> EnvironmentInfo:
    """Capture Python version, platform summary, and installed versions for tracked packages."""
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
    }


def collect_compute() -> ComputeInfo:
    """Capture PBS job identity, host, CPU count, and GPU summary if torch is loaded."""
    cuda_available: bool | None = None
    gpu_name: str | None = None
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            cuda_available = bool(torch_mod.cuda.is_available())
            if cuda_available and torch_mod.cuda.device_count() > 0:
                gpu_name = str(torch_mod.cuda.get_device_name(0))
        except Exception:
            cuda_available = None
            gpu_name = None
    return {
        "pbs_job_id": os.environ.get("PBS_JOBID") or None,
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
    }


def safe_clts_catalog_metadata() -> CltsCatalogMetadata | None:
    """Return offline CLTS catalog metadata when the catalog path exists, else ``None``."""
    try:
        return clts_catalog_metadata()
    except (FileNotFoundError, OSError, ValueError):
        return None


def hash_files(
    paths: Mapping[str, Path | None], *, require_exists: bool = False
) -> dict[str, str]:
    """Compute SHA-256 digests for labeled file paths, skipping absent optional files."""
    digests: dict[str, str] = {}
    for label in sorted(paths):
        path = paths[label]
        if path is None:
            continue
        if not path.is_file():
            if require_exists:
                raise FileNotFoundError(f"Required manifest file not found ({label}): {path}")
            continue
        digests[label] = file_hash(path)
    return digests


def hash_directory_files(
    directory: Path, *, exclude: Sequence[str] = (MANIFEST_FILENAME,)
) -> dict[str, str]:
    """Hash every regular file beneath ``directory`` using sorted relative POSIX paths."""
    if not directory.is_dir():
        return {}
    excluded = set(exclude)
    digests: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(directory).as_posix()
        if path.name in excluded or rel in excluded:
            continue
        digests[rel] = file_hash(path)
    return digests


def build_run_manifest(
    *,
    run_id: str,
    method: str,
    variant: str,
    stage: str,
    split: str,
    status: RunStatus,
    command: Sequence[str],
    settings: Mapping[str, Any],
    seeds: Mapping[str, int | None],
    started_at_utc: str,
    completed_at_utc: str,
    elapsed_seconds: float,
    input_sha256: Mapping[str, str],
    output_sha256: Mapping[str, str],
    artifacts: Mapping[str, str],
    source_revision: SourceRevision | None = None,
    environment: EnvironmentInfo | None = None,
    compute: ComputeInfo | None = None,
    clts_catalog: CltsCatalogMetadata | None = None,
    include_clts_catalog: bool = True,
) -> RunManifest:
    """Assemble and validate a typed RSG §12 ``RunManifest`` record.

    Raises:
        ValueError: If ``status`` is invalid or ``elapsed_seconds`` is negative.
    """
    if status not in VALID_RUN_STATUSES:
        raise ValueError(f"Invalid manifest status: {status!r}")
    if elapsed_seconds < 0:
        raise ValueError(f"elapsed_seconds must be non-negative, got {elapsed_seconds}")
    resolved_clts = (
        clts_catalog
        if clts_catalog is not None
        else (safe_clts_catalog_metadata() if include_clts_catalog else None)
    )
    manifest: RunManifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "method": method,
        "variant": variant,
        "stage": stage,
        "split": split,
        "status": status,
        "source_revision": source_revision if source_revision is not None else git_source_revision(),
        "command": [str(part) for part in command],
        "settings": dict(settings),
        "seeds": dict(seeds),
        "environment": environment if environment is not None else collect_environment(),
        "compute": compute if compute is not None else collect_compute(),
        "clts_catalog": resolved_clts,
        "started_at_utc": started_at_utc,
        "completed_at_utc": completed_at_utc,
        "elapsed_seconds": round(float(elapsed_seconds), 6),
        "input_sha256": dict(sorted(input_sha256.items())),
        "output_sha256": dict(sorted(output_sha256.items())),
        "artifacts": dict(sorted(artifacts.items())),
    }
    validate_run_manifest(manifest)
    return manifest


def validate_run_manifest(manifest: Mapping[str, object]) -> None:
    """Validate that a manifest conforms to the required RSG §12 schema contract.

    Raises:
        ValueError: If required fields are missing or have invalid types or values.
    """
    missing = REQUIRED_MANIFEST_FIELDS - set(manifest.keys())
    if missing:
        raise ValueError(f"Run manifest missing required fields: {sorted(missing)}")
    schema_version = manifest["schema_version"]
    if type(schema_version) is not int or schema_version < 1:
        raise ValueError(f"Invalid manifest schema_version: {schema_version!r}")
    status = manifest["status"]
    if not isinstance(status, str) or status not in VALID_RUN_STATUSES:
        raise ValueError(f"Invalid manifest status: {status!r}")
    for key in ("run_id", "method", "variant", "stage", "split", "started_at_utc", "completed_at_utc"):
        if not isinstance(manifest[key], str) or not manifest[key]:
            raise ValueError(f"Manifest field {key!r} must be a non-empty string")
    if not isinstance(manifest["command"], list):
        raise ValueError("Manifest field 'command' must be a list of strings")
    elapsed = manifest["elapsed_seconds"]
    if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or elapsed < 0:
        raise ValueError(f"Invalid manifest elapsed_seconds: {elapsed!r}")
    for mapping_key in (
        "source_revision",
        "settings",
        "seeds",
        "environment",
        "compute",
        "input_sha256",
        "output_sha256",
        "artifacts",
    ):
        if not isinstance(manifest[mapping_key], Mapping):
            raise ValueError(f"Manifest field {mapping_key!r} must be a mapping")


def write_run_manifest(
    output_dir: Path,
    manifest: RunManifest,
    *,
    filename: str = MANIFEST_FILENAME,
) -> Path:
    """Validate and atomically publish ``run-manifest.json`` inside ``output_dir``."""
    validate_run_manifest(manifest)
    destination = output_dir / filename
    write_json(destination, manifest)
    return destination
