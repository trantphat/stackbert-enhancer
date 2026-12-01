"""Run provenance helpers."""

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import torch
import transformers

from stackbert_enhancer import __version__

_PACKAGE_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = Path(os.environ.get("STACKBERT_REPO_ROOT", _PACKAGE_ROOT))
if not (REPO_ROOT / "requirements.lock").is_file():
    REPO_ROOT = Path.cwd()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_hashes(
    path: Path,
    exclude: tuple[str, ...] = (),
) -> dict[str, str]:
    """Return SHA-256 values for every file under a directory."""
    excluded = set(exclude)
    return {
        str(file.relative_to(path)): file_sha256(file)
        for file in sorted(path.rglob("*"))
        if file.is_file() and str(file.relative_to(path)) not in excluded
    }


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_dirty() -> bool | None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return bool(result.stdout.strip())


def lock_sha256() -> str | None:
    path = REPO_ROOT / "requirements.lock"
    return file_sha256(path) if path.is_file() else None


def _looks_like_model_id(value: str) -> bool:
    parts = value.split("/")
    return (
        len(parts) == 2
        and all(parts)
        and not value.startswith((".", "/"))
        and not any(part in {".", ".."} for part in parts)
    )


def _input_record(key: str, value) -> dict | None:
    if key == "model_path" and isinstance(value, str):
        if not Path(value).exists() and _looks_like_model_id(value):
            return {"model_id": value}
    return _path_record(value)


def _path_record(
    value,
    exclude: tuple[str, ...] = (),
) -> dict | None:
    if value is None:
        return None
    path = Path(value)
    if not path.exists():
        return {"path": str(path), "missing": True}
    if path.is_dir():
        return {"path": str(path), "sha256": directory_hashes(path, exclude)}
    return {"path": str(path), "sha256": file_sha256(path)}


def build_manifest(
    run_id: str,
    command: str,
    argv: list[str],
    inputs: dict | None = None,
    seeds: dict | None = None,
    config: dict | None = None,
    selected_epoch: int | None = None,
    metrics: dict | None = None,
    checkpoints: dict | None = None,
) -> dict:
    """Build the canonical manifest for one run."""
    return {
        "run_id": run_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "command": command,
        "argv": list(argv),
        "commit": git_commit(),
        "dirty": git_dirty(),
        "lock_sha256": lock_sha256(),
        "package_version": __version__,
        "python_version": os.sys.version.split()[0],
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "inputs": {
            key: _input_record(key, value)
            for key, value in (inputs or {}).items()
        },
        "seeds": dict(seeds or {}),
        "config": dict(config or {}),
        "selected_epoch": selected_epoch,
        "metrics": dict(metrics or {}),
        "checkpoints": {
            key: _path_record(value, exclude=("manifest.json",))
            for key, value in (checkpoints or {}).items()
        },
    }


def write_manifest(path: Path, manifest: dict) -> None:
    """Write a manifest atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
