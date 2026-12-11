"""Reproducibility manifests for scientific exports and model checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from typing import Any, Optional

import soundfile as sf


APP_VERSION = "1.2.0"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: str, text: str) -> None:
    """Replace a text artifact atomically using a temporary file in its directory."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=directory
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as destination:
            destination.write(text)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary_path, path)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: str, value: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )


def build_run_manifest(
    *,
    input_audio_path: Optional[str] = None,
    input_audio_sha256: Optional[str] = None,
    sample_rate: Optional[int] = None,
    dsp_parameters: Optional[dict[str, Any]] = None,
    detector_parameters: Optional[dict[str, Any]] = None,
    hydrophone_sensitivity_db: Optional[float] = None,
    hydrophone_sensitivity_dbv_re_1uPa: Optional[float] = None,
    model_checkpoint_path: Optional[str] = None,
    training_seed: Optional[int] = None,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Create a JSON-ready provenance record without inventing unavailable values."""
    if input_audio_sha256 is not None and not _SHA256_RE.fullmatch(input_audio_sha256):
        raise ValueError("input_audio_sha256 must be a 64-character hexadecimal SHA-256.")
    if sample_rate is not None and sample_rate <= 0:
        raise ValueError("sample_rate must be positive when provided.")

    audio = None
    if input_audio_path or input_audio_sha256:
        audio = {
            "path": os.path.realpath(input_audio_path) if input_audio_path else None,
            "sha256": (
                input_audio_sha256.lower()
                if input_audio_sha256
                else (
                    sha256_file(input_audio_path)
                    if input_audio_path and os.path.isfile(input_audio_path)
                    else None
                )
            ),
            "sample_rate": sample_rate,
        }
        if input_audio_path and os.path.isfile(input_audio_path) and sample_rate is None:
            audio["sample_rate"] = int(sf.info(input_audio_path).samplerate)

    checkpoint = None
    if model_checkpoint_path:
        checkpoint = {
            "path": os.path.realpath(model_checkpoint_path),
            "sha256": (
                sha256_file(model_checkpoint_path)
                if os.path.isfile(model_checkpoint_path)
                else None
            ),
        }

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None

    manifest = {
        "schema_version": 1,
        "app_version": APP_VERSION,
        "git_commit": commit or None,
        "input_audio": audio,
        "dsp_parameters": dsp_parameters or {},
        "detector_parameters": detector_parameters or {},
        "hydrophone_sensitivity_db_re_1uPa": hydrophone_sensitivity_db,
        "hydrophone_sensitivity_dbv_re_1uPa": hydrophone_sensitivity_dbv_re_1uPa,
        "model_checkpoint": checkpoint,
        "training_seed": training_seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        manifest["extra"] = extra
    return manifest


def write_run_manifest(
    output_path: str,
    *,
    input_audio_path: Optional[str] = None,
    input_audio_sha256: Optional[str] = None,
    sample_rate: Optional[int] = None,
    dsp_parameters: Optional[dict[str, Any]] = None,
    detector_parameters: Optional[dict[str, Any]] = None,
    hydrophone_sensitivity_db: Optional[float] = None,
    hydrophone_sensitivity_dbv_re_1uPa: Optional[float] = None,
    model_checkpoint_path: Optional[str] = None,
    training_seed: Optional[int] = None,
    extra: Optional[dict[str, Any]] = None,
) -> str:
    """Write a sidecar manifest next to an output file and return its path."""
    manifest_path = f"{output_path}.run_manifest.json"
    manifest = build_run_manifest(
        input_audio_path=input_audio_path,
        input_audio_sha256=input_audio_sha256,
        sample_rate=sample_rate,
        dsp_parameters=dsp_parameters,
        detector_parameters=detector_parameters,
        hydrophone_sensitivity_db=hydrophone_sensitivity_db,
        hydrophone_sensitivity_dbv_re_1uPa=hydrophone_sensitivity_dbv_re_1uPa,
        model_checkpoint_path=model_checkpoint_path,
        training_seed=training_seed,
        extra=extra,
    )
    atomic_write_json(manifest_path, manifest)
    return manifest_path


def write_manifest_record(
    manifest: dict[str, Any], manifest_root: str = os.path.join("runs", "manifests")
) -> str:
    """Persist an in-memory export manifest in a unique, retrievable directory."""
    import uuid

    manifest_id = uuid.uuid4().hex
    manifest_dir = os.path.join(manifest_root, manifest_id)
    os.makedirs(manifest_dir, exist_ok=False)
    atomic_write_json(os.path.join(manifest_dir, "run_manifest.json"), manifest)
    return manifest_id
