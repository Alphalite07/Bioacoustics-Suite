"""Deployment-level acoustic activity summary for multi-file projects.

The summary reads a bounded window from each indexed recording, runs the same
Python detectors used by the workbench, and reports one row per file plus
deployment totals. It never loads a whole file into memory.
"""

from __future__ import annotations

import csv
import io
import math
from typing import Any, Optional

import numpy as np

from . import project as project_store
from .dolphin import detect_dolphin_clicks, extract_whistle_contours
from .indices import compute_indices

DEFAULT_WINDOW_SEC = 10.0
MAX_WINDOW_SEC = 30.0


def _slice_metrics(
    mono: np.ndarray,
    sample_rate: int,
    *,
    window_sec: float,
) -> dict[str, Any]:
    """Click, buzz, whistle and soundscape metrics for one native-rate slice."""
    sr = int(sample_rate)
    clicks: list[dict[str, Any]] = []
    whistle_count = 0
    indices: dict[str, Any] = {}
    try:
        click_result = detect_dolphin_clicks(
            y=mono,
            sr=sr,
            highpass_hz=min(5000.0, max(100.0, sr / 4.0)),
            min_ici_ms=2.0,
            threshold_sigma=6.0,
            buzz_threshold_ms=12.0,
        )
        clicks = list(click_result.get("clicks") or [])
    except (ValueError, FloatingPointError):
        clicks = []
    buzz_count = sum(
        1
        for click in clicks
        if click.get("type") == "buzz_or_burst"
        or (click.get("ici_ms") is not None and float(click["ici_ms"]) <= 12.0)
    )
    whistle_fmax = min(30_000.0, max(500.0, sr / 2.0 * 0.95))
    try:
        whistle_result = extract_whistle_contours(
            y=mono,
            sr=sr,
            fmin_hz=min(2_000.0, whistle_fmax * 0.1),
            fmax_hz=whistle_fmax,
            snr_percentile=82.0,
        )
        whistle_count = int(whistle_result.get("whistle_count") or len(whistle_result.get("whistles") or []))
    except (ValueError, FloatingPointError):
        whistle_count = 0
    try:
        raw = compute_indices(mono, sr)
        indices = {"aci": raw.get("aci"), "ndsi": raw.get("ndsi")}
    except (ValueError, FloatingPointError):
        indices = {"aci": None, "ndsi": None}
    duration = len(mono) / float(max(1, sr))
    return {
        "duration_analyzed_sec": round(duration, 4),
        "click_count": len(clicks),
        "buzz_count": int(buzz_count),
        "whistle_count": int(whistle_count),
        "aci": indices.get("aci"),
        "ndsi": indices.get("ndsi"),
        "clicks_per_minute": round(len(clicks) * 60.0 / duration, 3) if duration > 0 else 0.0,
    }


def compute_project_summary(
    project_id: str,
    *,
    db_path: str = project_store.DEFAULT_PROJECT_DB,
    window_sec: float = DEFAULT_WINDOW_SEC,
) -> dict[str, Any]:
    """Return per-file activity metrics and deployment totals."""
    if not math.isfinite(window_sec) or window_sec <= 0:
        raise ValueError("window_sec must be finite and positive.")
    window = min(MAX_WINDOW_SEC, max(0.25, float(window_sec)))
    project = project_store.get_project(project_id, db_path=db_path)
    files = project_store.list_audio_files(project_id, db_path=db_path)
    if not files:
        raise ValueError("This project has no indexed WAV or FLAC audio files.")

    rows: list[dict[str, Any]] = []
    for order, record in enumerate(files, start=1):
        row: dict[str, Any] = {
            "order": order,
            "file_id": record["id"],
            "filename": record["filepath"],
            "start_timestamp_utc": record.get("start_timestamp_utc"),
            "duration_sec": round(float(record["duration_sec"]), 4),
            "sample_rate": int(record["sample_rate"]),
            "click_count": 0,
            "buzz_count": 0,
            "whistle_count": 0,
            "aci": None,
            "ndsi": None,
            "duration_analyzed_sec": 0.0,
            "clicks_per_minute": 0.0,
            "error": None,
        }
        if float(record["duration_sec"]) <= 0:
            row["error"] = "Empty recording."
            rows.append(row)
            continue
        duration = min(window, float(record["duration_sec"]))
        try:
            samples, sr = project_store.read_audio_slice(
                project_id,
                record["id"],
                0.0,
                duration,
                db_path=db_path,
            )
        except (KeyError, ValueError, OSError) as exc:
            row["error"] = str(exc)
            rows.append(row)
            continue
        array = np.asarray(samples, dtype=np.float32)
        mono = array if array.ndim == 1 else np.mean(array, axis=1)
        row.update(_slice_metrics(mono, sr, window_sec=duration))
        rows.append(row)

    analyzed = [row for row in rows if not row["error"]]
    totals = {
        "file_count": len(rows),
        "analyzed_file_count": len(analyzed),
        "total_duration_sec": round(sum(row["duration_sec"] for row in rows), 3),
        "click_count": sum(row["click_count"] for row in analyzed),
        "buzz_count": sum(row["buzz_count"] for row in analyzed),
        "whistle_count": sum(row["whistle_count"] for row in analyzed),
        "mean_aci": round(float(np.mean([r["aci"] for r in analyzed if r["aci"] is not None])), 6) if any(r["aci"] is not None for r in analyzed) else None,
        "mean_ndsi": round(float(np.mean([r["ndsi"] for r in analyzed if r["ndsi"] is not None])), 6) if any(r["ndsi"] is not None for r in analyzed) else None,
    }
    return {
        "project_id": project_id,
        "project_name": project["name"],
        "window_sec": window,
        "files": rows,
        "totals": totals,
    }


SUMMARY_CSV_COLUMNS = [
    "order",
    "file_id",
    "filename",
    "start_timestamp_utc",
    "duration_sec",
    "sample_rate",
    "duration_analyzed_sec",
    "click_count",
    "buzz_count",
    "whistle_count",
    "clicks_per_minute",
    "aci",
    "ndsi",
    "error",
]


def summary_to_csv(summary: dict[str, Any]) -> str:
    """Render a deployment summary as RFC 4180 CSV."""
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(SUMMARY_CSV_COLUMNS)
    for row in summary.get("files") or []:
        writer.writerow([
            "" if row.get(column) is None else row.get(column)
            for column in SUMMARY_CSV_COLUMNS
        ])
    return out.getvalue()
