"""Deployment-level acoustic activity summary for multi-file projects.

The summary reads a bounded window from each indexed recording, runs the same
Python detectors used by the workbench, and reports one row per file plus
deployment totals. It never loads a whole file into memory.
"""

from __future__ import annotations

import csv
import io
import math
import os
from typing import Any, Optional

import numpy as np
import soundfile as sf

from . import project as project_store
from .dolphin import detect_dolphin_clicks, extract_whistle_contours
from .indices import compute_indices
from .manifest import atomic_write_json, atomic_write_text, build_run_manifest, sha256_file
from .pam_suite import detect_gpl_events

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


# ---------------------------------------------------------------------------
# Headless deployment batch analysis (``biosuite analyze``)
# ---------------------------------------------------------------------------

BATCH_CSV_COLUMNS = [
    "filename",
    "duration_sec",
    "sample_rate",
    "duration_analyzed_sec",
    "click_count",
    "buzz_count",
    "whistle_count",
    "gpl_count",
    "clicks_per_minute",
    "aci",
    "adi",
    "aei",
    "bio",
    "ndsi",
    "raven_table",
    "error",
]

RAVEN_HEADER = [
    "Selection",
    "View",
    "Channel",
    "Begin Time (s)",
    "End Time (s)",
    "Low Freq (Hz)",
    "High Freq (Hz)",
    "Annotation",
]

AUDIO_SUFFIXES = (".wav", ".flac")


def _clean_optional(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def analyze_audio_file(path: str, *, max_seconds: Optional[float] = None) -> dict[str, Any]:
    """Run every deployment detector and the soundscape indices on one recording."""
    info = sf.info(path)
    sr = int(info.samplerate)
    frames = -1 if not max_seconds else max(1, int(float(max_seconds) * sr))
    data, sr = sf.read(path, frames=frames, dtype="float32", always_2d=False)
    array = np.asarray(data, dtype=np.float32)
    mono = array if array.ndim == 1 else np.mean(array, axis=1)
    duration = mono.size / float(max(1, sr))

    result: dict[str, Any] = {
        "filename": os.path.basename(path),
        "duration_sec": round(float(info.frames) / float(max(1, sr)), 4),
        "sample_rate": sr,
        "duration_analyzed_sec": round(duration, 4),
        "click_count": 0,
        "buzz_count": 0,
        "whistle_count": 0,
        "gpl_count": 0,
        "clicks_per_minute": 0.0,
        "aci": None,
        "adi": None,
        "aei": None,
        "bio": None,
        "ndsi": None,
        "error": None,
        "clicks": [],
        "whistles": [],
        "gpl_events": [],
        "gpl_band_hz": None,
    }
    if mono.size < 32:
        result["error"] = "Recording is too short to analyze."
        return result

    click_result: dict[str, Any] = {}
    try:
        click_result = detect_dolphin_clicks(
            y=mono,
            sr=sr,
            highpass_hz=min(5000.0, max(100.0, sr / 4.0)),
            min_ici_ms=2.0,
            threshold_sigma=6.0,
            buzz_threshold_ms=12.0,
        )
    except (ValueError, FloatingPointError):
        click_result = {}
    clicks = list(click_result.get("clicks") or [])
    result["clicks"] = clicks
    result["click_count"] = len(clicks)
    result["buzz_count"] = sum(
        1
        for click in clicks
        if click.get("type") == "buzz_or_burst"
        or (click.get("ici_ms") is not None and float(click["ici_ms"]) <= 12.0)
    )

    whistle_fmax = min(30_000.0, max(500.0, sr / 2.0 * 0.95))
    whistle_result: dict[str, Any] = {}
    try:
        whistle_result = extract_whistle_contours(
            y=mono,
            sr=sr,
            fmin_hz=min(2_000.0, whistle_fmax * 0.1),
            fmax_hz=whistle_fmax,
            snr_percentile=82.0,
        )
    except (ValueError, FloatingPointError):
        whistle_result = {}
    whistles = list(whistle_result.get("whistles") or [])
    result["whistles"] = whistles
    result["whistle_count"] = int(whistle_result.get("whistle_count") or len(whistles))

    try:
        gpl_result = detect_gpl_events(mono, sr)
    except (ValueError, FloatingPointError):
        gpl_result = {}
    events = list(gpl_result.get("events") or [])
    result["gpl_events"] = events
    result["gpl_count"] = len(events)
    if gpl_result.get("fmin_hz") is not None and gpl_result.get("fmax_hz") is not None:
        result["gpl_band_hz"] = [gpl_result["fmin_hz"], gpl_result["fmax_hz"]]

    try:
        indices = compute_indices(mono, sr)
    except (ValueError, FloatingPointError):
        indices = {}
    for key in ("aci", "adi", "aei", "bio", "ndsi"):
        result[key] = _clean_optional(indices.get(key))

    if duration > 0:
        result["clicks_per_minute"] = round(len(clicks) * 60.0 / duration, 3)
    return result


def _raven_table(result: dict[str, Any]) -> str:
    """Render one file's detections as a Raven Pro tab-delimited selection table."""
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(RAVEN_HEADER)
    selection = 1
    for whistle in result.get("whistles") or []:
        writer.writerow(
            [
                selection,
                "Spectrogram 1",
                1,
                whistle.get("start_sec"),
                whistle.get("end_sec"),
                whistle.get("min_freq_hz"),
                whistle.get("max_freq_hz"),
                f"Whistle:{whistle.get('sweep_shape', 'contour')}",
            ]
        )
        selection += 1
    nyquist = float(result.get("sample_rate") or 0) / 2.0
    for click in result.get("clicks") or []:
        time_sec = float(click.get("time_sec", 0.0))
        label = "Buzz" if click.get("type") == "buzz_or_burst" else "Click"
        peak_hz = float(click.get("peak_freq_khz") or 0.0) * 1000.0
        low_hz = click.get("low_freq_hz")
        high_hz = click.get("high_freq_hz")
        if low_hz is None:
            low_hz = max(0.0, peak_hz - 1000.0) if peak_hz else 2000.0
        if high_hz is None:
            high_hz = min(nyquist, peak_hz + 5000.0) if peak_hz and nyquist else 50_000.0
        writer.writerow(
            [
                selection,
                "Waveform 1",
                1,
                max(0.0, round(time_sec - 0.001, 5)),
                round(time_sec + 0.001, 5),
                round(float(low_hz), 1),
                round(float(high_hz), 1),
                label,
            ]
        )
        selection += 1
    band = result.get("gpl_band_hz") or [0.0, result["sample_rate"] / 2.0]
    for event in result.get("gpl_events") or []:
        writer.writerow(
            [
                selection,
                "Spectrogram 1",
                1,
                event.get("start_sec"),
                event.get("end_sec"),
                band[0],
                band[1],
                "GPL",
            ]
        )
        selection += 1
    return out.getvalue()


def _tex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in str(text))


def _tex_number(value: Any, digits: int = 2) -> str:
    if value is None or value == "":
        return "--"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "--"


def summary_to_tex(summary: dict[str, Any]) -> str:
    """Render a deployment summary as a thesis-ready LaTeX table."""
    rows = summary.get("files") or []
    lines = [
        "% Generated by Bioacoustics Suite " + str(summary.get("app_version", "")),
        "% Requires: \\usepackage{booktabs}",
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\caption{Deployment acoustic summary for "
        + _tex_escape(summary.get("input_dir", ""))
        + ".}",
        "  \\label{tab:deployment-summary}",
        "  \\scriptsize",
        "  \\begin{tabular}{lrrrrrrrrrr}",
        "    \\toprule",
        "    Recording & Dur. (s) & Clicks & Buzzes & Whistles & GPL & ACI & ADI & AEI & BIO & NDSI \\\\",
        "    \\midrule",
    ]
    for row in rows:
        lines.append(
            "    "
            + " & ".join(
                [
                    _tex_escape(row.get("filename", "")),
                    _tex_number(row.get("duration_sec"), 1),
                    str(row.get("click_count", 0)),
                    str(row.get("buzz_count", 0)),
                    str(row.get("whistle_count", 0)),
                    str(row.get("gpl_count", 0)),
                    _tex_number(row.get("aci"), 2),
                    _tex_number(row.get("adi"), 2),
                    _tex_number(row.get("aei"), 2),
                    _tex_number(row.get("bio"), 1),
                    _tex_number(row.get("ndsi"), 2),
                ]
            )
            + " \\\\"
        )
    totals = summary.get("totals") or {}
    lines.extend(
        [
            "    \\midrule",
            "    \\textit{Total} & "
            + _tex_number(totals.get("total_duration_sec"), 1)
            + " & "
            + str(totals.get("click_count", 0))
            + " & "
            + str(totals.get("buzz_count", 0))
            + " & "
            + str(totals.get("whistle_count", 0))
            + " & "
            + str(totals.get("gpl_count", 0))
            + " & "
            + _tex_number(totals.get("mean_aci"), 2)
            + " & "
            + _tex_number(totals.get("mean_adi"), 2)
            + " & "
            + _tex_number(totals.get("mean_aei"), 2)
            + " & "
            + _tex_number(totals.get("mean_bio"), 1)
            + " & "
            + _tex_number(totals.get("mean_ndsi"), 2)
            + " \\\\",
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def analyze_folder(
    input_dir: str,
    output_dir: str,
    *,
    max_seconds: Optional[float] = None,
    sensitivity_dbv: Optional[float] = None,
) -> dict[str, Any]:
    """Analyze every WAV/FLAC in ``input_dir`` and write the deployment bundle."""
    if not os.path.isdir(input_dir):
        raise ValueError(f"Input directory not found: {input_dir}")
    names = sorted(
        name
        for name in os.listdir(input_dir)
        if name.lower().endswith(AUDIO_SUFFIXES) and os.path.isfile(os.path.join(input_dir, name))
    )
    if not names:
        raise ValueError(f"No .wav or .flac files in {input_dir}")
    os.makedirs(output_dir, exist_ok=True)

    rows: list[dict[str, Any]] = []
    manifest_files: list[dict[str, Any]] = []
    for name in names:
        path = os.path.join(input_dir, name)
        try:
            result = analyze_audio_file(path, max_seconds=max_seconds)
        except (OSError, RuntimeError, ValueError) as exc:
            result = {
                "filename": name,
                "duration_sec": 0.0,
                "sample_rate": 0,
                "duration_analyzed_sec": 0.0,
                "click_count": 0,
                "buzz_count": 0,
                "whistle_count": 0,
                "gpl_count": 0,
                "clicks_per_minute": 0.0,
                "aci": None,
                "adi": None,
                "aei": None,
                "bio": None,
                "ndsi": None,
                "error": str(exc),
                "clicks": [],
                "whistles": [],
                "gpl_events": [],
                "gpl_band_hz": None,
            }
        raven_name = f"{os.path.splitext(name)[0]}.txt"
        atomic_write_text(os.path.join(output_dir, raven_name), _raven_table(result))
        row = {column: result.get(column) for column in BATCH_CSV_COLUMNS}
        row["raven_table"] = raven_name
        rows.append(row)
        manifest_files.append(
            {
                "filename": name,
                "sha256": sha256_file(path),
                "sample_rate": result.get("sample_rate"),
                "duration_sec": result.get("duration_sec"),
                "raven_table": raven_name,
            }
        )

    analyzed = [row for row in rows if not row["error"]]

    def _mean(key: str) -> Optional[float]:
        values = [float(row[key]) for row in analyzed if row.get(key) is not None]
        return round(float(np.mean(values)), 6) if values else None

    totals = {
        "file_count": len(rows),
        "analyzed_file_count": len(analyzed),
        "total_duration_sec": round(sum(float(row["duration_sec"] or 0.0) for row in rows), 3),
        "click_count": sum(int(row["click_count"] or 0) for row in analyzed),
        "buzz_count": sum(int(row["buzz_count"] or 0) for row in analyzed),
        "whistle_count": sum(int(row["whistle_count"] or 0) for row in analyzed),
        "gpl_count": sum(int(row["gpl_count"] or 0) for row in analyzed),
        "mean_aci": _mean("aci"),
        "mean_adi": _mean("adi"),
        "mean_aei": _mean("aei"),
        "mean_bio": _mean("bio"),
        "mean_ndsi": _mean("ndsi"),
    }
    summary = {
        "input_dir": os.path.abspath(input_dir),
        "output_dir": os.path.abspath(output_dir),
        "max_seconds": max_seconds,
        "files": rows,
        "totals": totals,
    }

    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(BATCH_CSV_COLUMNS)
    for row in rows:
        writer.writerow(["" if row.get(column) is None else row.get(column) for column in BATCH_CSV_COLUMNS])
    summary_path = os.path.join(output_dir, "deployment_summary.csv")
    atomic_write_text(summary_path, out.getvalue())
    tex_path = os.path.join(output_dir, "deployment_summary.tex")
    atomic_write_text(tex_path, summary_to_tex({**summary, "app_version": "1.2.0"}))

    manifest = build_run_manifest(
        dsp_parameters={
            "max_seconds": max_seconds,
            "band_hz": [1000.0, 11000.0],
            "indices": ["ACI", "ADI", "AEI", "BIO", "NDSI"],
        },
        detector_parameters={
            "click": {"threshold_sigma": 6.0, "min_ici_ms": 2.0, "buzz_threshold_ms": 12.0},
            "whistle": {"snr_percentile": 82.0},
            "gpl": {"nu": 2.5, "snr_db": 7.0, "min_dur_ms": 150.0},
        },
        hydrophone_sensitivity_dbv_re_1uPa=sensitivity_dbv,
        extra={
            "mode": "batch_analyze",
            "input_dir": os.path.abspath(input_dir),
            "output_dir": os.path.abspath(output_dir),
            "file_count": len(rows),
            "files": manifest_files,
            "outputs": {
                "summary_csv": os.path.basename(summary_path),
                "summary_tex": os.path.basename(tex_path),
            },
        },
    )
    manifest_path = os.path.join(output_dir, "run_manifest.json")
    atomic_write_json(manifest_path, manifest)
    summary["outputs"] = {
        "summary_csv": summary_path,
        "summary_tex": tex_path,
        "run_manifest": manifest_path,
    }
    return summary
