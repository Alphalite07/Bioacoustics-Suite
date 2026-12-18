"""SQLite-backed project indexing and lazy native-rate audio access."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import soundfile as sf
from scipy.signal import welch


DEFAULT_PROJECT_DB = os.path.join("runs", "projects.db")
AUDIO_EXTENSIONS = {".wav", ".flac"}

_FORBIDDEN_SYSTEM_ROOTS = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/root",
    "/var/run",
    r"C:\Windows",
    r"C:\Program Files",
    r"C:\Program Files (x86)",
)


def _is_within_directory(root_dir: str, path: str) -> bool:
    try:
        root = Path(root_dir).resolve()
        candidate = Path(path).resolve()
        return candidate == root or candidate.is_relative_to(root)
    except (OSError, ValueError):
        return False


def validate_safe_path(
    raw_path: str,
    *,
    must_exist: bool = True,
    expect_dir: Optional[bool] = None,
    allowed_root: Optional[str] = None,
) -> str:
    """Resolve and validate a filesystem path against system roots and BIOSUITE_DATA_ROOT."""
    if not raw_path or "\x00" in raw_path:
        raise ValueError("Invalid filesystem path.")
    candidate = Path(raw_path).expanduser().resolve()
    cand_norm = os.path.normcase(str(candidate))
    for forbidden in _FORBIDDEN_SYSTEM_ROOTS:
        forb_norm = os.path.normcase(str(Path(forbidden)))
        if cand_norm == forb_norm or cand_norm.startswith(forb_norm + os.sep):
            raise PermissionError(f"Access to system directory is not permitted: {candidate}")

    jail_root = allowed_root or os.environ.get("BIOSUITE_DATA_ROOT")
    if jail_root:
        if not _is_within_directory(jail_root, str(candidate)):
            raise PermissionError(
                f"Path '{candidate}' is outside allowed data root '{Path(jail_root).resolve()}'."
            )

    if must_exist:
        if expect_dir is True and not candidate.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {candidate}")
        if expect_dir is False and not candidate.is_file():
            raise FileNotFoundError(f"File does not exist: {candidate}")
        if expect_dir is None and not candidate.exists():
            raise FileNotFoundError(f"Path does not exist: {candidate}")
    return str(candidate)


def _connect(db_path: str = DEFAULT_PROJECT_DB) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            root_dir TEXT NOT NULL,
            hydrophone_sensitivity_db REAL,
            species_preset TEXT NOT NULL DEFAULT 'marine_cetacean',
            created_at TEXT NOT NULL,
            config_json TEXT NOT NULL DEFAULT '{}',
            video_path TEXT,
            video_offset_sec REAL NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS audio_files (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            filepath TEXT NOT NULL,
            sample_rate INTEGER NOT NULL,
            channels INTEGER NOT NULL,
            duration_sec REAL NOT NULL,
            start_timestamp_utc TEXT,
            sha256 TEXT NOT NULL,
            UNIQUE(project_id, filepath)
        );
        CREATE TABLE IF NOT EXISTS model_runs (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            architecture TEXT NOT NULL,
            seed INTEGER,
            metrics_json TEXT NOT NULL DEFAULT '{}',
            checkpoint_path TEXT,
            manifest_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS annotations (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            file_id TEXT REFERENCES audio_files(id) ON DELETE SET NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            min_hz REAL NOT NULL DEFAULT 0,
            max_hz REAL NOT NULL DEFAULT 0,
            label TEXT NOT NULL,
            confidence REAL,
            source TEXT NOT NULL CHECK (source IN ('detector', 'ai', 'human')),
            verified_status TEXT NOT NULL DEFAULT 'pending'
                CHECK (verified_status IN ('pending', 'accepted', 'rejected', 'relabeled')),
            model_run_id TEXT REFERENCES model_runs(id) ON DELETE SET NULL
        );
        CREATE INDEX IF NOT EXISTS idx_audio_project ON audio_files(project_id);
        CREATE INDEX IF NOT EXISTS idx_annotations_project_status
            ON annotations(project_id, verified_status);
        """
    )
    project_columns = {
        row["name"] for row in conn.execute("PRAGMA table_info(projects)").fetchall()
    }
    if "video_path" not in project_columns:
        conn.execute("ALTER TABLE projects ADD COLUMN video_path TEXT")
    if "video_offset_sec" not in project_columns:
        conn.execute(
            "ALTER TABLE projects ADD COLUMN video_offset_sec REAL NOT NULL DEFAULT 0"
        )
    return conn


def _project_dict(row: sqlite3.Row) -> dict[str, Any]:
    project = dict(row)
    project["config"] = json.loads(project.pop("config_json") or "{}")
    return project


def create_project(
    name: str,
    root_dir: str,
    hydrophone_sensitivity_db: Optional[float] = None,
    species_preset: str = "marine_cetacean",
    config: Optional[dict[str, Any]] = None,
    db_path: str = DEFAULT_PROJECT_DB,
) -> dict[str, Any]:
    """Create a project pointing at an existing recording directory; never copies audio."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Project name cannot be empty.")
    resolved_root = validate_safe_path(root_dir, must_exist=True, expect_dir=True)
    project_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    config_json = json.dumps(config or {}, sort_keys=True)
    with _connect(db_path) as conn:
        conn.execute(
            """INSERT INTO projects
            (id, name, root_dir, hydrophone_sensitivity_db, species_preset, created_at, config_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                project_id,
                clean_name,
                resolved_root,
                hydrophone_sensitivity_db,
                species_preset,
                created_at,
                config_json,
            ),
        )
    return get_project(project_id, db_path=db_path)


def get_project(project_id: str, db_path: str = DEFAULT_PROJECT_DB) -> dict[str, Any]:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    if row is None:
        raise KeyError(f"Project '{project_id}' was not found.")
    return _project_dict(row)


def attach_project_video(
    project_id: str,
    video_path: str,
    video_offset_sec: float = 0.0,
    db_path: str = DEFAULT_PROJECT_DB,
) -> dict[str, Any]:
    """Associate an existing video with a project and its deployment timeline."""
    project = get_project(project_id, db_path=db_path)
    resolved_video = validate_safe_path(video_path, must_exist=True, expect_dir=False)
    if os.path.splitext(resolved_video)[1].lower() not in {
        ".mp4", ".mov", ".avi", ".mkv", ".webm"
    }:
        raise ValueError("Unsupported video extension.")
    if not np.isfinite(video_offset_sec):
        raise ValueError("Video offset must be a finite number.")
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE projects SET video_path = ?, video_offset_sec = ? WHERE id = ?",
            (resolved_video, float(video_offset_sec), project_id),
        )
    return get_project(project["id"], db_path=db_path)


def find_project_by_root(root_dir: str, db_path: str = DEFAULT_PROJECT_DB) -> Optional[dict[str, Any]]:
    resolved_root = os.path.realpath(root_dir)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM projects WHERE root_dir = ? ORDER BY created_at DESC LIMIT 1",
            (resolved_root,),
        ).fetchone()
    return _project_dict(row) if row is not None else None


def list_projects(db_path: str = DEFAULT_PROJECT_DB) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            """SELECT p.*, COUNT(a.id) AS audio_file_count
            FROM projects p LEFT JOIN audio_files a ON a.project_id = p.id
            GROUP BY p.id ORDER BY p.created_at DESC"""
        ).fetchall()
    return [_project_dict(row) for row in rows]


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as src:
        while chunk := src.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def index_project_audio(
    project_id: str,
    db_path: str = DEFAULT_PROJECT_DB,
    progress_callback: Optional[Callable[[int, Optional[int], str], None]] = None,
) -> list[dict[str, Any]]:
    """Index WAV/FLAC headers and hashes in place, using bounded-memory file reads."""
    project = get_project(project_id, db_path=db_path)
    root = project["root_dir"]
    paths: list[str] = []
    for current, dirs, filenames in os.walk(root, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs if not os.path.islink(os.path.join(current, d))
        )
        for filename in sorted(filenames):
            path = os.path.join(current, filename)
            if os.path.splitext(filename)[1].lower() not in AUDIO_EXTENSIONS:
                continue
            if os.path.islink(path):
                continue
            paths.append(os.path.realpath(path))

    records: list[dict[str, Any]] = []
    for index, path in enumerate(paths, start=1):
        try:
            relative_path = os.path.relpath(path, root)
            info = sf.info(path)
            if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
                raise ValueError("Audio file has invalid stream metadata.")
            record = {
                "id": uuid.uuid4().hex,
                "project_id": project_id,
                "filepath": relative_path,
                "sample_rate": int(info.samplerate),
                "channels": int(info.channels),
                "duration_sec": float(info.duration),
                "start_timestamp_utc": None,
                "sha256": _sha256_file(path),
            }
            records.append(record)
            if progress_callback:
                progress_callback(index, len(paths), relative_path)
        except (OSError, RuntimeError, ValueError):
            if progress_callback:
                progress_callback(index, len(paths), f"skipped: {os.path.relpath(path, root)}")

    with _connect(db_path) as conn:
        for record in records:
            existing = conn.execute(
                "SELECT id FROM audio_files WHERE project_id = ? AND filepath = ?",
                (project_id, record["filepath"]),
            ).fetchone()
            if existing:
                record["id"] = existing["id"]
            conn.execute(
                """INSERT INTO audio_files
                (id, project_id, filepath, sample_rate, channels, duration_sec,
                 start_timestamp_utc, sha256)
                VALUES (:id, :project_id, :filepath, :sample_rate, :channels, :duration_sec,
                        :start_timestamp_utc, :sha256)
                ON CONFLICT(project_id, filepath) DO UPDATE SET
                    sample_rate = excluded.sample_rate,
                    channels = excluded.channels,
                    duration_sec = excluded.duration_sec,
                    start_timestamp_utc = excluded.start_timestamp_utc,
                    sha256 = excluded.sha256""",
                record,
            )
    return list_audio_files(project_id, db_path=db_path)


def list_audio_files(project_id: str, db_path: str = DEFAULT_PROJECT_DB) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audio_files WHERE project_id = ? ORDER BY filepath",
            (project_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_audio_file(
    project_id: str, file_id: str, db_path: str = DEFAULT_PROJECT_DB
) -> tuple[dict[str, Any], str]:
    project = get_project(project_id, db_path=db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM audio_files WHERE project_id = ? AND id = ?",
            (project_id, file_id),
        ).fetchone()
    if row is None:
        raise KeyError(f"Audio file '{file_id}' was not found in project '{project_id}'.")
    record = dict(row)
    path = os.path.realpath(os.path.join(project["root_dir"], record["filepath"]))
    if not _is_within_directory(project["root_dir"], path):
        raise ValueError("Indexed audio path is outside the project directory.")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Indexed audio file is missing: {record['filepath']}")
    return record, path


def read_audio_slice(
    project_id: str,
    file_id: str,
    start_sec: float,
    duration_sec: float,
    db_path: str = DEFAULT_PROJECT_DB,
    max_duration_sec: float = 30.0,
) -> tuple[Any, int]:
    """Seek directly into an indexed recording and return a native-rate slice."""
    if not math.isfinite(start_sec) or start_sec < 0:
        raise ValueError("start_sec must be non-negative.")
    if (
        not math.isfinite(duration_sec)
        or duration_sec <= 0
        or duration_sec > max_duration_sec
    ):
        raise ValueError(f"duration_sec must be between 0 and {max_duration_sec:g} seconds.")
    record, path = get_audio_file(project_id, file_id, db_path=db_path)
    sr = int(record["sample_rate"])
    with sf.SoundFile(path) as audio:
        start_frame = min(len(audio), int(round(start_sec * sr)))
        frame_count = min(len(audio) - start_frame, int(round(duration_sec * sr)))
        if frame_count <= 0:
            raise ValueError("Requested slice starts at or beyond the end of the recording.")
        audio.seek(start_frame)
        samples = audio.read(frame_count, dtype="float32", always_2d=False)
    return samples, sr


def build_project_ltsa(
    project_id: str,
    output_dir: str,
    db_path: str = DEFAULT_PROJECT_DB,
    time_bin_sec: float = 5.0,
    freq_bin_hz: float = 200.0,
    max_freq_hz: Optional[float] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> dict[str, Any]:
    """Write a deployment LTSA to disk-backed arrays so working RAM is independent of duration."""
    project = get_project(project_id, db_path=db_path)
    audio_files = list_audio_files(project_id, db_path=db_path)
    if not audio_files:
        raise ValueError("This project has no indexed WAV or FLAC audio files.")

    if not math.isfinite(time_bin_sec) or time_bin_sec <= 0:
        raise ValueError("time_bin_sec must be finite and positive.")
    if not math.isfinite(freq_bin_hz) or freq_bin_hz <= 0:
        raise ValueError("freq_bin_hz must be finite and positive.")
    if max_freq_hz is not None and (
        not math.isfinite(max_freq_hz) or max_freq_hz <= 0
    ):
        raise ValueError("max_freq_hz must be finite and positive.")
    time_bin = max(0.5, float(time_bin_sec))
    freq_bin = max(20.0, float(freq_bin_hz))
    root = project["root_dir"]
    info_rows: list[tuple[dict[str, Any], str, int, float]] = []
    min_nyquist: Optional[float] = None
    total_bins = 0
    for record in audio_files:
        path = os.path.realpath(os.path.join(root, record["filepath"]))
        if not _is_within_directory(root, path) or not os.path.isfile(path):
            continue
        info = sf.info(path)
        if info.frames <= 0 or info.samplerate <= 0:
            continue
        duration = float(info.frames) / float(info.samplerate)
        bins = max(1, int((duration + time_bin - 1e-12) // time_bin))
        total_bins += bins
        min_nyquist = min(min_nyquist or float(info.samplerate) / 2.0, float(info.samplerate) / 2.0)
        info_rows.append((record, path, int(info.samplerate), duration))

    if not info_rows or total_bins <= 0 or min_nyquist is None:
        raise ValueError("No readable audio streams found for this project.")

    upper_hz = min(float(max_freq_hz), min_nyquist) if max_freq_hz else min_nyquist
    n_freqs = min(1024, max(16, int(np.ceil(upper_hz / freq_bin)) + 1))
    freqs = np.linspace(0.0, upper_hz, num=n_freqs, dtype=np.float64)
    os.makedirs(output_dir, exist_ok=True)
    matrix_path = os.path.join(output_dir, "ltsa_db.npy")
    times_path = os.path.join(output_dir, "times.npy")
    matrix = np.lib.format.open_memmap(
        matrix_path, mode="w+", dtype=np.float32, shape=(n_freqs, total_bins)
    )
    times = np.lib.format.open_memmap(
        times_path, mode="w+", dtype=np.float64, shape=(total_bins,)
    )

    file_map: list[dict[str, Any]] = []
    global_start = 0.0
    bin_cursor = 0
    for record, path, sample_rate, duration in info_rows:
        file_map.append(
            {
                "file_id": record["id"],
                "file_path": path,
                "filename": os.path.basename(path),
                "global_start": round(global_start, 6),
                "global_end": round(global_start + duration, 6),
                "local_start": 0.0,
                "local_end": round(duration, 6),
                "sr": sample_rate,
            }
        )
        chunk_frames = max(256, int(round(time_bin * sample_rate)))
        nperseg = min(4096, max(64, int(round(sample_rate / freq_bin))))
        with sf.SoundFile(path) as audio:
            local_start = 0.0
            while True:
                block = audio.read(chunk_frames, dtype="float32", always_2d=True)
                if len(block) == 0:
                    break
                mono = np.mean(block, axis=1)
                f_welch, power = welch(
                    mono,
                    fs=sample_rate,
                    nperseg=min(nperseg, len(mono)),
                    noverlap=min(nperseg, len(mono)) // 2,
                )
                db = 10.0 * np.log10(np.maximum(power, 1e-16))
                matrix[:, bin_cursor] = np.interp(freqs, f_welch, db, right=-160.0)
                block_duration = len(block) / float(sample_rate)
                times[bin_cursor] = global_start + local_start + block_duration / 2.0
                local_start += block_duration
                bin_cursor += 1
                if progress_callback:
                    progress_callback(bin_cursor, total_bins, record["filepath"])
        global_start += duration

    matrix.flush()
    times.flush()
    del matrix
    del times
    return {
        "project_id": project_id,
        "matrix_path": matrix_path,
        "times_path": times_path,
        "freqs": freqs.tolist(),
        "time_bin_sec": time_bin,
        "freq_bin_hz": freq_bin,
        "num_time_bins": total_bins,
        "num_freq_bins": n_freqs,
        "total_duration_sec": round(global_start, 3),
        "sample_rate": min(record["sample_rate"] for record in audio_files),
        "file_map": file_map,
    }


def read_project_ltsa_preview(
    metadata: dict[str, Any], max_time_bins: int = 800, max_freq_bins: int = 300
) -> dict[str, Any]:
    """Return a bounded-resolution Plotly payload from the disk-backed LTSA arrays."""
    matrix = np.load(metadata["matrix_path"], mmap_mode="r")
    times = np.load(metadata["times_path"], mmap_mode="r")
    time_indexes = np.linspace(
        0, max(0, matrix.shape[1] - 1), min(max_time_bins, matrix.shape[1]), dtype=np.int64
    )
    freq_indexes = np.linspace(
        0, max(0, matrix.shape[0] - 1), min(max_freq_bins, matrix.shape[0]), dtype=np.int64
    )
    return {
        "times": np.round(times[time_indexes], 3).tolist(),
        "freqs": np.round(np.asarray(metadata["freqs"])[freq_indexes], 1).tolist(),
        "ltsa_db": np.round(matrix[np.ix_(freq_indexes, time_indexes)], 2).tolist(),
        "total_duration_sec": metadata["total_duration_sec"],
        "sample_rate": metadata["sample_rate"],
        "time_bin_sec": metadata["time_bin_sec"],
        "num_time_bins": metadata["num_time_bins"],
        "num_freq_bins": metadata["num_freq_bins"],
        "file_map": metadata["file_map"],
    }


def create_project_annotation(
    project_id: str,
    file_id: str,
    start_sec: float,
    end_sec: float,
    min_hz: float,
    max_hz: float,
    label: str,
    confidence: Optional[float] = None,
    source: str = "human",
    verified_status: str = "pending",
    model_run_id: Optional[str] = None,
    db_path: str = DEFAULT_PROJECT_DB,
) -> dict[str, Any]:
    if source not in ("detector", "ai", "human"):
        raise ValueError("source must be detector, ai, or human.")
    if verified_status not in ("pending", "accepted", "rejected", "relabeled"):
        raise ValueError("Invalid annotation verification status.")
    if (
        not all(math.isfinite(value) for value in (start_sec, end_sec))
        or start_sec < 0
        or end_sec <= start_sec
    ):
        raise ValueError("Annotation time bounds must be non-negative and increasing.")
    if (
        not all(math.isfinite(value) for value in (min_hz, max_hz))
        or min_hz < 0
        or max_hz < min_hz
    ):
        raise ValueError("Annotation frequency bounds must be non-negative and increasing.")
    if confidence is not None and (
        not math.isfinite(confidence) or not 0 <= confidence <= 1
    ):
        raise ValueError("confidence must be between 0 and 1.")
    clean_label = label.strip()
    if not clean_label:
        raise ValueError("Annotation label cannot be empty.")
    annotation_id = uuid.uuid4().hex
    with _connect(db_path) as conn:
        file_row = conn.execute(
            "SELECT duration_sec, sample_rate FROM audio_files WHERE id = ? AND project_id = ?",
            (file_id, project_id),
        ).fetchone()
        if not file_row:
            raise KeyError(f"Audio file '{file_id}' was not found in project '{project_id}'.")
        if end_sec > file_row["duration_sec"] or max_hz > file_row["sample_rate"] / 2.0:
            raise ValueError("Annotation bounds exceed the indexed audio duration or Nyquist frequency.")
        conn.execute(
            """INSERT INTO annotations
            (id, project_id, file_id, start_sec, end_sec, min_hz, max_hz, label,
             confidence, source, verified_status, model_run_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                annotation_id,
                project_id,
                file_id,
                float(start_sec),
                float(end_sec),
                float(min_hz),
                float(max_hz),
                clean_label,
                confidence,
                source,
                verified_status,
                model_run_id,
            ),
        )
    return get_project_annotation(project_id, annotation_id, db_path=db_path)


def get_project_annotation(
    project_id: str, annotation_id: str, db_path: str = DEFAULT_PROJECT_DB
) -> dict[str, Any]:
    with _connect(db_path) as conn:
        row = conn.execute(
            """SELECT a.*, f.filepath AS filename FROM annotations a
            LEFT JOIN audio_files f ON f.id = a.file_id
            WHERE a.project_id = ? AND a.id = ?""",
            (project_id, annotation_id),
        ).fetchone()
    if row is None:
        raise KeyError(f"Annotation '{annotation_id}' was not found.")
    return dict(row)


def list_project_annotations(
    project_id: str,
    file_id: Optional[str] = None,
    verified_status: Optional[str] = None,
    db_path: str = DEFAULT_PROJECT_DB,
) -> list[dict[str, Any]]:
    query = """SELECT a.*, f.filepath AS filename FROM annotations a
        LEFT JOIN audio_files f ON f.id = a.file_id
        WHERE a.project_id = ?"""
    params: list[Any] = [project_id]
    if file_id is not None:
        query += " AND a.file_id = ?"
        params.append(file_id)
    if verified_status is not None:
        query += " AND a.verified_status = ?"
        params.append(verified_status)
    query += """ ORDER BY CASE a.verified_status WHEN 'pending' THEN 0 ELSE 1 END,
        COALESCE(a.confidence, 0), a.start_sec"""
    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def update_project_annotation(
    project_id: str,
    annotation_id: str,
    verified_status: Optional[str] = None,
    label: Optional[str] = None,
    confidence: Optional[float] = None,
    db_path: str = DEFAULT_PROJECT_DB,
) -> dict[str, Any]:
    if verified_status is not None and verified_status not in (
        "pending",
        "accepted",
        "rejected",
        "relabeled",
    ):
        raise ValueError("Invalid annotation verification status.")
    if confidence is not None and (
        not math.isfinite(confidence) or not 0 <= confidence <= 1
    ):
        raise ValueError("confidence must be between 0 and 1.")
    clean_label = label.strip() if label is not None else None
    if clean_label == "":
        raise ValueError("Annotation label cannot be empty.")
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT label FROM annotations WHERE project_id = ? AND id = ?",
            (project_id, annotation_id),
        ).fetchone()
        if row is None:
            raise KeyError(f"Annotation '{annotation_id}' was not found.")
        if clean_label is not None and clean_label != row["label"] and verified_status is None:
            verified_status = "relabeled"
        conn.execute(
            """UPDATE annotations SET
                label = COALESCE(?, label),
                confidence = COALESCE(?, confidence),
                verified_status = COALESCE(?, verified_status),
                source = CASE WHEN ? IS NOT NULL OR ? IS NOT NULL THEN 'human' ELSE source END
            WHERE project_id = ? AND id = ?""",
            (
                clean_label,
                confidence,
                verified_status,
                clean_label,
                verified_status,
                project_id,
                annotation_id,
            ),
        )
    return get_project_annotation(project_id, annotation_id, db_path=db_path)


def delete_project_annotation(
    project_id: str, annotation_id: str, db_path: str = DEFAULT_PROJECT_DB
) -> bool:
    with _connect(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM annotations WHERE project_id = ? AND id = ?",
            (project_id, annotation_id),
        )
    return cursor.rowcount > 0


def record_project_model_run(
    project_id: str,
    architecture: str,
    seed: int,
    metrics: dict[str, Any],
    checkpoint_path: Optional[str],
    manifest: Optional[dict[str, Any]] = None,
    db_path: str = DEFAULT_PROJECT_DB,
) -> dict[str, Any]:
    run_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """INSERT INTO model_runs
            (id, project_id, architecture, seed, metrics_json, checkpoint_path, manifest_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                project_id,
                architecture,
                int(seed),
                json.dumps(metrics, sort_keys=True),
                checkpoint_path,
                json.dumps(manifest or {}, sort_keys=True),
                created_at,
            ),
        )
    return {
        "id": run_id,
        "project_id": project_id,
        "architecture": architecture,
        "seed": int(seed),
        "metrics": metrics,
        "checkpoint_path": checkpoint_path,
        "created_at": created_at,
    }


def list_project_model_runs(
    project_id: str, db_path: str = DEFAULT_PROJECT_DB
) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM model_runs WHERE project_id = ? ORDER BY created_at",
            (project_id,),
        ).fetchall()
    return [
        {
            **{key: row[key] for key in row.keys() if key not in ("metrics_json", "manifest_json")},
            "metrics": json.loads(row["metrics_json"]),
            "manifest": json.loads(row["manifest_json"]),
        }
        for row in rows
    ]
