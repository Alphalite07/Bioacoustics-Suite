"""FastAPI application providing multi-taxa REST and WebSocket endpoints."""

from __future__ import annotations

import asyncio
import base64
import csv
import hashlib
import hmac
import io
import json
import os
import re
import shutil
import tempfile
import threading
import uuid
import zipfile
import wave
from pathlib import Path
from typing import Any, Optional

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .aplose import (
    add_annotation,
    compute_aplose_spectrogram,
    crop_annotations_to_training_set,
    delete_annotation,
    export_aplose_csv,
    export_aplose_raven_tsv,
    list_campaigns,
    load_campaign_annotations,
    rank_active_learning_annotations,
    update_annotation_status,
)
from .audio import (
    analyze_audio_segments,
    audio_to_pil_spectrogram,
    compute_forensics,
    extract_audio_from_video_bytes,
)
from .config import (
    BEHAVIOR_CLASSES,
    BEHAVIOR_MODEL_PATH,
    DEFAULT_VISION_MODEL,
    MODELS_DIR,
    discover_vocal_classes,
    get_device,
    get_model_path_for_taxon,
    get_resource_path,
)
from .dataset import compile_image_dataset, train_acoustic_model
from .deployment import compute_project_summary, summary_to_csv
from .importers import parse_annotations
from .indices import compute_indices as compute_diversity_indices
from .dolphin import (
    build_raven_selection_table,
    check_external_bioacoustic_backends,
    compute_soundscape_indices,
    detect_dolphin_clicks,
    extract_whistle_contours,
    time_expand_audio_b64,
)
from .models import SUPPORTED_BACKBONES, AcousticPredictor, pil_to_base64
from .pam_suite import (
    calibrate_spl_db,
    cluster_signature_whistles,
    compute_click_bearings_and_snapshots,
    compute_diel_actogram,
    compute_extended_soundscape_indices,
    compute_inter_annotator_agreement,
    compute_third_octave_bands,
    detect_baleen_moans,
    detect_gpl_events,
    estimate_tdoa_bearing,
    generate_demo_encounter_wav,
    parse_aplose_csv,
    parse_raven_selection_table,
)
from . import project as project_store
from .learning import build_verified_project_splits, train_embedding_probe
from .manifest import build_run_manifest, sha256_file, write_manifest_record
from .praat import (
    DATA_DICTIONARY_MARKDOWN,
    analyze_omni_npz_bytes,
    export_praat_textgrid,
    extract_praat_features,
    format_bioacoustic_report,
    omni_npz_bytes,
)
from .storage import list_job_history, record_job_history
from .taxa import TAXA_PROFILES, get_taxon_profile
from .triton_ltsa import (
    add_logger_event,
    compute_ltsa_from_files,
    delete_logger_event,
    export_logger_csv,
    load_logger_events,
    load_ltsa_npz_bytes,
    ltsa_npz_bytes,
    zoom_ltsa_window,
)
from .triton_features import (
    audio_to_flac,
    decimate_file,
    flac_to_audio,
    interpolate_transfer_function,
    read_xwav,
    sequence_deployment,
)
from .remoras.detectors import detect_impulses
from .remoras.logger import export_raven_table, export_tethys
from .remoras.soundscape import compute_decidecade_bands
from .universal_ml import (
    RAW_PHOTOS_DIR,
    TABULAR_DATA_DIR,
    TABULAR_MODEL_PATH,
    VISUAL_MODEL_PATH,
    VisualPredictor,
    discover_visual_classes,
    ingest_huggingface_dataset,
    ingest_zip_dataset,
    predict_tabular_df,
    train_tabular_model,
    train_visual_model,
)
from .multimodal.behavior import train_behavior_model
from .multimodal.vision import (
    analyze_video_kinematics,
    correlate_audio_and_kinematics,
    list_available_vision_models,
)

FRONTEND_DIST = get_resource_path(os.path.join("frontend", "dist"))
JOBS_ROOT = os.path.join("runs", "api_jobs")
PROJECT_DB_PATH = os.environ.get("BIOSUITE_PROJECT_DB", os.path.join("runs", "projects.db"))
LARGE_FILE_WINDOW_SEC = 45.0
INLINE_AUDIO_B64_MAX_SEC = 20.0
PROJECT_LTSAS: dict[str, dict[str, Any]] = {}
PROJECT_LTSAS_LOCK = threading.Lock()
PROJECT_ANALYSES: dict[str, dict[str, Any]] = {}
PROJECT_ANALYSES_LOCK = threading.Lock()


def _export_response(
    content: str | bytes,
    media_type: str,
    filename: str,
    *,
    input_audio_path: Optional[str] = None,
    input_audio_sha256: Optional[str] = None,
    sample_rate: Optional[int] = None,
    dsp_parameters: Optional[dict[str, Any]] = None,
    detector_parameters: Optional[dict[str, Any]] = None,
    hydrophone_sensitivity_db: Optional[float] = None,
    hydrophone_sensitivity_dbv_re_1uPa: Optional[float] = None,
    extra: Optional[dict[str, Any]] = None,
) -> Response:
    manifest = build_run_manifest(
        input_audio_path=input_audio_path,
        input_audio_sha256=input_audio_sha256,
        sample_rate=sample_rate,
        dsp_parameters=dsp_parameters,
        detector_parameters=detector_parameters,
        hydrophone_sensitivity_db=hydrophone_sensitivity_db,
        hydrophone_sensitivity_dbv_re_1uPa=hydrophone_sensitivity_dbv_re_1uPa,
        extra={"export_filename": filename, **(extra or {})},
    )
    manifest_id = write_manifest_record(
        manifest, manifest_root=os.path.join(JOBS_ROOT, "run_manifests")
    )
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Run-Manifest-URL": f"/api/run-manifests/{manifest_id}",
        },
    )


async def _save_upload_to_path(uf: UploadFile, dest_path: str) -> str:
    """Stream uploaded file to disk in 2 MB chunks without copying 300+ MB into RAM."""
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    with open(dest_path, "wb") as out:
        while True:
            chunk = await uf.read(2 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return dest_path


def _find_peak_window_from_soundfile(disk_path: str, sr: int, total_frames: int, window_sec: float) -> float:
    """Scan coarse 2-second RMS energy blocks in constant memory to locate peak acoustic activity."""
    block_frames = max(256, sr * 2)
    best_score = -1.0
    best_frame = 0
    with sf.SoundFile(disk_path) as f:
        pos = 0
        while pos < total_frames:
            blk = f.read(block_frames, dtype="float32", always_2d=True)
            if len(blk) == 0:
                break
            score = float(np.mean(blk**2))
            if score > best_score:
                best_score = score
                best_frame = pos
            pos += len(blk)
    full_dur = total_frames / float(max(1, sr))
    peak_t = best_frame / float(max(1, sr))
    return max(0.0, min(max(0.0, full_dur - window_sec), peak_t - window_sec * 0.25))


def _load_audio_from_path(
    disk_path: str,
    filename: str,
    mono: bool = True,
    max_window_sec: Optional[float] = LARGE_FILE_WINDOW_SEC,
    start_sec_hint: Optional[float] = None,
) -> tuple[np.ndarray, int, float, dict[str, Any]]:
    """
    Fast audio decoder using native libsndfile (5-10x faster than librosa) with automatic
    peak-window seeking for multi-minute / 300+ MB files so pipelines never hang.
    """
    ext = os.path.splitext(filename)[1].lower()
    work_path = disk_path
    tmp_vid_wav: Optional[str] = None
    try:
        if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
            with open(disk_path, "rb") as vf:
                wav_bytes = extract_audio_from_video_bytes(vf.read(), suffix=ext)
            os.makedirs(JOBS_ROOT, exist_ok=True)
            tmp_vid_wav = os.path.join(JOBS_ROOT, f"vid_{uuid.uuid4().hex}.wav")
            with open(tmp_vid_wav, "wb") as wf:
                wf.write(wav_bytes)
            work_path = tmp_vid_wav

        try:
            info = sf.info(work_path)
            sr = int(info.samplerate)
            total_frames = int(info.frames)
            full_dur = round(total_frames / float(max(1, sr)), 3)

            if max_window_sec and full_dur > max_window_sec * 1.35:
                w_start = (
                    max(0.0, min(max(0.0, full_dur - max_window_sec), float(start_sec_hint)))
                    if start_sec_hint is not None
                    else _find_peak_window_from_soundfile(work_path, sr, total_frames, max_window_sec)
                )
                start_frame = int(round(w_start * sr))
                read_frames = int(round(max_window_sec * sr))
                with sf.SoundFile(work_path) as f:
                    f.seek(start_frame)
                    arr = f.read(read_frames, dtype="float32", always_2d=True)
                scope = {
                    "mode": "peak_window",
                    "full_duration_sec": full_dur,
                    "window_start_sec": round(w_start, 2),
                    "window_end_sec": round(min(full_dur, w_start + len(arr) / float(sr)), 2),
                }
            else:
                arr, sr = sf.read(work_path, dtype="float32", always_2d=True)
                sr = int(sr)
                scope = {
                    "mode": "full",
                    "full_duration_sec": full_dur,
                    "window_start_sec": 0.0,
                    "window_end_sec": full_dur,
                }

            y_out = np.mean(arr, axis=1).astype(np.float32) if mono else arr.T.astype(np.float32)
            if not mono and y_out.shape[0] == 1:
                y_out = y_out[0]
            return y_out, sr, full_dur, scope
        except Exception:
            y_lib, sr_lib = librosa.load(work_path, sr=None, mono=mono)
            y_arr = np.asarray(y_lib, dtype=np.float32)
            sr_int = int(sr_lib)
            n_samples = y_arr.shape[-1] if y_arr.ndim > 1 else len(y_arr)
            full_dur = round(n_samples / float(max(1, sr_int)), 3)
            if max_window_sec and full_dur > max_window_sec * 1.35:
                win_len = int(max_window_sec * sr_int)
                y_sliced = y_arr[..., :win_len]
                scope = {
                    "mode": "peak_window",
                    "full_duration_sec": full_dur,
                    "window_start_sec": 0.0,
                    "window_end_sec": round(win_len / float(sr_int), 2),
                }
                return y_sliced, sr_int, full_dur, scope
            return (
                y_arr,
                sr_int,
                full_dur,
                {"mode": "full", "full_duration_sec": full_dur, "window_start_sec": 0.0, "window_end_sec": full_dur},
            )
    finally:
        if tmp_vid_wav and os.path.exists(tmp_vid_wav):
            try:
                os.remove(tmp_vid_wav)
            except OSError:
                pass


def _wav_bytes_from_array(y: np.ndarray, sr: int, slowdown_factor: float = 1.0) -> bytes:
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    factor = max(0.05, min(1.0, float(slowdown_factor)))
    playback_sr = max(8000, min(48000, int(round(sr * factor)))) if slowdown_factor < 0.999 else int(sr)
    buf = io.BytesIO()
    sf.write(buf, y_arr, playback_sr, format="WAV")
    return buf.getvalue()


def _audio_src_or_url(
    y: np.ndarray,
    sr: int,
    stream_url: str,
    slowdown_factor: float = 1.0,
) -> str:
    """Inline WAV base64 only for short clips (<=20 s); stream via HTTP URL for larger files."""
    if len(y) <= int(sr * INLINE_AUDIO_B64_MAX_SEC):
        return time_expand_audio_b64(y, sr, slowdown_factor=slowdown_factor)
    return stream_url


def _safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip().lower()).strip("_")
    if not cleaned:
        raise HTTPException(status_code=400, detail="Invalid class name.")
    return cleaned


class AppState:
    """Thread-safe shared state for taxon predictors, baseline pools, and background jobs."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.predictors: dict[str, AcousticPredictor] = {}
        self.visual_predictor: Optional[VisualPredictor] = None
        self.media_jobs: dict[str, dict[str, Any]] = {}
        self.forensics_jobs: dict[str, dict[str, Any]] = {}
        self.batch_jobs: dict[str, dict[str, Any]] = {}
        self.dolphin_jobs: dict[str, dict[str, Any]] = {}
        self.ltsa_jobs: dict[str, dict[str, Any]] = {}
        self.aplose_sessions: dict[str, dict[str, Any]] = {}
        self.vision_jobs: dict[str, dict[str, Any]] = {}
        self.hf_jobs: dict[str, dict[str, Any]] = {}
        self.train_jobs: dict[str, dict[str, Any]] = {
            "acoustic": {"status": "idle", "history": [], "message": "Ready", "result": None},
            "visual": {"status": "idle", "history": [], "message": "Ready", "result": None},
            "behavior": {"status": "idle", "history": [], "message": "Ready", "result": None},
        }

    def get_visual_predictor(self) -> VisualPredictor:
        with self.lock:
            if self.visual_predictor is None:
                self.visual_predictor = VisualPredictor()
            return self.visual_predictor

    def refresh_visual_predictor(self) -> VisualPredictor:
        with self.lock:
            self.visual_predictor = VisualPredictor()
            return self.visual_predictor

    def get_predictor(self, taxon_id: str = "universal") -> AcousticPredictor:
        tid = get_taxon_profile(taxon_id).id
        with self.lock:
            if tid not in self.predictors:
                pred = AcousticPredictor(taxon_id=tid)
                pred.load_baseline_pool(
                    raw_images_dir="raw_images",
                    raw_audio_dir="raw_audio",
                    audio_to_spec_fn=lambda y, sr: audio_to_pil_spectrogram(
                        y, sr, cmap="gray", taxon_id=tid
                    ),
                    taxon_id=tid,
                )
                self.predictors[tid] = pred
            return self.predictors[tid]

    def refresh_predictors(self, taxon_id: Optional[str] = None) -> AcousticPredictor:
        tid = get_taxon_profile(taxon_id).id if taxon_id else "universal"
        with self.lock:
            self.predictors.clear()
            pred = AcousticPredictor(taxon_id=tid)
            pred.load_baseline_pool(
                raw_images_dir="raw_images",
                raw_audio_dir="raw_audio",
                audio_to_spec_fn=lambda y, sr: audio_to_pil_spectrogram(
                    y, sr, cmap="gray", taxon_id=tid
                ),
                taxon_id=tid,
            )
            self.predictors[tid] = pred
            return pred


state = AppState()

app = FastAPI(
    title="Bioacoustics Suite API",
    version="1.0.0",
    description="User-trainable multi-taxa bioacoustic classification, Praat physics forensics, WebSocket radar, and wildlife tracking for birds, marine mammals, and terrestrial species.",
)


@app.middleware("http")
async def _api_token_guard(request: Request, call_next):
    """Enforce Bearer token auth on /api/* when BIOSUITE_API_TOKEN is configured."""
    token = os.environ.get("BIOSUITE_API_TOKEN", "").strip()
    if token and request.url.path.startswith("/api/") and request.url.path != "/api/health":
        auth = request.headers.get("authorization", "")
        prefix = "Bearer "
        supplied = auth[len(prefix):].strip() if auth.startswith(prefix) else ""
        if not hmac.compare_digest(supplied, token):
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing or invalid Bearer token."},
                headers={"WWW-Authenticate": "Bearer"},
            )
    return await call_next(request)


@app.get("/api/run-manifests/{manifest_id}")
def get_run_manifest_endpoint(manifest_id: str) -> dict[str, Any]:
    try:
        uuid.UUID(manifest_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Run manifest not found.")
    manifest_path = os.path.join(
        JOBS_ROOT, "run_manifests", manifest_id, "run_manifest.json"
    )
    if not os.path.isfile(manifest_path):
        raise HTTPException(status_code=404, detail="Run manifest not found.")
    with open(manifest_path, "r", encoding="utf-8") as source:
        return json.load(source)


class ProjectCreateRequest(BaseModel):
    name: str
    root_dir: str
    hydrophone_sensitivity_db: Optional[float] = None
    species_preset: str = "marine_cetacean"
    config: dict[str, Any] = Field(default_factory=dict)


class ProjectLtsaRequest(BaseModel):
    time_bin_sec: float = 5.0
    freq_bin_hz: float = 200.0
    max_freq_hz: Optional[float] = None


class ProjectAnnotationCreate(BaseModel):
    file_id: str
    start_sec: float
    end_sec: float
    min_hz: float = 0.0
    max_hz: float = 0.0
    label: str
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    source: str = "human"
    verified_status: str = "pending"


class ProjectAnnotationUpdate(BaseModel):
    verified_status: Optional[str] = None
    label: Optional[str] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)


class ProjectRetrainRequest(BaseModel):
    seed: int = 42
    val_ratio: float = Field(0.1, ge=0.0, lt=1.0)
    test_ratio: float = Field(0.1, ge=0.0, lt=1.0)
    backbone: str = "resnet18"
    mode: str = Field("probe", pattern="^(probe|cnn)$")
    epochs: int = Field(1, ge=1, le=50)
    lr: float = 5e-4


def _run_project_ltsa(
    project_id: str,
    job_id: str,
    request: ProjectLtsaRequest,
) -> None:
    job = PROJECT_LTSAS[job_id]
    try:
        def _progress(done: int, total: int, filename: str) -> None:
            with PROJECT_LTSAS_LOCK:
                job.update(
                    status="running",
                    progress=done / max(1, total),
                    completed_bins=done,
                    total_bins=total,
                    message=f"Processing {filename}",
                )

        metadata = project_store.build_project_ltsa(
            project_id,
            os.path.join(JOBS_ROOT, "project_ltsa", job_id),
            db_path=PROJECT_DB_PATH,
            time_bin_sec=request.time_bin_sec,
            freq_bin_hz=request.freq_bin_hz,
            max_freq_hz=request.max_freq_hz,
            progress_callback=_progress,
        )
        with PROJECT_LTSAS_LOCK:
            job.update(status="completed", progress=1.0, metadata=metadata, message="LTSA ready.")
    except Exception as exc:
        with PROJECT_LTSAS_LOCK:
            job.update(status="failed", message=str(exc), error=str(exc))


def _get_project_ltsa_job(project_id: str, job_id: str) -> dict[str, Any]:
    with PROJECT_LTSAS_LOCK:
        job = PROJECT_LTSAS.get(job_id)
        if not job or job["project_id"] != project_id:
            raise HTTPException(status_code=404, detail="Project LTSA job not found.")
        return dict(job)


@app.post("/api/projects")
def create_project_endpoint(
    req: ProjectCreateRequest, background_tasks: BackgroundTasks
) -> dict[str, Any]:
    try:
        project = project_store.create_project(
            name=req.name,
            root_dir=req.root_dir,
            hydrophone_sensitivity_db=req.hydrophone_sensitivity_db,
            species_preset=req.species_preset,
            config=req.config,
            db_path=PROJECT_DB_PATH,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    background_tasks.add_task(project_store.index_project_audio, project["id"], db_path=PROJECT_DB_PATH)
    return {"project": project, "indexing": True}


@app.post("/api/audio/open-large")
async def open_large_audio_endpoint(
    file: UploadFile = File(...),
    hydrophone_sensitivity_db: Optional[float] = Form(-165.0),
    species_preset: str = Form("marine_cetacean"),
) -> dict[str, Any]:
    """Stream a large (150 MB - 2 GB+) WAV/FLAC file to disk in 4 MB chunks and index it for lazy slicing."""
    orig_name = os.path.basename(file.filename or "recording.wav")
    ext = os.path.splitext(orig_name)[1].lower()
    if ext not in (".wav", ".flac"):
        raise HTTPException(
            status_code=400,
            detail="Large-file streaming supports WAV and FLAC recordings.",
        )
    safe_base = re.sub(r"[^a-zA-Z0-9._-]+", "_", orig_name).strip("._") or f"recording{ext}"
    session_id = uuid.uuid4().hex[:12]
    session_dir = os.path.abspath(os.path.join(JOBS_ROOT, "uploaded_sessions", session_id))
    os.makedirs(session_dir, exist_ok=True)
    target_path = os.path.join(session_dir, safe_base)
    try:
        with open(target_path, "wb") as out:
            while True:
                chunk = await file.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        project = project_store.create_project(
            name=os.path.splitext(safe_base)[0],
            root_dir=session_dir,
            hydrophone_sensitivity_db=hydrophone_sensitivity_db,
            species_preset=species_preset,
            db_path=PROJECT_DB_PATH,
        )
        files = project_store.index_project_audio(project["id"], db_path=PROJECT_DB_PATH)
        if not files:
            raise HTTPException(status_code=400, detail="Uploaded file could not be read as valid WAV/FLAC audio.")
        return {"project": project, "audio_files": files, "file": files[0]}
    except HTTPException:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Could not stream large audio file: {exc}") from exc


@app.get("/api/projects")
def list_projects_endpoint() -> dict[str, Any]:
    return {"projects": project_store.list_projects(db_path=PROJECT_DB_PATH)}


@app.get("/api/projects/{project_id}")
def get_project_endpoint(project_id: str) -> dict[str, Any]:
    try:
        project = project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {
        "project": project,
        "audio_files": project_store.list_audio_files(project_id, db_path=PROJECT_DB_PATH),
    }


@app.post("/api/projects/{project_id}/video")
async def attach_project_video_endpoint(
    project_id: str,
    file: UploadFile = File(...),
    video_offset_sec: float = Form(0.0),
) -> dict[str, Any]:
    try:
        project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    filename = os.path.basename(file.filename or "deployment.mp4")
    extension = os.path.splitext(filename)[1].lower()
    if extension not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail="Unsupported video extension.")
    video_dir = os.path.join(JOBS_ROOT, "project_videos", project_id)
    os.makedirs(video_dir, exist_ok=True)
    video_path = os.path.join(video_dir, f"{uuid.uuid4().hex}{extension}")
    try:
        with open(video_path, "wb") as target:
            while chunk := await file.read(1024 * 1024):
                target.write(chunk)
        project = project_store.attach_project_video(
            project_id,
            video_path,
            video_offset_sec=video_offset_sec,
            db_path=PROJECT_DB_PATH,
        )
    except (ValueError, FileNotFoundError) as exc:
        if os.path.exists(video_path):
            os.remove(video_path)
        raise HTTPException(status_code=400, detail=str(exc))
    return {"project": project, "video_url": f"/api/projects/{project_id}/video"}


@app.get("/api/projects/{project_id}/video")
def get_project_video_endpoint(project_id: str) -> FileResponse:
    try:
        project = project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    video_path = project.get("video_path")
    if not video_path or not os.path.isfile(video_path):
        raise HTTPException(status_code=404, detail="Project video is not attached.")
    return FileResponse(video_path)


@app.post("/api/projects/{project_id}/video/analyze")
def analyze_project_video_endpoint(
    project_id: str,
    conf: float = Form(0.5),
    model_path: str = Form(DEFAULT_VISION_MODEL),
) -> dict[str, Any]:
    try:
        project = project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    video_path = project.get("video_path")
    if not video_path or not os.path.isfile(video_path):
        raise HTTPException(status_code=404, detail="Project video is not attached.")
    return _queue_vision_job(video_path, os.path.basename(video_path), conf, model_path)


@app.get("/api/projects/{project_id}/annotations")
def list_project_annotations_endpoint(
    project_id: str,
    file_id: Optional[str] = Query(None),
    verified_status: Optional[str] = Query(None),
) -> dict[str, Any]:
    try:
        project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
        annotations = project_store.list_project_annotations(
            project_id,
            file_id=file_id,
            verified_status=verified_status,
            db_path=PROJECT_DB_PATH,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"annotations": annotations}


@app.post("/api/projects/{project_id}/annotations")
def create_project_annotation_endpoint(
    project_id: str, req: ProjectAnnotationCreate
) -> dict[str, Any]:
    try:
        result = project_store.create_project_annotation(
            project_id=project_id,
            file_id=req.file_id,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            min_hz=req.min_hz,
            max_hz=req.max_hz,
            label=req.label,
            confidence=req.confidence,
            source=req.source,
            verified_status=req.verified_status,
            db_path=PROJECT_DB_PATH,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"annotation": result}


@app.patch("/api/projects/{project_id}/annotations/{annotation_id}")
def update_project_annotation_endpoint(
    project_id: str, annotation_id: str, req: ProjectAnnotationUpdate
) -> dict[str, Any]:
    try:
        updated = project_store.update_project_annotation(
            project_id,
            annotation_id,
            verified_status=req.verified_status,
            label=req.label,
            confidence=req.confidence,
            db_path=PROJECT_DB_PATH,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"annotation": updated}


@app.delete("/api/projects/{project_id}/annotations/{annotation_id}")
def delete_project_annotation_endpoint(project_id: str, annotation_id: str) -> dict[str, Any]:
    if not project_store.delete_project_annotation(
        project_id, annotation_id, db_path=PROJECT_DB_PATH
    ):
        raise HTTPException(status_code=404, detail="Project annotation not found.")
    return {"deleted": True, "id": annotation_id}


MAX_ANNOTATION_IMPORT_BYTES = 20 * 1024 * 1024


async def _parse_annotation_upload(file: UploadFile, kind: str) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(raw) > MAX_ANNOTATION_IMPORT_BYTES:
        raise HTTPException(status_code=413, detail="Annotation file is too large.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    try:
        annotations = parse_annotations(kind, text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "format": kind,
        "source_filename": os.path.basename(file.filename or "annotations"),
        "count": len(annotations),
        "annotations": annotations,
    }


def _persist_imported_annotations(
    project_id: str,
    annotations: list[dict[str, Any]],
    file_id: Optional[str] = None,
) -> dict[str, Any]:
    """Write parsed boxes into the project SQLite annotations table."""
    try:
        project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
        files = project_store.list_audio_files(project_id, db_path=PROJECT_DB_PATH)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if not files:
        raise HTTPException(status_code=400, detail="This project has no indexed audio files.")
    by_id = {item["id"]: item for item in files}
    if file_id is not None and file_id not in by_id:
        raise HTTPException(status_code=404, detail="Audio file not found in this project.")
    by_name = {os.path.basename(item["filepath"]).lower(): item for item in files}
    persisted: list[dict[str, Any]] = []
    skipped = 0
    for item in annotations:
        if file_id:
            record = by_id[file_id]
        else:
            record = by_name.get(
                os.path.basename(str(item.get("filename") or "")).lower()
            ) or files[0]
        nyquist = float(record["sample_rate"]) / 2.0
        duration = float(record["duration_sec"])
        start = min(max(0.0, float(item["start_sec"])), max(0.0, duration - 0.001))
        end = min(max(float(item["end_sec"]), start + 0.001), duration)
        low = min(max(0.0, float(item.get("min_hz") or 0.0)), nyquist)
        high = min(max(float(item.get("max_hz") or nyquist), low), nyquist)
        if end <= start or high < low:
            skipped += 1
            continue
        try:
            persisted.append(
                project_store.create_project_annotation(
                    project_id=project_id,
                    file_id=record["id"],
                    start_sec=start,
                    end_sec=end,
                    min_hz=low,
                    max_hz=high,
                    label=str(item.get("label") or "unlabelled"),
                    confidence=item.get("confidence"),
                    source="human",
                    verified_status="pending",
                    db_path=PROJECT_DB_PATH,
                )
            )
        except (KeyError, ValueError):
            skipped += 1
    return {
        "project_id": project_id,
        "count": len(persisted),
        "imported": len(persisted),
        "skipped": skipped,
        "annotations": persisted,
    }


@app.post("/api/import/raven")
async def import_raven_annotations(file: UploadFile = File(...)) -> dict[str, Any]:
    """Parse a Raven Pro tab-delimited selection table into unified annotations."""
    return await _parse_annotation_upload(file, "raven")


@app.post("/api/import/textgrid")
async def import_textgrid_annotations(file: UploadFile = File(...)) -> dict[str, Any]:
    """Parse a Praat TextGrid interval tier into unified annotations."""
    return await _parse_annotation_upload(file, "textgrid")


@app.post("/api/projects/{project_id}/import/raven")
async def import_project_raven_annotations(
    project_id: str,
    file: UploadFile = File(...),
    file_id: Optional[str] = Form(None),
) -> dict[str, Any]:
    """Import Raven selections and persist them in the project SQLite table."""
    parsed = await _parse_annotation_upload(file, "raven")
    return _persist_imported_annotations(project_id, parsed["annotations"], file_id=file_id)


@app.post("/api/projects/{project_id}/import/textgrid")
async def import_project_textgrid_annotations(
    project_id: str,
    file: UploadFile = File(...),
    file_id: Optional[str] = Form(None),
) -> dict[str, Any]:
    """Import Praat TextGrid intervals and persist them in the project table."""
    parsed = await _parse_annotation_upload(file, "textgrid")
    return _persist_imported_annotations(project_id, parsed["annotations"], file_id=file_id)


@app.get("/api/projects/{project_id}/summary")
def project_deployment_summary(
    project_id: str,
    window_sec: float = Query(10.0, gt=0, le=30),
) -> dict[str, Any]:
    """Per-file click, buzz, whistle and soundscape activity for a deployment."""
    try:
        return compute_project_summary(
            project_id, db_path=PROJECT_DB_PATH, window_sec=window_sec
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/projects/{project_id}/summary.csv")
def project_deployment_summary_csv(
    project_id: str,
    window_sec: float = Query(10.0, gt=0, le=30),
) -> Response:
    """CSV export of the deployment activity timeline summary."""
    try:
        summary = compute_project_summary(
            project_id, db_path=PROJECT_DB_PATH, window_sec=window_sec
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    filename = f"{summary['project_name'].replace(' ', '_')}_deployment_activity.csv"
    return _export_response(
        summary_to_csv(summary),
        "text/csv; charset=utf-8",
        filename,
        extra={
            "export_type": "deployment_activity_csv",
            "project_id": project_id,
            "totals": summary["totals"],
        },
    )


@app.post("/api/projects/{project_id}/active-learning/retrain")
def retrain_project_probe(
    project_id: str, req: ProjectRetrainRequest
) -> dict[str, Any]:
    try:
        project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
        round_number = len(
            project_store.list_project_model_runs(project_id, db_path=PROJECT_DB_PATH)
        ) + 1
        data_dir = os.path.join(
            JOBS_ROOT, "project_training", project_id, f"round_{round_number:02d}", "dataset"
        )
        output_dir = os.path.dirname(data_dir)
        split_info = build_verified_project_splits(
            project_id,
            data_dir,
            db_path=PROJECT_DB_PATH,
            seed=req.seed,
            val_ratio=req.val_ratio,
            test_ratio=req.test_ratio,
        )
        if req.mode == "cnn":
            cnn_result = train_acoustic_model(
                data_dir=data_dir,
                model_path=os.path.join(output_dir, "project_cnn.pt"),
                taxon_id="universal",
                backbone=req.backbone,
                epochs=req.epochs,
                lr=req.lr,
                seed=req.seed,
            )
            evaluation = cnn_result.get("evaluation") or {}
            matrix = evaluation.get("confusion_matrix") or []
            total = sum(sum(row) for row in matrix) or 1
            correct = sum(matrix[i][i] for i in range(len(matrix))) if matrix else 0
            metrics = {
                "backend": "torch_cnn",
                "labels": cnn_result.get("classes", []),
                "classes": cnn_result.get("classes", []),
                "confusion_matrix": matrix,
                "per_class": evaluation.get("per_class", []),
                "macro_f1": evaluation.get("macro_f1", 0.0),
                "pr_auc": None,
                "accuracy": round(correct / total, 4),
                "evaluation_split": evaluation.get("split", "val"),
                "seed": req.seed,
                "backbone": req.backbone,
                "epochs": req.epochs,
                "model_path": cnn_result.get("model_path"),
                "history": cnn_result.get("history", []),
            }
            architecture = f"torch_cnn:{req.backbone}"
        else:
            metrics = train_embedding_probe(
                data_dir=data_dir,
                output_dir=output_dir,
                backbone=req.backbone,
                seed=req.seed,
            )
            metrics.setdefault("labels", metrics.get("classes", []))
            metrics.setdefault("pr_auc", metrics.get("macro_pr_auc"))
            metrics.setdefault("accuracy", None)
            if metrics["accuracy"] is None:
                matrix = metrics.get("confusion_matrix") or []
                total = sum(sum(row) for row in matrix) or 1
                correct = sum(matrix[i][i] for i in range(len(matrix))) if matrix else 0
                metrics["accuracy"] = round(correct / total, 4)
            metrics["backend"] = "few_shot_probe"
            architecture = f"embedding_probe:{req.backbone}"
        run = project_store.record_project_model_run(
            project_id=project_id,
            architecture=architecture,
            seed=req.seed,
            metrics=metrics,
            checkpoint_path=metrics["model_path"],
            manifest={
                "round": round_number,
                "split": split_info,
                "mode": req.mode,
                "epochs": req.epochs,
            },
            db_path=PROJECT_DB_PATH,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "round": round_number,
        "mode": req.mode,
        "split": split_info,
        "metrics": metrics,
        "run": run,
        "history": project_store.list_project_model_runs(
            project_id, db_path=PROJECT_DB_PATH
        ),
    }


@app.post("/api/projects/{project_id}/index")
def index_project_endpoint(project_id: str, background_tasks: BackgroundTasks) -> dict[str, Any]:
    try:
        project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    background_tasks.add_task(project_store.index_project_audio, project_id, db_path=PROJECT_DB_PATH)
    return {"project_id": project_id, "indexing": True}


@app.get("/api/projects/{project_id}/files/{file_id}/slice")
def get_project_audio_slice(
    project_id: str,
    file_id: str,
    start_sec: float = Query(..., ge=0),
    duration_sec: float = Query(..., gt=0, le=30),
) -> Response:
    try:
        samples, sample_rate = project_store.read_audio_slice(
            project_id,
            file_id,
            start_sec,
            duration_sec,
            db_path=PROJECT_DB_PATH,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    output = io.BytesIO()
    sf.write(output, samples, sample_rate, format="WAV")
    return Response(
        content=output.getvalue(),
        media_type="audio/wav",
        headers={"X-Sample-Rate": str(sample_rate)},
    )


@app.post("/api/projects/{project_id}/ltsa")
def start_project_ltsa(
    project_id: str,
    request: ProjectLtsaRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    try:
        project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    job_id = uuid.uuid4().hex[:12]
    PROJECT_LTSAS[job_id] = {
        "job_id": job_id,
        "project_id": project_id,
        "status": "queued",
        "progress": 0.0,
        "message": "Queued project LTSA.",
    }
    background_tasks.add_task(_run_project_ltsa, project_id, job_id, request)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/projects/{project_id}/ltsa/{job_id}")
def get_project_ltsa(project_id: str, job_id: str) -> dict[str, Any]:
    job = _get_project_ltsa_job(project_id, job_id)
    if job["status"] != "completed":
        return {key: value for key, value in job.items() if key != "metadata"}
    preview = project_store.read_project_ltsa_preview(job["metadata"])
    preview["file_map"] = [
        {key: value for key, value in item.items() if key != "file_path"}
        for item in preview["file_map"]
    ]
    return {"job_id": job_id, "status": "completed", **preview}


class ProjectAnalyzeRequest(BaseModel):
    start_sec: float = Field(0.0, ge=0.0)
    duration_sec: float = Field(8.0, gt=0.0, le=30.0)
    click_highpass_hz: float = 5000.0
    min_ici_ms: float = 2.0
    threshold_sigma: float = 6.0
    buzz_threshold_ms: float = 12.0
    whistle_fmin_hz: float = 2000.0
    whistle_fmax_hz: float = 30000.0
    snr_percentile: float = 82.0
    detect_gpl: bool = True
    gpl_nu: float = 2.5
    detect_baleen: bool = False
    baleen_fmin_hz: float = 15.0
    baleen_fmax_hz: float = 600.0
    mic_spacing_m: float = 0.5
    cluster_whistles: bool = True


class ProjectForensicsRequest(BaseModel):
    start_sec: float = Field(0.0, ge=0.0)
    duration_sec: float = Field(2.0, gt=0.0, le=30.0)
    taxon_id: str = "universal"


class ProjectIndicesRequest(BaseModel):
    file_id: str
    start_sec: float = 0.0
    duration_sec: float = 60.0


class ProjectMeasureRequest(BaseModel):
    file_id: str
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    min_hz: float = Field(0.0, ge=0.0)
    max_hz: float = Field(0.0, ge=0.0)


def _split_project_slice(samples: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return (mono, channels) from a native-rate slice without resampling."""
    array = np.asarray(samples, dtype=np.float32)
    if array.ndim == 1:
        mono = array
        channels = array[np.newaxis, :]
    else:
        channels = array.T
        mono = np.mean(channels, axis=0)
    return np.ascontiguousarray(mono, dtype=np.float32), np.ascontiguousarray(channels, dtype=np.float32)


def _band_measurement(
    y: np.ndarray, sr: int, min_hz: float, max_hz: float
) -> dict[str, float]:
    """Peak frequency/power and band SNR from a Hann-windowed Welch PSD."""
    from scipy.signal import welch

    signal = np.asarray(y, dtype=np.float32)
    if signal.size < 16:
        raise ValueError("Audio slice is too short to measure.")
    nperseg = int(min(len(signal), max(256, min(8192, sr // 4))))
    freqs, power = welch(signal, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    db = 10.0 * np.log10(np.maximum(power, 1e-20))
    nyquist = sr / 2.0
    low = max(0.0, float(min_hz))
    high = min(nyquist, float(max_hz)) if max_hz > 0 else nyquist
    if high <= low:
        high = nyquist
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        raise ValueError("Frequency band lies outside the recording Nyquist limit.")
    band_db = db[mask]
    peak_index = int(np.argmax(band_db))
    peak_freq = float(freqs[mask][peak_index])
    peak_power = float(band_db[peak_index])
    noise = float(np.median(db[~mask])) if np.any(~mask) else float(np.median(db))
    return {
        "peak_freq_hz": round(peak_freq, 2),
        "peak_power_db": round(peak_power, 3),
        "snr_db": round(max(0.0, peak_power - noise), 3),
        "low_freq_hz": round(low, 2),
        "high_freq_hz": round(high, 2),
    }


@app.post("/api/projects/{project_id}/files/{file_id}/analyze")
def analyze_project_slice(
    project_id: str, file_id: str, req: ProjectAnalyzeRequest
) -> dict[str, Any]:
    """Run the Python TKEO click, whistle, moan and GPL detectors on an indexed slice."""
    try:
        record, _path = project_store.get_audio_file(project_id, file_id, db_path=PROJECT_DB_PATH)
        samples, sr = project_store.read_audio_slice(
            project_id,
            file_id,
            req.start_sec,
            req.duration_sec,
            db_path=PROJECT_DB_PATH,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    mono, channels = _split_project_slice(samples)
    clicks_res = detect_dolphin_clicks(
        y=mono,
        sr=int(sr),
        highpass_hz=req.click_highpass_hz,
        min_ici_ms=req.min_ici_ms,
        threshold_sigma=req.threshold_sigma,
        buzz_threshold_ms=req.buzz_threshold_ms,
    )
    whistle_res = extract_whistle_contours(
        y=mono,
        sr=int(sr),
        fmin_hz=req.whistle_fmin_hz,
        fmax_hz=req.whistle_fmax_hz,
        snr_percentile=req.snr_percentile,
    )
    if req.cluster_whistles and whistle_res["whistles"]:
        clusters = cluster_signature_whistles(whistle_res["whistles"])
        whistle_res["whistles"] = clusters["whistles"]
        whistle_res["clusters"] = clusters["clusters"]
        whistle_res["num_clusters"] = clusters["num_clusters"]
    clicks_res["clicks"] = compute_click_bearings_and_snapshots(
        y_raw=channels,
        sr=int(sr),
        clicks=clicks_res["clicks"],
        mic_spacing_m=req.mic_spacing_m,
    )
    classified, classifier_info = _apply_click_classifier_rule(
        clicks_res["clicks"], rule="all"
    )
    clicks_res["clicks"] = classified
    gpl_res = (
        detect_gpl_events(
            mono,
            int(sr),
            fmin_hz=req.baleen_fmin_hz,
            fmax_hz=max(req.baleen_fmax_hz, 1200.0),
            nu=req.gpl_nu,
        )
        if req.detect_gpl
        else None
    )
    baleen_res = (
        detect_baleen_moans(
            mono, int(sr), fmin_hz=req.baleen_fmin_hz, fmax_hz=req.baleen_fmax_hz
        )
        if req.detect_baleen
        else None
    )
    detector_parameters = {
        "click_highpass_hz": req.click_highpass_hz,
        "min_ici_ms": req.min_ici_ms,
        "threshold_sigma": req.threshold_sigma,
        "buzz_threshold_ms": req.buzz_threshold_ms,
        "whistle_fmin_hz": req.whistle_fmin_hz,
        "whistle_fmax_hz": req.whistle_fmax_hz,
        "snr_percentile": req.snr_percentile,
        "gpl_nu": req.gpl_nu,
        "detect_gpl": req.detect_gpl,
        "detect_baleen": req.detect_baleen,
        "mic_spacing_m": req.mic_spacing_m,
    }
    job_id = uuid.uuid4().hex[:12]
    with PROJECT_ANALYSES_LOCK:
        if len(PROJECT_ANALYSES) > 20:
            PROJECT_ANALYSES.pop(next(iter(PROJECT_ANALYSES)), None)
        PROJECT_ANALYSES[job_id] = {
            "kind": "detections",
            "project_id": project_id,
            "file_id": file_id,
            "filename": os.path.splitext(os.path.basename(record["filepath"]))[0],
            "start_sec": float(req.start_sec),
            "duration_sec": float(req.duration_sec),
            "sample_rate": int(sr),
            "input_audio_sha256": record.get("sha256"),
            "detector_parameters": detector_parameters,
            "clicks": clicks_res["clicks"],
            "whistles": whistle_res["whistles"],
        }

    preview_step = max(1, len(mono) // 1400)
    return {
        "job_id": job_id,
        "file_id": file_id,
        "filename": record["filepath"],
        "start_sec": float(req.start_sec),
        "duration_sec": round(len(mono) / float(sr), 6),
        "sample_rate": int(sr),
        "nyquist_hz": int(sr) // 2,
        "channels": int(channels.shape[0]),
        "clicks_analysis": clicks_res,
        "whistles_analysis": whistle_res,
        "baleen_analysis": baleen_res,
        "gpl_analysis": gpl_res,
        "click_classifier": classifier_info,
        "detector_parameters": detector_parameters,
        "waveform_preview": {
            "times": [
                round(float(index) / sr, 5)
                for index in range(0, len(mono), preview_step)
            ],
            "amplitudes": [
                round(float(value), 5) for value in mono[::preview_step]
            ],
        },
    }


@app.post("/api/projects/{project_id}/files/{file_id}/forensics")
def analyze_project_forensics(
    project_id: str, file_id: str, req: ProjectForensicsRequest
) -> dict[str, Any]:
    """Run the Python parselmouth/Praat pipeline on an indexed native-rate slice."""
    try:
        record, _path = project_store.get_audio_file(project_id, file_id, db_path=PROJECT_DB_PATH)
        samples, sr = project_store.read_audio_slice(
            project_id, file_id, req.start_sec, req.duration_sec, db_path=PROJECT_DB_PATH
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    mono, _channels = _split_project_slice(samples)
    try:
        praat_res = extract_praat_features(
            y=mono, sr=int(sr), taxon_id=req.taxon_id, max_window_sec=req.duration_sec
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Praat analysis failed: {exc}")
    summary = praat_res["summary"]
    job_id = uuid.uuid4().hex[:12]
    duration = round(len(mono) / float(sr), 6)
    with PROJECT_ANALYSES_LOCK:
        if len(PROJECT_ANALYSES) > 20:
            PROJECT_ANALYSES.pop(next(iter(PROJECT_ANALYSES)), None)
        PROJECT_ANALYSES[job_id] = {
            "kind": "forensics",
            "project_id": project_id,
            "file_id": file_id,
            "filename": os.path.splitext(os.path.basename(record["filepath"]))[0],
            "start_sec": float(req.start_sec),
            "duration_sec": duration,
            "sample_rate": int(sr),
            "input_audio_sha256": record.get("sha256"),
            "dsp_parameters": {
                "taxon_id": req.taxon_id,
                "praat_window_sec": req.duration_sec,
            },
            "summary": summary,
        }
    return {
        "job_id": job_id,
        "file_id": file_id,
        "start_sec": float(req.start_sec),
        "duration_sec": duration,
        "sample_rate": int(sr),
        "praat": {
            "summary": summary,
            "contours": praat_res["contours"],
            "spectrogram_shape": praat_res["spectrogram_shape"],
        },
        "summary": summary,
    }


@app.post("/api/projects/{project_id}/measure")
def measure_project_selection(project_id: str, req: ProjectMeasureRequest) -> dict[str, Any]:
    """Backend peak frequency, peak power and SNR for one selection box."""
    if req.end_sec <= req.start_sec:
        raise HTTPException(status_code=400, detail="end_sec must be greater than start_sec.")
    try:
        samples, sr = project_store.read_audio_slice(
            project_id,
            req.file_id,
            req.start_sec,
            min(30.0, req.end_sec - req.start_sec),
            db_path=PROJECT_DB_PATH,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    mono, _channels = _split_project_slice(samples)
    try:
        measurement = _band_measurement(mono, int(sr), req.min_hz, req.max_hz)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {**measurement, "file_id": req.file_id, "sample_rate": int(sr)}


def _project_analysis_job(job_id: str) -> dict[str, Any]:
    with PROJECT_ANALYSES_LOCK:
        job = PROJECT_ANALYSES.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Project analysis job not found or expired.")
    return dict(job)


@app.get("/api/project-analyses/{job_id}/raven")
def download_project_analysis_raven(job_id: str) -> Response:
    job = _project_analysis_job(job_id)
    if job["kind"] != "detections":
        raise HTTPException(status_code=400, detail="This job has no detection table.")
    table = build_raven_selection_table(
        clicks=job["clicks"],
        whistles=job["whistles"],
        click_low_hz=float(job["detector_parameters"]["click_highpass_hz"]),
        sr=int(job["sample_rate"]),
    )
    return _export_response(
        table,
        "text/tab-separated-values; charset=utf-8",
        f"{job['filename']}_raven_selections.txt",
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sample_rate"),
        detector_parameters=job.get("detector_parameters"),
        extra={
            "export_type": "raven_selection_table",
            "job_id": job_id,
            "project_id": job.get("project_id"),
            "file_id": job.get("file_id"),
            "start_sec": job.get("start_sec"),
        },
    )


@app.get("/api/project-analyses/{job_id}/textgrid")
def download_project_analysis_textgrid(job_id: str) -> Response:
    job = _project_analysis_job(job_id)
    start = float(job.get("start_sec", 0.0))
    duration = float(job.get("duration_sec", 1.0))
    if job["kind"] == "detections":
        intervals = [
            {
                "start_time": max(0.0, float(w["start_sec"]) - start if start else float(w["start_sec"])),
                "end_time": max(0.0, float(w["end_sec"]) - start if start else float(w["end_sec"])),
                "label": f"Whistle:{w['sweep_shape']}",
            }
            for w in job.get("whistles", [])
        ]
        if not intervals:
            intervals = [
                {
                    "start_time": max(0.0, float(c["time_sec"]) - 0.002),
                    "end_time": float(c["time_sec"]) + 0.002,
                    "label": c.get("click_species_class") or c.get("type", "click"),
                }
                for c in job.get("clicks", [])[:500]
            ]
        dsp_parameters = job.get("detector_parameters")
        detector_parameters = job.get("detector_parameters")
    else:
        label = job.get("summary", {}).get("hnr_classification", "vocalization")
        intervals = [{"start_time": 0.0, "end_time": duration, "label": label}]
        dsp_parameters = job.get("dsp_parameters")
        detector_parameters = None
    textgrid = export_praat_textgrid(
        intervals or [{"start_time": 0.0, "end_time": duration, "label": "silence"}],
        total_duration=max(duration, 0.01),
        tier_name="biosuite_analysis",
    )
    return _export_response(
        textgrid,
        "text/plain; charset=utf-8",
        f"{job['filename']}.TextGrid",
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sample_rate"),
        dsp_parameters=dsp_parameters,
        detector_parameters=detector_parameters,
        extra={"export_type": "praat_textgrid", "job_id": job_id},
    )


@app.get("/api/project-analyses/{job_id}/clicks.csv")
def download_project_analysis_clicks_csv(job_id: str) -> Response:
    job = _project_analysis_job(job_id)
    if job["kind"] != "detections":
        raise HTTPException(status_code=400, detail="This job has no click table.")
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([
        "ID", "Time(s)", "Amplitude", "Peak_Freq(kHz)", "Centroid(kHz)",
        "ICI(ms)", "Type", "Species_Class", "Bearing(deg)",
    ])
    for click in job.get("clicks", []):
        writer.writerow([
            click.get("id"), click.get("time_sec"), click.get("amplitude"),
            click.get("peak_freq_khz"), click.get("centroid_khz"), click.get("ici_ms"),
            click.get("type"), click.get("click_species_class"), click.get("bearing_deg"),
        ])
    return _export_response(
        out.getvalue(),
        "text/csv; charset=utf-8",
        f"{job['filename']}_clicks.csv",
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sample_rate"),
        detector_parameters=job.get("detector_parameters"),
        extra={"export_type": "click_detections", "job_id": job_id},
    )


@app.get("/api/projects/{project_id}/export/raven")
def export_project_annotations_raven(project_id: str) -> Response:
    """Raven Pro selection table built from SQLite annotations, with backend measurements."""
    try:
        project = project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
        annotations = project_store.list_project_annotations(project_id, db_path=PROJECT_DB_PATH)
        files = project_store.list_audio_files(project_id, db_path=PROJECT_DB_PATH)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    file_lookup = {item["id"]: item for item in files}
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow([
        "Selection", "View", "Channel", "Begin File", "Begin Time (s)", "End Time (s)",
        "Low Freq (Hz)", "High Freq (Hz)", "Delta Time (s)", "Delta Freq (Hz)",
        "Peak Freq (Hz)", "Peak Power (dB)", "SNR (dB)", "Annotation",
        "Confidence", "Status",
    ])
    for index, annotation in enumerate(annotations[:2000], start=1):
        delta_time = float(annotation["end_sec"]) - float(annotation["start_sec"])
        delta_freq = float(annotation["max_hz"]) - float(annotation["min_hz"])
        peak_freq = peak_power = snr = ""
        file_info = file_lookup.get(annotation.get("file_id"))
        if file_info is not None:
            try:
                samples, sr = project_store.read_audio_slice(
                    project_id,
                    annotation["file_id"],
                    float(annotation["start_sec"]),
                    min(30.0, max(0.002, delta_time)),
                    db_path=PROJECT_DB_PATH,
                )
                mono, _channels = _split_project_slice(samples)
                measurement = _band_measurement(
                    mono, int(sr), float(annotation["min_hz"]), float(annotation["max_hz"])
                )
                peak_freq = measurement["peak_freq_hz"]
                peak_power = measurement["peak_power_db"]
                snr = measurement["snr_db"]
            except (ValueError, OSError, KeyError):
                pass
        writer.writerow([
            index, "Spectrogram 1", 1,
            annotation.get("filename") or "",
            round(float(annotation["start_sec"]), 5),
            round(float(annotation["end_sec"]), 5),
            round(float(annotation["min_hz"]), 2),
            round(float(annotation["max_hz"]), 2),
            round(delta_time, 5), round(delta_freq, 2),
            peak_freq, peak_power, snr,
            annotation["label"],
            annotation.get("confidence") if annotation.get("confidence") is not None else "",
            annotation.get("verified_status", "pending"),
        ])
    return _export_response(
        out.getvalue(),
        "text/tab-separated-values; charset=utf-8",
        f"{project['name'].replace(' ', '_')}_raven_selections.txt",
        dsp_parameters={"view": "Spectrogram 1", "backend": "biosuite"},
        extra={
            "export_type": "project_raven_selection_table",
            "project_id": project_id,
            "audio_files": [
                {
                    "filepath": item["filepath"],
                    "sha256": item["sha256"],
                    "sample_rate": item["sample_rate"],
                }
                for item in files
            ],
            "annotation_count": len(annotations),
        },
    )


@app.get("/api/projects/{project_id}/export/textgrid")
def export_project_annotations_textgrid(project_id: str) -> Response:
    try:
        project = project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
        annotations = project_store.list_project_annotations(project_id, db_path=PROJECT_DB_PATH)
        files = project_store.list_audio_files(project_id, db_path=PROJECT_DB_PATH)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    total_duration = max(
        [float(item["duration_sec"]) for item in files] + [0.01]
    )
    intervals = [
        {
            "start_time": float(annotation["start_sec"]),
            "end_time": float(annotation["end_sec"]),
            "label": annotation["label"],
        }
        for annotation in annotations
    ]
    textgrid = export_praat_textgrid(
        intervals or [{"start_time": 0.0, "end_time": total_duration, "label": "empty"}],
        total_duration=total_duration,
        tier_name="annotation",
    )
    return _export_response(
        textgrid,
        "text/plain; charset=utf-8",
        f"{project['name'].replace(' ', '_')}.TextGrid",
        dsp_parameters={"tier": "annotation"},
        extra={
            "export_type": "project_praat_textgrid",
            "project_id": project_id,
            "audio_files": [
                {"filepath": item["filepath"], "sha256": item["sha256"], "sample_rate": item["sample_rate"]}
                for item in files
            ],
        },
    )


@app.get("/api/projects/{project_id}/export/csv")
def export_project_annotations_csv(project_id: str) -> Response:
    try:
        project = project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
        annotations = project_store.list_project_annotations(project_id, db_path=PROJECT_DB_PATH)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([
        "annotation_id", "file_id", "filename", "start_sec", "end_sec",
        "min_hz", "max_hz", "label", "confidence", "source", "verified_status",
    ])
    for item in annotations:
        writer.writerow([
            item["id"], item.get("file_id"), item.get("filename"),
            item["start_sec"], item["end_sec"], item["min_hz"], item["max_hz"],
            item["label"], item.get("confidence"), item.get("source"), item.get("verified_status"),
        ])
    return _export_response(
        out.getvalue(),
        "text/csv; charset=utf-8",
        f"{project['name'].replace(' ', '_')}_annotations.csv",
        extra={"export_type": "project_annotations_csv", "project_id": project_id},
    )


def _latex_escape(value: Any) -> str:
    text = str(value)
    for source, target in (
        ("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
        ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
        ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
    ):
        text = text.replace(source, target)
    return text


def _zip_response(entries: dict[str, str | bytes], filename: str) -> Response:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            archive.writestr(name, data)
    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _indices_csv(rows: list[dict[str, Any]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([
        "file_id", "filename", "start_sec", "duration_sec", "sample_rate",
        "ACI", "ADI", "AEI", "BIO", "NDSI", "band_low_hz", "band_high_hz",
    ])
    for row in rows:
        writer.writerow([
            row.get("file_id"), row.get("filename"), row.get("start_sec"),
            row.get("duration_sec"), row.get("sample_rate"),
            row.get("aci"), row.get("adi"), row.get("aei"), row.get("bio"), row.get("ndsi"),
            (row.get("band_hz") or [None, None])[0], (row.get("band_hz") or [None, None])[1],
        ])
    return out.getvalue()


def _summary_tex(title: str, rows: list[tuple[str, Any]], *, index_rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{_latex_escape(title)}}}",
        r"\begin{tabular}{lr}",
        r"\hline",
        r"Metric & Value \\",
        r"\hline",
    ]
    for label, value in rows:
        if isinstance(value, float):
            rendered = f"{value:.4f}"
        else:
            rendered = _latex_escape(value)
        lines.append(f"{_latex_escape(label)} & {rendered} \\\\")
    if index_rows:
        lines.append(r"\hline")
        means = {
            key: sum(float(row.get(key) or 0.0) for row in index_rows) / len(index_rows)
            for key in ("aci", "adi", "aei", "bio", "ndsi")
        }
        for key, label in (("aci", "Mean ACI"), ("adi", "Mean ADI"), ("aei", "Mean AEI"),
                           ("bio", "Mean BIO"), ("ndsi", "Mean NDSI")):
            lines.append(f"{label} & {means[key]:.4f} \\\\")
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _project_index_rows(project_id: str, files: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in files[:limit]:
        try:
            samples, sr = project_store.read_audio_slice(
                project_id, item["id"], 0.0,
                min(60.0, float(item.get("duration_sec") or 60.0)),
                db_path=PROJECT_DB_PATH,
            )
            mono, _channels = _split_project_slice(samples)
            result = compute_diversity_indices(mono, int(sr))
            rows.append({
                **result, "file_id": item["id"], "filename": item.get("filename"),
                "start_sec": 0.0,
            })
        except (ValueError, KeyError, OSError):
            continue
    return rows


@app.get("/api/project-analyses/{job_id}/bundle.zip")
def download_analysis_thesis_bundle(job_id: str) -> Response:
    """Zip one analysis into a thesis-ready, reproducible bundle."""
    job = _project_analysis_job(job_id)
    if job["kind"] != "detections":
        raise HTTPException(status_code=400, detail="This job has no detection tables.")
    start = float(job.get("start_sec", 0.0))
    duration = float(job.get("duration_sec", 1.0))
    table = build_raven_selection_table(
        clicks=job["clicks"], whistles=job["whistles"],
        click_low_hz=float(job["detector_parameters"]["click_highpass_hz"]),
        sr=int(job["sample_rate"]),
    )
    intervals = [
        {
            "start_time": max(0.0, float(w["start_sec"]) - start),
            "end_time": max(0.0, float(w["end_sec"]) - start),
            "label": f"Whistle:{w['sweep_shape']}",
        }
        for w in job.get("whistles", [])
    ]
    if not intervals:
        intervals = [
            {"start_time": max(0.0, float(c["time_sec"]) - 0.002),
             "end_time": float(c["time_sec"]) + 0.002,
             "label": c.get("click_species_class") or c.get("type", "click")}
            for c in job.get("clicks", [])[:500]
        ]
    textgrid = export_praat_textgrid(
        intervals or [{"start_time": 0.0, "end_time": max(duration, 0.01), "label": "silence"}],
        total_duration=max(duration, 0.01), tier_name="biosuite_analysis",
    )
    click_csv = io.StringIO()
    click_writer = csv.writer(click_csv)
    click_writer.writerow(["ID", "Time(s)", "Amplitude", "Peak_Freq(kHz)", "Centroid(kHz)",
                           "ICI(ms)", "Type", "Species_Class", "Bearing(deg)"])
    for click in job.get("clicks", []):
        click_writer.writerow([
            click.get("id"), click.get("time_sec"), click.get("amplitude"),
            click.get("peak_freq_khz"), click.get("centroid_khz"), click.get("ici_ms"),
            click.get("type"), click.get("click_species_class"), click.get("bearing_deg"),
        ])
    whistle_csv = io.StringIO()
    whistle_writer = csv.writer(whistle_csv)
    whistle_writer.writerow(["ID", "Start(s)", "End(s)", "Min_Hz", "Max_Hz", "Sweep", "Duration(s)"])
    for index, whistle in enumerate(job.get("whistles", []), start=1):
        whistle_writer.writerow([
            whistle.get("id", index), whistle.get("start_sec"), whistle.get("end_sec"),
            whistle.get("min_hz"), whistle.get("max_hz"), whistle.get("sweep_shape"),
            (float(whistle.get("end_sec", 0)) - float(whistle.get("start_sec", 0))),
        ])
    index_rows: list[dict[str, Any]] = []
    if job.get("project_id") and job.get("file_id"):
        try:
            samples, sr = project_store.read_audio_slice(
                job["project_id"], job["file_id"], start, max(1.0, min(60.0, duration)),
                db_path=PROJECT_DB_PATH,
            )
            mono, _channels = _split_project_slice(samples)
            index_rows.append({
                **compute_diversity_indices(mono, int(sr)),
                "file_id": job["file_id"], "filename": job["filename"], "start_sec": start,
            })
        except (ValueError, KeyError, OSError):
            pass
    manifest = build_run_manifest(
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sample_rate"),
        dsp_parameters={"backend": "biosuite", "mode": "slice-analysis"},
        detector_parameters=job.get("detector_parameters"),
        extra={
            "export_type": "thesis_bundle",
            "job_id": job_id,
            "filename": job.get("filename"),
            "start_sec": start,
            "duration_sec": duration,
            "n_clicks": len(job.get("clicks", [])),
            "n_whistles": len(job.get("whistles", [])),
        },
    )
    summary_rows = [
        ("Recording", job.get("filename")),
        ("Start (s)", start), ("Duration (s)", duration),
        ("Clicks", len(job.get("clicks", []))), ("Whistles", len(job.get("whistles", []))),
        ("Sample rate (Hz)", job.get("sample_rate")),
    ]
    entries = {
        "raven_selections.txt": table,
        "annotations.TextGrid": textgrid,
        "clicks.csv": click_csv.getvalue(),
        "whistles.csv": whistle_csv.getvalue(),
        "acoustic_indices.csv": _indices_csv(index_rows),
        "run_manifest.json": json.dumps(manifest, indent=2, sort_keys=True),
        "summary.tex": _summary_tex(f"Bioacoustics analysis: {job.get('filename', '')}", summary_rows, index_rows=index_rows),
    }
    return _zip_response(entries, f"{Path(job['filename']).stem}_thesis_bundle.zip")


@app.get("/api/projects/{project_id}/export/bundle.zip")
def export_project_thesis_bundle(project_id: str) -> Response:
    """Zip annotations, indices, manifest and LaTeX summary for a deployment."""
    try:
        project = project_store.get_project(project_id, db_path=PROJECT_DB_PATH)
        files = project_store.list_audio_files(project_id, db_path=PROJECT_DB_PATH)
        annotations = project_store.list_project_annotations(project_id, db_path=PROJECT_DB_PATH)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    raven = export_project_annotations_raven(project_id).body.decode("utf-8")
    textgrid = export_project_annotations_textgrid(project_id).body.decode("utf-8")
    annotations_csv = export_project_annotations_csv(project_id).body.decode("utf-8")
    events = io.StringIO()
    writer = csv.writer(events)
    writer.writerow(["ID", "File", "Start(s)", "End(s)", "Low_Hz", "High_Hz", "Label",
                     "Confidence", "Source", "Status"])
    for index, item in enumerate(annotations, start=1):
        writer.writerow([
            index, item.get("filename"), item.get("start_sec"), item.get("end_sec"),
            item.get("min_hz"), item.get("max_hz"), item.get("label"),
            item.get("confidence"), item.get("source"), item.get("verified_status"),
        ])
    index_rows = _project_index_rows(project_id, files)
    manifest = build_run_manifest(
        sample_rate=(files[0]["sample_rate"] if files else None),
        dsp_parameters={"backend": "biosuite", "mode": "project-annotations"},
        extra={
            "export_type": "thesis_bundle",
            "project_id": project_id,
            "project_name": project["name"],
            "annotation_count": len(annotations),
            "audio_files": [
                {"filepath": item["filepath"], "sha256": item["sha256"],
                 "sample_rate": item["sample_rate"], "duration_sec": item["duration_sec"]}
                for item in files
            ],
        },
    )
    summary_rows = [
        ("Project", project["name"]),
        ("Audio files", len(files)),
        ("Annotations", len(annotations)),
        ("Accepted", sum(1 for a in annotations if a.get("verified_status") == "accepted")),
        ("Rejected", sum(1 for a in annotations if a.get("verified_status") == "rejected")),
    ]
    entries = {
        "raven_selections.txt": raven,
        "annotations.TextGrid": textgrid,
        "annotations.csv": annotations_csv,
        "detections.csv": events.getvalue(),
        "acoustic_indices.csv": _indices_csv(index_rows),
        "run_manifest.json": json.dumps(manifest, indent=2, sort_keys=True),
        "summary.tex": _summary_tex(f"Deployment summary: {project['name']}", summary_rows, index_rows=index_rows),
    }
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", project["name"]).strip("_") or "project"
    return _zip_response(entries, f"{safe_name}_thesis_bundle.zip")


@app.post("/api/indices")
async def soundscape_indices_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    """ACI, ADI, AEI, BIO and NDSI for an uploaded quick-mode clip."""
    os.makedirs(JOBS_ROOT, exist_ok=True)
    tmp_path = os.path.join(JOBS_ROOT, f"indices_{uuid.uuid4().hex}.wav")
    try:
        await _save_upload_to_path(file, tmp_path)
        try:
            samples, sr = sf.read(tmp_path, dtype="float32", always_2d=True)
        except (OSError, RuntimeError, sf.LibsndfileError) as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}")
        mono, _channels = _split_project_slice(samples)
        try:
            return compute_diversity_indices(mono, int(sr))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/api/projects/{project_id}/indices")
def project_soundscape_indices(project_id: str, req: ProjectIndicesRequest) -> dict[str, Any]:
    """Soundscape indices for one project slice, streamed from disk."""
    try:
        samples, sr = project_store.read_audio_slice(
            project_id,
            req.file_id,
            max(0.0, req.start_sec),
            max(1.0, min(300.0, req.duration_sec)),
            db_path=PROJECT_DB_PATH,
            max_duration_sec=300.0,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    mono, _channels = _split_project_slice(samples)
    try:
        result = compute_diversity_indices(mono, int(sr))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {**result, "file_id": req.file_id, "start_sec": req.start_sec}


@app.post("/api/measure/wav")
async def measure_wav_selection(
    file: UploadFile = File(...),
    min_hz: float = Form(0.0),
    max_hz: float = Form(0.0),
) -> dict[str, Any]:
    """Backend peak frequency/power/SNR for a quick-mode selection clip."""
    os.makedirs(JOBS_ROOT, exist_ok=True)
    tmp_path = os.path.join(JOBS_ROOT, f"measure_{uuid.uuid4().hex}.wav")
    try:
        await _save_upload_to_path(file, tmp_path)
        try:
            samples, sr = sf.read(tmp_path, dtype="float32", always_2d=True)
        except (OSError, RuntimeError, sf.LibsndfileError) as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}")
        mono, _channels = _split_project_slice(samples)
        try:
            measurement = _band_measurement(mono, int(sr), min_hz, max_hz)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {**measurement, "sample_rate": int(sr), "duration_sec": round(len(mono) / float(sr), 6)}
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.websocket("/ws/projects/ltsa/{job_id}")
async def project_ltsa_websocket(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    try:
        while True:
            with PROJECT_LTSAS_LOCK:
                job = PROJECT_LTSAS.get(job_id)
                payload = dict(job) if job else {"status": "failed", "error": "Job not found."}
            payload.pop("metadata", None)
            await websocket.send_json(payload)
            if payload["status"] in ("completed", "failed"):
                return
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        return

_EXTRA_CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("BIOSUITE_CORS_ORIGINS", "").split(",")
    if origin.strip()
]
_DEFAULT_LOCAL_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_DEFAULT_LOCAL_ORIGINS + _EXTRA_CORS_ORIGINS,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)


def _count_files_by_class(root_dir: str, exts: tuple[str, ...]) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not os.path.exists(root_dir):
        return counts
    for root, _, files in os.walk(root_dir):
        rel = os.path.relpath(root, root_dir)
        if rel == ".":
            continue
        cnt = sum(1 for f in files if f.lower().endswith(exts))
        if cnt > 0 or not any(os.path.isdir(os.path.join(root, d)) for d in os.listdir(root)):
            key = rel.replace(os.sep, "/")
            counts[key] = cnt
    return counts


def _count_behavior_data(behavior_dir: str = "behavior_data") -> dict[str, int]:
    counts = {cls_name: 0 for cls_name in BEHAVIOR_CLASSES}
    if not os.path.exists(behavior_dir):
        return counts
    for cls_name in BEHAVIOR_CLASSES:
        if os.path.exists(os.path.join(behavior_dir, f"{cls_name}.npy")):
            counts[cls_name] += 1
        sub = os.path.join(behavior_dir, cls_name)
        if os.path.isdir(sub):
            counts[cls_name] += sum(1 for f in os.listdir(sub) if f.lower().endswith(".npy"))
    return counts


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True}


@app.get("/api/taxa")
def list_taxa() -> dict[str, Any]:
    return {
        "taxa": [
            {
                **profile.to_dict(),
                "discovered_classes": discover_vocal_classes(taxon_id=profile.id),
            }
            for profile in TAXA_PROFILES.values()
        ]
    }


@app.get("/api/status")
def get_status(taxon_id: str = Query("universal")) -> dict[str, Any]:
    profile = get_taxon_profile(taxon_id)
    pred = state.get_predictor(profile.id)
    device = get_device()
    pool_counts = {k: len(v) for k, v in pred.pool.items()}
    vision_models = list_available_vision_models()
    return {
        "taxon": profile.to_dict(),
        "device": device.type,
        "cuda_available": device.type == "cuda",
        "models": {
            "acoustic_resnet": {
                "path": pred.model_path,
                "ready": pred.is_trained,
                "backbone": pred.backbone,
                "inference_mode": pred.backbone if pred.is_trained else ("zero_shot_baseline" if pred.pool else "unconfigured"),
                "classes": pred.classes,
            },
            "supported_backbones": list(SUPPORTED_BACKBONES),
            "behavior_lstm": {
                "path": BEHAVIOR_MODEL_PATH,
                "ready": os.path.exists(BEHAVIOR_MODEL_PATH),
            },
            "vision_models": vision_models,
        },
        "classes": discover_vocal_classes(taxon_id=profile.id),
        "behavior_classes": BEHAVIOR_CLASSES,
        "baseline_pool": {
            "total": sum(pool_counts.values()),
            "counts": pool_counts,
        },
        "datasets": {
            "raw_images": _count_files_by_class("raw_images", (".png", ".jpg", ".jpeg")),
            "raw_audio": _count_files_by_class("raw_audio", (".wav", ".mp3", ".flac", ".ogg")),
            "behavior_data": _count_behavior_data("behavior_data"),
        },
        "ecosystem_backends": check_external_bioacoustic_backends(),
    }


@app.post("/api/pool/refresh")
def refresh_pool(taxon_id: str = Query("universal")) -> dict[str, Any]:
    pred = state.refresh_predictors(taxon_id)
    return {
        "taxon": pred.taxon_id,
        "total": sum(len(v) for v in pred.pool.values()),
        "counts": {k: len(v) for k, v in pred.pool.items()},
        "acoustic_model_ready": pred.is_trained,
    }


class PcaRequest(BaseModel):
    target_features: Optional[list[float]] = None
    label: str = "TARGET SOUND"
    taxon_id: str = "universal"


@app.post("/api/pca")
def compute_pca(req: PcaRequest) -> dict[str, Any]:
    pred = state.get_predictor(req.taxon_id)
    return pred.compute_pca_galaxy(target_features=req.target_features, label=req.label)


@app.post("/api/analyze/media")
async def analyze_media(
    file: UploadFile = File(...),
    taxon_id: str = Form("universal"),
    silence_thresh: float = Form(25.0),
    min_length: float = Form(0.2),
    min_conf: float = Form(0.0),
    reduce_noise: bool = Form(True),
    fmax: Optional[int] = Form(None),
    cmap: str = Form("gray"),
    image_mode: str = Form("auto"),
) -> dict[str, Any]:
    pred = state.get_predictor(taxon_id)
    filename = file.filename or "upload"
    ext = os.path.splitext(filename)[1].lower()
    if ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        raw_bytes = await file.read()
        try:
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

        if image_mode == "visual" or (
            image_mode == "auto" and not pred.is_trained and not pred.pool and bool(discover_visual_classes())
        ):
            vpred = state.get_visual_predictor()
            vres = vpred.predict_pil(img)
            return {
                "kind": "image",
                "taxon": "visual_photo",
                "filename": filename,
                "image_b64": pil_to_base64(img),
                "analysis": vres,
                "pca": {"points": [], "explained_variance": [0, 0, 0]},
            }

        result = pred.predict_pil(img)
        pca = pred.compute_pca_galaxy(target_features=result["features"], label="TARGET IMAGE")
        return {
            "kind": "image",
            "taxon": pred.taxon_id,
            "filename": filename,
            "image_b64": pil_to_base64(img),
            "analysis": result,
            "pca": pca,
        }

    source_kind = "video" if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm") else "audio"
    os.makedirs(JOBS_ROOT, exist_ok=True)
    tmp_up = os.path.join(JOBS_ROOT, f"media_up_{uuid.uuid4().hex}{ext or '.wav'}")
    try:
        await _save_upload_to_path(file, tmp_up)
        input_audio_sha256 = sha256_file(tmp_up)
        y, sr, _, scope = _load_audio_from_path(tmp_up, filename, mono=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}")
    finally:
        if os.path.exists(tmp_up):
            try:
                os.remove(tmp_up)
            except OSError:
                pass

    payload = analyze_audio_segments(
        y=y,
        sr=int(sr),
        predictor=pred,
        silence_thresh=silence_thresh,
        min_length=min_length,
        min_conf=min_conf,
        reduce_noise=reduce_noise,
        cmap=cmap,
        taxon_id=pred.taxon_id,
        fmax=fmax,
    )

    job_id = uuid.uuid4().hex[:12]
    if len(state.media_jobs) > 20:
        state.media_jobs.pop(next(iter(state.media_jobs)), None)

    state.media_jobs[job_id] = {
        "filename": filename,
        "taxon": pred.taxon_id,
        "segments": payload["segments"],
        "y": y,
        "sr": int(sr),
        "input_audio_sha256": input_audio_sha256,
        "detector_parameters": {
            "silence_thresh": silence_thresh,
            "min_length": min_length,
            "min_conf": min_conf,
            "reduce_noise": reduce_noise,
        },
    }
    if not payload.get("clean_audio_b64"):
        payload["clean_audio_b64"] = f"/api/media/jobs/{job_id}/audio"

    first_feats = payload["segments"][0]["features"] if payload["segments"] else None
    pca = pred.compute_pca_galaxy(target_features=first_feats, label="SEGMENT 001")

    return {
        "kind": source_kind,
        "job_id": job_id,
        "filename": filename,
        "analysis_scope": scope,
        "pca": pca,
        **payload,
    }


@app.get("/api/media/jobs/{job_id}/audio")
def stream_media_audio(job_id: str) -> Response:
    job = state.media_jobs.get(job_id)
    if not job or "y" not in job:
        raise HTTPException(status_code=404, detail="Audio stream not found.")
    return Response(
        content=_wav_bytes_from_array(job["y"], int(job["sr"])),
        media_type="audio/wav",
    )


@app.get("/api/media/jobs/{job_id}/csv")
def download_media_csv(job_id: str) -> Response:
    job = state.media_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job expired or not found.")

    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(
        [
            "ID",
            "Taxon",
            "Start(s)",
            "End(s)",
            "Dur(s)",
            "Pred_Class",
            "Pred_Conf(%)",
            "Match_Class",
            "Match_Conf(%)",
            "Matched_File",
            "HNR_Class",
            "Avg_Pitch_Hz",
            "Peak_Pitch_Hz",
            "Voiced_Pct",
            "Peak_Intensity_dB",
            "Avg_HNR_dB",
            "Avg_F1_Hz",
        ]
    )
    for seg in job["segments"]:
        pr = seg.get("praat", {})
        writer.writerow(
            [
                seg["id"],
                job.get("taxon", "universal"),
                seg["start_sec"],
                seg["end_sec"],
                seg["duration"],
                seg["pred_label"].upper(),
                seg["pred_conf"],
                seg["match_label"].upper(),
                seg["match_conf"],
                seg["match_name"],
                pr.get("hnr_classification", ""),
                pr.get("avg_pitch_hz", ""),
                pr.get("peak_pitch_hz", ""),
                pr.get("voiced_percentage", ""),
                pr.get("peak_intensity_db", ""),
                pr.get("avg_hnr_db", ""),
                pr.get("avg_f1_hz", ""),
            ]
        )

    return _export_response(
        out.getvalue(),
        "text/csv",
        f"bioacoustics_{job_id}.csv",
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sr"),
        detector_parameters=job.get("detector_parameters"),
        extra={"job_id": job_id, "taxon": job.get("taxon")},
    )


@app.get("/api/media/jobs/{job_id}/textgrid")
def download_media_textgrid(job_id: str) -> Response:
    job = state.media_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job expired or not found.")
    segs = job["segments"]
    dur = max([float(s.get("end_sec", 0.0)) for s in segs], default=1.0)
    tg = export_praat_textgrid(segs, total_duration=dur, tier_name="segments")
    return _export_response(
        tg,
        "text/plain; charset=utf-8",
        f"bioacoustics_{job_id}.TextGrid",
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sr"),
        detector_parameters=job.get("detector_parameters"),
        extra={"job_id": job_id, "taxon": job.get("taxon"), "export_type": "praat_textgrid"},
    )


@app.get("/api/media/jobs/{job_id}/zip")
def download_media_zip(job_id: str) -> Response:
    job = state.media_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job expired or not found.")

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
        for seg in job["segments"]:
            b64_part = seg["audio_b64"].split(",", 1)[1]
            zf.writestr(f"clip_{seg['id']:03d}_{seg['pred_label']}.wav", base64.b64decode(b64_part))

    return Response(
        content=zbuf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="clips_{job_id}.zip"'},
    )


@app.post("/api/analyze/forensics")
async def analyze_forensics(
    file: UploadFile = File(...),
    taxon_id: str = Form("universal"),
    fmax: Optional[int] = Form(None),
    cmap: str = Form("gray"),
    calibrate_spl: bool = Form(False),
    sensitivity_dbv: float = Form(-165.0),
    preamp_gain_db: float = Form(0.0),
) -> dict[str, Any]:
    profile = get_taxon_profile(taxon_id)
    filename = file.filename or "audio.wav"
    ext = os.path.splitext(filename)[1].lower()
    job_id = uuid.uuid4().hex[:12]

    if len(state.forensics_jobs) > 20:
        state.forensics_jobs.pop(next(iter(state.forensics_jobs)), None)

    if ext == ".npz":
        raw_bytes = await file.read()
        try:
            npz_res = analyze_omni_npz_bytes(raw_bytes, filename=filename, taxon_id=profile.id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid .npz archive: {exc}")

        state.forensics_jobs[job_id] = {
            "filename": filename,
            "npz_bytes": raw_bytes,
            "report": npz_res["report"],
            "input_archive_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }
        return {"kind": "npz", "job_id": job_id, **npz_res}

    os.makedirs(JOBS_ROOT, exist_ok=True)
    tmp_up = os.path.join(JOBS_ROOT, f"forensics_{uuid.uuid4().hex}{ext or '.wav'}")
    try:
        await _save_upload_to_path(file, tmp_up)
        input_audio_sha256 = sha256_file(tmp_up)
        y, sr, _, scope = _load_audio_from_path(tmp_up, filename, mono=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}")
    finally:
        if os.path.exists(tmp_up):
            try:
                os.remove(tmp_up)
            except OSError:
                pass

    result = compute_forensics(y, int(sr), cmap=cmap, taxon_id=profile.id, fmax=fmax)
    praat_res = extract_praat_features(y=y, sr=int(sr), taxon_id=profile.id)
    report = format_bioacoustic_report(
        filename=filename,
        summary=praat_res["summary"],
        spectrogram_shape=praat_res["spectrogram_shape"],
        taxon_id=profile.id,
    )
    npz_payload = omni_npz_bytes(praat_res["raw_arrays"])
    cal_spl = (
        calibrate_spl_db(y, int(sr), sensitivity_dbv=sensitivity_dbv, preamp_gain_db=preamp_gain_db)
        if calibrate_spl
        else None
    )
    dur = round(float(len(y) / max(1, int(sr))), 3)
    state.forensics_jobs[job_id] = {
        "filename": os.path.splitext(filename)[0],
        "npz_bytes": npz_payload,
        "report": report,
        "duration_sec": dur,
        "summary": praat_res["summary"],
        "sample_rate": int(sr),
        "input_audio_sha256": input_audio_sha256,
        "dsp_parameters": {
            "fmax_hz": fmax,
            "cmap": cmap,
            "calibrate_spl": calibrate_spl,
            "sensitivity_dbv": sensitivity_dbv,
            "preamp_gain_db": preamp_gain_db,
        },
        "hydrophone_sensitivity_dbv_re_1uPa": sensitivity_dbv if calibrate_spl else None,
    }
    record_job_history(
        job_id,
        "forensics",
        filename,
        {"taxon": profile.id, "hnr_class": praat_res["summary"]["hnr_classification"]},
    )

    return {
        "kind": "audio",
        "taxon": profile.id,
        "job_id": job_id,
        "filename": filename,
        "analysis_scope": scope,
        "calibrated_spl": cal_spl,
        "praat": {
            "spectrogram_shape": praat_res["spectrogram_shape"],
            "summary": praat_res["summary"],
            "contours": praat_res["contours"],
        },
        "report": report,
        **result,
    }


@app.get("/api/forensics/jobs/{job_id}/textgrid")
def download_forensics_textgrid(job_id: str) -> Response:
    job = state.forensics_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Forensics job expired or not found.")
    dur = float(job.get("duration_sec", 1.0))
    label = job.get("summary", {}).get("hnr_classification", "vocalization")
    tg = export_praat_textgrid(
        [{"start_time": 0.0, "end_time": dur, "label": label}],
        total_duration=dur,
        tier_name="praat_forensics",
    )
    base = job["filename"]
    return _export_response(
        tg,
        "text/plain; charset=utf-8",
        f"{base}.TextGrid",
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sample_rate"),
        dsp_parameters=job.get("dsp_parameters"),
        hydrophone_sensitivity_dbv_re_1uPa=job.get("hydrophone_sensitivity_dbv_re_1uPa"),
        extra={"export_type": "praat_textgrid", "filename": base},
    )


@app.get("/api/forensics/jobs/{job_id}/npz")
def download_forensics_npz(job_id: str) -> Response:
    job = state.forensics_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Forensics job expired or not found.")
    base = job["filename"]
    return _export_response(
        job["npz_bytes"],
        "application/octet-stream",
        f"{base}_omni.npz",
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sample_rate"),
        dsp_parameters=job.get("dsp_parameters"),
        hydrophone_sensitivity_dbv_re_1uPa=job.get("hydrophone_sensitivity_dbv_re_1uPa"),
        extra={"export_type": "praat_omni_npz", "filename": base},
    )


@app.get("/api/forensics/jobs/{job_id}/report")
def download_forensics_report(job_id: str) -> Response:
    job = state.forensics_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Forensics job expired or not found.")
    base = job["filename"]
    return Response(
        content=job["report"],
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{base}_report.txt"'},
    )


def _analyze_batch_item(
    y: np.ndarray,
    sr: int,
    name: str,
    pred: AcousticPredictor,
    taxon_id: str,
    fmax: Optional[int] = None,
) -> tuple[dict[str, Any], bytes, str]:
    img = audio_to_pil_spectrogram(y, int(sr), cmap="gray", taxon_id=taxon_id, fmax=fmax)
    res = pred.predict_pil(img)
    praat_res = extract_praat_features(y=y, sr=int(sr), taxon_id=taxon_id)
    ps = praat_res["summary"]
    report = format_bioacoustic_report(
        filename=name,
        summary=ps,
        spectrogram_shape=praat_res["spectrogram_shape"],
        taxon_id=taxon_id,
    )
    npz_bytes = omni_npz_bytes(praat_res["raw_arrays"])
    row = {
        "file": name,
        "taxon": taxon_id,
        "duration_sec": round(float(len(y) / max(1, sr)), 2),
        "sample_rate": int(sr),
        "prediction": res["pred_label"].upper(),
        "pred_conf": res["pred_conf"],
        "match_class": res["match_label"].upper(),
        "best_match": res["match_name"],
        "match_score": res["match_conf"],
        "hnr_class": ps["hnr_classification"],
        "avg_pitch_hz": ps["avg_pitch_hz"],
        "peak_pitch_hz": ps["peak_pitch_hz"],
        "voiced_pct": ps["voiced_percentage"],
        "peak_intensity_db": ps["peak_intensity_db"],
        "avg_hnr_db": ps["avg_hnr_db"],
        "avg_f1_hz": ps["avg_f1_hz"],
    }
    return row, npz_bytes, report


@app.post("/api/analyze/batch")
async def analyze_batch(
    taxon_id: str = Form("universal"),
    fmax: Optional[int] = Form(None),
    folder_path: Optional[str] = Form(None),
    recursive: bool = Form(False),
    files: Optional[list[UploadFile]] = File(None),
) -> dict[str, Any]:
    pred = state.get_predictor(taxon_id)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    npz_map: dict[str, bytes] = {}
    reports: list[str] = []

    if files:
        for uf in files:
            name = uf.filename or "unknown.wav"
            try:
                raw = await uf.read()
                y, sr = librosa.load(io.BytesIO(raw), sr=None)
                row, npz_b, rep = _analyze_batch_item(y, int(sr), name, pred, pred.taxon_id, fmax)
                results.append(row)
                npz_map[f"{os.path.splitext(name)[0]}_omni.npz"] = npz_b
                reports.append(rep)
            except Exception as exc:
                errors.append({"file": name, "error": str(exc)})
    elif folder_path:
        if not os.path.isdir(folder_path):
            raise HTTPException(status_code=400, detail=f"Directory not found: {folder_path}")

        audio_paths: list[str] = []
        exts = (".wav", ".mp3", ".flac", ".ogg")
        if recursive:
            for root, _, fnames in os.walk(folder_path):
                for f in sorted(fnames):
                    if f.lower().endswith(exts):
                        audio_paths.append(os.path.join(root, f))
        else:
            for f in sorted(os.listdir(folder_path)):
                if f.lower().endswith(exts):
                    audio_paths.append(os.path.join(folder_path, f))

        if not audio_paths:
            raise HTTPException(status_code=404, detail="No audio files found in specified folder.")

        for p in audio_paths:
            rel_name = os.path.relpath(p, folder_path)
            try:
                y, sr = librosa.load(p, sr=None)
                row, npz_b, rep = _analyze_batch_item(y, int(sr), rel_name, pred, pred.taxon_id, fmax)
                results.append(row)
                safe_name = os.path.splitext(rel_name)[0].replace(os.sep, "_")
                npz_map[f"{safe_name}_omni.npz"] = npz_b
                reports.append(rep)
            except Exception as exc:
                errors.append({"file": rel_name, "error": str(exc)})
    else:
        raise HTTPException(status_code=400, detail="Provide either uploaded audio files or a folder_path.")

    pred_dist: dict[str, int] = {}
    match_dist: dict[str, int] = {}
    hnr_dist: dict[str, int] = {}
    for row in results:
        pred_dist[row["prediction"]] = pred_dist.get(row["prediction"], 0) + 1
        match_dist[row["match_class"]] = match_dist.get(row["match_class"], 0) + 1
        hnr_dist[row["hnr_class"]] = hnr_dist.get(row["hnr_class"], 0) + 1

    batch_id = uuid.uuid4().hex[:12]
    if len(state.batch_jobs) > 15:
        state.batch_jobs.pop(next(iter(state.batch_jobs)), None)
    state.batch_jobs[batch_id] = {
        "results": results,
        "npz_map": npz_map,
        "report_txt": "\n\n".join(reports),
    }

    actogram = compute_diel_actogram(
        [{"filename": r["file"], "value": 1.0} for r in results]
    )
    record_job_history(
        batch_id,
        "batch",
        f"{len(results)} file(s) ({pred.taxon_id})",
        {"total_processed": len(results), "taxon": pred.taxon_id},
    )

    return {
        "batch_id": batch_id,
        "taxon": pred.taxon_id,
        "total_processed": len(results),
        "errors": errors,
        "results": results,
        "prediction_distribution": pred_dist,
        "match_distribution": match_dist,
        "hnr_distribution": hnr_dist,
        "actogram": actogram,
        "model_trained": pred.is_trained,
    }


@app.get("/api/batch/jobs/{batch_id}/report")
def download_batch_report(batch_id: str) -> Response:
    job = state.batch_jobs.get(batch_id)
    if not job:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    return Response(
        content=job["report_txt"],
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="batch_report_{batch_id}.txt"'},
    )


@app.get("/api/batch/jobs/{batch_id}/npz-zip")
def download_batch_npz_zip(batch_id: str) -> Response:
    job = state.batch_jobs.get(batch_id)
    if not job:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname, raw in job["npz_map"].items():
            zf.writestr(fname, raw)
    return Response(
        content=zbuf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="omni_features_{batch_id}.zip"'},
    )


@app.get("/api/batch/dictionary")
def download_data_dictionary() -> Response:
    return Response(
        content=DATA_DICTIONARY_MARKDOWN,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="README_Data_Dictionary.md"'},
    )


@app.post("/api/analyze/dolphin")
async def analyze_dolphin_audio(
    file: UploadFile = File(...),
    click_highpass_hz: float = Form(5000.0),
    min_ici_ms: float = Form(2.0),
    threshold_sigma: float = Form(6.0),
    buzz_threshold_ms: float = Form(12.0),
    whistle_fmin_hz: float = Form(2000.0),
    whistle_fmax_hz: float = Form(30000.0),
    snr_percentile: float = Form(82.0),
    time_expansion: float = Form(0.2),
    calibrate_spl: bool = Form(False),
    sensitivity_dbv: float = Form(-165.0),
    preamp_gain_db: float = Form(0.0),
    detect_baleen: bool = Form(False),
    baleen_fmin_hz: float = Form(15.0),
    baleen_fmax_hz: float = Form(600.0),
    detect_gpl: bool = Form(True),
    gpl_nu: float = Form(2.5),
    cluster_whistles: bool = Form(True),
    mic_spacing_m: float = Form(0.5),
) -> dict[str, Any]:
    """Run specialized cetacean DSP: TKEO click/ICI detector, whistle contour tracker, DTW clusters, TDOA, baleen moans, soundscape indices & exports."""
    filename = os.path.basename(file.filename or "hydrophone.wav")
    ext = os.path.splitext(filename)[1].lower()
    os.makedirs(JOBS_ROOT, exist_ok=True)
    tmp_up = os.path.join(JOBS_ROOT, f"dolphin_{uuid.uuid4().hex}{ext or '.wav'}")
    try:
        await _save_upload_to_path(file, tmp_up)
        input_audio_sha256 = sha256_file(tmp_up)
        y_raw, sr_int, full_dur, scope = _load_audio_from_path(tmp_up, filename, mono=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode hydrophone audio: {exc}")
    finally:
        if os.path.exists(tmp_up):
            try:
                os.remove(tmp_up)
            except OSError:
                pass

    y_arr = np.asarray(y_raw, dtype=np.float32)
    y = np.mean(y_arr, axis=0) if y_arr.ndim > 1 else y_arr

    clicks_res = detect_dolphin_clicks(
        y=y,
        sr=sr_int,
        highpass_hz=click_highpass_hz,
        min_ici_ms=min_ici_ms,
        threshold_sigma=threshold_sigma,
        buzz_threshold_ms=buzz_threshold_ms,
    )
    whistle_res = extract_whistle_contours(
        y=y,
        sr=sr_int,
        fmin_hz=whistle_fmin_hz,
        fmax_hz=whistle_fmax_hz,
        snr_percentile=snr_percentile,
    )
    whistle_clusters = (
        cluster_signature_whistles(whistle_res["whistles"])
        if cluster_whistles and whistle_res["whistles"]
        else {"num_clusters": 0, "whistles": whistle_res["whistles"], "clusters": []}
    )
    whistle_res["whistles"] = whistle_clusters["whistles"]
    whistle_res["clusters"] = whistle_clusters["clusters"]
    whistle_res["num_clusters"] = whistle_clusters["num_clusters"]

    baleen_res = (
        detect_baleen_moans(y, sr_int, fmin_hz=baleen_fmin_hz, fmax_hz=baleen_fmax_hz)
        if detect_baleen
        else None
    )
    gpl_res = (
        detect_gpl_events(y, sr_int, fmin_hz=baleen_fmin_hz, fmax_hz=max(baleen_fmax_hz, 1200.0), nu=gpl_nu)
        if detect_gpl
        else None
    )
    clicks_res["clicks"] = compute_click_bearings_and_snapshots(
        y_raw=y_raw, sr=sr_int, clicks=clicks_res["clicks"], mic_spacing_m=mic_spacing_m
    )
    cal_offset = -(sensitivity_dbv + preamp_gain_db) if calibrate_spl else 0.0
    third_octave = compute_third_octave_bands(y, sr_int, calibration_offset_db=cal_offset)
    cal_spl = (
        calibrate_spl_db(y, sr_int, sensitivity_dbv=sensitivity_dbv, preamp_gain_db=preamp_gain_db)
        if calibrate_spl
        else None
    )
    tdoa_res = estimate_tdoa_bearing(y_raw, sr_int, mic_spacing_m=mic_spacing_m)
    soundscape = compute_extended_soundscape_indices(y=y, sr=sr_int)
    raven_tsv = build_raven_selection_table(
        clicks=clicks_res["clicks"],
        whistles=whistle_res["whistles"],
        click_low_hz=click_highpass_hz,
        sr=sr_int,
    )
    dur_sec = round(float(len(y) / max(1, sr_int)), 3)
    job_id = uuid.uuid4().hex[:12]
    if len(state.dolphin_jobs) > 15:
        state.dolphin_jobs.pop(next(iter(state.dolphin_jobs)), None)
    state.dolphin_jobs[job_id] = {
        "filename": os.path.splitext(filename)[0],
        "full_filename": filename,
        "raven_tsv": raven_tsv,
        "clicks": clicks_res["clicks"],
        "whistles": whistle_res["whistles"],
        "moans": baleen_res["moans"] if baleen_res else [],
        "click_highpass_hz": click_highpass_hz,
        "nyquist_hz": sr_int // 2,
        "duration_sec": dur_sec,
        "time_expansion": time_expansion,
        "y": y,
        "sr": sr_int,
        "input_audio_sha256": input_audio_sha256,
        "detector_parameters": {
            "click_highpass_hz": click_highpass_hz,
            "min_ici_ms": min_ici_ms,
            "threshold_sigma": threshold_sigma,
            "buzz_threshold_ms": buzz_threshold_ms,
            "whistle_fmin_hz": whistle_fmin_hz,
            "whistle_fmax_hz": whistle_fmax_hz,
            "snr_percentile": snr_percentile,
        },
        "hydrophone_sensitivity_dbv_re_1uPa": sensitivity_dbv if calibrate_spl else None,
    }
    native_src = _audio_src_or_url(y, sr_int, f"/api/dolphin/jobs/{job_id}/audio?mode=native", slowdown_factor=1.0)
    expanded_src = _audio_src_or_url(y, sr_int, f"/api/dolphin/jobs/{job_id}/audio?mode=expanded", slowdown_factor=time_expansion)
    record_job_history(
        job_id,
        "dolphin",
        filename,
        {
            "clicks": clicks_res["click_count"],
            "buzzes": clicks_res["buzz_count"],
            "whistles": whistle_res["whistle_count"],
        },
    )

    return {
        "job_id": job_id,
        "filename": filename,
        "duration_sec": dur_sec,
        "analysis_scope": scope,
        "sample_rate": sr_int,
        "nyquist_hz": sr_int // 2,
        "clicks_analysis": clicks_res,
        "whistles_analysis": whistle_res,
        "baleen_analysis": baleen_res,
        "gpl_analysis": gpl_res,
        "third_octave_bands": third_octave,
        "calibrated_spl": cal_spl,
        "tdoa": tdoa_res,
        "soundscape": soundscape,
        "native_audio_b64": native_src,
        "expanded_audio_b64": expanded_src,
        "time_expansion_factor": time_expansion,
    }


@app.get("/api/dolphin/jobs/{job_id}/audio")
def stream_dolphin_audio(job_id: str, mode: str = Query("native")) -> Response:
    job = state.dolphin_jobs.get(job_id)
    if not job or "y" not in job:
        raise HTTPException(status_code=404, detail="Dolphin audio not found.")
    factor = float(job.get("time_expansion", 0.2)) if mode == "expanded" else 1.0
    return Response(
        content=_wav_bytes_from_array(job["y"], int(job["sr"]), slowdown_factor=factor),
        media_type="audio/wav",
    )


@app.get("/api/dolphin/jobs/{job_id}/raven")
def download_dolphin_raven(job_id: str) -> Response:
    job = state.dolphin_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dolphin job not found.")
    base = job["filename"]
    return _export_response(
        job["raven_tsv"],
        "text/tab-separated-values; charset=utf-8",
        f"{base}_raven_selections.txt",
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sr"),
        detector_parameters=job.get("detector_parameters"),
        hydrophone_sensitivity_dbv_re_1uPa=job.get("hydrophone_sensitivity_dbv_re_1uPa"),
        extra={"job_id": job_id, "export_type": "raven_selection_table"},
    )


@app.get("/api/dolphin/jobs/{job_id}/bundle.zip")
def download_dolphin_thesis_bundle(job_id: str) -> Response:
    """Zip a quick-mode dolphin analysis into a thesis-ready bundle."""
    job = state.dolphin_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dolphin job not found.")
    clicks = job.get("clicks", [])
    whistles = job.get("whistles", [])
    duration = float(job.get("duration_sec") or 1.0)
    click_csv = io.StringIO()
    writer = csv.writer(click_csv)
    writer.writerow(["ID", "Time(s)", "Amplitude", "Peak_Freq(kHz)", "Centroid(kHz)",
                     "ICI(ms)", "Type", "Species_Class", "Bearing(deg)"])
    for click in clicks:
        writer.writerow([
            click.get("id"), click.get("time_sec"), click.get("amplitude"),
            click.get("peak_freq_khz"), click.get("centroid_khz"), click.get("ici_ms"),
            click.get("type"), click.get("click_species_class"), click.get("bearing_deg"),
        ])
    whistle_csv = io.StringIO()
    whistle_writer = csv.writer(whistle_csv)
    whistle_writer.writerow(["ID", "Start(s)", "End(s)", "Min_Hz", "Max_Hz", "Sweep", "Duration(s)"])
    for index, whistle in enumerate(whistles, start=1):
        whistle_writer.writerow([
            whistle.get("id", index), whistle.get("start_sec"), whistle.get("end_sec"),
            whistle.get("min_hz"), whistle.get("max_hz"), whistle.get("sweep_shape"),
            float(whistle.get("end_sec", 0)) - float(whistle.get("start_sec", 0)),
        ])
    intervals = [
        {"start_time": float(w.get("start_sec", 0)), "end_time": float(w.get("end_sec", 0)),
         "label": f"Whistle:{w.get('sweep_shape', 'contour')}"}
        for w in whistles
    ]
    if not intervals:
        intervals = [
            {"start_time": max(0.0, float(c["time_sec"]) - 0.002),
             "end_time": float(c["time_sec"]) + 0.002,
             "label": c.get("click_species_class") or c.get("type", "click")}
            for c in clicks[:500]
        ]
    textgrid = export_praat_textgrid(
        intervals or [{"start_time": 0.0, "end_time": duration, "label": "silence"}],
        total_duration=max(duration, 0.01), tier_name="dolphin_analysis",
    )
    index_rows = []
    if job.get("y") is not None and job.get("sr"):
        try:
            index_rows.append({
                **compute_diversity_indices(np.asarray(job["y"], dtype=np.float32), int(job["sr"])),
                "filename": job.get("full_filename"), "start_sec": 0.0,
            })
        except ValueError:
            pass
    manifest = build_run_manifest(
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sr"),
        dsp_parameters={"backend": "biosuite", "mode": "dolphin-quick"},
        detector_parameters=job.get("detector_parameters"),
        hydrophone_sensitivity_dbv_re_1uPa=job.get("hydrophone_sensitivity_dbv_re_1uPa"),
        extra={
            "export_type": "thesis_bundle", "job_id": job_id,
            "filename": job.get("full_filename"), "n_clicks": len(clicks),
            "n_whistles": len(whistles),
        },
    )
    summary_rows = [
        ("Recording", job.get("full_filename")), ("Duration (s)", duration),
        ("Clicks", len(clicks)), ("Whistles", len(whistles)),
        ("Sample rate (Hz)", job.get("sr")),
    ]
    entries = {
        "raven_selections.txt": job.get("raven_tsv", ""),
        "annotations.TextGrid": textgrid,
        "clicks.csv": click_csv.getvalue(),
        "whistles.csv": whistle_csv.getvalue(),
        "acoustic_indices.csv": _indices_csv(index_rows),
        "run_manifest.json": json.dumps(manifest, indent=2, sort_keys=True),
        "summary.tex": _summary_tex(f"Dolphin analysis: {job.get('full_filename', '')}", summary_rows, index_rows=index_rows),
    }
    return _zip_response(entries, f"{job['filename']}_thesis_bundle.zip")


@app.get("/api/dolphin/jobs/{job_id}/clicks.csv")
def download_dolphin_clicks_csv(job_id: str) -> Response:
    job = state.dolphin_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dolphin job not found.")
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["ID", "Time(s)", "Amplitude", "Peak_Freq(kHz)", "Centroid(kHz)", "ICI(ms)", "Type"])
    for c in job["clicks"]:
        writer.writerow([c["id"], c["time_sec"], c["amplitude"], c["peak_freq_khz"], c["centroid_khz"], c["ici_ms"], c["type"]])
    base = job["filename"]
    return _export_response(
        out.getvalue(),
        "text/csv",
        f"{base}_clicks.csv",
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sr"),
        detector_parameters=job.get("detector_parameters"),
        hydrophone_sensitivity_dbv_re_1uPa=job.get("hydrophone_sensitivity_dbv_re_1uPa"),
        extra={"job_id": job_id, "export_type": "click_detections"},
    )


@app.get("/api/dolphin/jobs/{job_id}/whistles.csv")
def download_dolphin_whistles_csv(job_id: str) -> Response:
    job = state.dolphin_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dolphin job not found.")
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["ID", "Start(s)", "End(s)", "Dur(ms)", "Start_Hz", "End_Hz", "Min_Hz", "Max_Hz", "Mean_Hz", "Range_Hz", "Inflections", "Sweep_Shape"])
    for w in job["whistles"]:
        writer.writerow([w["id"], w["start_sec"], w["end_sec"], w["duration_ms"], w["start_freq_hz"], w["end_freq_hz"], w["min_freq_hz"], w["max_freq_hz"], w["mean_freq_hz"], w["freq_range_hz"], w["inflections"], w["sweep_shape"]])
    base = job["filename"]
    return _export_response(
        out.getvalue(),
        "text/csv",
        f"{base}_whistles.csv",
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sr"),
        detector_parameters=job.get("detector_parameters"),
        hydrophone_sensitivity_dbv_re_1uPa=job.get("hydrophone_sensitivity_dbv_re_1uPa"),
        extra={"job_id": job_id, "export_type": "whistle_detections"},
    )


@app.get("/api/dolphin/jobs/{job_id}/textgrid")
def download_dolphin_textgrid(job_id: str) -> Response:
    job = state.dolphin_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dolphin job not found.")
    intervals = [
        {
            "start_time": w["start_sec"],
            "end_time": w["end_sec"],
            "label": f"Whistle:{w['sweep_shape']}",
        }
        for w in job.get("whistles", [])
    ]
    if not intervals:
        intervals = [
            {
                "start_time": max(0.0, c["time_sec"] - 0.002),
                "end_time": c["time_sec"] + 0.002,
                "label": c["type"],
            }
            for c in job.get("clicks", [])[:200]
        ]
    tg = export_praat_textgrid(
        intervals,
        total_duration=float(job.get("duration_sec", 1.0)),
        tier_name="cetacean_detections",
    )
    base = job["filename"]
    return _export_response(
        tg,
        "text/plain; charset=utf-8",
        f"{base}.TextGrid",
        input_audio_sha256=job.get("input_audio_sha256"),
        sample_rate=job.get("sr"),
        detector_parameters=job.get("detector_parameters"),
        hydrophone_sensitivity_dbv_re_1uPa=job.get("hydrophone_sensitivity_dbv_re_1uPa"),
        extra={"job_id": job_id, "export_type": "praat_textgrid"},
    )


def _decode_audio_upload(
    raw_bytes: bytes,
    filename: str,
    prefix: str = "audio",
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Decode uploaded audio (or extract audio from video) preserving native sample rate."""
    ext = os.path.splitext(filename)[1].lower()
    data = raw_bytes
    if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        data = extract_audio_from_video_bytes(raw_bytes, suffix=ext)
    try:
        y, sr = librosa.load(io.BytesIO(data), sr=None, mono=mono)
        return np.asarray(y, dtype=np.float32), int(sr)
    except Exception:
        os.makedirs(JOBS_ROOT, exist_ok=True)
        tmp_path = os.path.join(JOBS_ROOT, f"{prefix}_{uuid.uuid4().hex}{ext or '.wav'}")
        try:
            with open(tmp_path, "wb") as f:
                f.write(data)
            y, sr = librosa.load(tmp_path, sr=None, mono=mono)
            return np.asarray(y, dtype=np.float32), int(sr)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


def _apply_click_classifier_rule(
    clicks: list[dict[str, Any]],
    rule: str = "all",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """PAMGuard-style click classifier band rule annotating & optionally filtering click species bands."""
    band_defs = {
        "delphinid_20_80khz": (20.0, 80.0, "Delphinid (20-80 kHz)"),
        "porpoise_gt100khz": (100.0, 250.0, "NBHF Porpoise (>100 kHz)"),
        "sperm_whale_lt15khz": (1.0, 15.0, "Sperm Whale (<15 kHz)"),
    }
    counts: dict[str, int] = {
        "Delphinid (20-80 kHz)": 0,
        "NBHF Porpoise (>100 kHz)": 0,
        "Sperm Whale (<15 kHz)": 0,
        "Unclassified / Broadband": 0,
    }
    annotated: list[dict[str, Any]] = []
    for c in clicks:
        pk = float(c.get("peak_freq_khz", 0.0))
        if pk >= 100.0:
            cls_label = "NBHF Porpoise (>100 kHz)"
        elif 20.0 <= pk <= 80.0:
            cls_label = "Delphinid (20-80 kHz)"
        elif pk <= 15.0:
            cls_label = "Sperm Whale (<15 kHz)"
        else:
            cls_label = "Unclassified / Broadband"
        counts[cls_label] += 1
        item = {**c, "click_species_class": cls_label}
        if rule in band_defs:
            lo, hi, _ = band_defs[rule]
            if lo <= pk <= hi:
                annotated.append(item)
        else:
            annotated.append(item)
    return annotated, {
        "rule": rule,
        "total_raw_clicks": len(clicks),
        "matched_clicks": len(annotated),
        "band_counts": counts,
    }


@app.post("/api/pipeline/run")
async def run_unified_pipeline(
    file: UploadFile = File(...),
    pipeline_config: str = Form("{}"),
) -> dict[str, Any]:
    """PAMGuard-style Data Model & Unified Single-Audio Pipeline executing selected modules in one upload."""
    try:
        cfg = json.loads(pipeline_config or "{}")
        if not isinstance(cfg, dict):
            cfg = {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid pipeline_config JSON: {exc}")

    taxon_id = get_taxon_profile(str(cfg.get("taxon_id", "universal"))).id
    channel_mode = str(cfg.get("channel_mode", "stereo_array"))
    calibrate_spl = bool(cfg.get("calibrate_spl", False))
    sensitivity_dbv = float(cfg.get("sensitivity_dbv", -165.0))
    preamp_gain_db = float(cfg.get("preamp_gain_db", 0.0))
    mic_spacing_m = float(cfg.get("mic_spacing_m", 0.5))

    enable_clicks = bool(cfg.get("enable_clicks", True))
    enable_whistles = bool(cfg.get("enable_whistles", True))
    enable_gpl = bool(cfg.get("enable_gpl", True))
    enable_baleen = bool(cfg.get("enable_baleen", False))
    enable_ltsa = bool(cfg.get("enable_ltsa", True))
    enable_praat = bool(cfg.get("enable_praat", True))
    enable_slicer = bool(cfg.get("enable_slicer", True))
    enable_aplose = bool(cfg.get("enable_aplose", True))
    auto_send_to_aplose = bool(cfg.get("auto_send_to_aplose", False))
    aplose_campaign = _safe_slug(str(cfg.get("aplose_campaign", "unified_survey")))

    click_highpass_hz = float(cfg.get("click_highpass_hz", 5000.0))
    min_ici_ms = float(cfg.get("min_ici_ms", 2.0))
    threshold_sigma = float(cfg.get("threshold_sigma", 6.0))
    buzz_threshold_ms = float(cfg.get("buzz_threshold_ms", 12.0))
    click_rule = str(cfg.get("click_rule", "all"))
    whistle_fmin_hz = float(cfg.get("whistle_fmin_hz", 2000.0))
    whistle_fmax_hz = float(cfg.get("whistle_fmax_hz", 30000.0))
    snr_percentile = float(cfg.get("snr_percentile", 82.0))
    time_expansion = float(cfg.get("time_expansion", 0.2))
    gpl_nu = float(cfg.get("gpl_nu", 2.5))
    baleen_fmin_hz = float(cfg.get("baleen_fmin_hz", 15.0))
    baleen_fmax_hz = float(cfg.get("baleen_fmax_hz", 600.0))

    silence_thresh = float(cfg.get("silence_thresh", 25.0))
    min_length = float(cfg.get("min_length", 0.2))
    min_conf = float(cfg.get("min_conf", 0.0))
    reduce_noise = bool(cfg.get("reduce_noise", True))
    cmap = str(cfg.get("cmap", "gray"))
    fmax_raw = cfg.get("fmax")
    fmax = int(fmax_raw) if fmax_raw not in (None, "", 0) else None
    n_fft = int(cfg.get("n_fft", 2048))
    overlap = float(cfg.get("overlap", 0.75))

    filename = os.path.basename(file.filename or "recording.wav")
    base_name = os.path.splitext(filename)[0]
    ext = os.path.splitext(filename)[1].lower()
    cal_offset = -(sensitivity_dbv + preamp_gain_db) if calibrate_spl else 0.0

    # Stream upload directly to disk once (serves both Triton LTSA & peak-window readers)
    ltsa_job_id = uuid.uuid4().hex[:12]
    ltsa_dir = os.path.join(JOBS_ROOT, f"ltsa_{ltsa_job_id}")
    disk_path = os.path.join(ltsa_dir, filename)
    await _save_upload_to_path(file, disk_path)

    full_dur_guess = 0.0
    try:
        full_dur_guess = float(sf.info(disk_path).duration)
    except Exception:
        full_dur_guess = 0.0

    # --- 1. Streaming Triton LTSA Across ENTIRE Recording First ---
    ltsa_payload: Optional[dict[str, Any]] = None
    peak_hint_sec: Optional[float] = None
    if enable_ltsa and ext not in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        default_bin = round(float(min(10.0, max(0.5, (full_dur_guess or 10.0) / 120.0))), 2)
        time_bin_sec = float(cfg.get("ltsa_time_bin_sec", default_bin))
        freq_bin_hz = float(cfg.get("ltsa_freq_bin_hz", 200.0))
        try:
            ltsa_res = compute_ltsa_from_files(
                file_paths=[disk_path],
                time_bin_sec=time_bin_sec,
                freq_bin_hz=freq_bin_hz,
                max_freq_hz=float(fmax) if fmax else None,
                calibration_offset_db=cal_offset,
            )
            if len(state.ltsa_jobs) >= 10:
                old_id = next(iter(state.ltsa_jobs))
                old_job = state.ltsa_jobs.pop(old_id, None)
                if old_job and old_job.get("temp_dir") and os.path.isdir(old_job["temp_dir"]):
                    shutil.rmtree(old_job["temp_dir"], ignore_errors=True)
            state.ltsa_jobs[ltsa_job_id] = {
                "file_map": ltsa_res["file_map"],
                "npz_bytes": ltsa_npz_bytes(ltsa_res),
                "temp_dir": ltsa_dir,
                "sample_rate": ltsa_res.get("sample_rate"),
                "time_bin_sec": ltsa_res.get("time_bin_sec"),
                "freq_bin_hz": ltsa_res.get("freq_bin_hz"),
            }
            ltsa_mat = np.asarray(ltsa_res.get("ltsa_db", []), dtype=np.float32)
            ltsa_times = ltsa_res.get("times", [])
            if ltsa_mat.ndim == 2 and ltsa_mat.shape[1] > 0 and len(ltsa_times) == ltsa_mat.shape[1]:
                best_col = int(np.argmax(np.mean(ltsa_mat, axis=0)))
                peak_hint_sec = max(0.0, float(ltsa_times[best_col]) - LARGE_FILE_WINDOW_SEC * 0.25)

            actogram = compute_diel_actogram([{"filename": filename, "value": 1.0}])
            total_ltsa_dur = float(ltsa_res.get("total_duration_sec", full_dur_guess))
            ltsa_payload = {
                "job_id": ltsa_job_id,
                **{k: v for k, v in ltsa_res.items() if k != "file_map"},
                "actogram": actogram,
                "file_boundaries": [{"filename": filename, "global_start": 0.0, "global_end": total_ltsa_dur}],
                "file_segments": [
                    {
                        "filename": m["filename"],
                        "global_start": m["global_start"],
                        "global_end": m["global_end"],
                    }
                    for m in ltsa_res["file_map"]
                ],
            }
        except Exception:
            ltsa_payload = None

    # --- 2. Load Full Audio (<=60s) or Peak-Activity 45s Window (>60s / 300+ MB files) ---
    y_raw, sr_int, full_dur_sec, scope = _load_audio_from_path(
        disk_path,
        filename,
        mono=False,
        max_window_sec=LARGE_FILE_WINDOW_SEC,
        start_sec_hint=peak_hint_sec,
    )
    if not enable_ltsa and os.path.isdir(ltsa_dir):
        shutil.rmtree(ltsa_dir, ignore_errors=True)

    y_arr = np.asarray(y_raw, dtype=np.float32)
    channels = int(y_arr.shape[0]) if y_arr.ndim > 1 else 1
    y = np.mean(y_arr, axis=0) if y_arr.ndim > 1 else y_arr
    y_raw_eff = y if channel_mode == "mono_mix" else y_arr
    dur_sec = round(float(len(y) / max(1, sr_int)), 3)

    # --- Dolphin / PAM DSP Modules ---
    dolphin_payload: Optional[dict[str, Any]] = None
    click_summary: dict[str, Any] = {"rule": click_rule, "total_raw_clicks": 0, "matched_clicks": 0, "band_counts": {}}
    dolphin_job_id: Optional[str] = None
    if enable_clicks or enable_whistles or enable_gpl or enable_baleen:
        clicks_res = (
            detect_dolphin_clicks(
                y=y,
                sr=sr_int,
                highpass_hz=click_highpass_hz,
                min_ici_ms=min_ici_ms,
                threshold_sigma=threshold_sigma,
                buzz_threshold_ms=buzz_threshold_ms,
            )
            if enable_clicks
            else {"click_count": 0, "buzz_count": 0, "mean_ici_ms": 0.0, "clicks": [], "waveform_times": []}
        )
        filtered_clicks, click_summary = _apply_click_classifier_rule(clicks_res.get("clicks", []), rule=click_rule)
        clicks_res["clicks"] = compute_click_bearings_and_snapshots(
            y_raw=y_raw_eff, sr=sr_int, clicks=filtered_clicks, mic_spacing_m=mic_spacing_m
        )
        clicks_res["click_count"] = len(clicks_res["clicks"])
        clicks_res["buzz_count"] = sum(1 for c in clicks_res["clicks"] if "Buzz" in c.get("type", ""))

        whistle_res = (
            extract_whistle_contours(
                y=y,
                sr=sr_int,
                fmin_hz=whistle_fmin_hz,
                fmax_hz=whistle_fmax_hz,
                snr_percentile=snr_percentile,
            )
            if enable_whistles
            else {"whistle_count": 0, "whistles": [], "nyquist_hz": sr_int // 2}
        )
        if whistle_res["whistles"]:
            wc = cluster_signature_whistles(whistle_res["whistles"])
            whistle_res["whistles"] = wc["whistles"]
            whistle_res["clusters"] = wc["clusters"]
            whistle_res["num_clusters"] = wc["num_clusters"]
        else:
            whistle_res["clusters"] = []
            whistle_res["num_clusters"] = 0

        baleen_res = (
            detect_baleen_moans(y, sr_int, fmin_hz=baleen_fmin_hz, fmax_hz=baleen_fmax_hz)
            if enable_baleen
            else None
        )
        gpl_res = (
            detect_gpl_events(y, sr_int, fmin_hz=baleen_fmin_hz, fmax_hz=max(baleen_fmax_hz, 1200.0), nu=gpl_nu)
            if enable_gpl
            else None
        )
        third_octave = compute_third_octave_bands(y, sr_int, calibration_offset_db=cal_offset)
        cal_spl = (
            calibrate_spl_db(y, sr_int, sensitivity_dbv=sensitivity_dbv, preamp_gain_db=preamp_gain_db)
            if calibrate_spl
            else None
        )
        tdoa_res = estimate_tdoa_bearing(y_raw_eff, sr_int, mic_spacing_m=mic_spacing_m)
        soundscape = compute_extended_soundscape_indices(y=y, sr=sr_int)
        raven_tsv = build_raven_selection_table(
            clicks=clicks_res["clicks"],
            whistles=whistle_res["whistles"],
            click_low_hz=click_highpass_hz,
            sr=sr_int,
        )
        dolphin_job_id = uuid.uuid4().hex[:12]
        if len(state.dolphin_jobs) > 15:
            state.dolphin_jobs.pop(next(iter(state.dolphin_jobs)), None)
        state.dolphin_jobs[dolphin_job_id] = {
            "filename": base_name,
            "full_filename": filename,
            "raven_tsv": raven_tsv,
            "clicks": clicks_res["clicks"],
            "whistles": whistle_res["whistles"],
            "moans": baleen_res["moans"] if baleen_res else [],
            "click_highpass_hz": click_highpass_hz,
            "nyquist_hz": sr_int // 2,
            "duration_sec": dur_sec,
            "time_expansion": time_expansion,
            "y": y,
            "sr": sr_int,
        }
        native_b64 = _audio_src_or_url(y, sr_int, f"/api/dolphin/jobs/{dolphin_job_id}/audio?mode=native", slowdown_factor=1.0)
        audible_b64 = _audio_src_or_url(y, sr_int, f"/api/dolphin/jobs/{dolphin_job_id}/audio?mode=expanded", slowdown_factor=time_expansion)
        dolphin_payload = {
            "job_id": dolphin_job_id,
            "filename": filename,
            "duration_sec": dur_sec,
            "analysis_scope": scope,
            "sample_rate": sr_int,
            "nyquist_hz": sr_int // 2,
            "clicks_analysis": clicks_res,
            "whistles_analysis": whistle_res,
            "baleen_analysis": baleen_res,
            "gpl_analysis": gpl_res,
            "third_octave_bands": third_octave,
            "calibrated_spl": cal_spl,
            "tdoa": tdoa_res,
            "soundscape": soundscape,
            "native_audio_b64": native_b64,
            "expanded_audio_b64": audible_b64,
            "time_expansion_factor": time_expansion,
        }

    # --- Praat & Librosa Forensics ---
    forensics_payload: Optional[dict[str, Any]] = None
    if enable_praat:
        f_res = compute_forensics(y, sr_int, cmap=cmap, taxon_id=taxon_id, fmax=fmax)
        praat_res = extract_praat_features(y=y, sr=sr_int, taxon_id=taxon_id)
        report = format_bioacoustic_report(
            filename=filename,
            summary=praat_res["summary"],
            spectrogram_shape=praat_res["spectrogram_shape"],
            taxon_id=taxon_id,
        )
        f_job_id = uuid.uuid4().hex[:12]
        if len(state.forensics_jobs) > 20:
            state.forensics_jobs.pop(next(iter(state.forensics_jobs)), None)
        state.forensics_jobs[f_job_id] = {
            "filename": base_name,
            "npz_bytes": omni_npz_bytes(praat_res["raw_arrays"]),
            "report": report,
            "duration_sec": dur_sec,
            "summary": praat_res["summary"],
        }
        cal_spl_f = (
            calibrate_spl_db(y, sr_int, sensitivity_dbv=sensitivity_dbv, preamp_gain_db=preamp_gain_db)
            if calibrate_spl
            else None
        )
        forensics_payload = {
            "kind": "audio",
            "taxon": taxon_id,
            "job_id": f_job_id,
            "filename": filename,
            "calibrated_spl": cal_spl_f,
            "praat": {
                "spectrogram_shape": praat_res["spectrogram_shape"],
                "summary": praat_res["summary"],
                "contours": praat_res["contours"],
            },
            "report": report,
            **f_res,
        }

    # --- Slicer & Neural Classifier ---
    media_payload: Optional[dict[str, Any]] = None
    media_job_id: Optional[str] = None
    if enable_slicer:
        pred = state.get_predictor(taxon_id)
        m_res = analyze_audio_segments(
            y=y,
            sr=sr_int,
            predictor=pred,
            silence_thresh=silence_thresh,
            min_length=min_length,
            min_conf=min_conf,
            reduce_noise=reduce_noise,
            cmap=cmap,
            taxon_id=pred.taxon_id,
            fmax=fmax,
        )
        media_job_id = uuid.uuid4().hex[:12]
        if len(state.media_jobs) > 20:
            state.media_jobs.pop(next(iter(state.media_jobs)), None)
        state.media_jobs[media_job_id] = {
            "filename": filename,
            "taxon": pred.taxon_id,
            "segments": m_res["segments"],
            "y": y,
            "sr": sr_int,
        }
        if not m_res.get("clean_audio_b64"):
            m_res["clean_audio_b64"] = f"/api/media/jobs/{media_job_id}/audio"
        first_feats = m_res["segments"][0]["features"] if m_res["segments"] else None
        pca = pred.compute_pca_galaxy(target_features=first_feats, label="SEGMENT 001")
        media_payload = {
            "kind": "audio",
            "job_id": media_job_id,
            "filename": filename,
            "analysis_scope": scope,
            "pca": pca,
            **m_res,
        }

    # --- OSmOSE APLOSE Spectrogram & Optional Auto-Import ---
    aplose_payload: Optional[dict[str, Any]] = None
    imported_count = 0
    if enable_aplose:
        spec_res = compute_aplose_spectrogram(
            y=y,
            sr=sr_int,
            n_fft=n_fft,
            overlap=overlap,
            fmin_hz=0.0,
            fmax_hz=float(fmax) if fmax else None,
            include_audio_b64=False,
        )
        sess_id = uuid.uuid4().hex[:12]
        if len(state.aplose_sessions) >= 10:
            state.aplose_sessions.pop(next(iter(state.aplose_sessions)), None)
        state.aplose_sessions[sess_id] = {"y": y, "sr": sr_int, "filename": filename}
        spec_res["audio_b64"] = _audio_src_or_url(
            y, sr_int, f"/api/aplose/sessions/{sess_id}/audio?mode=native", slowdown_factor=1.0
        )
        spec_res["expanded_audio_b64"] = _audio_src_or_url(
            y, sr_int, f"/api/aplose/sessions/{sess_id}/audio?mode=expanded", slowdown_factor=0.2
        )
        aplose_payload = {
            "session_id": sess_id,
            "filename": filename,
            "analysis_scope": scope,
            **spec_res,
        }

        if auto_send_to_aplose:
            if dolphin_job_id:
                res_imp = import_detections_to_aplose(
                    aplose_campaign,
                    AploseImportDetectionsRequest(source_kind="dolphin", job_id=dolphin_job_id),
                )
                imported_count += int(res_imp.get("imported_count", 0))
            elif media_job_id:
                res_imp = import_detections_to_aplose(
                    aplose_campaign,
                    AploseImportDetectionsRequest(source_kind="media", job_id=media_job_id),
                )
                imported_count += int(res_imp.get("imported_count", 0))

    run_id = uuid.uuid4().hex[:12]
    record_job_history(
        run_id,
        "pipeline",
        filename,
        {
            "taxon": taxon_id,
            "clicks": dolphin_payload["clicks_analysis"]["click_count"] if dolphin_payload else 0,
            "whistles": dolphin_payload["whistles_analysis"]["whistle_count"] if dolphin_payload else 0,
            "segments": media_payload.get("segment_count", 0) if media_payload else 0,
            "imported_aplose": imported_count,
        },
    )

    return {
        "job_id": run_id,
        "filename": filename,
        "duration_sec": full_dur_sec,
        "analyzed_window_sec": dur_sec,
        "analysis_scope": scope,
        "sample_rate": sr_int,
        "channels": channels,
        "taxon": taxon_id,
        "pipeline_config": cfg,
        "click_classifier": click_summary,
        "imported_aplose": imported_count,
        "aplose_campaign": aplose_campaign,
        "dolphin": dolphin_payload,
        "forensics": forensics_payload,
        "media": media_payload,
        "ltsa": ltsa_payload,
        "aplose": aplose_payload,
    }


# ---------------------------------------------------------------------------
# Triton LTSA & Soundscape Remora Endpoints
# ---------------------------------------------------------------------------


@app.post("/api/ltsa/build")
async def build_ltsa(
    time_bin_sec: float = Form(5.0),
    freq_bin_hz: float = Form(200.0),
    max_freq_hz: Optional[float] = Form(None),
    calibration_offset_db: float = Form(0.0),
    folder_path: Optional[str] = Form(None),
    recursive: bool = Form(False),
    files: Optional[list[UploadFile]] = File(None),
) -> dict[str, Any]:
    """Build a MATLAB-free Triton LTSA, percentile curves, and band SPL series from files or a folder."""
    job_id = uuid.uuid4().hex[:12]
    temp_dir: Optional[str] = None
    file_paths: list[str] = []

    if files:
        temp_dir = os.path.join(JOBS_ROOT, f"ltsa_{job_id}")
        os.makedirs(temp_dir, exist_ok=True)
        for idx, uf in enumerate(files):
            fname = os.path.basename(uf.filename or f"recording_{idx:03d}.wav")
            out_path = os.path.join(temp_dir, f"{idx:03d}_{fname}")
            await _save_upload_to_path(uf, out_path)
            file_paths.append(out_path)
    elif folder_path:
        if not os.path.isdir(folder_path):
            raise HTTPException(status_code=400, detail=f"Directory not found: {folder_path}")
        exts = (".wav", ".flac", ".ogg")
        if recursive:
            for root, _, fnames in os.walk(folder_path):
                for fname in sorted(fnames):
                    if fname.lower().endswith(exts):
                        file_paths.append(os.path.join(root, fname))
        else:
            for fname in sorted(os.listdir(folder_path)):
                if fname.lower().endswith(exts):
                    file_paths.append(os.path.join(folder_path, fname))
        if not file_paths:
            raise HTTPException(status_code=404, detail="No .wav/.flac/.ogg files found in folder.")
    else:
        raise HTTPException(status_code=400, detail="Provide uploaded audio files or a folder_path.")

    try:
        res = compute_ltsa_from_files(
            file_paths=file_paths,
            time_bin_sec=time_bin_sec,
            freq_bin_hz=freq_bin_hz,
            max_freq_hz=max_freq_hz,
            calibration_offset_db=calibration_offset_db,
        )
    except Exception as exc:
        if temp_dir and os.path.isdir(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Failed to compute LTSA: {exc}")

    npz_bytes = ltsa_npz_bytes(res)
    if len(state.ltsa_jobs) >= 10:
        old_id = next(iter(state.ltsa_jobs))
        old_job = state.ltsa_jobs.pop(old_id, None)
        if old_job and old_job.get("temp_dir") and os.path.isdir(old_job["temp_dir"]):
            shutil.rmtree(old_job["temp_dir"], ignore_errors=True)

    state.ltsa_jobs[job_id] = {
        "file_map": res["file_map"],
        "npz_bytes": npz_bytes,
        "temp_dir": temp_dir,
        "sample_rate": res.get("sample_rate"),
        "time_bin_sec": res.get("time_bin_sec"),
        "freq_bin_hz": res.get("freq_bin_hz"),
    }
    unique_names = sorted({m["filename"] for m in res["file_map"]})
    actogram = compute_diel_actogram([{"filename": fn, "value": 1.0} for fn in unique_names])
    # Collapse per-bin file_map into file-level boundaries for LTSA timeline overlays
    file_boundaries: list[dict[str, Any]] = []
    for m in res["file_map"]:
        if file_boundaries and file_boundaries[-1]["filename"] == m["filename"]:
            file_boundaries[-1]["global_end"] = m["global_end"]
        else:
            file_boundaries.append(
                {
                    "filename": m["filename"],
                    "global_start": m["global_start"],
                    "global_end": m["global_end"],
                }
            )
    record_job_history(
        job_id,
        "ltsa",
        f"LTSA ({res['num_files']} files, {res['total_duration_sec']}s)",
        {"num_files": res["num_files"], "duration_sec": res["total_duration_sec"]},
    )

    return {
        "job_id": job_id,
        **{k: v for k, v in res.items() if k != "file_map"},
        "actogram": actogram,
        "file_boundaries": file_boundaries,
        "file_segments": [
            {
                "filename": m["filename"],
                "global_start": m["global_start"],
                "global_end": m["global_end"],
            }
            for m in res["file_map"]
        ],
    }


@app.get("/api/ltsa/logger")
def get_triton_logger() -> dict[str, Any]:
    return {"events": load_logger_events()}


class LoggerEventCreate(BaseModel):
    start_sec: float
    end_sec: float
    category: str = "Biological"
    species_or_source: str
    call_type: str = ""
    notes: str = ""
    deployment: str = "default_deployment"
    min_hz: Optional[float] = None
    max_hz: Optional[float] = None
    received_level_db: Optional[float] = None


@app.post("/api/ltsa/logger")
def create_triton_logger_event(req: LoggerEventCreate) -> dict[str, Any]:
    entry = add_logger_event(
        start_sec=req.start_sec,
        end_sec=req.end_sec,
        category=req.category,
        species_or_source=req.species_or_source,
        call_type=req.call_type,
        notes=req.notes,
        deployment=req.deployment,
        min_hz=req.min_hz,
        max_hz=req.max_hz,
        received_level_db=req.received_level_db,
    )
    return {"event": entry}


@app.delete("/api/ltsa/logger/{event_id}")
def remove_triton_logger_event(event_id: str) -> dict[str, Any]:
    if not delete_logger_event(event_id):
        raise HTTPException(status_code=404, detail="Logger event not found.")
    return {"deleted": True, "id": event_id}


@app.post("/api/triton/deployment/sequence")
def sequence_triton_deployment(
    folder_path: str = Query(...),
    pattern: Optional[str] = Query(None),
    gap_pad: bool = Query(True),
) -> dict[str, Any]:
    if "\x00" in folder_path or ".." in Path(folder_path).parts:
        raise HTTPException(status_code=400, detail="Invalid deployment directory path.")
    try:
        safe_dir = project_store.validate_safe_path(folder_path, must_exist=True, expect_dir=True)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    root = Path(safe_dir)
    if any(parent.is_symlink() for parent in (root, *root.parents)) or not root.is_dir():
        raise HTTPException(status_code=404, detail="Deployment directory not found.")
    paths = [
        str(path)
        for path in root.iterdir()
        if not path.is_symlink() and path.is_file()
        and path.suffix.lower() in (".wav", ".flac", ".xwav")
    ]
    if not paths:
        raise HTTPException(status_code=404, detail="No WAV, FLAC, or XWAV files found in the deployment folder.")
    try:
        files = sequence_deployment(paths, pattern=pattern, gap_pad=gap_pad)
        if not files:
            raise HTTPException(status_code=404, detail="No deployment filenames matched the timestamp pattern.")
        return {"files": files}
    except re.error as exc:
        raise HTTPException(status_code=400, detail=f"Invalid timestamp regex: {exc}") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not sequence deployment audio: {exc}")


@app.post("/api/triton/transfer-function/interpolate")
async def interpolate_triton_transfer_function(
    file: UploadFile = File(...),
    frequencies_hz: str = Form(...),
) -> dict[str, Any]:
    if Path(file.filename or "").suffix.lower() != ".tf":
        raise HTTPException(status_code=400, detail="Upload a .tf transfer-function file.")
    try:
        frequencies = json.loads(frequencies_hz)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="frequencies_hz must be a JSON array.") from exc
    if (not isinstance(frequencies, list) or not frequencies or len(frequencies) > 10000
            or any(not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0
                   for value in frequencies)):
        raise HTTPException(status_code=400, detail="frequencies_hz must contain finite non-negative values.")
    os.makedirs(JOBS_ROOT, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tf_interp_", dir=JOBS_ROOT) as temp_dir:
        tf_path = os.path.join(temp_dir, "calibration.tf")
        await _save_upload_to_path(file, tf_path)
        try:
            values = interpolate_transfer_function(tf_path, frequencies)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"frequencies_hz": frequencies, "sensitivity_db": values.tolist()}


@app.post("/api/triton/detect-clicks")
async def detect_triton_clicks(file: UploadFile = File(...), low_hz: float = Form(5000),
                               high_hz: Optional[float] = Form(None),
                               threshold_sigma: float = Form(6.0)) -> dict[str, Any]:
    os.makedirs(JOBS_ROOT, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="click_detect_", dir=JOBS_ROOT) as temp_dir:
        path = os.path.join(temp_dir, "uploaded_audio")
        await _save_upload_to_path(file, path)
        try:
            y, sr = sf.read(path, always_2d=True, dtype="float32")
            mono = np.mean(y, axis=1)
            result = detect_impulses(mono, sr, low_hz=low_hz, high_hz=high_hz,
                                     threshold_sigma=threshold_sigma)
        except (OSError, RuntimeError, ValueError, sf.LibsndfileError) as exc:
            raise HTTPException(status_code=400, detail=f"Could not detect clicks: {exc}") from exc
    result["sample_rate"] = sr
    return result


@app.post("/api/triton/xwav/header")
async def read_triton_xwav(file: UploadFile = File(...)) -> dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".wav", ".xwav"}:
        raise HTTPException(status_code=400, detail="Upload a .wav or .xwav file.")
    os.makedirs(JOBS_ROOT, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="xwav_header_", dir=JOBS_ROOT) as temp_dir:
        path = os.path.join(temp_dir, f"recording{suffix}")
        await _save_upload_to_path(file, path)
        try:
            result = read_xwav(path, read_data=False)
        except wave.Error as exc:
            raise HTTPException(status_code=400, detail=f"Invalid WAVE/XWAV file: {exc}") from exc
    return {"sample_rate": result["sample_rate"], "channels": result["channels"],
            "frames": result["frames"], "sample_width": result["sample_width"],
            "header": result["header"]}


@app.post("/api/triton/audio2flac")
async def convert_triton_audio_to_flac(file: UploadFile = File(...)) -> Response:
    os.makedirs(JOBS_ROOT, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="audio2flac_", dir=JOBS_ROOT) as temp_dir:
        source = os.path.join(temp_dir, "uploaded_audio")
        await _save_upload_to_path(file, source)
        try:
            output = audio_to_flac(source, os.path.join(temp_dir, "converted.flac"))
        except (OSError, RuntimeError, ValueError, sf.LibsndfileError) as exc:
            raise HTTPException(status_code=400, detail=f"Audio-to-FLAC conversion failed: {exc}") from exc
        with open(output, "rb") as converted:
            content = converted.read()
    return Response(content=content, media_type="audio/flac",
                    headers={"Content-Disposition": 'attachment; filename="converted.flac"'})


@app.post("/api/triton/flac2audio")
async def convert_triton_flac_to_audio(file: UploadFile = File(...)) -> Response:
    if Path(file.filename or "").suffix.lower() != ".flac":
        raise HTTPException(status_code=400, detail="Upload a .flac file.")
    os.makedirs(JOBS_ROOT, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="flac2audio_", dir=JOBS_ROOT) as temp_dir:
        source = os.path.join(temp_dir, "uploaded.flac")
        await _save_upload_to_path(file, source)
        try:
            output = flac_to_audio(source, os.path.join(temp_dir, "converted.wav"))
        except (OSError, RuntimeError, ValueError, sf.LibsndfileError) as exc:
            raise HTTPException(status_code=400, detail=f"FLAC-to-audio conversion failed: {exc}") from exc
        with open(output, "rb") as converted:
            content = converted.read()
    return Response(content=content, media_type="audio/wav",
                    headers={"Content-Disposition": 'attachment; filename="converted.wav"'})


@app.post("/api/triton/decimate")
async def decimate_triton_audio(file: UploadFile = File(...),
                                target_sr: int = Form(...)) -> Response:
    os.makedirs(JOBS_ROOT, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="decimate_", dir=JOBS_ROOT) as temp_dir:
        path = os.path.join(temp_dir, "uploaded_audio")
        await _save_upload_to_path(file, path)
        try:
            output = decimate_file(path, target_sr, os.path.join(temp_dir, "decimated.wav"))
        except (OSError, RuntimeError, ValueError, sf.LibsndfileError) as exc:
            raise HTTPException(status_code=400, detail=f"Decimation failed: {exc}") from exc
        with open(output, "rb") as source:
            content = source.read()
    return Response(content=content, media_type="audio/wav",
                    headers={"Content-Disposition": f'attachment; filename="{os.path.basename(output)}"'})


@app.post("/api/remoras/soundscape")
async def compute_remora_soundscape(file: UploadFile = File(...),
                                    tf_file: Optional[UploadFile] = File(None)) -> dict[str, Any]:
    os.makedirs(JOBS_ROOT, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="soundscape_", dir=JOBS_ROOT) as temp_dir:
        path = os.path.join(temp_dir, "uploaded_audio")
        await _save_upload_to_path(file, path)
        try:
            y, sr = sf.read(path, always_2d=True, dtype="float32")
        except (OSError, RuntimeError, sf.LibsndfileError) as exc:
            raise HTTPException(status_code=400, detail=f"Could not read uploaded audio: {exc}") from exc
        if len(y) < 2 or sr <= 0 or not np.all(np.isfinite(y)):
            raise HTTPException(status_code=400, detail="Audio must contain finite samples.")
        mono = np.mean(y, axis=1)
        nperseg = min(8192, len(mono))
        freqs, psd = signal.welch(
            mono,
            fs=sr,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
            return_onesided=True,
        )
        psd_db = 10.0 * np.log10(np.maximum(psd, 1e-20))
        calibrated = False
        if tf_file is not None:
            if Path(tf_file.filename or "").suffix.lower() != ".tf":
                raise HTTPException(status_code=400, detail="Upload a .tf transfer-function file.")
            tf_path = os.path.join(temp_dir, "calibration.tf")
            await _save_upload_to_path(tf_file, tf_path)
            try:
                psd_db = psd_db - interpolate_transfer_function(tf_path, freqs)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            calibrated = True
        return compute_decidecade_bands(psd_db, freqs, calibrated=calibrated)


@app.get("/api/remoras")
def list_available_remoras() -> dict[str, Any]:
    return {"remoras": [
        {"id": "logger", "name": "Logger", "enabled": True},
        {"id": "soundscape", "name": "Soundscape Metrics", "enabled": True},
        {"id": "detectors", "name": "Click & Echo-Sounder Detector", "enabled": True},
        {"id": "ai_lab", "name": "Active Learning / AI Lab", "enabled": True},
        {"id": "aplose", "name": "APLOSE Review", "enabled": True},
        {"id": "sentinel", "name": "Sentinel Multimodal Sync", "enabled": True},
    ]}


@app.get("/api/ltsa/logger/export")
def download_triton_logger_csv() -> Response:
    csv_text = export_logger_csv(load_logger_events())
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="triton_logger_remora.csv"'},
    )


@app.get("/api/ltsa/logger/export/raven")
def download_triton_logger_raven() -> Response:
    table = export_raven_table(load_logger_events())
    return Response(content=table, media_type="text/tab-separated-values",
                    headers={"Content-Disposition": 'attachment; filename="triton_logger_raven.txt"'})


@app.get("/api/ltsa/logger/export/tethys")
def download_triton_logger_tethys() -> Response:
    xml = export_tethys(load_logger_events())
    return Response(content=xml, media_type="application/xml",
                    headers={"Content-Disposition": 'attachment; filename="triton_logger_tethys.xml"'})


@app.get("/api/demo/wav")
def download_demo_encounter_wav(preset: str = Query("hydrophone")) -> Response:
    """Generate a synthetic multi-signal hydrophone or avian encounter WAV for instant onboarding."""
    wav_bytes, fname = generate_demo_encounter_wav(preset=preset)
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/ltsa/load-npz")
async def load_existing_ltsa_npz(file: UploadFile = File(...)) -> dict[str, Any]:
    """Load an existing .ltsa.npz archive (e.g. from build_ltsa.py) into the interactive LTSA viewer."""
    raw_bytes = await file.read()
    try:
        res = load_ltsa_npz_bytes(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid .ltsa.npz file: {exc}")

    job_id = uuid.uuid4().hex[:12]
    state.ltsa_jobs[job_id] = {
        "file_map": [],
        "npz_bytes": raw_bytes,
        "temp_dir": None,
        "sample_rate": res.get("sample_rate"),
        "input_archive_sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    return {
        "job_id": job_id,
        "from_npz": True,
        "filename": file.filename or "deployment.ltsa.npz",
        **{k: v for k, v in res.items() if k != "file_map"},
        "file_segments": [],
    }


@app.post("/api/ltsa/jobs/{job_id}/slice-wav")
def download_ltsa_slice_wav(job_id: str, req: LtsaZoomRequest) -> Response:
    """Extract raw WAV bytes for a zoomed LTSA slice so it can be sent to Dolphin Lab or APLOSE."""
    job = state.ltsa_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="LTSA job not found or expired.")
    if not job.get("file_map"):
        raise HTTPException(status_code=400, detail="Zoom-to-raw requires underlying audio files (not standalone .ltsa.npz).")
    try:
        zoomed = zoom_ltsa_window(
            file_map=job["file_map"],
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            **_zoom_parameters(req),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    b64_part = zoomed["audio_b64"].split(",", 1)[1]
    wav_raw = base64.b64decode(b64_part)
    return Response(
        content=wav_raw,
        media_type="audio/wav",
        headers={
            "Content-Disposition": f'attachment; filename="ltsa_slice_{zoomed["start_sec"]}_{zoomed["end_sec"]}s.wav"'
        },
    )


class LtsaZoomRequest(BaseModel):
    start_sec: float
    end_sec: float
    n_fft: int = 2048
    max_freq_hz: Optional[float] = None
    min_freq_hz: Optional[float] = None
    hop_ratio: float = 0.25
    window: str = "hann"
    filter_low_hz: Optional[float] = None
    filter_high_hz: Optional[float] = None
    subtract_spectral_mean: bool = False


def _zoom_parameters(req: LtsaZoomRequest) -> dict[str, Any]:
    if not 0 < req.hop_ratio <= 1:
        raise HTTPException(status_code=400, detail="hop_ratio must be in (0, 1].")
    if req.n_fft < 64 or req.n_fft > 65536:
        raise HTTPException(status_code=400, detail="n_fft must be between 64 and 65536.")
    if req.window not in {"hann", "hamming", "blackman", "rect"}:
        raise HTTPException(status_code=400, detail="Unsupported FFT window.")
    return {
        "n_fft": req.n_fft,
        "hop_ratio": req.hop_ratio,
        "max_freq_hz": req.max_freq_hz,
        "min_freq_hz": req.min_freq_hz,
        "window": req.window,
        "filter_low_hz": req.filter_low_hz,
        "filter_high_hz": req.filter_high_hz,
        "subtract_spectral_mean": req.subtract_spectral_mean,
    }


@app.post("/api/ltsa/jobs/{job_id}/zoom")
def zoom_ltsa_job(job_id: str, req: LtsaZoomRequest) -> dict[str, Any]:
    job = state.ltsa_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="LTSA job not found or expired.")
    try:
        return zoom_ltsa_window(
            file_map=job["file_map"],
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            **_zoom_parameters(req),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/ltsa/jobs/{job_id}/npz")
def download_ltsa_npz(job_id: str) -> Response:
    job = state.ltsa_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="LTSA job not found or expired.")
    return _export_response(
        job["npz_bytes"],
        "application/octet-stream",
        f"deployment_{job_id}.ltsa.npz",
        input_audio_sha256=job.get("input_archive_sha256"),
        sample_rate=job.get("sample_rate"),
        dsp_parameters={
            "time_bin_sec": job.get("time_bin_sec"),
            "freq_bin_hz": job.get("freq_bin_hz"),
        },
        extra={"job_id": job_id, "export_type": "ltsa_npz", "file_map": job.get("file_map", [])},
    )


# ---------------------------------------------------------------------------
# OSmOSE APLOSE Annotation, Verification & Dataset Export Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/aplose/campaigns")
def get_aplose_campaigns() -> dict[str, Any]:
    return {"campaigns": list_campaigns()}


@app.get("/api/aplose/campaigns/{campaign}/annotations")
def get_aplose_annotations(
    campaign: str, filename: Optional[str] = Query(None)
) -> dict[str, Any]:
    items = load_campaign_annotations(campaign)
    if filename:
        items = [a for a in items if a.get("filename") == filename]
    return {"campaign": campaign, "annotations": items}


@app.post("/api/aplose/spectrogram")
async def aplose_spectrogram(
    file: UploadFile = File(...),
    n_fft: int = Form(2048),
    overlap: float = Form(0.75),
    fmin_hz: float = Form(0.0),
    fmax_hz: Optional[float] = Form(None),
) -> dict[str, Any]:
    filename = os.path.basename(file.filename or "hydrophone.wav")
    ext = os.path.splitext(filename)[1].lower()
    os.makedirs(JOBS_ROOT, exist_ok=True)
    tmp_up = os.path.join(JOBS_ROOT, f"aplose_{uuid.uuid4().hex}{ext or '.wav'}")
    try:
        await _save_upload_to_path(file, tmp_up)
        y, sr, _, scope = _load_audio_from_path(tmp_up, filename, mono=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}")
    finally:
        if os.path.exists(tmp_up):
            try:
                os.remove(tmp_up)
            except OSError:
                pass
    spec_res = compute_aplose_spectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        overlap=overlap,
        fmin_hz=fmin_hz,
        fmax_hz=fmax_hz,
        include_audio_b64=False,
    )
    session_id = uuid.uuid4().hex[:12]
    if len(state.aplose_sessions) >= 10:
        state.aplose_sessions.pop(next(iter(state.aplose_sessions)), None)
    state.aplose_sessions[session_id] = {
        "y": y,
        "sr": sr,
        "filename": filename,
    }
    spec_res["audio_b64"] = _audio_src_or_url(
        y, sr, f"/api/aplose/sessions/{session_id}/audio?mode=native", slowdown_factor=1.0
    )
    spec_res["expanded_audio_b64"] = _audio_src_or_url(
        y, sr, f"/api/aplose/sessions/{session_id}/audio?mode=expanded", slowdown_factor=0.2
    )
    return {"session_id": session_id, "filename": filename, "analysis_scope": scope, **spec_res}


@app.get("/api/aplose/sessions/{session_id}/audio")
def stream_aplose_audio(session_id: str, mode: str = Query("native")) -> Response:
    sess = state.aplose_sessions.get(session_id)
    if not sess or "y" not in sess:
        raise HTTPException(status_code=404, detail="APLOSE audio session not found.")
    factor = 0.2 if mode == "expanded" else 1.0
    return Response(
        content=_wav_bytes_from_array(sess["y"], int(sess["sr"]), slowdown_factor=factor),
        media_type="audio/wav",
    )


class AploseAnnotationCreate(BaseModel):
    dataset: str = "hydrophone_survey"
    filename: str
    start_time: float
    end_time: float
    min_freq: float
    max_freq: float
    label: str
    annotation_type: str = "strong"
    annotator: str = "researcher"
    phase: str = "annotation"
    confidence: int = 5
    status: str = "pending"
    comment: str = ""


@app.post("/api/aplose/campaigns/{campaign}/annotations")
def create_aplose_annotation(campaign: str, req: AploseAnnotationCreate) -> dict[str, Any]:
    if not req.label.strip():
        raise HTTPException(status_code=400, detail="Annotation label cannot be empty.")
    entry = add_annotation(
        campaign=campaign,
        dataset=req.dataset,
        filename=req.filename,
        start_time=req.start_time,
        end_time=req.end_time,
        min_freq=req.min_freq,
        max_freq=req.max_freq,
        label=req.label,
        annotation_type=req.annotation_type,
        annotator=req.annotator,
        phase=req.phase,
        confidence=req.confidence,
        status=req.status,
        comment=req.comment,
    )
    return {"annotation": entry}


class AploseAnnotationUpdate(BaseModel):
    status: Optional[str] = None
    label: Optional[str] = None
    phase: Optional[str] = None
    confidence: Optional[int] = None
    comment: Optional[str] = None


@app.patch("/api/aplose/campaigns/{campaign}/annotations/{ann_id}")
def patch_aplose_annotation(
    campaign: str, ann_id: str, req: AploseAnnotationUpdate
) -> dict[str, Any]:
    try:
        updated = update_annotation_status(
            campaign=campaign,
            ann_id=ann_id,
            status=req.status,
            label=req.label,
            phase=req.phase,
            confidence=req.confidence,
            comment=req.comment,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"annotation": updated}


@app.delete("/api/aplose/campaigns/{campaign}/annotations/{ann_id}")
def remove_aplose_annotation(campaign: str, ann_id: str) -> dict[str, Any]:
    ok = delete_annotation(campaign=campaign, ann_id=ann_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Annotation '{ann_id}' not found.")
    return {"deleted": True, "id": ann_id}


@app.get("/api/aplose/campaigns/{campaign}/export/csv")
def export_aplose_campaign_csv(campaign: str) -> Response:
    anns = load_campaign_annotations(campaign)
    return _export_response(
        export_aplose_csv(anns),
        "text/csv; charset=utf-8",
        f"{campaign}_aplose.csv",
        extra={"campaign": campaign, "annotation_count": len(anns), "export_type": "aplose_csv"},
    )


@app.get("/api/aplose/campaigns/{campaign}/export/raven")
def export_aplose_campaign_raven(campaign: str) -> Response:
    anns = load_campaign_annotations(campaign)
    return _export_response(
        export_aplose_raven_tsv(anns),
        "text/tab-separated-values; charset=utf-8",
        f"{campaign}_raven.txt",
        extra={"campaign": campaign, "annotation_count": len(anns), "export_type": "raven_selection_table"},
    )


@app.post("/api/aplose/campaigns/{campaign}/crop-to-training")
async def crop_aplose_to_training(
    campaign: str,
    session_id: Optional[str] = Form(None),
    taxon_id: str = Form("universal"),
    include_statuses: str = Form("accepted,pending"),
    filename: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
) -> dict[str, Any]:
    if file is not None:
        target_name = os.path.basename(file.filename or filename or "hydrophone.wav")
        y, sr = _decode_audio_upload(await file.read(), target_name, prefix="aplose_crop")
    elif session_id and session_id in state.aplose_sessions:
        sess = state.aplose_sessions[session_id]
        y, sr = sess["y"], sess["sr"]
        target_name = filename or sess["filename"]
    else:
        raise HTTPException(
            status_code=400, detail="Provide a valid session_id or upload an audio file."
        )

    anns = load_campaign_annotations(campaign)
    if target_name:
        anns = [a for a in anns if a.get("filename") == target_name]

    statuses = tuple(s.strip() for s in include_statuses.split(",") if s.strip()) or (
        "accepted",
        "pending",
    )
    res = crop_annotations_to_training_set(
        y=y,
        sr=sr,
        annotations=anns,
        taxon_id=taxon_id,
        include_statuses=statuses,
    )
    pred = state.refresh_predictors(taxon_id)
    return {
        **res,
        "baseline_total": sum(len(v) for v in pred.pool.values()),
    }


class AploseImportDetectionsRequest(BaseModel):
    source_kind: str  # "dolphin" or "media"
    job_id: str
    dataset: str = "auto_detections"
    annotator: str = "ai_detector"


@app.post("/api/aplose/campaigns/{campaign}/import-detections")
def import_detections_to_aplose(
    campaign: str, req: AploseImportDetectionsRequest
) -> dict[str, Any]:
    """Import automated detections from Dolphin Lab or Slicer into an APLOSE campaign as pending boxes."""
    imported: list[dict[str, Any]] = []
    if req.source_kind == "dolphin":
        job = state.dolphin_jobs.get(req.job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Dolphin job not found.")
        fname = job.get("full_filename") or f"{job['filename']}.wav"
        for w in job.get("whistles", []):
            imported.append(
                add_annotation(
                    campaign=campaign,
                    dataset=req.dataset,
                    filename=fname,
                    start_time=w["start_sec"],
                    end_time=w["end_sec"],
                    min_freq=w["min_freq_hz"],
                    max_freq=w["max_freq_hz"],
                    label=f"whistle_{w['sweep_shape'].lower().replace(' ', '_').replace('(', '').replace(')', '')}",
                    annotator=req.annotator,
                    phase="verification",
                    status="pending",
                    comment=f"Imported whistle #{w['id']}",
                )
            )
        hp = float(job.get("click_highpass_hz", 5000.0))
        nyq = float(job.get("nyquist_hz", 24000.0))
        for c in job.get("clicks", [])[:150]:
            t0 = max(0.0, float(c["time_sec"]) - 0.005)
            t1 = float(c["time_sec"]) + 0.005
            imported.append(
                add_annotation(
                    campaign=campaign,
                    dataset=req.dataset,
                    filename=fname,
                    start_time=t0,
                    end_time=t1,
                    min_freq=min(hp, nyq * 0.5),
                    max_freq=nyq,
                    label=c["type"],
                    annotator=req.annotator,
                    phase="verification",
                    status="pending",
                    comment=f"Click {c['peak_freq_khz']} kHz",
                )
            )
    elif req.source_kind == "media":
        job = state.media_jobs.get(req.job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Slicer job not found.")
        fname = job.get("filename", "recording.wav")
        for seg in job.get("segments", []):
            imported.append(
                add_annotation(
                    campaign=campaign,
                    dataset=req.dataset,
                    filename=fname,
                    start_time=seg["start_sec"],
                    end_time=seg["end_sec"],
                    min_freq=0.0,
                    max_freq=float(seg.get("sample_rate", 44100)) / 2.0,
                    label=seg.get("pred_label", "call"),
                    annotator=req.annotator,
                    phase="verification",
                    status="pending",
                    comment=f"Slicer conf {seg.get('pred_conf', 0)}%",
                )
            )
    else:
        raise HTTPException(status_code=400, detail="source_kind must be 'dolphin' or 'media'.")

    return {"imported_count": len(imported), "campaign": campaign}


@app.post("/api/aplose/campaigns/{campaign}/import-table")
async def import_table_to_aplose(
    campaign: str,
    file: UploadFile = File(...),
    default_filename: str = Form("recording.wav"),
) -> dict[str, Any]:
    """Import a Cornell Raven Pro .txt/.tsv selection table or APLOSE .csv into a campaign."""
    raw = (await file.read()).decode("utf-8", errors="replace")
    fname = (file.filename or "").lower()
    if fname.endswith(".csv"):
        rows = parse_aplose_csv(raw, campaign=campaign)
    else:
        rows = parse_raven_selection_table(raw, default_filename=default_filename, campaign=campaign)
    created = [
        add_annotation(
            campaign=campaign,
            dataset=r["dataset"],
            filename=r["filename"],
            start_time=r["start_time"],
            end_time=r["end_time"],
            min_freq=r["min_freq"],
            max_freq=r["max_freq"],
            label=r["label"],
            annotation_type=r["annotation_type"],
            annotator=r["annotator"],
            phase=r["phase"],
            confidence=r["confidence"],
            status=r["status"],
            comment=r["comment"],
        )
        for r in rows
    ]
    return {"imported_count": len(created), "campaign": campaign}


@app.get("/api/aplose/campaigns/{campaign}/agreement")
def get_aplose_agreement(campaign: str) -> dict[str, Any]:
    anns = load_campaign_annotations(campaign)
    return compute_inter_annotator_agreement(anns)


@app.get("/api/aplose/campaigns/{campaign}/export/textgrid")
def export_aplose_textgrid(
    campaign: str, filename: Optional[str] = Query(None)
) -> Response:
    anns = load_campaign_annotations(campaign)
    if filename:
        anns = [a for a in anns if a.get("filename") == filename]
    dur = max([float(a.get("end_time", 0.0)) for a in anns], default=1.0)
    tg = export_praat_textgrid(anns, total_duration=dur, tier_name=campaign)
    return _export_response(
        tg,
        "text/plain; charset=utf-8",
        f"{campaign}.TextGrid",
        extra={
            "campaign": campaign,
            "annotation_count": len(anns),
            "filename_filter": filename,
            "export_type": "praat_textgrid",
        },
    )


@app.post("/api/aplose/campaigns/{campaign}/active-learning")
def aplose_active_learning_rank(
    campaign: str,
    session_id: str = Form(...),
    taxon_id: str = Form("universal"),
    filename: Optional[str] = Form(None),
) -> dict[str, Any]:
    sess = state.aplose_sessions.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="APLOSE spectrogram session not found.")
    anns = load_campaign_annotations(campaign)
    target_name = filename or sess["filename"]
    anns = [a for a in anns if a.get("filename") == target_name]
    pred = state.get_predictor(taxon_id)
    ranked = rank_active_learning_annotations(
        predictor=pred, y=sess["y"], sr=sess["sr"], annotations=anns, taxon_id=taxon_id
    )
    return {"campaign": campaign, "annotations": ranked}


# ---------------------------------------------------------------------------
# Unified PAM Endpoints: Baleen Detector, Stereo TDOA, Actograms & History
# ---------------------------------------------------------------------------


@app.post("/api/pam/baleen")
async def analyze_baleen_audio(
    file: UploadFile = File(...),
    fmin_hz: float = Form(15.0),
    fmax_hz: float = Form(600.0),
    min_dur_ms: float = Form(250.0),
    snr_db: float = Form(6.0),
) -> dict[str, Any]:
    filename = file.filename or "baleen.wav"
    y, sr = _decode_audio_upload(await file.read(), filename, prefix="baleen")
    res = detect_baleen_moans(y, sr, fmin_hz=fmin_hz, fmax_hz=fmax_hz, min_dur_ms=min_dur_ms, snr_db=snr_db)
    return {"filename": filename, "sample_rate": sr, **res}


@app.post("/api/pam/tdoa")
async def analyze_tdoa(
    file: UploadFile = File(...),
    mic_spacing_m: float = Form(0.5),
    speed_of_sound_mps: float = Form(1500.0),
) -> dict[str, Any]:
    filename = file.filename or "array.wav"
    raw_bytes = await file.read()
    try:
        y_raw, sr = librosa.load(io.BytesIO(raw_bytes), sr=None, mono=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode multi-channel audio: {exc}")
    res = estimate_tdoa_bearing(y_raw, int(sr), mic_spacing_m=mic_spacing_m, speed_of_sound_mps=speed_of_sound_mps)
    return {"filename": filename, "sample_rate": int(sr), **res}


class ActogramRequest(BaseModel):
    records: list[dict[str, Any]]


@app.post("/api/pam/actogram")
def build_pam_actogram(req: ActogramRequest) -> dict[str, Any]:
    return compute_diel_actogram(req.records)


@app.get("/api/history")
def get_suite_history(limit: int = Query(25)) -> dict[str, Any]:
    return {"history": list_job_history(limit=limit)}


# ---------------------------------------------------------------------------
# Universal ML: Visual Photo ID, HuggingFace Ingest, ZIP Bulk & Tabular ML
# ---------------------------------------------------------------------------


@app.get("/api/ml/status")
def get_universal_ml_status() -> dict[str, Any]:
    vpred = state.get_visual_predictor()
    csv_files = (
        sorted(f for f in os.listdir(TABULAR_DATA_DIR) if f.lower().endswith(".csv"))
        if os.path.isdir(TABULAR_DATA_DIR)
        else []
    )
    return {
        "visual": {
            "classes": discover_visual_classes(),
            "ready": vpred.is_trained,
            "pool_total": sum(len(v) for v in vpred.pool.values()),
            "model_path": VISUAL_MODEL_PATH,
        },
        "tabular": {
            "ready": os.path.exists(TABULAR_MODEL_PATH),
            "model_path": TABULAR_MODEL_PATH,
            "csv_files": csv_files,
        },
        "hf_jobs": list(state.hf_jobs.values())[-5:],
    }


@app.post("/api/ml/visual/upload")
async def upload_visual_photos(
    photo_class: str = Form(...),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    cls_name = _safe_slug(photo_class)
    out_dir = os.path.join(RAW_PHOTOS_DIR, cls_name)
    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    for uf in files:
        fname = os.path.basename(uf.filename or f"photo_{saved}.png")
        ext = os.path.splitext(fname)[1].lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            continue
        with open(os.path.join(out_dir, fname), "wb") as f:
            f.write(await uf.read())
        saved += 1
    if saved == 0:
        raise HTTPException(status_code=400, detail="No valid image files (.png/.jpg/.webp/.bmp) uploaded.")
    vpred = state.refresh_visual_predictor()
    return {
        "saved": saved,
        "class": cls_name,
        "classes": discover_visual_classes(),
        "pool_total": sum(len(v) for v in vpred.pool.values()),
    }


class TrainVisualRequest(BaseModel):
    epochs: int = 8
    lr: float = 0.0005
    val_ratio: float = 0.2
    backbone: str = "resnet18"


@app.post("/api/ml/visual/train")
def start_visual_training(req: TrainVisualRequest) -> dict[str, Any]:
    job = state.train_jobs["visual"]
    if job["status"] == "running":
        return {"status": "running", "message": "Visual Photo classifier training already running."}

    job["status"] = "running"
    job["history"] = []
    job["result"] = None
    job["message"] = "Compiling photo classes..."

    def _worker() -> None:
        try:
            def _cb(metrics: dict[str, Any]) -> None:
                job["history"].append(metrics)
                job["message"] = f"Visual Epoch {metrics['epoch']}/{metrics['total_epochs']}"

            res = train_visual_model(
                epochs=req.epochs,
                lr=req.lr,
                val_ratio=req.val_ratio,
                backbone=req.backbone,
                progress_cb=_cb,
            )
            state.refresh_visual_predictor()
            job["status"] = "completed"
            job["result"] = res
            job["message"] = f"Visual Photo {req.backbone} trained ({len(res['classes'])} classes)."
        except Exception as exc:
            job["status"] = "failed"
            job["message"] = f"Visual training failed: {exc}"

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "running", "message": "Started Visual Photo ResNet-18 training."}


@app.post("/api/ml/visual/predict")
async def predict_visual_photo(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")
    vpred = state.get_visual_predictor()
    res = vpred.predict_pil(img)
    return {
        "filename": file.filename or "photo.png",
        "image_b64": pil_to_base64(img),
        "analysis": res,
    }


class HuggingFaceIngestRequest(BaseModel):
    dataset_id: str
    config_name: Optional[str] = None
    split: str = "train"
    label_col: str = ""
    taxon_id: str = "universal"
    max_samples: int = 80
    target_modality: str = "auto"
    auto_train: bool = False


@app.post("/api/ml/huggingface/ingest")
def start_huggingface_ingest(req: HuggingFaceIngestRequest) -> dict[str, Any]:
    if not req.dataset_id.strip():
        raise HTTPException(status_code=400, detail="Provide a HuggingFace dataset ID.")

    job_id = uuid.uuid4().hex[:10]
    state.hf_jobs[job_id] = {
        "job_id": job_id,
        "dataset_id": req.dataset_id.strip(),
        "status": "running",
        "message": f"Streaming '{req.dataset_id.strip()}' from HuggingFace...",
        "result": None,
        "error": None,
    }

    def _worker() -> None:
        try:
            res = ingest_huggingface_dataset(
                dataset_id=req.dataset_id,
                config_name=req.config_name,
                split=req.split,
                label_col=req.label_col,
                taxon_id=req.taxon_id,
                max_samples=req.max_samples,
                target_modality=req.target_modality,
            )
            if res["modality"] == "audio":
                state.refresh_predictors(req.taxon_id)
            elif res["modality"] == "image":
                state.refresh_visual_predictor()

            if req.auto_train and res["ingested_count"] >= 4:
                if res["modality"] == "image":
                    train_visual_model(epochs=5)
                    state.refresh_visual_predictor()
                elif res["modality"] == "audio":
                    comp = compile_image_dataset(raw_dir="raw_images", base_out_dir="dataset", taxon_id=res["taxon"])
                    if comp["success"]:
                        train_acoustic_model(data_dir="dataset", model_path=get_model_path_for_taxon(res["taxon"]), taxon_id=res["taxon"], epochs=5)
                        state.refresh_predictors(res["taxon"])

            state.hf_jobs[job_id]["status"] = "completed"
            state.hf_jobs[job_id]["result"] = res
            state.hf_jobs[job_id]["message"] = (
                f"Ingested {res['ingested_count']} {res['modality']} sample(s) across {len(res['classes'])} class(es)."
            )
            record_job_history(job_id, "huggingface", req.dataset_id, res)
        except Exception as exc:
            state.hf_jobs[job_id]["status"] = "failed"
            state.hf_jobs[job_id]["error"] = str(exc)
            state.hf_jobs[job_id]["message"] = f"HuggingFace ingest failed: {exc}"

    threading.Thread(target=_worker, daemon=True).start()
    return state.hf_jobs[job_id]


@app.get("/api/ml/huggingface/jobs/{job_id}")
def get_hf_job(job_id: str) -> dict[str, Any]:
    job = state.hf_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="HuggingFace ingest job not found.")
    return job


@app.post("/api/ml/zip/ingest")
async def upload_zip_dataset(
    file: UploadFile = File(...),
    target_modality: str = Form("auto"),
    taxon_id: str = Form("universal"),
) -> dict[str, Any]:
    raw = await file.read()
    try:
        res = ingest_zip_dataset(raw, target_modality=target_modality, taxon_id=taxon_id)
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail=f"Invalid ZIP file: {exc}")
    state.refresh_predictors(taxon_id)
    state.refresh_visual_predictor()
    return res


@app.post("/api/ml/tabular/inspect")
async def inspect_tabular_csv(
    file: Optional[UploadFile] = File(None),
    saved_csv: Optional[str] = Form(None),
) -> dict[str, Any]:
    if file is not None:
        df = pd.read_csv(io.BytesIO(await file.read()))
        name = file.filename or "upload.csv"
    elif saved_csv:
        path = os.path.join(TABULAR_DATA_DIR, os.path.basename(saved_csv))
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail="CSV not found.")
        df = pd.read_csv(path)
        name = os.path.basename(saved_csv)
    else:
        raise HTTPException(status_code=400, detail="Provide a CSV upload or saved_csv.")
    return {
        "filename": name,
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "preview": df.head(5).fillna("").to_dict(orient="records"),
    }


@app.post("/api/ml/tabular/train")
async def train_tabular_endpoint(
    target_col: Optional[str] = Form(None),
    algorithm: str = Form("random_forest"),
    saved_csv: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
) -> dict[str, Any]:
    if file is not None:
        raw = await file.read()
        os.makedirs(TABULAR_DATA_DIR, exist_ok=True)
        fname = os.path.basename(file.filename or "dataset.csv")
        with open(os.path.join(TABULAR_DATA_DIR, fname), "wb") as f:
            f.write(raw)
        df = pd.read_csv(io.BytesIO(raw))
    elif saved_csv:
        path = os.path.join(TABULAR_DATA_DIR, os.path.basename(saved_csv))
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail="Saved CSV not found.")
        df = pd.read_csv(path)
    else:
        raise HTTPException(status_code=400, detail="Provide a CSV file or select a saved CSV.")

    try:
        res = train_tabular_model(df, target_col=target_col, algorithm=algorithm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    record_job_history(uuid.uuid4().hex[:8], "tabular_ml", f"Target: {res['target_col']}", {"val_acc": res["val_acc"], "classes": res["classes"]})
    return res


@app.post("/api/ml/tabular/predict")
async def predict_tabular_endpoint(file: UploadFile = File(...)) -> dict[str, Any]:
    df = pd.read_csv(io.BytesIO(await file.read()))
    try:
        return predict_tabular_df(df)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/vision/upload-model")
async def upload_vision_model(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = os.path.basename(file.filename or "custom_model.pt")
    if not filename.lower().endswith(".pt"):
        raise HTTPException(status_code=400, detail="Only .pt YOLO weight files are supported.")
    os.makedirs(MODELS_DIR, exist_ok=True)
    out_path = os.path.join(MODELS_DIR, filename)
    with open(out_path, "wb") as f:
        f.write(await file.read())
    return {
        "saved_to": out_path,
        "vision_models": list_available_vision_models(),
    }


@app.post("/api/vision/analyze")
async def start_vision_job(
    file: UploadFile = File(...),
    conf: float = Form(0.5),
    model_path: str = Form(DEFAULT_VISION_MODEL),
) -> dict[str, Any]:
    ext = os.path.splitext(file.filename or "video.mp4")[1].lower() or ".mp4"
    input_dir = os.path.join(JOBS_ROOT, "vision_uploads")
    os.makedirs(input_dir, exist_ok=True)
    in_path = os.path.join(input_dir, f"{uuid.uuid4().hex}{ext}")
    with open(in_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)
    return _queue_vision_job(in_path, file.filename or os.path.basename(in_path), conf, model_path)


def _queue_vision_job(
    in_path: str, filename: str, conf: float, model_path: str
) -> dict[str, Any]:
    if model_path != DEFAULT_VISION_MODEL and not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail=f"Missing vision model '{model_path}'.")

    job_id = uuid.uuid4().hex[:12]
    job_dir = os.path.join(JOBS_ROOT, f"vision_{job_id}")
    os.makedirs(job_dir, exist_ok=True)
    out_vid = os.path.join(job_dir, "annotated.mp4")
    out_npy = os.path.join(job_dir, "trajectory.npy")
    state.vision_jobs[job_id] = {
        "job_id": job_id,
        "filename": filename,
        "status": "running",
        "progress": 0.05,
        "message": "Queued tracking pipeline...",
        "result": None,
        "error": None,
        "input_video_path": in_path,
        "video_path": out_vid,
        "npy_path": out_npy,
    }

    def _worker() -> None:
        try:
            def _cb(msg: str, frac: float) -> None:
                state.vision_jobs[job_id]["message"] = msg
                state.vision_jobs[job_id]["progress"] = round(float(frac), 3)

            res = analyze_video_kinematics(
                video_path=in_path,
                output_video_path=out_vid,
                output_npy_path=out_npy,
                pose_model_path=model_path,
                behavior_model_path=BEHAVIOR_MODEL_PATH,
                conf=conf,
                progress_cb=_cb,
            )
            state.vision_jobs[job_id]["status"] = "completed"
            state.vision_jobs[job_id]["progress"] = 1.0
            state.vision_jobs[job_id]["message"] = "Kinematic scan complete."
            state.vision_jobs[job_id]["result"] = {
                "model_used": res["model_used"],
                "model_task": res["model_task"],
                "frames_analyzed": res["frames_analyzed"],
                "skeletal_frames_harvested": res["skeletal_frames_harvested"],
                "detection_frames_harvested": res["detection_frames_harvested"],
                "fps": res["fps"],
                "unique_track_ids": res["unique_track_ids"],
                "device": res["device"],
                "behavior": res["behavior"],
                "trajectory": res["trajectory"],
                "spatial_summary": res["spatial_summary"],
                "video_url": f"/api/vision/jobs/{job_id}/video",
                "npy_url": f"/api/vision/jobs/{job_id}/npy",
            }
        except Exception as exc:
            state.vision_jobs[job_id]["status"] = "failed"
            state.vision_jobs[job_id]["error"] = str(exc)
            state.vision_jobs[job_id]["message"] = f"Failed: {exc}"

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.get("/api/vision/jobs/{job_id}")
def get_vision_job(job_id: str) -> dict[str, Any]:
    job = state.vision_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Vision job not found.")
    return {
        "job_id": job["job_id"],
        "filename": job["filename"],
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
        "result": job["result"],
        "error": job["error"],
    }


@app.get("/api/vision/jobs/{job_id}/video")
def get_vision_video(job_id: str) -> FileResponse:
    job = state.vision_jobs.get(job_id)
    if not job or not os.path.exists(job["video_path"]):
        raise HTTPException(status_code=404, detail="Annotated video not available.")
    return FileResponse(job["video_path"], media_type="video/mp4", filename=f"kinematics_{job_id}.mp4")


@app.get("/api/vision/jobs/{job_id}/npy")
def get_vision_npy(job_id: str) -> FileResponse:
    job = state.vision_jobs.get(job_id)
    if not job or not os.path.exists(job["npy_path"]):
        raise HTTPException(status_code=404, detail="Trajectory matrix not available.")
    return FileResponse(
        job["npy_path"],
        media_type="application/octet-stream",
        filename=f"trajectory_{job_id}.npy",
    )


@app.post("/api/vision/jobs/{job_id}/fuse-audio")
def fuse_vision_audio(job_id: str, bin_sec: float = Form(0.5)) -> dict[str, Any]:
    """Correlate video audio energy & acoustic bursts with ByteTrack locomotion velocity."""
    job = state.vision_jobs.get(job_id)
    if not job or job.get("status") != "completed" or not job.get("result"):
        raise HTTPException(status_code=404, detail="Completed vision job not found.")
    in_vid = job.get("input_video_path")
    if not in_vid or not os.path.exists(in_vid):
        raise HTTPException(status_code=404, detail="Original video file no longer available.")
    traj = job["result"].get("trajectory", [])
    return correlate_audio_and_kinematics(video_path=in_vid, trajectory=traj, bin_sec=bin_sec)


class SaveBehaviorRequest(BaseModel):
    behavior_class: str


@app.post("/api/vision/jobs/{job_id}/save-behavior")
def save_clip_to_behavior_dataset(job_id: str, req: SaveBehaviorRequest) -> dict[str, Any]:
    cls_name = req.behavior_class.lower().strip()
    if cls_name not in BEHAVIOR_CLASSES:
        raise HTTPException(
            status_code=400, detail=f"Behavior class must be one of {BEHAVIOR_CLASSES}"
        )
    job = state.vision_jobs.get(job_id)
    if not job or not os.path.exists(job["npy_path"]):
        raise HTTPException(status_code=404, detail="Trajectory matrix not found for job.")

    dest_dir = os.path.join("behavior_data", cls_name)
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, f"clip_{job_id}.npy")
    shutil.copy2(job["npy_path"], dest_path)
    return {
        "saved_path": dest_path,
        "behavior_counts": _count_behavior_data("behavior_data"),
    }


class CreateClassRequest(BaseModel):
    vocal_class: str
    taxon_id: str = "universal"


@app.post("/api/baselines/create-class")
def create_vocal_class(req: CreateClassRequest) -> dict[str, Any]:
    cls_name = _safe_slug(req.vocal_class)
    tid = get_taxon_profile(req.taxon_id).id
    if tid == "universal":
        out_dir = os.path.join("raw_images", cls_name)
    else:
        out_dir = os.path.join("raw_images", tid, cls_name)
    os.makedirs(out_dir, exist_ok=True)
    return {
        "created": out_dir,
        "classes": discover_vocal_classes(taxon_id=tid),
    }


@app.post("/api/baselines/upload")
async def upload_baseline_sample(
    vocal_class: str = Form(...),
    taxon_id: str = Form("universal"),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    cls_name = _safe_slug(vocal_class)
    tid = get_taxon_profile(taxon_id).id
    filename = os.path.basename(file.filename or "sample")
    ext = os.path.splitext(filename)[1].lower()
    raw_bytes = await file.read()

    sub_parts = [cls_name] if tid == "universal" else [tid, cls_name]

    if ext in (".jpg", ".jpeg", ".png"):
        out_dir = os.path.join("raw_images", *sub_parts)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, filename)
        with open(out_path, "wb") as f:
            f.write(raw_bytes)
    elif ext in (".wav", ".mp3", ".flac", ".ogg"):
        out_dir = os.path.join("raw_audio", *sub_parts)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, filename)
        with open(out_path, "wb") as f:
            f.write(raw_bytes)
        y, sr = librosa.load(out_path, sr=None)
        img = audio_to_pil_spectrogram(y, int(sr), cmap="gray", taxon_id=tid)
        img_dir = os.path.join("raw_images", *sub_parts)
        os.makedirs(img_dir, exist_ok=True)
        img.save(os.path.join(img_dir, os.path.splitext(filename)[0] + ".png"))
    else:
        raise HTTPException(
            status_code=400, detail="Only .png, .jpg, .jpeg, .wav, .mp3, .flac, or .ogg supported."
        )

    pred = state.refresh_predictors(tid)
    return {
        "saved_to": out_path,
        "taxon": tid,
        "classes": discover_vocal_classes(taxon_id=tid),
        "baseline_total": sum(len(v) for v in pred.pool.values()),
        "raw_images": _count_files_by_class("raw_images", (".png", ".jpg", ".jpeg")),
        "raw_audio": _count_files_by_class("raw_audio", (".wav", ".mp3", ".flac", ".ogg")),
    }


class TrainAcousticRequest(BaseModel):
    taxon_id: str = "universal"
    epochs: int = 12
    lr: float = 0.0005
    val_ratio: float = 0.2
    backbone: str = "resnet18"


@app.post("/api/train/acoustic")
def start_acoustic_training(req: TrainAcousticRequest) -> dict[str, Any]:
    job = state.train_jobs["acoustic"]
    if job["status"] == "running":
        return {"status": "running", "message": "Training already in progress."}

    tid = get_taxon_profile(req.taxon_id).id
    job["status"] = "running"
    job["history"] = []
    job["result"] = None
    job["message"] = f"Compiling raw_images dataset for '{tid}'..."

    def _worker() -> None:
        try:
            comp = compile_image_dataset(
                raw_dir="raw_images",
                base_out_dir="dataset",
                taxon_id=tid,
                val_ratio=req.val_ratio,
            )
            if not comp["success"]:
                job["status"] = "failed"
                job["message"] = comp["message"]
                return

            job["message"] = comp["message"]

            def _cb(metrics: dict[str, Any]) -> None:
                job["history"].append(metrics)
                job["message"] = f"Epoch {metrics['epoch']}/{metrics['total_epochs']} ({tid})"

            res = train_acoustic_model(
                data_dir="dataset",
                model_path=get_model_path_for_taxon(tid),
                taxon_id=tid,
                backbone=req.backbone,
                epochs=req.epochs,
                lr=req.lr,
                progress_cb=_cb,
            )
            state.refresh_predictors(tid)
            job["status"] = "completed"
            job["result"] = res
            job["message"] = f"{req.backbone} ({tid}) trained & loaded ({len(res['classes'])} classes)."
        except Exception as exc:
            job["status"] = "failed"
            job["message"] = f"Training failed: {exc}"

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "running", "message": f"Started acoustic {req.backbone} training ({tid})."}


class TrainBehaviorRequest(BaseModel):
    epochs: int = 150
    lr: float = 0.001


@app.post("/api/train/behavior")
def start_behavior_training(req: TrainBehaviorRequest) -> dict[str, Any]:
    job = state.train_jobs["behavior"]
    if job["status"] == "running":
        return {"status": "running", "message": "Behavior training already in progress."}

    job["status"] = "running"
    job["history"] = []
    job["result"] = None
    job["message"] = "Loading skeletal trajectories from behavior_data/..."

    def _worker() -> None:
        try:
            def _cb(metrics: dict[str, Any]) -> None:
                job["history"].append(metrics)
                job["message"] = (
                    f"Epoch {metrics['epoch']}/{metrics['total_epochs']} "
                    f"| Loss {metrics['loss']:.4f} | Acc {metrics['acc']:.2%}"
                )

            res = train_behavior_model(
                behavior_dir="behavior_data",
                model_path=BEHAVIOR_MODEL_PATH,
                epochs=req.epochs,
                lr=req.lr,
                progress_cb=_cb,
            )
            job["status"] = "completed"
            job["result"] = res
            job["message"] = "Behavior LSTM training complete."
        except Exception as exc:
            job["status"] = "failed"
            job["message"] = f"Training failed: {exc}"

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "running", "message": "Started Behavior LSTM training."}


@app.get("/api/train/status")
def get_training_status() -> dict[str, Any]:
    return state.train_jobs


@app.websocket("/ws/radar")
async def radar_websocket(ws: WebSocket) -> None:
    """Real-time taxon-aware acoustic telemetry WebSocket."""
    await ws.accept()
    taxon_id = "universal"
    pred = state.get_predictor(taxon_id)
    sample_rate = 22050
    db_threshold = -38.0
    ring_buffer = np.zeros(0, dtype=np.float32)
    frames_received = 0
    cooldown_chunks = 0

    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if "text" in message and message["text"] is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue
                msg_type = payload.get("type")
                if msg_type == "config":
                    sample_rate = int(payload.get("sample_rate", sample_rate))
                    db_threshold = float(payload.get("db_threshold", db_threshold))
                    if "taxon_id" in payload:
                        taxon_id = get_taxon_profile(payload["taxon_id"]).id
                        pred = state.get_predictor(taxon_id)
                elif msg_type == "classify_now" and len(ring_buffer) >= int(sample_rate * 0.25):
                    window = ring_buffer[-int(sample_rate * 1.2) :]
                    spec = audio_to_pil_spectrogram(
                        window, sample_rate, cmap="gray", taxon_id=taxon_id
                    )
                    res = pred.predict_pil(spec)
                    await ws.send_json(
                        {
                            "type": "detection",
                            "taxon": taxon_id,
                            "pred_label": res["pred_label"],
                            "pred_conf": res["pred_conf"],
                            "prob_dict": res["prob_dict"],
                            "match_label": res["match_label"],
                            "match_name": res["match_name"],
                            "match_conf": res["match_conf"],
                            "spectrogram_b64": pil_to_base64(
                                audio_to_pil_spectrogram(
                                    window, sample_rate, cmap="gray", taxon_id=taxon_id
                                )
                            ),
                        }
                    )
                continue

            raw_bytes = message.get("bytes")
            if not raw_bytes:
                continue

            chunk = np.frombuffer(raw_bytes, dtype=np.float32)
            if len(chunk) == 0:
                continue

            frames_received += 1
            ring_buffer = np.concatenate([ring_buffer, chunk])
            max_samples = sample_rate * 3
            if len(ring_buffer) > max_samples:
                ring_buffer = ring_buffer[-max_samples:]

            rms = float(np.sqrt(np.mean(chunk**2)))
            rms_db = round(float(20.0 * np.log10(max(rms, 1e-7))), 1)

            fft_mag = np.abs(np.fft.rfft(chunk))
            fft_freqs = np.fft.rfftfreq(len(chunk), d=1.0 / sample_rate)
            peak_hz = round(
                float(fft_freqs[int(np.argmax(fft_mag))]) if len(fft_mag) > 0 else 0.0, 1
            )

            step = max(1, len(chunk) // 64)
            wave_preview = [round(float(x), 4) for x in chunk[::step]]

            # Live spectrogram waterfall column (64 bins) + impulse burst count
            spec_step = max(1, len(fft_mag) // 64)
            spec_db = [
                round(float(20.0 * np.log10(max(v, 1e-6))), 1)
                for v in fft_mag[::spec_step][:64]
            ]
            tkeo_clicks = 0
            if len(chunk) >= 16:
                psi = (chunk[1:-1].astype(np.float64) ** 2) - (
                    chunk[:-2].astype(np.float64) * chunk[2:].astype(np.float64)
                )
                med_p = float(np.median(np.abs(psi))) + 1e-12
                tkeo_clicks = int(np.sum(np.abs(psi) > med_p * 35.0) // 4)

            await ws.send_json(
                {
                    "type": "telemetry",
                    "frames_received": frames_received,
                    "buffer_seconds": round(len(ring_buffer) / max(1, sample_rate), 2),
                    "rms_db": rms_db,
                    "peak_hz": peak_hz,
                    "waveform": wave_preview,
                    "spectrum_db": spec_db,
                    "tkeo_clicks": tkeo_clicks,
                }
            )

            if cooldown_chunks > 0:
                cooldown_chunks -= 1
            elif rms_db >= db_threshold and len(ring_buffer) >= int(sample_rate * 0.5):
                window = ring_buffer[-int(sample_rate * 1.0) :]
                spec_gray = audio_to_pil_spectrogram(
                    window, sample_rate, cmap="gray", taxon_id=taxon_id
                )
                res = pred.predict_pil(spec_gray)
                cooldown_chunks = 4
                await ws.send_json(
                    {
                        "type": "detection",
                        "taxon": taxon_id,
                        "rms_db": rms_db,
                        "peak_hz": peak_hz,
                        "pred_label": res["pred_label"],
                        "pred_conf": res["pred_conf"],
                        "prob_dict": res["prob_dict"],
                        "match_label": res["match_label"],
                        "match_name": res["match_name"],
                        "match_conf": res["match_conf"],
                        "spectrogram_b64": pil_to_base64(
                            audio_to_pil_spectrogram(
                                window, sample_rate, cmap="gray", taxon_id=taxon_id
                            )
                        ),
                    }
                )
    except Exception:
        return


assets_dir = os.path.join(FRONTEND_DIST, "assets")
index_path = os.path.join(FRONTEND_DIST, "index.html")
frontend_ready = os.path.isfile(index_path) and os.path.isdir(assets_dir)

if frontend_ready:
    app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa(full_path: str) -> Response:
    if full_path.startswith(("api/", "ws/")):
        raise HTTPException(status_code=404, detail="Endpoint not found.")
    if frontend_ready:
        candidate = os.path.join(FRONTEND_DIST, full_path)
        if full_path and os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(index_path)
    build_command = "npm --prefix frontend ci && npm --prefix frontend run build"
    return Response(
        content=f"""<!doctype html><html><body style="font-family:system-ui;padding:2rem">
<h1>Bioacoustics Suite</h1>
<p>The frontend build is missing.</p>
<pre>{build_command}</pre>
</body></html>""",
        media_type="text/html",
        status_code=200,
        headers={"X-Bioacoustics-Build-Required": build_command},
    )
