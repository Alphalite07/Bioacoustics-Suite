"""FastAPI application providing multi-taxa REST and WebSocket endpoints."""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
import shutil
import threading
import uuid
import zipfile
from typing import Any, Optional

import librosa
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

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
)
from .dataset import compile_image_dataset, train_acoustic_model, train_behavior_model
from .dolphin import (
    build_raven_selection_table,
    check_external_bioacoustic_backends,
    compute_soundscape_indices,
    detect_dolphin_clicks,
    extract_whistle_contours,
    time_expand_audio_b64,
)
from .models import AcousticPredictor, pil_to_base64
from .praat import (
    DATA_DICTIONARY_MARKDOWN,
    analyze_omni_npz_bytes,
    extract_praat_features,
    format_bioacoustic_report,
    omni_npz_bytes,
)
from .taxa import TAXA_PROFILES, get_taxon_profile
from .vision import analyze_video_kinematics, list_available_vision_models

FRONTEND_DIST = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "dist")
JOBS_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "runs", "api_jobs")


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
        self.media_jobs: dict[str, dict[str, Any]] = {}
        self.forensics_jobs: dict[str, dict[str, Any]] = {}
        self.batch_jobs: dict[str, dict[str, Any]] = {}
        self.dolphin_jobs: dict[str, dict[str, Any]] = {}
        self.vision_jobs: dict[str, dict[str, Any]] = {}
        self.train_jobs: dict[str, dict[str, Any]] = {
            "acoustic": {"status": "idle", "history": [], "message": "Ready", "result": None},
            "behavior": {"status": "idle", "history": [], "message": "Ready", "result": None},
        }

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
    version="3.0.0",
    description="User-trainable multi-taxa bioacoustic classification, Praat physics forensics, WebSocket radar, and wildlife tracking for birds, marine mammals, and terrestrial species.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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
                "inference_mode": "resnet18" if pred.is_trained else ("zero_shot_baseline" if pred.pool else "unconfigured"),
                "classes": pred.classes,
            },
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
) -> dict[str, Any]:
    pred = state.get_predictor(taxon_id)
    filename = file.filename or "upload"
    ext = os.path.splitext(filename)[1].lower()
    raw_bytes = await file.read()

    if ext in (".jpg", ".jpeg", ".png"):
        try:
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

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

    wav_bytes = raw_bytes
    source_kind = "audio"
    if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        source_kind = "video"
        try:
            wav_bytes = extract_audio_from_video_bytes(raw_bytes, suffix=ext)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Video audio extraction failed: {exc}")

    try:
        y, sr = librosa.load(io.BytesIO(wav_bytes), sr=None)
    except Exception:
        os.makedirs(JOBS_ROOT, exist_ok=True)
        tmp_path = os.path.join(JOBS_ROOT, f"tmp_{uuid.uuid4().hex}{ext or '.wav'}")
        try:
            with open(tmp_path, "wb") as f:
                f.write(wav_bytes)
            y, sr = librosa.load(tmp_path, sr=None)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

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
    }

    first_feats = payload["segments"][0]["features"] if payload["segments"] else None
    pca = pred.compute_pca_galaxy(target_features=first_feats, label="SEGMENT 001")

    return {
        "kind": source_kind,
        "job_id": job_id,
        "filename": filename,
        "pca": pca,
        **payload,
    }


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

    return Response(
        content=out.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="bioacoustics_{job_id}.csv"'},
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
) -> dict[str, Any]:
    profile = get_taxon_profile(taxon_id)
    filename = file.filename or "audio.wav"
    ext = os.path.splitext(filename)[1].lower()
    raw_bytes = await file.read()
    job_id = uuid.uuid4().hex[:12]

    if len(state.forensics_jobs) > 20:
        state.forensics_jobs.pop(next(iter(state.forensics_jobs)), None)

    if ext == ".npz":
        try:
            npz_res = analyze_omni_npz_bytes(raw_bytes, filename=filename, taxon_id=profile.id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid .npz archive: {exc}")

        state.forensics_jobs[job_id] = {
            "filename": filename,
            "npz_bytes": raw_bytes,
            "report": npz_res["report"],
        }
        return {"kind": "npz", "job_id": job_id, **npz_res}

    if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        raw_bytes = extract_audio_from_video_bytes(raw_bytes, suffix=ext)

    try:
        y, sr = librosa.load(io.BytesIO(raw_bytes), sr=None)
    except Exception:
        os.makedirs(JOBS_ROOT, exist_ok=True)
        tmp_path = os.path.join(JOBS_ROOT, f"forensics_{uuid.uuid4().hex}{ext or '.wav'}")
        try:
            with open(tmp_path, "wb") as f:
                f.write(raw_bytes)
            y, sr = librosa.load(tmp_path, sr=None)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    result = compute_forensics(y, int(sr), cmap=cmap, taxon_id=profile.id, fmax=fmax)
    praat_res = extract_praat_features(y=y, sr=int(sr), taxon_id=profile.id)
    report = format_bioacoustic_report(
        filename=filename,
        summary=praat_res["summary"],
        spectrogram_shape=praat_res["spectrogram_shape"],
        taxon_id=profile.id,
    )
    npz_payload = omni_npz_bytes(praat_res["raw_arrays"])
    state.forensics_jobs[job_id] = {
        "filename": os.path.splitext(filename)[0],
        "npz_bytes": npz_payload,
        "report": report,
    }

    return {
        "kind": "audio",
        "taxon": profile.id,
        "job_id": job_id,
        "filename": filename,
        "praat": {
            "spectrogram_shape": praat_res["spectrogram_shape"],
            "summary": praat_res["summary"],
            "contours": praat_res["contours"],
        },
        "report": report,
        **result,
    }


@app.get("/api/forensics/jobs/{job_id}/npz")
def download_forensics_npz(job_id: str) -> Response:
    job = state.forensics_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Forensics job expired or not found.")
    base = job["filename"]
    return Response(
        content=job["npz_bytes"],
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{base}_omni.npz"'},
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

    return {
        "batch_id": batch_id,
        "taxon": pred.taxon_id,
        "total_processed": len(results),
        "errors": errors,
        "results": results,
        "prediction_distribution": pred_dist,
        "match_distribution": match_dist,
        "hnr_distribution": hnr_dist,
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
) -> dict[str, Any]:
    """Run specialized cetacean DSP: TKEO click/ICI detector, whistle contour tracker, soundscape indices & Raven export."""
    filename = file.filename or "hydrophone.wav"
    ext = os.path.splitext(filename)[1].lower()
    raw_bytes = await file.read()

    if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        raw_bytes = extract_audio_from_video_bytes(raw_bytes, suffix=ext)

    try:
        y, sr = librosa.load(io.BytesIO(raw_bytes), sr=None)
    except Exception:
        os.makedirs(JOBS_ROOT, exist_ok=True)
        tmp_path = os.path.join(JOBS_ROOT, f"dolphin_{uuid.uuid4().hex}{ext or '.wav'}")
        try:
            with open(tmp_path, "wb") as f:
                f.write(raw_bytes)
            y, sr = librosa.load(tmp_path, sr=None)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode hydrophone audio: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    sr_int = int(sr)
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
    soundscape = compute_soundscape_indices(y=y, sr=sr_int)
    raven_tsv = build_raven_selection_table(
        clicks=clicks_res["clicks"],
        whistles=whistle_res["whistles"],
        click_low_hz=click_highpass_hz,
        sr=sr_int,
    )
    audible_b64 = time_expand_audio_b64(y, sr_int, slowdown_factor=time_expansion)
    native_b64 = time_expand_audio_b64(y, sr_int, slowdown_factor=1.0)

    job_id = uuid.uuid4().hex[:12]
    if len(state.dolphin_jobs) > 15:
        state.dolphin_jobs.pop(next(iter(state.dolphin_jobs)), None)
    state.dolphin_jobs[job_id] = {
        "filename": os.path.splitext(filename)[0],
        "raven_tsv": raven_tsv,
        "clicks": clicks_res["clicks"],
        "whistles": whistle_res["whistles"],
    }

    return {
        "job_id": job_id,
        "filename": filename,
        "duration_sec": round(float(len(y) / max(1, sr_int)), 3),
        "sample_rate": sr_int,
        "nyquist_hz": sr_int // 2,
        "clicks_analysis": clicks_res,
        "whistles_analysis": whistle_res,
        "soundscape": soundscape,
        "native_audio_b64": native_b64,
        "expanded_audio_b64": audible_b64,
        "time_expansion_factor": time_expansion,
    }


@app.get("/api/dolphin/jobs/{job_id}/raven")
def download_dolphin_raven(job_id: str) -> Response:
    job = state.dolphin_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dolphin job not found.")
    base = job["filename"]
    return Response(
        content=job["raven_tsv"],
        media_type="text/tab-separated-values; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{base}_raven_selections.txt"'},
    )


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
    return Response(
        content=out.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{base}_clicks.csv"'},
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
    return Response(
        content=out.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{base}_whistles.csv"'},
    )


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
    if model_path != DEFAULT_VISION_MODEL and not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail=f"Missing vision model '{model_path}'.")

    job_id = uuid.uuid4().hex[:12]
    job_dir = os.path.join(JOBS_ROOT, f"vision_{job_id}")
    os.makedirs(job_dir, exist_ok=True)

    ext = os.path.splitext(file.filename or "video.mp4")[1].lower() or ".mp4"
    in_path = os.path.join(job_dir, f"input{ext}")
    out_vid = os.path.join(job_dir, "annotated.mp4")
    out_npy = os.path.join(job_dir, "trajectory.npy")

    with open(in_path, "wb") as f:
        f.write(await file.read())

    state.vision_jobs[job_id] = {
        "job_id": job_id,
        "filename": file.filename,
        "status": "running",
        "progress": 0.05,
        "message": "Queued tracking pipeline...",
        "result": None,
        "error": None,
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
                epochs=req.epochs,
                lr=req.lr,
                progress_cb=_cb,
            )
            state.refresh_predictors(tid)
            job["status"] = "completed"
            job["result"] = res
            job["message"] = f"ResNet-18 ({tid}) trained & loaded ({len(res['classes'])} classes)."
        except Exception as exc:
            job["status"] = "failed"
            job["message"] = f"Training failed: {exc}"

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "running", "message": f"Started acoustic ResNet-18 training ({tid})."}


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

            await ws.send_json(
                {
                    "type": "telemetry",
                    "frames_received": frames_received,
                    "buffer_seconds": round(len(ring_buffer) / max(1, sample_rate), 2),
                    "rms_db": rms_db,
                    "peak_hz": peak_hz,
                    "waveform": wave_preview,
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


if os.path.isdir(FRONTEND_DIST):
    assets_dir = os.path.join(FRONTEND_DIST, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith(("api/", "ws/")):
            raise HTTPException(status_code=404, detail="Endpoint not found.")
        candidate = os.path.join(FRONTEND_DIST, full_path)
        if full_path and os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(os.path.join(FRONTEND_DIST, "index.html"))
