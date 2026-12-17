"""Lightweight Python implementation of OSmOSE APLOSE spectrogram annotation, verification, and dataset export."""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import librosa
import numpy as np
import soundfile as sf

from .audio import audio_to_pil_spectrogram
from .taxa import get_taxon_profile

ANNOTATIONS_DIR = "annotations"


def _safe_name(val: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", val.strip()).strip("_")
    return cleaned or "default_campaign"


def compute_aplose_spectrogram(
    y: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    overlap: float = 0.75,
    fmin_hz: float = 0.0,
    fmax_hz: Optional[float] = None,
    include_audio_b64: bool = True,
) -> dict[str, Any]:
    """Compute configurable high-res STFT spectrogram matrix and audio URL for APLOSE-style box annotation."""
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)

    duration = len(y_arr) / float(max(1, sr))
    eff_nfft = min(max(256, int(n_fft)), max(256, len(y_arr)))
    base_hop = max(32, int(round(eff_nfft * (1.0 - min(0.95, max(0.1, float(overlap)))))))
    hop = max(base_hop, len(y_arr) // 16000)

    D = np.abs(librosa.stft(y_arr, n_fft=eff_nfft, hop_length=hop, window="hann"))
    D_db = librosa.amplitude_to_db(D, ref=np.max)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=eff_nfft)
    times = librosa.frames_to_time(np.arange(D.shape[1]), sr=sr, hop_length=hop)

    nyq = sr / 2.0
    eff_fmax = min(float(fmax_hz), nyq) if fmax_hz else nyq
    eff_fmin = max(0.0, min(float(fmin_hz), eff_fmax * 0.8))

    fmask = (freqs >= eff_fmin) & (freqs <= eff_fmax)
    if np.any(fmask):
        freqs = freqs[fmask]
        D_db = D_db[fmask, :]

    t_step = max(1, D_db.shape[1] // 320)
    f_step = max(1, D_db.shape[0] // 180)

    if include_audio_b64 and len(y_arr) <= int(sr * 25):
        wav_buf = io.BytesIO()
        sf.write(wav_buf, y_arr, sr, format="WAV")
        wav_b64 = "data:audio/wav;base64," + base64.b64encode(wav_buf.getvalue()).decode("ascii")

        exp_sr = max(8000, min(48000, int(round(sr * 0.2))))
        exp_buf = io.BytesIO()
        sf.write(exp_buf, y_arr, exp_sr, format="WAV")
        exp_b64 = "data:audio/wav;base64," + base64.b64encode(exp_buf.getvalue()).decode("ascii")
    else:
        wav_b64 = ""
        exp_b64 = ""

    return {
        "duration_sec": round(duration, 3),
        "sample_rate": int(sr),
        "nyquist_hz": int(nyq),
        "fmin_hz": round(eff_fmin, 1),
        "fmax_hz": round(eff_fmax, 1),
        "n_fft": eff_nfft,
        "overlap": overlap,
        "db_min": round(float(np.min(D_db)), 1) if D_db.size else -80.0,
        "db_max": round(float(np.max(D_db)), 1) if D_db.size else 0.0,
        "audio_b64": wav_b64,
        "expanded_audio_b64": exp_b64,
        "spectrogram": {
            "times": [round(float(t), 3) for t in times[::t_step]],
            "freqs": [round(float(f), 1) for f in freqs[::f_step]],
            "z": np.round(D_db[::f_step, ::t_step], 2).tolist(),
        },
    }


def _campaign_path(campaign: str, base_dir: Optional[str] = None) -> str:
    resolved = base_dir or ANNOTATIONS_DIR
    os.makedirs(resolved, exist_ok=True)
    return os.path.join(resolved, f"{_safe_name(campaign)}.json")


def load_campaign_annotations(
    campaign: str = "default_campaign", base_dir: Optional[str] = None
) -> list[dict[str, Any]]:
    path = _campaign_path(campaign, base_dir=base_dir)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def save_campaign_annotations(
    campaign: str, annotations: list[dict[str, Any]], base_dir: Optional[str] = None
) -> str:
    path = _campaign_path(campaign, base_dir=base_dir)
    tmp_path = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, indent=2)
    os.replace(tmp_path, path)
    return path


def list_campaigns(base_dir: Optional[str] = None) -> list[str]:
    resolved = base_dir or ANNOTATIONS_DIR
    if not os.path.isdir(resolved):
        return ["default_campaign"]
    names = [
        os.path.splitext(f)[0]
        for f in sorted(os.listdir(resolved))
        if f.lower().endswith(".json")
    ]
    return names or ["default_campaign"]


def add_annotation(
    campaign: str,
    dataset: str,
    filename: str,
    start_time: float,
    end_time: float,
    min_freq: float,
    max_freq: float,
    label: str,
    annotation_type: str = "strong",
    annotator: str = "researcher",
    phase: str = "annotation",
    confidence: int = 5,
    status: str = "pending",
    comment: str = "",
    base_dir: Optional[str] = None,
) -> dict[str, Any]:
    """Append an APLOSE-compatible annotation entry to a campaign."""
    items = load_campaign_annotations(campaign, base_dir=base_dir)
    t0 = min(float(start_time), float(end_time))
    t1 = max(float(start_time), float(end_time))
    f0 = min(float(min_freq), float(max_freq))
    f1 = max(float(min_freq), float(max_freq))

    entry = {
        "id": uuid.uuid4().hex[:10],
        "campaign": _safe_name(campaign),
        "dataset": dataset or "hydrophone_survey",
        "filename": filename,
        "start_time": round(t0, 4),
        "end_time": round(t1, 4),
        "min_freq": round(f0, 1),
        "max_freq": round(f1, 1),
        "label": label.strip(),
        "annotation_type": "weak" if annotation_type == "weak" else "strong",
        "annotator": annotator or "researcher",
        "phase": "verification" if phase == "verification" else "annotation",
        "confidence": max(1, min(5, int(confidence))),
        "status": status if status in ("pending", "accepted", "rejected") else "pending",
        "comment": comment,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    items.append(entry)
    save_campaign_annotations(campaign, items, base_dir=base_dir)
    return entry


def update_annotation_status(
    campaign: str,
    ann_id: str,
    status: Optional[str] = None,
    label: Optional[str] = None,
    phase: Optional[str] = None,
    confidence: Optional[int] = None,
    comment: Optional[str] = None,
    base_dir: Optional[str] = None,
) -> dict[str, Any]:
    items = load_campaign_annotations(campaign, base_dir=base_dir)
    for item in items:
        if item["id"] == ann_id:
            if status in ("pending", "accepted", "rejected"):
                item["status"] = status
            if label is not None and label.strip():
                item["label"] = label.strip()
            if phase in ("annotation", "verification"):
                item["phase"] = phase
            if confidence is not None:
                item["confidence"] = max(1, min(5, int(confidence)))
            if comment is not None:
                item["comment"] = comment
            save_campaign_annotations(campaign, items, base_dir=base_dir)
            return item
    raise KeyError(f"Annotation '{ann_id}' not found in campaign '{campaign}'.")


def delete_annotation(
    campaign: str, ann_id: str, base_dir: Optional[str] = None
) -> bool:
    items = load_campaign_annotations(campaign, base_dir=base_dir)
    new_items = [it for it in items if it["id"] != ann_id]
    if len(new_items) == len(items):
        return False
    save_campaign_annotations(campaign, new_items, base_dir=base_dir)
    return True


def export_aplose_csv(annotations: list[dict[str, Any]]) -> str:
    """Export annotations using the OSmOSE APLOSE CSV schema."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "dataset",
            "filename",
            "campaign",
            "start_time",
            "end_time",
            "min_freq",
            "max_freq",
            "label",
            "annotation_type",
            "annotator",
            "phase",
            "confidence",
            "status",
            "comment",
            "created_at",
        ]
    )
    for a in annotations:
        writer.writerow(
            [
                a.get("dataset", ""),
                a.get("filename", ""),
                a.get("campaign", ""),
                a.get("start_time", 0.0),
                a.get("end_time", 0.0),
                a.get("min_freq", 0.0),
                a.get("max_freq", 0.0),
                a.get("label", ""),
                a.get("annotation_type", "strong"),
                a.get("annotator", ""),
                a.get("phase", "annotation"),
                a.get("confidence", 5),
                a.get("status", "pending"),
                a.get("comment", ""),
                a.get("created_at", ""),
            ]
        )
    return out.getvalue()


def export_aplose_raven_tsv(annotations: list[dict[str, Any]]) -> str:
    """Export annotations in Cornell Raven Pro TSV format."""
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "Selection",
            "View",
            "Channel",
            "Begin Time (s)",
            "End Time (s)",
            "Low Freq (Hz)",
            "High Freq (Hz)",
            "Annotation",
            "Status",
        ]
    )
    for idx, a in enumerate(annotations, start=1):
        writer.writerow(
            [
                idx,
                "Spectrogram 1",
                1,
                a.get("start_time", 0.0),
                a.get("end_time", 0.0),
                a.get("min_freq", 0.0),
                a.get("max_freq", 0.0),
                a.get("label", ""),
                a.get("status", "pending"),
            ]
        )
    return out.getvalue()


def crop_annotations_to_training_set(
    y: np.ndarray,
    sr: int,
    annotations: list[dict[str, Any]],
    taxon_id: str = "universal",
    raw_images_dir: str = "raw_images",
    raw_audio_dir: str = "raw_audio",
    include_statuses: tuple[str, ...] = ("accepted", "pending"),
) -> dict[str, Any]:
    """
    Slice audio segments from APLOSE annotations, render band-cropped grayscale spectrograms
    into raw_images/, and save WAV clips into raw_audio/ ready for ResNet-18 training.
    """
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)

    tid = get_taxon_profile(taxon_id).id
    created_files: list[str] = []
    skipped = 0

    for ann in annotations:
        if ann.get("status", "pending") not in include_statuses:
            skipped += 1
            continue

        label_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", ann["label"].strip().lower()).strip("_")
        if not label_slug:
            skipped += 1
            continue

        s_idx = max(0, int(round(float(ann["start_time"]) * sr)))
        e_idx = min(len(y_arr), int(round(float(ann["end_time"]) * sr)))
        if e_idx - s_idx < max(64, int(sr * 0.015)):
            skipped += 1
            continue

        seg = y_arr[s_idx:e_idx]
        f0 = int(max(0.0, float(ann.get("min_freq", 0.0))))
        f1 = int(min(sr / 2.0, float(ann.get("max_freq", sr / 2.0))))
        if f1 <= f0 + 50:
            f0 = 0
            f1 = int(sr // 2)

        sub_parts = [label_slug] if tid == "universal" else [tid, label_slug]
        img_dir = os.path.join(raw_images_dir, *sub_parts)
        aud_dir = os.path.join(raw_audio_dir, *sub_parts)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(aud_dir, exist_ok=True)

        stem = f"aplose_{ann['id']}"
        img_path = os.path.join(img_dir, f"{stem}.png")
        wav_path = os.path.join(aud_dir, f"{stem}.wav")

        img = audio_to_pil_spectrogram(
            seg, sr, cmap="gray", fmin=f0, fmax=f1, taxon_id=tid
        )
        img.save(img_path, format="PNG")
        sf.write(wav_path, seg, sr)
        created_files.append(img_path)

    return {
        "exported_count": len(created_files),
        "skipped_count": skipped,
        "files": created_files,
        "taxon": tid,
    }


def rank_active_learning_annotations(
    predictor: Any,
    y: np.ndarray,
    sr: int,
    annotations: list[dict[str, Any]],
    taxon_id: str = "universal",
) -> list[dict[str, Any]]:
    """
    Score pending/existing annotations by classifier uncertainty (margin / entropy)
    so human reviewers verify the most ambiguous calls first.
    """
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    tid = get_taxon_profile(taxon_id).id

    scored: list[dict[str, Any]] = []
    for ann in annotations:
        s_idx = max(0, int(round(float(ann.get("start_time", 0.0)) * sr)))
        e_idx = min(len(y_arr), int(round(float(ann.get("end_time", 0.0)) * sr)))
        if e_idx - s_idx < max(64, int(sr * 0.015)):
            scored.append({**ann, "uncertainty": 0.5, "suggested_label": ann.get("label", ""), "suggested_conf": 0.0})
            continue
        seg = y_arr[s_idx:e_idx]
        f0 = int(max(0.0, float(ann.get("min_freq", 0.0))))
        f1 = int(min(sr / 2.0, float(ann.get("max_freq", sr / 2.0))))
        if f1 <= f0 + 50:
            f0, f1 = 0, int(sr // 2)
        img = audio_to_pil_spectrogram(seg, sr, cmap="gray", fmin=f0, fmax=f1, taxon_id=tid)
        pred = predictor.predict_pil(img)
        probs = list((pred.get("prob_dict") or {}).values())
        if len(probs) >= 2:
            p_sorted = sorted([float(p) / 100.0 for p in probs], reverse=True)
            margin_unc = 1.0 - max(0.0, p_sorted[0] - p_sorted[1])
        else:
            margin_unc = round(1.0 - float(pred.get("pred_conf", 50.0)) / 100.0, 3)

        scored.append(
            {
                **ann,
                "uncertainty": round(float(margin_unc), 3),
                "suggested_label": pred.get("pred_label", ann.get("label", "")),
                "suggested_conf": pred.get("pred_conf", 0.0),
            }
        )

    scored.sort(key=lambda item: (0 if item.get("status") == "pending" else 1, -item["uncertainty"]))
    return scored
