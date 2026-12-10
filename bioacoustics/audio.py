"""Multi-taxa audio signal processing, spectrogram rendering, segmentation, and forensics."""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile
from typing import Any, Optional

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import noisereduce as nr
import numpy as np
import soundfile as sf
from PIL import Image
from scipy.signal import butter, filtfilt

from .models import AcousticPredictor, pil_to_base64
from .taxa import get_taxon_profile


def _resolve_freq_bounds(
    sr: int,
    taxon_id: str = "universal",
    fmin: Optional[int] = None,
    fmax: Optional[int] = None,
    n_mels: Optional[int] = None,
) -> tuple[int, int, int]:
    profile = get_taxon_profile(taxon_id)
    nyquist = max(500, sr // 2)
    eff_fmax = min(fmax if fmax is not None else profile.fmax, nyquist)
    eff_fmin = max(0, min(fmin if fmin is not None else profile.fmin, eff_fmax // 2))
    eff_mels = n_mels if n_mels is not None else profile.n_mels
    return eff_fmin, eff_fmax, eff_mels


def audio_to_pil_spectrogram(
    y: np.ndarray,
    sr: int,
    cmap: str = "gray",
    n_mels: Optional[int] = None,
    fmin: Optional[int] = None,
    fmax: Optional[int] = None,
    taxon_id: str = "universal",
) -> Image.Image:
    """Render a borderless Mel-spectrogram image calibrated to the active taxon's bandwidth."""
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    if len(y_arr) == 0:
        y_arr = np.zeros(max(512, sr // 10), dtype=np.float32)

    eff_fmin, eff_fmax, eff_mels = _resolve_freq_bounds(
        sr, taxon_id=taxon_id, fmin=fmin, fmax=fmax, n_mels=n_mels
    )
    S = librosa.feature.melspectrogram(
        y=y_arr, sr=sr, n_mels=eff_mels, fmin=eff_fmin, fmax=eff_fmax
    )
    peak = float(np.max(S))
    S_dB = librosa.power_to_db(S, ref=peak if peak > 0 else 1.0)

    fig = plt.figure(figsize=(3, 3), frameon=False)
    ax = plt.Axes(fig, [0.0, 0.0, 1.0, 1.0])
    ax.set_axis_off()
    fig.add_axes(ax)
    librosa.display.specshow(
        S_dB,
        sr=sr,
        x_axis=None,
        y_axis=None,
        ax=ax,
        cmap=cmap,
        fmin=eff_fmin,
        fmax=eff_fmax,
    )

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_spectrogram_image(
    y: np.ndarray,
    sr: int,
    output_path: str,
    cmap: str = "gray",
    taxon_id: str = "universal",
) -> None:
    """Render and save a borderless spectrogram PNG to disk."""
    img = audio_to_pil_spectrogram(y, sr, cmap=cmap, taxon_id=taxon_id)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    img.save(output_path, format="PNG")


def apply_highpass_filter(
    audio_signal: np.ndarray, sample_rate: int, cutoff_freq: float = 120.0
) -> np.ndarray:
    """Apply a 4th-order Butterworth high-pass filter, safely clamping cutoff below Nyquist."""
    nyquist = 0.5 * sample_rate
    if nyquist <= 1.0 or len(audio_signal) < 16:
        return np.asarray(audio_signal, dtype=np.float32)
    safe_cutoff = min(max(1.0, float(cutoff_freq)), nyquist * 0.95)
    normalized_cutoff = safe_cutoff / nyquist
    b, a = butter(4, normalized_cutoff, btype="high", analog=False)
    return filtfilt(b, a, audio_signal)


def extract_vocalizations(
    audio_path: str,
    output_dir: str = "extracted_clips",
    cutoff: Optional[float] = None,
    silence_thresh: Optional[float] = None,
    min_length: Optional[float] = None,
    taxon_id: str = "universal",
) -> list[str]:
    """Filter and slice non-silent vocalizations from an audio file using taxon defaults."""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    profile = get_taxon_profile(taxon_id)
    eff_cutoff = profile.highpass_hz if cutoff is None else cutoff
    eff_thresh = profile.silence_thresh_db if silence_thresh is None else silence_thresh
    eff_min_len = profile.min_length_sec if min_length is None else min_length

    y, sr = librosa.load(audio_path, sr=None)
    y_clean = apply_highpass_filter(y, int(sr), cutoff_freq=eff_cutoff)
    intervals = librosa.effects.split(y_clean, top_db=eff_thresh)

    os.makedirs(output_dir, exist_ok=True)
    saved_paths: list[str] = []
    for start_sample, end_sample in intervals:
        segment = y_clean[start_sample:end_sample]
        if (len(segment) / sr) >= eff_min_len:
            out_file = os.path.join(output_dir, f"vocalization_{len(saved_paths):03d}.wav")
            sf.write(out_file, segment, sr)
            saved_paths.append(out_file)
    return saved_paths


def extract_audio_from_video_bytes(video_bytes: bytes, suffix: str = ".mp4") -> bytes:
    """Extract WAV audio bytes from an uploaded video file safely with full temp cleanup."""
    ext = suffix if suffix.startswith(".") else f".{suffix}"
    tmp_vid = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    vid_path = tmp_vid.name
    wav_path = tmp_wav.name
    tmp_vid.close()
    tmp_wav.close()

    try:
        with open(vid_path, "wb") as f:
            f.write(video_bytes)

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    vid_path,
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "44100",
                    "-ac",
                    "1",
                    wav_path,
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and os.path.exists(wav_path) and os.path.getsize(wav_path) > 44:
                with open(wav_path, "rb") as f:
                    return f.read()

        import moviepy.editor as mp

        clip = mp.VideoFileClip(vid_path)
        try:
            if clip.audio is None:
                raise ValueError("No audio track found in the uploaded video.")
            clip.audio.write_audiofile(wav_path, logger=None)
        finally:
            clip.close()

        with open(wav_path, "rb") as f:
            return f.read()
    finally:
        for p in (vid_path, wav_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def _wav_bytes_b64(segment: np.ndarray, sr: int) -> str:
    buf = io.BytesIO()
    sf.write(buf, segment, sr, format="WAV")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def _png_bytes_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


_CLASS_PALETTE = [
    "#1d4ed8",
    "#b45309",
    "#6d28d9",
    "#0f766e",
    "#be123c",
    "#0369a1",
    "#4d7c0f",
    "#3f3f46",
]


def _color_for_label(label: str) -> str:
    idx = sum(ord(ch) for ch in label.lower()) % len(_CLASS_PALETTE)
    return _CLASS_PALETTE[idx]


def create_master_timeline_b64(
    y: np.ndarray,
    sr: int,
    intervals_with_labels: list[tuple[tuple[int, int], str]],
    cmap: str = "gray",
    taxon_id: str = "universal",
    fmax: Optional[int] = None,
) -> str:
    """Render annotated master timeline spectrogram image as base64 PNG."""
    fig, ax = plt.subplots(figsize=(14, 3.8), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    eff_fmin, eff_fmax, eff_mels = _resolve_freq_bounds(sr, taxon_id=taxon_id, fmax=fmax)
    hop = max(512, len(y) // 1800)
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=eff_mels, fmin=eff_fmin, fmax=eff_fmax, hop_length=hop
    )
    peak = float(np.max(S))
    librosa.display.specshow(
        librosa.power_to_db(S, ref=peak if peak > 0 else 1.0),
        x_axis="time",
        y_axis="mel",
        sr=sr,
        hop_length=hop,
        fmin=eff_fmin,
        fmax=eff_fmax,
        ax=ax,
        cmap=cmap,
    )
    ax.tick_params(colors="#52525b", labelsize=9)
    ax.xaxis.label.set_color("#52525b")
    ax.yaxis.label.set_color("#52525b")
    for spine in ax.spines.values():
        spine.set_edgecolor("#e4e4e7")

    for (start, end), label in intervals_with_labels:
        t_start = start / sr
        dur = (end - start) / sr
        c = _color_for_label(label)
        ax.add_patch(
            patches.Rectangle(
                (t_start, eff_fmin),
                dur,
                eff_fmax - eff_fmin,
                linewidth=1.5,
                edgecolor=c,
                facecolor=c,
                alpha=0.18,
            )
        )
        ax.text(
            t_start,
            eff_fmax * 0.92,
            label.upper(),
            color="#ffffff",
            fontsize=8,
            weight="bold",
            bbox=dict(facecolor=c, alpha=0.9, edgecolor="none", pad=1.5),
        )

    return _png_bytes_b64(fig)


def analyze_audio_segments(
    y: np.ndarray,
    sr: int,
    predictor: AcousticPredictor,
    silence_thresh: float = 25.0,
    min_length: float = 0.2,
    min_conf: float = 0.0,
    reduce_noise: bool = True,
    cmap: str = "gray",
    taxon_id: str = "universal",
    fmax: Optional[int] = None,
    max_segments: int = 35,
) -> dict[str, Any]:
    """Denoise, split vocalization intervals, classify each segment, and compute cadence + Praat stats."""
    from .praat import extract_praat_features

    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)

    if reduce_noise and 256 < len(y_arr) <= int(sr * 45):
        try:
            y_clean = nr.reduce_noise(y=y_arr, sr=sr, prop_decrease=0.8, stationary=True)
        except Exception:
            y_clean = y_arr
    else:
        y_clean = y_arr

    duration = round(float(len(y_clean) / max(1, sr)), 3)
    intervals = librosa.effects.split(y_clean, top_db=silence_thresh)

    kept_intervals = [
        (int(start), int(end))
        for start, end in intervals
        if ((end - start) / max(1, sr)) >= min_length
    ]
    segments: list[dict[str, Any]] = []
    valid_intervals: list[tuple[tuple[int, int], str]] = []

    for start, end in kept_intervals[: max(1, int(max_segments))]:
        seg = y_clean[start:end]
        seg_dur = len(seg) / max(1, sr)

        spec_gray = audio_to_pil_spectrogram(
            seg, sr, cmap="gray", taxon_id=taxon_id, fmax=fmax
        )
        spec_color = audio_to_pil_spectrogram(
            seg, sr, cmap=cmap, taxon_id=taxon_id, fmax=fmax
        )
        analysis = predictor.predict_pil(spec_gray)

        if analysis["match_conf"] < min_conf:
            continue

        seg_id = len(segments) + 1
        start_sec = round(float(start / sr), 3)
        end_sec = round(float(end / sr), 3)
        valid_intervals.append(((int(start), int(end)), analysis["pred_label"]))

        try:
            praat_summary = extract_praat_features(y=seg, sr=sr, taxon_id=taxon_id)["summary"]
        except Exception:
            praat_summary = {
                "avg_pitch_hz": 0.0,
                "peak_pitch_hz": 0.0,
                "voiced_percentage": 0.0,
                "peak_intensity_db": 0.0,
                "avg_hnr_db": 0.0,
                "avg_f1_hz": 0.0,
                "hnr_classification": "Unknown",
            }

        segments.append(
            {
                "id": seg_id,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration": round(float(seg_dur), 3),
                "pred_label": analysis["pred_label"],
                "pred_conf": analysis["pred_conf"],
                "prob_dict": analysis["prob_dict"],
                "match_label": analysis["match_label"],
                "match_name": analysis["match_name"],
                "match_conf": analysis["match_conf"],
                "match_image_b64": analysis["match_image_b64"],
                "spectrogram_b64": pil_to_base64(spec_color),
                "audio_b64": _wav_bytes_b64(seg, sr),
                "features": analysis["features"],
                "praat": praat_summary,
            }
        )

    # Inter-Call Interval (ICI) & Call Rate telemetry across all detected intervals
    all_times = [(round(s / sr, 3), round(e / sr, 3)) for s, e in kept_intervals]
    ici_list = [
        round(all_times[i][0] - all_times[i - 1][1], 3)
        for i in range(1, len(all_times))
    ]
    mean_ici = round(float(np.mean(ici_list)), 3) if ici_list else None
    call_rate = round(len(kept_intervals) / duration, 3) if duration > 0 else 0.0

    timeline_b64 = create_master_timeline_b64(
        y_clean, sr, valid_intervals, cmap=cmap, taxon_id=taxon_id, fmax=fmax
    )

    max_pts = 1500
    step = max(1, len(y_clean) // max_pts)
    wave_ds = y_clean[::step]
    wave_times = np.linspace(0.0, duration, num=len(wave_ds))

    return {
        "taxon": get_taxon_profile(taxon_id).id,
        "duration": duration,
        "sample_rate": int(sr),
        "nyquist_hz": int(sr // 2),
        "model_trained": predictor.is_trained,
        "segment_count": len(segments),
        "total_intervals_detected": len(kept_intervals),
        "call_rate_hz": call_rate,
        "mean_ici_sec": mean_ici,
        "segments": segments,
        "timeline_image_b64": timeline_b64,
        "waveform": {
            "times": [round(float(t), 4) for t in wave_times],
            "amplitudes": [round(float(a), 5) for a in wave_ds],
        },
        "clean_audio_b64": _wav_bytes_b64(y_clean, sr) if len(y_clean) <= int(sr * 25) else "",
    }


def compute_forensics(
    y: np.ndarray,
    sr: int,
    cmap: str = "gray",
    taxon_id: str = "universal",
    fmax: Optional[int] = None,
) -> dict[str, Any]:
    """Compute acoustic physics metrics (including bandwidth & flatness) and interactive plot arrays."""
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    if len(y_arr) == 0:
        raise ValueError("Empty audio signal.")

    duration = round(float(len(y_arr) / sr), 3)
    peak_amp = round(float(np.max(np.abs(y_arr))), 4)
    rms = float(np.sqrt(np.mean(y_arr**2)))
    rms_db = round(float(20.0 * np.log10(max(rms, 1e-9))), 2)

    hop = max(512, len(y_arr) // 2000)
    zcr = librosa.feature.zero_crossing_rate(y_arr, hop_length=hop)[0]
    centroid = librosa.feature.spectral_centroid(y=y_arr, sr=sr, hop_length=hop)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y_arr, sr=sr, hop_length=hop)[0]
    flatness = librosa.feature.spectral_flatness(y=y_arr, hop_length=hop)[0]

    eff_fmin, eff_fmax, eff_mels = _resolve_freq_bounds(sr, taxon_id=taxon_id, fmax=fmax)
    mel = librosa.feature.melspectrogram(
        y=y_arr, sr=sr, n_mels=eff_mels, fmin=eff_fmin, fmax=eff_fmax, hop_length=hop
    )
    mel_peak = float(np.max(mel))
    mel_db = librosa.power_to_db(mel, ref=mel_peak if mel_peak > 0 else 1.0)
    mfccs = librosa.feature.mfcc(y=y_arr, sr=sr, n_mfcc=13, hop_length=hop)

    # Bounded dominant frequency FFT (avoid 100M+ point single FFT on long deployments)
    fft_slice = y_arr[: min(len(y_arr), 131072)]
    fft_mag = np.abs(np.fft.rfft(fft_slice))
    fft_freqs = np.fft.rfftfreq(len(fft_slice), d=1.0 / sr)
    dom_freq = round(float(fft_freqs[int(np.argmax(fft_mag))]) if len(fft_mag) > 0 else 0.0, 1)

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), facecolor="#ffffff")
    for ax in axes:
        ax.set_facecolor("#fafafa")
        ax.tick_params(colors="#52525b", labelsize=9)
        ax.title.set_color("#18181b")
        ax.xaxis.label.set_color("#52525b")
        ax.yaxis.label.set_color("#52525b")
        for spine in ax.spines.values():
            spine.set_edgecolor("#e4e4e7")

    plot_step = max(1, len(y_arr) // 4000)
    plot_y = y_arr[::plot_step]
    plot_t = np.linspace(0.0, duration, num=len(plot_y))
    axes[0].plot(plot_t, plot_y, color="#1d4ed8", linewidth=0.7)
    axes[0].set_xlim(0.0, max(0.01, duration))
    axes[0].set_xlabel("Time (s)")
    axes[0].set_title("Waveform (Amplitude vs Time)", fontsize=11, weight="semibold")
    librosa.display.specshow(
        mel_db,
        x_axis="time",
        y_axis="mel",
        sr=sr,
        hop_length=hop,
        fmin=eff_fmin,
        fmax=eff_fmax,
        ax=axes[1],
        cmap=cmap,
    )
    axes[1].set_title(
        f"Mel-Spectrogram ({eff_fmin}–{eff_fmax} Hz)", fontsize=11, weight="semibold"
    )
    librosa.display.specshow(mfccs, x_axis="time", sr=sr, hop_length=hop, ax=axes[2], cmap="coolwarm")
    axes[2].set_title("MFCC Signature (1-13)", fontsize=11, weight="semibold")
    plt.tight_layout()
    composite_b64 = _png_bytes_b64(fig)

    max_pts = 1000
    w_step = max(1, len(y_arr) // max_pts)
    w_vals = y_arr[::w_step]
    w_times = np.linspace(0.0, duration, num=len(w_vals))

    frame_times = librosa.frames_to_time(np.arange(len(centroid)), sr=sr, hop_length=hop)

    t_step = max(1, mel_db.shape[1] // 220)
    mel_ds = mel_db[:, ::t_step]
    mfcc_ds = mfccs[:, ::t_step]
    spec_times = librosa.frames_to_time(np.arange(0, mel_db.shape[1], t_step), sr=sr, hop_length=hop)
    mel_freqs = librosa.mel_frequencies(n_mels=eff_mels, fmin=eff_fmin, fmax=eff_fmax)

    return {
        "metrics": {
            "duration_sec": duration,
            "sample_rate": int(sr),
            "nyquist_hz": int(sr // 2),
            "fmin_hz": eff_fmin,
            "fmax_hz": eff_fmax,
            "peak_amplitude": peak_amp,
            "rms_db": rms_db,
            "dominant_freq_hz": dom_freq,
            "mean_centroid_hz": round(float(np.mean(centroid)), 1),
            "mean_bandwidth_hz": round(float(np.mean(bandwidth)), 1),
            "mean_flatness": round(float(np.mean(flatness)), 5),
            "mean_zcr": round(float(np.mean(zcr)), 4),
        },
        "composite_image_b64": composite_b64,
        "waveform": {
            "times": [round(float(t), 4) for t in w_times],
            "amplitudes": [round(float(a), 5) for a in w_vals],
        },
        "spectral_centroid": {
            "times": [round(float(t), 3) for t in frame_times[:: max(1, len(frame_times) // 400)]],
            "hz": [round(float(c), 1) for c in centroid[:: max(1, len(centroid) // 400)]],
        },
        "mel_spectrogram": {
            "times": [round(float(t), 3) for t in spec_times],
            "freqs": [round(float(f), 1) for f in mel_freqs],
            "z": np.round(mel_ds, 2).tolist(),
        },
        "mfcc": {
            "times": [round(float(t), 3) for t in spec_times],
            "coeffs": [f"MFCC {i+1}" for i in range(mfcc_ds.shape[0])],
            "z": np.round(mfcc_ds, 2).tolist(),
        },
    }
