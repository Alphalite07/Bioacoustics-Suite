"""Praat (parselmouth) taxon-aware acoustic physics extraction and .npz archive utilities."""

from __future__ import annotations

import io
import os
import tempfile
import warnings
from typing import Any, Optional

import numpy as np
import parselmouth
import soundfile as sf

from .taxa import get_taxon_profile
from .manifest import write_run_manifest

warnings.filterwarnings(action="ignore", message="Mean of empty slice")

DATA_DICTIONARY_MARKDOWN = """# Multi-Taxa Bioacoustics Dataset Dictionary

This document describes the acoustic physics features extracted by the Praat (`parselmouth`) + Librosa pipeline into `bioacoustics_dataset.csv` and `*_omni.npz` archives across canines, birds, and marine mammals.

| Column / Array | Description |
| :--- | :--- |
| **Filename** | Original name of the analyzed audio file. |
| **Taxon** | Active taxon profile (`universal`, `avian`, `marine_cetacean`, `marine_baleen`, `pinniped`, `terrestrial`). |
| **Classification** | Acoustic physics tonality estimate adapted to the active taxon (e.g. `Tonal/Whistle`, `Broadband/Click`, `Tonal/Song`, `Infrasonic/Moan`). |
| **Avg_Pitch_Hz** | Average fundamental frequency ($F_0$). |
| **Peak_Pitch_Hz** | Maximum fundamental frequency ($F_0$) reached during the clip. |
| **Voiced_Percentage** | Percentage of frames containing a detectable tonal pitch. |
| **Peak_Intensity_dB** | Maximum loudness reached during the clip, measured in dB. |
| **Avg_Harmonicity_HNR** | Harmonics-to-Noise Ratio (dB). Negative values indicate broadband noise/clicks; positive values indicate harmonic/tonal calls or whistles. |
| **Avg_F1_Hz** | Mean first formant ($F_1$), reflecting primary vocal tract / air-sac resonance. |
| **spectrogram / pitch / intensity / f1 / f2 / f3 / hnr** | Raw NumPy arrays stored in compressed `*_omni.npz` archives for ML ingestion. |
"""


def _safe_nanmean(arr: np.ndarray, default: float = 0.0) -> float:
    finite = arr[np.isfinite(arr)]
    return float(np.mean(finite)) if len(finite) > 0 else default


def _safe_nanmax(arr: np.ndarray, default: float = 0.0) -> float:
    finite = arr[np.isfinite(arr)]
    return float(np.max(finite)) if len(finite) > 0 else default


def classify_hnr(
    hnr_mean: float,
    taxon_id: str = "universal",
    pitch_mean: float = 0.0,
    voiced_pct: float = 0.0,
) -> tuple[str, str]:
    """Classify tonality from HNR and F0 using taxon-aware acoustic heuristics."""
    tid = get_taxon_profile(taxon_id).id

    if tid == "avian":
        if hnr_mean < -5.0 or voiced_pct < 15.0:
            return (
                "Broadband/Alarm",
                "Broadband/noisy avian vocalization (harsh alarm call, squawk, or chatter)",
            )
        if hnr_mean < 4.0:
            return (
                "Trill/Call",
                "Modulated avian vocalization (rapid trill, chirp, or contact call)",
            )
        return (
            "Tonal/Song",
            "Pure-tone harmonic avian vocalization (songbird whistle, flute note, or owl hoot)",
        )

    if tid == "marine_cetacean":
        if hnr_mean < -8.0 or voiced_pct < 10.0:
            return (
                "Broadband/Click",
                "Impulsive broadband cetacean signal (echolocation click train or burst-pulse)",
            )
        if hnr_mean < 2.0:
            return (
                "Burst-Pulse/Call",
                "Mixed harmonic-impulsive cetacean call (burst-pulse or social call)",
            )
        return (
            "Tonal/Whistle",
            "Narrowband tonal cetacean vocalization (signature whistle or harmonic contour)",
        )

    if tid == "marine_baleen":
        if hnr_mean < -6.0:
            return (
                "Pulse/Grunt",
                "Broadband low-frequency baleen pulse, gunshot, or feeding grunt",
            )
        if pitch_mean > 0 and pitch_mean < 220.0:
            return (
                "Infrasonic/Moan",
                "Low-frequency mysticete moan, downsweep, or right-whale upcall",
            )
        return (
            "Song/Harmonic",
            "Harmonic baleen song unit (humpback/bowhead complex phrase)",
        )

    if tid == "pinniped":
        if hnr_mean < -8.0:
            return (
                "Broadband/Roar",
                "Broadband pinniped threat roar or low-frequency vocalization",
            )
        if hnr_mean < 1.0:
            return (
                "Pulsed/Call",
                "Pulsed pinniped vocalization or territorial call",
            )
        return (
            "Trill/Pup-Call",
            "Harmonic pinniped underwater trill or tonal pup attraction call",
        )

    # Terrestrial or Universal
    if hnr_mean < -10.0:
        return (
            "Noisy/Broadband",
            "Highly broadband/noisy signal (click train, harsh pulse, or broadband call)",
        )
    if hnr_mean < 0.0:
        return (
            "Mixed/Call",
            "Mixed tonality (pulsed call, modulated chirp, or broadband note)",
        )
    return (
        "Tonal/Harmonic",
        "Highly tonal harmonic signal (bird song, note, or cetacean whistle)",
    )


def _summarize_arrays(
    spectrogram: np.ndarray,
    pitch: np.ndarray,
    intensity: np.ndarray,
    hnr: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    f3: np.ndarray,
    duration: float = 0.0,
    taxon_id: str = "universal",
) -> dict[str, Any]:
    valid_pitch = pitch[np.isfinite(pitch)]
    if len(pitch) > 0 and len(valid_pitch) > 0:
        pitch_mean = round(float(np.mean(valid_pitch)), 2)
        pitch_max = round(float(np.max(valid_pitch)), 2)
        voiced_pct = round(float((len(valid_pitch) / len(pitch)) * 100.0), 2)
    else:
        pitch_mean, pitch_max, voiced_pct = 0.0, 0.0, 0.0

    int_max = round(_safe_nanmax(intensity, 0.0), 2)
    int_mean = round(_safe_nanmean(intensity, 0.0), 2)
    hnr_mean = round(_safe_nanmean(hnr, 0.0), 2)
    f1_mean = round(_safe_nanmean(f1, 0.0), 2)
    f2_mean = round(_safe_nanmean(f2, 0.0), 2)
    f3_mean = round(_safe_nanmean(f3, 0.0), 2)
    formant_disp = round((f3_mean - f1_mean) / 2.0, 2) if f3_mean > f1_mean > 0 else 0.0

    # LTAS spectral slope (high vs low spectrogram energy dB)
    if spectrogram.ndim == 2 and spectrogram.shape[0] >= 4:
        spec_db = 10.0 * np.log10(np.maximum(np.mean(spectrogram, axis=1), 1e-12))
        mid_f = len(spec_db) // 2
        ltas_slope = round(float(np.mean(spec_db[mid_f:]) - np.mean(spec_db[:mid_f])), 2)
    else:
        ltas_slope = 0.0

    hnr_class, hnr_insight = classify_hnr(
        hnr_mean, taxon_id=taxon_id, pitch_mean=pitch_mean, voiced_pct=voiced_pct
    )

    def _clean_series(arr: np.ndarray, max_pts: int = 350) -> list[Optional[float]]:
        step = max(1, len(arr) // max_pts)
        sub = arr[::step]
        return [round(float(v), 2) if np.isfinite(v) else None for v in sub]

    n_pitch = max(1, len(pitch))
    n_int = max(1, len(intensity))
    n_hnr = max(1, len(hnr))
    n_fmt = max(1, len(f1))
    dur = duration if duration > 0 else float(n_hnr) * 0.01

    def _times(n: int, max_pts: int = 350) -> list[float]:
        step = max(1, n // max_pts)
        ts = np.linspace(0.0, dur, num=n)[::step]
        return [round(float(t), 3) for t in ts]

    return {
        "taxon": get_taxon_profile(taxon_id).id,
        "spectrogram_shape": [int(s) for s in spectrogram.shape],
        "summary": {
            "avg_pitch_hz": pitch_mean,
            "peak_pitch_hz": pitch_max,
            "voiced_percentage": voiced_pct,
            "peak_intensity_db": int_max,
            "mean_intensity_db": int_mean,
            "avg_hnr_db": hnr_mean,
            "avg_f1_hz": f1_mean,
            "avg_f2_hz": f2_mean,
            "avg_f3_hz": f3_mean,
            "formant_dispersion_hz": formant_disp,
            "ltas_slope_db": ltas_slope,
            "hnr_classification": hnr_class,
            "hnr_insight": hnr_insight,
        },
        "contours": {
            "pitch": {"times": _times(n_pitch), "hz": _clean_series(pitch)},
            "intensity": {"times": _times(n_int), "db": _clean_series(intensity)},
            "hnr": {"times": _times(n_hnr), "db": _clean_series(hnr)},
            "formants": {
                "times": _times(n_fmt),
                "f1": _clean_series(f1),
                "f2": _clean_series(f2),
                "f3": _clean_series(f3),
            },
        },
    }


def _select_peak_window(y: np.ndarray, sr: int, max_sec: float = 45.0) -> tuple[np.ndarray, float]:
    """Return a contiguous `max_sec` window centered on highest acoustic RMS energy for long files."""
    total_dur = len(y) / float(max(1, sr))
    if total_dur <= max_sec:
        return y, total_dur
    win_len = int(sr * max_sec)
    hop = max(1, int(sr * 1.0))
    # Coarse 1-second RMS scan to find active signal rather than leading silence
    energies = [float(np.mean(y[i : i + hop] ** 2)) for i in range(0, len(y) - hop + 1, hop)]
    best_idx = int(np.argmax(energies)) * hop if energies else 0
    start = max(0, min(len(y) - win_len, best_idx - win_len // 4))
    return y[start : start + win_len], total_dur


def extract_praat_features(
    audio_path: Optional[str] = None,
    y: Optional[np.ndarray] = None,
    sr: Optional[int] = None,
    taxon_id: str = "universal",
    max_window_sec: float = 45.0,
) -> dict[str, Any]:
    """Extract taxon-calibrated Praat Spectrogram, Pitch (F0), Intensity, HNR, and Formants."""
    profile = get_taxon_profile(taxon_id)
    tmp_path: Optional[str] = None
    full_duration: Optional[float] = None
    try:
        if audio_path is not None:
            info = sf.info(audio_path)
            if info.duration > max_window_sec:
                raw_y, raw_sr = sf.read(audio_path, dtype="float32", always_2d=False)
                if raw_y.ndim > 1:
                    raw_y = np.mean(raw_y, axis=1)
                win_y, full_duration = _select_peak_window(raw_y, int(raw_sr), max_sec=max_window_sec)
                tf = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                tmp_path = tf.name
                tf.close()
                sf.write(tmp_path, win_y, int(raw_sr))
                sound = parselmouth.Sound(tmp_path)
            else:
                sound = parselmouth.Sound(audio_path)
        elif y is not None and sr is not None:
            y_arr = np.asarray(y, dtype=np.float32)
            if y_arr.ndim > 1:
                y_arr = np.mean(y_arr, axis=0)
            y_arr = np.nan_to_num(y_arr, nan=0.0, posinf=0.0, neginf=0.0)
            y_arr, full_duration = _select_peak_window(y_arr, int(sr), max_sec=max_window_sec)
            min_samples = int(sr * max(0.08, 3.2 / profile.praat_pitch_floor))
            if len(y_arr) < min_samples:
                y_arr = np.pad(y_arr, (0, min_samples - len(y_arr)))
            tf = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            tmp_path = tf.name
            tf.close()
            sf.write(tmp_path, y_arr, int(sr))
            sound = parselmouth.Sound(tmp_path)
        else:
            raise ValueError("Provide either audio_path or (y, sr).")

        duration = float(full_duration) if full_duration is not None else float(sound.duration)
        nyquist = float(sound.sampling_frequency) / 2.0
        spec_max_freq = min(float(profile.fmax), nyquist)
        pitch_ceiling = min(float(profile.praat_pitch_ceiling), nyquist * 0.95)
        pitch_floor = min(float(profile.praat_pitch_floor), pitch_ceiling * 0.5)
        max_formant = min(float(profile.praat_max_formant), nyquist * 0.95)

        spectrogram = sound.to_spectrogram(
            window_length=profile.praat_window_length,
            maximum_frequency=max(1000.0, spec_max_freq),
        ).values

        try:
            pitch = sound.to_pitch(
                pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling
            ).selected_array["frequency"]
            pitch = pitch.astype(np.float64)
            pitch[pitch == 0] = np.nan
        except Exception:
            pitch = np.array([np.nan], dtype=np.float64)

        try:
            intensity = sound.to_intensity(minimum_pitch=max(30.0, pitch_floor)).values.flatten()
        except Exception:
            intensity = np.array([0.0], dtype=np.float64)

        try:
            hnr = sound.to_harmonicity(
                time_step=0.01, minimum_pitch=max(30.0, pitch_floor)
            ).values.flatten()
            hnr = np.where(hnr <= -199.0, np.nan, hnr)
        except Exception:
            hnr = np.array([np.nan], dtype=np.float64)

        try:
            formant = sound.to_formant_burg(
                time_step=0.01,
                max_number_of_formants=5,
                maximum_formant=max(1500.0, max_formant),
            )
            times = formant.xs()
            f1 = np.array([formant.get_value_at_time(1, t) for t in times], dtype=np.float64)
            f2 = np.array([formant.get_value_at_time(2, t) for t in times], dtype=np.float64)
            f3 = np.array([formant.get_value_at_time(3, t) for t in times], dtype=np.float64)
        except Exception:
            f1 = np.array([np.nan], dtype=np.float64)
            f2 = np.array([np.nan], dtype=np.float64)
            f3 = np.array([np.nan], dtype=np.float64)

        jitter_pct = 0.0
        shimmer_pct = 0.0
        try:
            pp = parselmouth.praat.call(
                sound, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling
            )
            jit = parselmouth.praat.call(
                pp, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3
            )
            shim = parselmouth.praat.call(
                [sound, pp], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6
            )
            if np.isfinite(jit):
                jitter_pct = round(float(jit) * 100.0, 3)
            if np.isfinite(shim):
                shimmer_pct = round(float(shim) * 100.0, 3)
        except Exception:
            pass

        raw_arrays = {
            "spectrogram": spectrogram,
            "pitch": pitch,
            "intensity": intensity,
            "f1": f1,
            "f2": f2,
            "f3": f3,
            "hnr": hnr,
        }
        parsed = _summarize_arrays(
            spectrogram=spectrogram,
            pitch=pitch,
            intensity=intensity,
            hnr=hnr,
            f1=f1,
            f2=f2,
            f3=f3,
            duration=duration,
            taxon_id=profile.id,
        )
        parsed["summary"]["jitter_local_pct"] = jitter_pct
        parsed["summary"]["shimmer_local_pct"] = shimmer_pct
        return {**parsed, "raw_arrays": raw_arrays}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def save_omni_npz(
    raw_arrays: dict[str, np.ndarray],
    output_path: str,
    input_audio_path: Optional[str] = None,
    sample_rate: Optional[int] = None,
) -> str:
    """Save Praat omni-feature arrays to a compressed .npz archive."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez_compressed(
        output_path,
        spectrogram=raw_arrays["spectrogram"],
        pitch=raw_arrays["pitch"],
        intensity=raw_arrays["intensity"],
        f1=raw_arrays["f1"],
        f2=raw_arrays["f2"],
        f3=raw_arrays["f3"],
        hnr=raw_arrays["hnr"],
    )
    write_run_manifest(
        output_path,
        input_audio_path=input_audio_path,
        sample_rate=sample_rate,
        extra={"export_type": "praat_omni_npz"},
    )
    return output_path


def omni_npz_bytes(raw_arrays: dict[str, np.ndarray]) -> bytes:
    """Serialize Praat omni-feature arrays to an in-memory compressed .npz buffer."""
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        spectrogram=raw_arrays["spectrogram"],
        pitch=raw_arrays["pitch"],
        intensity=raw_arrays["intensity"],
        f1=raw_arrays["f1"],
        f2=raw_arrays["f2"],
        f3=raw_arrays["f3"],
        hnr=raw_arrays["hnr"],
    )
    return buf.getvalue()


def load_omni_data(file_path: str) -> dict[str, np.ndarray]:
    """Load an omni-extracted .npz file, clean NaNs to 0.0, and stack formants (3, T)."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find {file_path}")

    with np.load(file_path, allow_pickle=False) as data:
        spectrogram = data["spectrogram"]
        pitch = data["pitch"]
        intensity = data["intensity"]
        f1 = data["f1"]
        f2 = data["f2"]
        f3 = data["f3"]
        hnr = data["hnr"]

    clean_f1 = np.nan_to_num(f1, nan=0.0)
    clean_f2 = np.nan_to_num(f2, nan=0.0)
    clean_f3 = np.nan_to_num(f3, nan=0.0)

    return {
        "spectrogram": spectrogram,
        "pitch": np.nan_to_num(pitch, nan=0.0),
        "intensity": np.nan_to_num(intensity, nan=0.0),
        "formants": np.vstack((clean_f1, clean_f2, clean_f3)),
        "hnr": np.nan_to_num(hnr, nan=0.0),
    }


def analyze_omni_npz_bytes(
    npz_bytes: bytes, filename: str = "archive_omni.npz", taxon_id: str = "universal"
) -> dict[str, Any]:
    """Analyze an uploaded *_omni.npz archive and return summary, contours, and text report."""
    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as data:
        spectrogram = data["spectrogram"]
        pitch = data["pitch"]
        intensity = data["intensity"]
        f1 = data["f1"]
        f2 = data["f2"]
        f3 = data["f3"]
        hnr = data["hnr"]

    parsed = _summarize_arrays(
        spectrogram=spectrogram,
        pitch=pitch,
        intensity=intensity,
        hnr=hnr,
        f1=f1,
        f2=f2,
        f3=f3,
        taxon_id=taxon_id,
    )
    report = format_bioacoustic_report(
        filename=filename,
        summary=parsed["summary"],
        spectrogram_shape=tuple(parsed["spectrogram_shape"]),
        taxon_id=taxon_id,
    )
    return {
        "filename": filename,
        "arrays": ["spectrogram", "pitch", "intensity", "f1", "f2", "f3", "hnr"],
        "report": report,
        **parsed,
    }


def format_bioacoustic_report(
    filename: str,
    summary: dict[str, Any],
    spectrogram_shape: tuple[int, ...] | list[int],
    taxon_id: str = "universal",
) -> str:
    """Format a structured multi-taxa bioacoustic analysis report."""
    profile = get_taxon_profile(taxon_id)
    lines = [
        "=" * 58,
        f" BIOACOUSTIC ANALYSIS REPORT: {filename}",
        f" Taxon Profile: {profile.name}",
        "=" * 58,
        "",
        "[ SPECTROGRAM ]",
        f"Matrix Shape:   {tuple(spectrogram_shape)} (Frequency bands x Time slices)",
        "",
        "[ PITCH (F0) & TONALITY ]",
    ]
    if summary["voiced_percentage"] > 0:
        lines.extend(
            [
                f"Average Pitch:  {summary['avg_pitch_hz']:.1f} Hz",
                f"Peak Pitch:     {summary['peak_pitch_hz']:.1f} Hz",
                f"Voiced Frames:  {summary['voiced_percentage']:.1f}%",
            ]
        )
    else:
        lines.append("Pitch:          No clear pitch detected (Unvoiced / Broadband sound).")

    lines.extend(
        [
            f"Harmonicity:    {summary['avg_hnr_db']:.1f} HNR",
            f"Classification: {summary['hnr_insight']}",
            "",
            "[ INTENSITY (LOUDNESS) ]",
            f"Peak Volume:    {summary['peak_intensity_db']:.1f} dB",
            f"Mean Volume:    {summary['mean_intensity_db']:.1f} dB",
            "",
            "[ FORMANT (RESONANCE) ]",
            f"Average F1:     {summary['avg_f1_hz']:.1f} Hz",
            f"Average F2:     {summary['avg_f2_hz']:.1f} Hz",
            f"Average F3:     {summary['avg_f3_hz']:.1f} Hz",
            f"Jitter (local): {summary.get('jitter_local_pct', 0.0):.3f}%",
            f"Shimmer(local): {summary.get('shimmer_local_pct', 0.0):.3f}%",
            f"LTAS Slope:     {summary.get('ltas_slope_db', 0.0):.2f} dB",
            "=" * 58,
        ]
    )
    return "\n".join(lines)


def export_praat_textgrid(
    intervals: list[dict[str, Any]],
    total_duration: float,
    tier_name: str = "vocalizations",
) -> str:
    """Export time-aligned intervals into standard Praat ooTextFile TextGrid format."""
    dur = max(0.01, float(total_duration))
    cleaned: list[tuple[float, float, str]] = []
    for item in sorted(intervals, key=lambda x: float(x.get("start_time", x.get("start_sec", 0.0)))):
        t0 = max(0.0, min(dur, float(item.get("start_time", item.get("start_sec", 0.0)))))
        t1 = max(t0 + 0.001, min(dur, float(item.get("end_time", item.get("end_sec", t0 + 0.05)))))
        lbl = str(item.get("label", item.get("pred_label", item.get("sweep_shape", "call")))).replace('"', "'")
        cleaned.append((t0, t1, lbl))

    # Build contiguous non-overlapping Praat IntervalTier segments
    full_intervals: list[tuple[float, float, str]] = []
    cursor = 0.0
    for t0, t1, lbl in cleaned:
        t0 = max(cursor, t0)
        if t1 <= t0:
            continue
        if t0 > cursor + 1e-4:
            full_intervals.append((cursor, t0, ""))
        full_intervals.append((t0, t1, lbl))
        cursor = t1
    if cursor < dur - 1e-4 or not full_intervals:
        full_intervals.append((cursor, dur, ""))

    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        "xmin = 0",
        f"xmax = {dur:.6f}",
        "tiers? <exists>",
        "size = 1",
        "item []:",
        "    item [1]:",
        '        class = "IntervalTier"',
        f'        name = "{tier_name}"',
        "        xmin = 0",
        f"        xmax = {dur:.6f}",
        f"        intervals: size = {len(full_intervals)}",
    ]
    for idx, (xmin, xmax, text) in enumerate(full_intervals, start=1):
        lines.extend(
            [
                f"        intervals [{idx}]:",
                f"            xmin = {xmin:.6f}",
                f"            xmax = {xmax:.6f}",
                f'            text = "{text}"',
            ]
        )
    return "\n".join(lines) + "\n"
