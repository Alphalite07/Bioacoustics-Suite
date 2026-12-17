"""Specialized dolphin & cetacean DSP: TKEO click detector, ICI/buzz dynamics, whistle contour tracking, soundscape indices, and Raven export."""

from __future__ import annotations

import base64
import csv
import io
from typing import Any, Optional

import librosa
import numpy as np
from scipy.signal import butter, find_peaks, medfilt, sosfiltfilt


def _highpass(y: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    nyq = 0.5 * sr
    if sr <= 0 or cutoff_hz <= 0 or cutoff_hz >= nyq * 0.95 or len(y) <= 27:
        return y
    sos = butter(4, cutoff_hz / nyq, btype="high", analog=False, output="sos")
    out = sosfiltfilt(sos, y)
    return out if np.isfinite(out).all() else y


def _tkeo(x: np.ndarray) -> np.ndarray:
    """Compute Teager-Kaiser Energy Operator: psi[n] = x[n]^2 - x[n-1]*x[n+1]."""
    if len(x) < 3:
        return np.abs(x)
    x32 = np.asarray(x, dtype=np.float32)
    psi = np.zeros_like(x32, dtype=np.float32)
    psi[1:-1] = (x32[1:-1] ** 2) - (x32[:-2] * x32[2:])
    return np.abs(psi)


def _click_envelope(y: np.ndarray, sr: int, highpass_hz: float = 5000.0) -> np.ndarray:
    """Return a smoothed TKEO envelope for a mono signal."""
    signal = np.asarray(y, dtype=np.float32)
    if signal.ndim > 1:
        signal = np.mean(signal, axis=0)
    effective_highpass = min(highpass_hz, sr * 0.35) if sr > 4000 else 0.0
    filtered = _highpass(signal, sr, effective_highpass)
    energy = _tkeo(filtered)
    window = max(3, int(sr * 0.0004))
    return np.convolve(
        energy, np.ones(window, dtype=np.float32) / window, mode="same"
    )


def _click_noise_statistics(envelope: np.ndarray) -> tuple[float, float, float]:
    stride = max(1, len(envelope) // 200_000)
    sampled = envelope[::stride]
    median = float(np.median(sampled))
    robust_std = 1.4826 * (float(np.median(np.abs(sampled - median))) + 1e-12)
    return median, robust_std, float(np.max(envelope))


def _click_peak_indices(
    envelope: np.ndarray,
    sr: int,
    *,
    median: float,
    robust_std: float,
    maximum: float,
    min_ici_ms: float = 2.0,
    threshold_sigma: float = 6.0,
) -> np.ndarray:
    """Find impulsive peaks while rejecting repeated peaks in sustained tonal energy."""
    if len(envelope) < 3 or sr <= 0 or maximum <= 0:
        return np.empty(0, dtype=np.int64)

    height_threshold = max(
        median + threshold_sigma * robust_std,
        maximum * 0.08,
    )
    min_distance = max(1, int(sr * (min_ici_ms / 1000.0)))
    prominence_window = max(3, int(round(sr * 0.02)) | 1)
    peaks, properties = find_peaks(
        envelope,
        height=height_threshold,
        distance=min_distance,
        prominence=0.0,
        wlen=prominence_window,
    )
    if len(peaks) == 0:
        return peaks

    # Increase the transientness requirement with the measured robust noise-to-peak ratio.
    # This rejects low-prominence oscillations in sustained tones without a fixed amplitude
    # cutoff that would discard genuine weak clicks in quieter recordings.
    noise_ratio = robust_std / maximum
    min_prominence_ratio = float(
        np.clip(0.12 + 0.4 * np.log10(1.0 + 10_000.0 * noise_ratio), 0.12, 0.8)
    )
    ratios = properties["prominences"] / np.maximum(
        properties["peak_heights"], np.finfo(np.float32).tiny
    )
    return peaks[ratios >= min_prominence_ratio]


def detect_dolphin_clicks(
    y: np.ndarray,
    sr: int,
    highpass_hz: float = 5000.0,
    min_ici_ms: float = 2.0,
    threshold_sigma: float = 6.0,
    buzz_threshold_ms: float = 12.0,
) -> dict[str, Any]:
    """
    Detect broadband echolocation clicks via TKEO + adaptive MAD threshold,
    compute Inter-Click Intervals (ICI), terminal feeding buzzes, and per-click spectral peaks.
    """
    if sr <= 0:
        raise ValueError("Sample rate must be a positive integer.")
    y_arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    if len(y_arr) < 32:
        return {
            "click_count": 0,
            "clicks": [],
            "icis_ms": [],
            "mean_ici_ms": None,
            "median_ici_ms": None,
            "min_ici_ms": None,
            "click_rate_hz": 0.0,
            "buzz_count": 0,
            "waveform_preview": {"times": [], "amplitudes": []},
        }

    eff_hp = min(highpass_hz, sr * 0.35) if sr > 4000 else 0.0
    y_hp = _highpass(y_arr, sr, eff_hp)
    env = _click_envelope(y_arr, sr, highpass_hz)
    med, robust_std, max_env = _click_noise_statistics(env)
    peaks = _click_peak_indices(
        env,
        sr,
        median=med,
        robust_std=robust_std,
        maximum=max_env,
        min_ici_ms=min_ici_ms,
        threshold_sigma=threshold_sigma,
    )

    click_times = peaks / float(sr)
    icis_ms = [round(float((click_times[i] - click_times[i - 1]) * 1000.0), 2) for i in range(1, len(click_times))]

    half_win = max(16, int(sr * 0.001))
    clicks: list[dict[str, Any]] = []
    for idx, pk in enumerate(peaks[:2000]):
        s_i = max(0, int(pk) - half_win)
        e_i = min(len(y_hp), int(pk) + half_win)
        seg = y_hp[s_i:e_i]
        if len(seg) >= 8:
            spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
            peak_freq = float(freqs[int(np.argmax(spec))]) if len(spec) > 0 else 0.0
            spec_sum = float(np.sum(spec)) + 1e-12
            centroid = float(np.sum(freqs * spec) / spec_sum)
        else:
            peak_freq = 0.0
            centroid = 0.0

        ici_prev = icis_ms[idx - 1] if idx > 0 else None
        click_type = (
            "buzz_or_burst"
            if (ici_prev is not None and ici_prev <= buzz_threshold_ms)
            else "echolocation_click"
        )
        clicks.append(
            {
                "id": idx + 1,
                "time_sec": round(float(click_times[idx]), 5),
                "amplitude": round(float(abs(y_hp[pk])), 4),
                "peak_freq_khz": round(peak_freq / 1000.0, 2),
                "centroid_khz": round(centroid / 1000.0, 2),
                "ici_ms": ici_prev,
                "type": click_type,
            }
        )

    duration = len(y_arr) / float(sr)
    buzz_count = sum(1 for v in icis_ms if v <= buzz_threshold_ms)

    max_pts = 1400
    step = max(1, len(y_hp) // max_pts)
    w_vals = y_hp[::step]
    w_times = np.linspace(0.0, duration, num=len(w_vals))

    return {
        "click_count": int(len(peaks)),
        "clicks": clicks,
        "icis_ms": icis_ms,
        "mean_ici_ms": round(float(np.mean(icis_ms)), 2) if icis_ms else None,
        "median_ici_ms": round(float(np.median(icis_ms)), 2) if icis_ms else None,
        "min_ici_ms": round(float(np.min(icis_ms)), 2) if icis_ms else None,
        "click_rate_hz": round(float(len(peaks) / max(1e-6, duration)), 2),
        "buzz_count": int(buzz_count),
        "highpass_hz": round(eff_hp, 1),
        "waveform_preview": {
            "times": [round(float(t), 4) for t in w_times],
            "amplitudes": [round(float(a), 5) for a in w_vals],
        },
    }


def _classify_whistle_shape(valid_hz: np.ndarray) -> tuple[str, int]:
    """Classify ROCCA-style whistle contour shape and count slope inflection points."""
    if len(valid_hz) < 4:
        return "Short/Fragment", 0

    diffs = np.diff(valid_hz)
    # Ignore tiny jitter < 40 Hz
    signs = np.sign(np.where(np.abs(diffs) < 40.0, 0.0, diffs))
    nonzero = signs[signs != 0]
    inflections = int(np.sum(np.diff(nonzero) != 0)) if len(nonzero) >= 2 else 0

    delta = float(valid_hz[-1] - valid_hz[0])
    freq_range = float(np.max(valid_hz) - np.min(valid_hz))
    if freq_range < 250.0:
        return "Flat/Constant", inflections
    if inflections == 0:
        return ("Upsweep" if delta > 0 else "Downsweep"), inflections
    if inflections == 1:
        mid = float(np.mean(valid_hz[len(valid_hz) // 3 : (2 * len(valid_hz)) // 3]))
        ends = 0.5 * float(valid_hz[0] + valid_hz[-1])
        return ("Concave (U-Shape)" if mid < ends else "Convex (Inverted-U)"), inflections
    return "Modulated/Sine", inflections


def extract_whistle_contours(
    y: np.ndarray,
    sr: int,
    fmin_hz: float = 2000.0,
    fmax_hz: float = 30000.0,
    snr_percentile: float = 82.0,
    min_whistle_ms: float = 80.0,
) -> dict[str, Any]:
    """
    Extract tonal dolphin signature whistle contours via high-res STFT ridge tracking
    and compute ROCCA-style whistle metrics (min/max/start/end freq, inflections, sweep shape).
    """
    y_arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    if sr <= 0 or len(y_arr) < 64:
        return {
            "whistle_count": 0,
            "whistles": [],
            "fmin_hz": float(fmin_hz),
            "fmax_hz": float(fmax_hz),
            "snr_percentile": float(snr_percentile),
        }

    nyq = sr / 2.0
    eff_fmax = min(fmax_hz, nyq)
    eff_fmin = min(fmin_hz, eff_fmax * 0.4)

    n_fft = 2048 if sr >= 32000 else 1024
    # Adapt hop length cleanly on multi-minute files so STFT stays responsive
    base_hop = max(64, int(sr * 0.005))
    hop = max(base_hop, len(y_arr) // 16000)
    D = np.abs(librosa.stft(y_arr, n_fft=n_fft, hop_length=hop, window="hann"))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(D.shape[1]), sr=sr, hop_length=hop)

    band_mask = (freqs >= eff_fmin) & (freqs <= eff_fmax)
    if not np.any(band_mask):
        band_mask = np.ones_like(freqs, dtype=bool)

    band_freqs = freqs[band_mask]
    band_spec = D[band_mask, :]
    if band_spec.size == 0:
        return {"whistle_count": 0, "whistles": [], "contour": {"times": [], "hz": []}, "spectrogram": {"times": [], "freqs": [], "z": []}}

    peak_idx = np.argmax(band_spec, axis=0)
    peak_energy = np.max(band_spec, axis=0)
    frame_median = np.median(band_spec, axis=0)
    global_noise = float(np.median(band_spec)) + 1e-9
    snr_ratio = max(2.5, (snr_percentile - 40.0) * 0.15)
    raw_hz = band_freqs[peak_idx]
    smoothed_hz = medfilt(raw_hz, kernel_size=5)

    active = (peak_energy >= frame_median * snr_ratio) & (peak_energy >= global_noise * snr_ratio)

    # Group contiguous active frames into whistle events
    whistles: list[dict[str, Any]] = []
    contour_masked = np.where(active, smoothed_hz, np.nan)

    in_seg = False
    start_i = 0
    min_frames = max(2, int((min_whistle_ms / 1000.0) / (hop / float(sr))))
    for i, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            start_i = i
        elif not flag and in_seg:
            in_seg = False
            if (i - start_i) >= min_frames:
                seg_hz = smoothed_hz[start_i:i]
                shape, infl = _classify_whistle_shape(seg_hz)
                contour_seg = np.interp(
                    np.linspace(0.0, 1.0, 16),
                    np.linspace(0.0, 1.0, len(seg_hz)),
                    seg_hz,
                )
                whistles.append(
                    {
                        "id": len(whistles) + 1,
                        "start_sec": round(float(times[start_i]), 3),
                        "end_sec": round(float(times[i - 1]), 3),
                        "duration_ms": round(float((times[i - 1] - times[start_i]) * 1000.0), 1),
                        "start_freq_hz": round(float(seg_hz[0]), 1),
                        "end_freq_hz": round(float(seg_hz[-1]), 1),
                        "min_freq_hz": round(float(np.min(seg_hz)), 1),
                        "max_freq_hz": round(float(np.max(seg_hz)), 1),
                        "mean_freq_hz": round(float(np.mean(seg_hz)), 1),
                        "freq_range_hz": round(float(np.max(seg_hz) - np.min(seg_hz)), 1),
                        "inflections": infl,
                        "sweep_shape": shape,
                        "contour_hz": [round(float(v), 1) for v in contour_seg],
                    }
                )
    if in_seg and (len(active) - start_i) >= min_frames:
        seg_hz = smoothed_hz[start_i:]
        shape, infl = _classify_whistle_shape(seg_hz)
        contour_seg = np.interp(
            np.linspace(0.0, 1.0, 16),
            np.linspace(0.0, 1.0, len(seg_hz)),
            seg_hz,
        )
        whistles.append(
            {
                "id": len(whistles) + 1,
                "start_sec": round(float(times[start_i]), 3),
                "end_sec": round(float(times[-1]), 3),
                "duration_ms": round(float((times[-1] - times[start_i]) * 1000.0), 1),
                "start_freq_hz": round(float(seg_hz[0]), 1),
                "end_freq_hz": round(float(seg_hz[-1]), 1),
                "min_freq_hz": round(float(np.min(seg_hz)), 1),
                "max_freq_hz": round(float(np.max(seg_hz)), 1),
                "mean_freq_hz": round(float(np.mean(seg_hz)), 1),
                "freq_range_hz": round(float(np.max(seg_hz) - np.min(seg_hz)), 1),
                "inflections": infl,
                "sweep_shape": shape,
                "contour_hz": [round(float(v), 1) for v in contour_seg],
            }
        )

    # Downsample spectrogram + contour for responsive browser heatmap
    t_step = max(1, band_spec.shape[1] // 220)
    f_step = max(1, band_spec.shape[0] // 140)
    spec_ds = librosa.amplitude_to_db(band_spec[::f_step, ::t_step], ref=np.max)
    c_times = [round(float(t), 3) for t in times[::t_step]]
    c_hz = [round(float(v), 1) if np.isfinite(v) else None for v in contour_masked[::t_step]]

    return {
        "whistle_count": len(whistles),
        "whistles": whistles,
        "fmin_hz": round(eff_fmin, 1),
        "fmax_hz": round(eff_fmax, 1),
        "contour": {"times": c_times, "hz": c_hz},
        "spectrogram": {
            "times": c_times,
            "freqs": [round(float(f), 1) for f in band_freqs[::f_step]],
            "z": np.round(spec_ds, 2).tolist(),
        },
    }


def compute_soundscape_indices(y: np.ndarray, sr: int) -> dict[str, Any]:
    """
    Compute ecoacoustic / marine soundscape indices (inspired by scikit-maad):
    - Acoustic Complexity Index (ACI)
    - Temporal Entropy (Ht)
    - Spectral Entropy (Hf)
    - Bioacoustic Index (BI)
    """
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)

    n_fft = 1024
    hop = 512
    S = np.abs(librosa.stft(y_arr, n_fft=n_fft, hop_length=hop)) + 1e-12
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # ACI: sum over time of |S(f, t+1) - S(f, t)| / sum S(f, t)
    if S.shape[1] > 1:
        diff_t = np.abs(np.diff(S, axis=1))
        aci_per_band = np.sum(diff_t, axis=1) / np.sum(S, axis=1)
        aci = float(np.sum(aci_per_band))
    else:
        aci = 0.0

    # Temporal Entropy Ht
    env = np.abs(y_arr) + 1e-12
    env_p = env / np.sum(env)
    ht = float(-np.sum(env_p * np.log2(env_p)) / max(1.0, np.log2(len(env_p))))

    # Spectral Entropy Hf
    mean_spec = np.mean(S, axis=1)
    spec_p = mean_spec / np.sum(mean_spec)
    hf = float(-np.sum(spec_p * np.log2(spec_p)) / max(1.0, np.log2(len(spec_p))))

    # Bioacoustic Index (area under dB curve above min in 2-20 kHz band, adapted to Nyquist)
    hi = min(20000.0, sr * 0.48)
    lo = min(2000.0, hi * 0.25)
    mask = (freqs >= lo) & (freqs <= hi)
    if np.any(mask):
        band_db = librosa.amplitude_to_db(mean_spec[mask], ref=np.max)
        bi = float(np.sum(band_db - np.min(band_db)))
    else:
        bi = 0.0

    return {
        "aci": round(aci, 2),
        "temporal_entropy": round(ht, 4),
        "spectral_entropy": round(hf, 4),
        "bioacoustic_index": round(bi, 2),
    }


def time_expand_audio_b64(y: np.ndarray, sr: int, slowdown_factor: float = 0.2) -> str:
    """
    Create a time-expanded (pitch-shifted down) WAV data URL so ultrasonic dolphin
    whistles and echolocation clicks become clearly audible on standard speakers.
    """
    import soundfile as sf

    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    # Slow down by adjusting playback sample rate metadata clamped to browser-friendly rates
    factor = max(0.05, min(1.0, float(slowdown_factor)))
    playback_sr = max(8000, min(48000, int(round(sr * factor))))
    buf = io.BytesIO()
    sf.write(buf, y_arr, playback_sr, format="WAV")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def build_raven_selection_table(
    clicks: list[dict[str, Any]],
    whistles: list[dict[str, Any]],
    click_low_hz: float = 5000.0,
    sr: int = 48000,
) -> str:
    """Export detections in Cornell Raven Pro / PAMGuard compatible TSV selection table format."""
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
        ]
    )
    sel = 1
    nyq = sr / 2.0
    for w in whistles:
        writer.writerow(
            [
                sel,
                "Spectrogram 1",
                1,
                w["start_sec"],
                w["end_sec"],
                w["min_freq_hz"],
                w["max_freq_hz"],
                f"Whistle:{w['sweep_shape']}",
            ]
        )
        sel += 1

    for c in clicks:
        t0 = max(0.0, round(c["time_sec"] - 0.001, 5))
        t1 = round(c["time_sec"] + 0.001, 5)
        writer.writerow(
            [
                sel,
                "Waveform 1",
                1,
                t0,
                t1,
                round(min(click_low_hz, nyq * 0.5), 1),
                round(nyq, 1),
                f"{c['type']}@{c['peak_freq_khz']}kHz",
            ]
        )
        sel += 1

    return out.getvalue()


def check_external_bioacoustic_backends() -> dict[str, bool]:
    """Detect optional ecosystem packages (BirdNET-Analyzer, OpenSoundscape, scikit-maad)."""
    import importlib.util

    return {
        "birdnet_analyzer": importlib.util.find_spec("birdnet_analyzer") is not None,
        "birdnet": importlib.util.find_spec("birdnet") is not None,
        "opensoundscape": importlib.util.find_spec("opensoundscape") is not None,
        "maad": importlib.util.find_spec("maad") is not None,
    }
