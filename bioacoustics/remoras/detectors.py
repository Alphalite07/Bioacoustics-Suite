from __future__ import annotations

import numpy as np
from scipy import signal


def detect_impulses(y: np.ndarray, sr: int, low_hz: float = 5000.0,
                    high_hz: float | None = None, threshold_sigma: float = 6.0) -> dict:
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        axis = 0 if y.shape[0] <= 16 and y.shape[0] < y.shape[1] else 1
        y = np.mean(y, axis=axis)
    if sr <= 0 or y.ndim != 1 or len(y) < 64 or not np.all(np.isfinite(y)):
        raise ValueError("Audio must be a finite mono signal with at least 64 samples.")
    nyquist = sr / 2.0
    low_hz = float(low_hz)
    high_hz = min(nyquist * 0.95, nyquist if high_hz is None else float(high_hz))
    if not np.isfinite(low_hz) or not np.isfinite(high_hz) or low_hz <= 0 or low_hz >= high_hz:
        raise ValueError("Bandpass cutoffs must satisfy 0 < low_hz < high_hz < Nyquist.")
    if not np.isfinite(threshold_sigma) or threshold_sigma <= 0:
        raise ValueError("threshold_sigma must be a finite positive value.")
    sos = signal.butter(4, [low_hz / nyquist, high_hz / nyquist],
                        btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, y)
    analytic = np.abs(signal.hilbert(filtered))
    threshold = np.mean(analytic) + threshold_sigma * np.std(analytic)
    peaks, properties = signal.find_peaks(analytic, height=threshold, distance=max(1, int(sr * 0.0002)))
    click_times = peaks.astype(np.float64) / sr
    ici = np.diff(click_times)
    detections = []
    for time_sec, peak in zip(click_times, peaks):
        begin = max(0, int(peak) - 128)
        end = min(len(filtered), int(peak) + 129)
        segment = filtered[begin:end]
        spectrum = np.abs(np.fft.rfft(segment - np.mean(segment), n=max(256, len(segment))))
        frequencies = np.fft.rfftfreq(max(256, len(segment)), d=1.0 / sr)
        peak_frequency = float(frequencies[int(np.argmax(spectrum))]) if len(spectrum) else None
        detections.append({
            "time_sec": float(time_sec),
            "received_level_db": float(20.0 * np.log10(max(analytic[peak], 1e-12))),
            "peak_frequency_hz": peak_frequency,
        })
    return {"detections": detections,
            "ici_sec": ici.tolist(), "click_density_per_sec": float(len(peaks) / (len(y) / sr))}
