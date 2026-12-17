"""Soundscape diversity indices for passive acoustic monitoring.

All functions are deterministic and depend only on NumPy/SciPy. They follow
the definitions used in the soundscape-ecology literature (Pieretti et al.
2011, Villanueva-Rivera et al. 2011, Kasten et al. 2012, Boelman et al. 2007).

Inputs are mono float arrays in the native sample rate; indices are computed on
the 1-11 kHz band unless the recording's Nyquist frequency is lower.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal


DEFAULT_BANDS_HZ = (1000.0, 2000.0, 11000.0)


def _spectrogram(y: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mono = np.asarray(y, dtype=np.float64)
    if mono.ndim == 2:
        axis = 0 if mono.shape[0] <= 16 and mono.shape[0] < mono.shape[1] else 1
        mono = np.mean(mono, axis=axis)
    mono = mono[np.isfinite(mono)]
    if mono.size < 32 or sample_rate <= 0:
        raise ValueError("Audio slice is too short for a soundscape index.")
    nperseg = int(min(1024, mono.size))
    noverlap = nperseg // 2
    freqs, _times, magnitude = signal.spectrogram(
        mono,
        fs=float(sample_rate),
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="spectrum",
        mode="magnitude",
    )
    return freqs, np.maximum(magnitude, 1e-12), mono


def _band_rows(freqs: np.ndarray, low: float, high: float) -> np.ndarray:
    return (freqs >= low) & (freqs < high)


def acoustic_complexity_index(magnitude: np.ndarray) -> float:
    """ACI: sum of frame-to-frame spectral change normalised by total energy."""
    if magnitude.shape[1] < 2:
        return 0.0
    delta = np.abs(np.diff(magnitude, axis=1)).sum(axis=1)
    total = magnitude.sum(axis=1) + 1e-12
    return float(np.sum(delta / total))


def _band_power(magnitude: np.ndarray, freqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    power = np.mean(magnitude**2, axis=1)
    return freqs, power


def _band_power_shares(
    freqs: np.ndarray, magnitude: np.ndarray, low_hz: float, high_hz: float, bin_hz: float
) -> np.ndarray:
    """Return the fraction of spectral power in each 1 kHz band."""
    _, power = _band_power(magnitude, freqs)
    edges = np.arange(low_hz, high_hz + bin_hz, bin_hz)
    shares = []
    for start, end in zip(edges[:-1], edges[1:]):
        rows = _band_rows(freqs, start, end)
        if not rows.any():
            continue
        shares.append(float(np.sum(power[rows])))
    values = np.asarray(shares, dtype=np.float64)
    total = float(values.sum())
    if values.size < 2 or total <= 0:
        return np.asarray([], dtype=np.float64)
    return values / total


def acoustic_diversity_index(
    freqs: np.ndarray, magnitude: np.ndarray, *, low_hz: float = 1000.0, high_hz: float = 11000.0,
    bin_hz: float = 1000.0,
) -> float:
    """ADI: Shannon evenness of the spectral power share of each 1 kHz band.

    Shares are computed from linear power, so the value does not depend on an
    absolute dB reference or on the recording gain.
    """
    proportions = _band_power_shares(freqs, magnitude, low_hz, high_hz, bin_hz)
    if proportions.size < 2:
        return 0.0
    entropy = -np.sum(proportions * np.log(proportions + 1e-18))
    return float(np.clip(entropy / np.log(proportions.size), 0.0, 1.0))


def acoustic_evenness_index(
    freqs: np.ndarray, magnitude: np.ndarray, *, low_hz: float = 1000.0, high_hz: float = 11000.0,
    bin_hz: float = 1000.0,
) -> float:
    """AEI: Gini evenness of the spectral power share of each 1 kHz band."""
    values = np.sort(_band_power_shares(freqs, magnitude, low_hz, high_hz, bin_hz))
    count = values.size
    if count < 2 or values.sum() <= 0:
        return 0.0
    index = np.arange(1, count + 1)
    gini = (np.sum((2 * index - count - 1) * values)) / (count * values.sum())
    return float(np.clip(1.0 - gini, 0.0, 1.0))


def bioacoustic_index(
    freqs: np.ndarray, magnitude: np.ndarray, *, low_hz: float = 2000.0, high_hz: float = 11000.0
) -> float:
    """BIO: area under the mean spectrum above its minimum level (dB)."""
    rows = _band_rows(freqs, low_hz, high_hz)
    if not rows.any():
        return 0.0
    mean_db = 20.0 * np.log10(np.mean(magnitude[rows], axis=1) + 1e-18)
    baseline = float(np.min(mean_db))
    return float(np.sum(np.maximum(0.0, mean_db - baseline)))


def normalized_difference_soundscape_index(
    freqs: np.ndarray, magnitude: np.ndarray, *, low_hz: float = 1000.0, high_hz: float = 2000.0,
    bio_low_hz: float = 2000.0, bio_high_hz: float = 11000.0,
) -> float:
    """NDSI: (biophony - anthrophony) / (biophony + anthrophony) in power."""
    _, power = _band_power(magnitude, freqs)
    anthro = _band_rows(freqs, low_hz, high_hz)
    bio = _band_rows(freqs, bio_low_hz, bio_high_hz)
    if not anthro.any() or not bio.any():
        return 0.0
    anthro_power = float(np.mean(power[anthro]))
    bio_power = float(np.mean(power[bio]))
    total = anthro_power + bio_power
    return float((bio_power - anthro_power) / total) if total > 0 else 0.0


def compute_indices(
    y: np.ndarray, sample_rate: int, *, settings: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return ACI, ADI, AEI, BIO and NDSI plus the analysis parameters."""
    freqs, magnitude, mono = _spectrogram(y, sample_rate)
    nyquist = sample_rate / 2.0
    high = min(11000.0, nyquist * 0.95)
    low = min(1000.0, high * 0.1)
    band_power_hz = high - low
    if band_power_hz <= 0:
        raise ValueError("Recording sample rate is too low for soundscape indices.")
    if float(np.ptp(mono)) < 1e-12:
        return {
            "aci": 0.0,
            "adi": 0.0,
            "aei": 0.0,
            "bio": 0.0,
            "ndsi": 0.0,
            "band_hz": [round(low, 1), round(high, 1)],
            "duration_sec": round(mono.size / float(sample_rate), 4),
            "sample_rate": int(sample_rate),
            "nperseg": int(min(1024, mono.size)),
            "settings": dict(settings or {}),
        }
    return {
        "aci": round(acoustic_complexity_index(magnitude), 6),
        "adi": round(acoustic_diversity_index(freqs, magnitude, low_hz=low, high_hz=high), 6),
        "aei": round(acoustic_evenness_index(freqs, magnitude, low_hz=low, high_hz=high), 6),
        "bio": round(bioacoustic_index(freqs, magnitude, low_hz=max(2000.0, low), high_hz=high), 6),
        "ndsi": round(
            normalized_difference_soundscape_index(
                freqs, magnitude,
                low_hz=low, high_hz=min(2000.0, high),
                bio_low_hz=min(2000.0, high), bio_high_hz=high,
            ),
            6,
        ),
        "band_hz": [round(low, 1), round(high, 1)],
        "duration_sec": round(mono.size / float(sample_rate), 4),
        "sample_rate": int(sample_rate),
        "nperseg": int(min(1024, mono.size)),
        "settings": dict(settings or {}),
    }
