from __future__ import annotations

import numpy as np


DECIDECADE_BANDS = (
    (25.0, 31.5), (31.5, 40.0), (40.0, 50.0), (50.0, 63.0),
    (63.0, 80.0), (80.0, 100.0), (100.0, 125.0),
    (125.0, 160.0), (160.0, 200.0), (200.0, 250.0),
    (250.0, 315.0), (315.0, 400.0), (400.0, 500.0),
    (500.0, 630.0), (630.0, 800.0), (800.0, 1000.0),
    (1000.0, 1250.0), (1250.0, 1600.0), (1600.0, 2000.0),
    (2000.0, 2500.0), (2500.0, 3150.0), (3150.0, 4000.0),
    (4000.0, 5000.0), (5000.0, 6300.0), (6300.0, 8000.0),
    (8000.0, 10000.0), (10000.0, 12500.0), (12500.0, 16000.0),
    (16000.0, 20000.0),
)


def compute_decidecade_bands(psd_db: np.ndarray, freqs: np.ndarray,
                             calibrated: bool = False) -> dict:
    psd_db = np.asarray(psd_db, dtype=np.float64)
    freqs = np.asarray(freqs, dtype=np.float64)
    if psd_db.ndim != 1 or freqs.ndim != 1 or psd_db.shape != freqs.shape:
        raise ValueError("PSD and frequency arrays must be matching one-dimensional arrays.")
    if len(freqs) < 2 or not np.all(np.isfinite(psd_db)) or not np.all(np.isfinite(freqs)):
        raise ValueError("PSD and frequency arrays must contain at least two finite values.")
    if np.any(np.diff(freqs) <= 0):
        raise ValueError("Frequencies must be strictly increasing.")

    psd = np.power(10.0, psd_db / 10.0)
    df = float(np.median(np.diff(freqs)))

    def band_level(mask: np.ndarray) -> float | None:
        if not np.any(mask):
            return None
        power = float(np.sum(psd[mask]) * df)
        return float(10.0 * np.log10(max(power, 1e-30)))

    bands = []
    for low, high in DECIDECADE_BANDS:
        mask = (freqs >= low) & (freqs < high)
        level = band_level(mask)
        bands.append({"low_hz": low, "high_hz": high, "level_db": level})
    broadband = float(10.0 * np.log10(max(float(np.sum(psd) * df), 1e-30)))
    percentiles = {
        f"L{p}": float(np.percentile(psd_db, p)) for p in (5, 50, 95)
    }
    return {"broadband_db": broadband, "percentiles": percentiles,
            "bands": bands, "calibrated": calibrated}
