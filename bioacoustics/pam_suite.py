"""Unified PAM analytics: hydrophone SPL calibration, baleen detector, DTW whistle clustering, TDOA bearing, actograms, and Raven/APLOSE importers."""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import datetime, timezone
from typing import Any, Optional

import librosa
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.distance import squareform

from .dolphin import compute_soundscape_indices


def calibrate_spl_db(
    y: np.ndarray,
    sr: int,
    sensitivity_dbv: float = -165.0,
    preamp_gain_db: float = 0.0,
    v_peak: float = 1.0,
) -> dict[str, Any]:
    """Convert normalized waveform [-1, 1] to calibrated physical SPL (dB re 1 uPa)."""
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    y_arr = y_arr[np.isfinite(y_arr)]
    if y_arr.size == 0:
        return {
            "dbfs_rms": -120.0,
            "spl_rms_db": 0.0,
            "spl_peak_db": 0.0,
            "sel_db": 0.0,
            "sensitivity_dbv": float(sensitivity_dbv),
            "preamp_gain_db": float(preamp_gain_db),
        }

    v_sig = y_arr * float(v_peak)
    v_rms = float(np.sqrt(np.mean(v_sig**2)))
    v_max = float(np.max(np.abs(v_sig)))

    dbfs_rms = 20.0 * math.log10(max(float(np.sqrt(np.mean(y_arr**2))), 1e-12))
    dbv_rms = 20.0 * math.log10(max(v_rms, 1e-12))
    dbv_peak = 20.0 * math.log10(max(v_max, 1e-12))

    offset = float(sensitivity_dbv) + float(preamp_gain_db)
    spl_rms = dbv_rms - offset
    spl_peak = dbv_peak - offset
    dur = max(1e-6, len(y_arr) / float(max(1, sr)))
    sel = spl_rms + 10.0 * math.log10(dur)

    return {
        "dbfs_rms": round(dbfs_rms, 2),
        "spl_rms_db": round(spl_rms, 2),
        "spl_peak_db": round(spl_peak, 2),
        "sel_db": round(sel, 2),
        "sensitivity_dbv": float(sensitivity_dbv),
        "preamp_gain_db": float(preamp_gain_db),
    }


def detect_baleen_moans(
    y: np.ndarray,
    sr: int,
    fmin_hz: float = 15.0,
    fmax_hz: float = 600.0,
    min_dur_ms: float = 250.0,
    snr_db: float = 6.0,
) -> dict[str, Any]:
    """Detect low-frequency mysticete moans, 20 Hz fin pulses, and pinniped calls."""
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    if len(y_arr) < 128:
        return {"moan_count": 0, "moans": [], "fmin_hz": fmin_hz, "fmax_hz": fmax_hz}

    nyq = sr * 0.5
    lo = max(5.0, min(float(fmin_hz), nyq * 0.4))
    hi = min(float(fmax_hz), nyq * 0.92)
    if hi <= lo + 10.0:
        hi = min(nyq * 0.92, lo + 200.0)

    if len(y_arr) > 27 and 0.0 < lo < hi < nyq * 0.98:
        sos = butter(4, [lo / nyq, hi / nyq], btype="band", analog=False, output="sos")
        y_filt = sosfiltfilt(sos, y_arr).astype(np.float32)
        if not np.isfinite(y_filt).all():
            y_filt = y_arr
    else:
        y_filt = y_arr

    n_fft = min(4096 if sr >= 8000 else 1024, max(256, len(y_filt)))
    hop = max(64, n_fft // 4)
    D = np.abs(librosa.stft(y_filt, n_fft=n_fft, hop_length=hop, window="hann"))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(D.shape[1]), sr=sr, hop_length=hop)

    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        mask = np.ones_like(freqs, dtype=bool)
    band_freqs = freqs[mask]
    band_spec = D[mask, :]

    frame_power = np.max(band_spec, axis=0)
    noise_floor = float(np.median(frame_power)) + 1e-9
    frame_snr_db = 20.0 * np.log10(np.maximum(frame_power, 1e-9) / noise_floor)
    active = frame_snr_db >= float(snr_db)

    min_frames = max(2, int((min_dur_ms / 1000.0) / (hop / float(sr))))
    moans: list[dict[str, Any]] = []
    in_seg = False
    s_i = 0

    def _emit(start_idx: int, end_idx: int) -> None:
        if end_idx - start_idx < min_frames:
            return
        seg_spec = band_spec[:, start_idx:end_idx]
        mean_profile = np.mean(seg_spec, axis=1)
        peak_f = float(band_freqs[int(np.argmax(mean_profile))])
        t0 = float(times[start_idx])
        t1 = float(times[end_idx - 1])
        peak_snr = float(np.max(frame_snr_db[start_idx:end_idx]))
        # Estimate sweep or pulse type
        peak_per_frame = band_freqs[np.argmax(seg_spec, axis=0)]
        delta_hz = float(peak_per_frame[-1] - peak_per_frame[0]) if len(peak_per_frame) > 1 else 0.0
        if peak_f <= 40.0 and (t1 - t0) <= 1.2:
            ctype = "20Hz_Fin_Pulse"
        elif delta_hz > 25.0:
            ctype = "RightWhale_Upcall"
        elif delta_hz < -25.0:
            ctype = "Mysticete_Downsweep"
        else:
            ctype = "LowFreq_Moan"

        moans.append(
            {
                "id": len(moans) + 1,
                "start_sec": round(t0, 3),
                "end_sec": round(t1, 3),
                "duration_ms": round((t1 - t0) * 1000.0, 1),
                "min_freq_hz": round(float(np.min(peak_per_frame)), 1),
                "max_freq_hz": round(float(np.max(peak_per_frame)), 1),
                "peak_freq_hz": round(peak_f, 1),
                "snr_db": round(peak_snr, 2),
                "call_type": ctype,
            }
        )

    for idx, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            s_i = idx
        elif not flag and in_seg:
            in_seg = False
            _emit(s_i, idx)
    if in_seg:
        _emit(s_i, len(active))

    return {
        "moan_count": len(moans),
        "moans": moans,
        "fmin_hz": round(lo, 1),
        "fmax_hz": round(hi, 1),
    }


def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Classic O(N*M) Dynamic Time Warping distance normalized by path length."""
    n, m = len(a), len(b)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(float(a[i - 1]) - float(b[j - 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / (n + m))


def cluster_signature_whistles(
    whistles: list[dict[str, Any]], distance_thresh: float = 0.45
) -> dict[str, Any]:
    """
    Cluster dolphin signature whistles by time-normalized DTW contour similarity.
    Each whistle gets a `cluster_id` (1..K) grouping repeated individual signature contours.
    """
    if not whistles:
        return {"num_clusters": 0, "whistles": [], "clusters": []}

    if len(whistles) == 1:
        w = {**whistles[0], "cluster_id": 1}
        return {
            "num_clusters": 1,
            "whistles": [w],
            "clusters": [
                {
                    "cluster_id": 1,
                    "count": 1,
                    "dominant_shape": w.get("sweep_shape", "Unknown"),
                    "mean_freq_hz": w.get("mean_freq_hz", 0.0),
                }
            ],
        }

    vectors: list[np.ndarray] = []
    for w in whistles:
        pts = w.get("contour_hz")
        if pts and len(pts) >= 3:
            arr = np.asarray(pts, dtype=np.float64)
        else:
            arr = np.array(
                [
                    w.get("start_freq_hz", 5000.0),
                    w.get("mean_freq_hz", 5000.0),
                    w.get("end_freq_hz", 5000.0),
                ],
                dtype=np.float64,
            )
        # Resample to 16 points & z-normalize for shape-based comparison
        x_old = np.linspace(0.0, 1.0, len(arr))
        x_new = np.linspace(0.0, 1.0, 16)
        resamp = np.interp(x_new, x_old, arr)
        std = float(np.std(resamp))
        normed = (resamp - float(np.mean(resamp))) / max(std, 200.0)
        vectors.append(normed)

    n = len(vectors)
    dist_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = _dtw_distance(vectors[i], vectors[j])
            dist_mat[i, j] = d
            dist_mat[j, i] = d

    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=float(distance_thresh), criterion="distance")

    enriched: list[dict[str, Any]] = []
    cluster_groups: dict[int, list[dict[str, Any]]] = {}
    for w, cid in zip(whistles, labels):
        cid_int = int(cid)
        item = {**w, "cluster_id": cid_int}
        enriched.append(item)
        cluster_groups.setdefault(cid_int, []).append(item)

    summaries = []
    for cid in sorted(cluster_groups.keys()):
        grp = cluster_groups[cid]
        shapes = [g.get("sweep_shape", "Unknown") for g in grp]
        dom_shape = max(set(shapes), key=shapes.count)
        summaries.append(
            {
                "cluster_id": cid,
                "count": len(grp),
                "dominant_shape": dom_shape,
                "mean_freq_hz": round(float(np.mean([g.get("mean_freq_hz", 0.0) for g in grp])), 1),
            }
        )

    return {
        "num_clusters": len(summaries),
        "whistles": enriched,
        "clusters": summaries,
    }


def estimate_tdoa_bearing(
    y_multi: np.ndarray,
    sr: int,
    mic_spacing_m: float = 0.5,
    speed_of_sound_mps: float = 1500.0,
) -> dict[str, Any]:
    """
    Estimate Time Difference of Arrival (TDOA) and acoustic bearing (azimuth deg)
    from a 2+ channel hydrophone/mic recording using GCC-PHAT.
    """
    arr = np.asarray(y_multi, dtype=np.float64)
    if arr.ndim == 1:
        return {
            "stereo_available": False,
            "channels": 1,
            "tdoa_ms": 0.0,
            "bearing_deg": 0.0,
            "confidence": 0.0,
            "note": "Mono recording provided; upload a 2+ channel recording for TDOA bearing.",
        }
    # Normalize shape to (channels, samples)
    if arr.shape[0] > arr.shape[1] and arr.shape[1] <= 16:
        arr = arr.T
    if arr.shape[0] < 2:
        return {
            "stereo_available": False,
            "channels": int(arr.shape[0]),
            "tdoa_ms": 0.0,
            "bearing_deg": 0.0,
            "confidence": 0.0,
            "note": "Need at least 2 channels for TDOA.",
        }

    ch0 = np.nan_to_num(arr[0], nan=0.0, posinf=0.0, neginf=0.0)
    ch1 = np.nan_to_num(arr[1], nan=0.0, posinf=0.0, neginf=0.0)
    ch0 = ch0 - np.mean(ch0)
    ch1 = ch1 - np.mean(ch1)
    n = len(ch0)
    if n < 2 or sr <= 0 or float(np.max(np.abs(ch0))) < 1e-12 or float(np.max(np.abs(ch1))) < 1e-12:
        return {
            "stereo_available": True,
            "channels": int(arr.shape[0]),
            "tdoa_ms": 0.0,
            "bearing_deg": 0.0,
            "confidence": 0.0,
            "mic_spacing_m": float(mic_spacing_m),
            "speed_of_sound_mps": float(speed_of_sound_mps),
        }
    n_fft = 1 << (2 * n - 1).bit_length()
    n_fft = min(n_fft, 1 << 19)

    S0 = np.fft.rfft(ch0, n=n_fft)
    S1 = np.fft.rfft(ch1, n=n_fft)
    R = S0 * np.conj(S1)
    R_phat = R / (np.abs(R) + 1e-12)
    cc = np.fft.irfft(R_phat, n=n_fft)

    max_tau = float(mic_spacing_m) / max(1.0, float(speed_of_sound_mps))
    max_shift = min(n_fft // 2, max(1, int(math.ceil(max_tau * sr)) + 2))

    cc_shifted = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    lags = np.arange(-max_shift, max_shift + 1)
    peak_idx = int(np.argmax(cc_shifted))
    best_lag = int(lags[peak_idx])
    tdoa_sec = best_lag / float(sr)

    ratio = max(-1.0, min(1.0, (tdoa_sec * float(speed_of_sound_mps)) / max(1e-4, float(mic_spacing_m))))
    bearing_deg = math.degrees(math.asin(ratio))
    med_cc = float(np.median(np.abs(cc_shifted))) + 1e-9
    conf = max(0.0, min(1.0, round(float(cc_shifted[peak_idx]) / (med_cc * 10.0), 3)))

    return {
        "stereo_available": True,
        "channels": int(arr.shape[0]),
        "tdoa_ms": round(tdoa_sec * 1000.0, 4),
        "bearing_deg": round(bearing_deg, 2),
        "confidence": conf,
        "mic_spacing_m": float(mic_spacing_m),
        "speed_of_sound_mps": float(speed_of_sound_mps),
    }


def compute_extended_soundscape_indices(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute ecoacoustic indices: ACI, Ht, Hf, BI, plus NDSI, ADI, and AEI."""
    base = compute_soundscape_indices(y, sr)
    y_arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    if sr <= 0 or len(y_arr) < 32 or float(np.ptp(y_arr)) < 1e-12:
        return {**base, "ndsi": 0.0, "adi": 0.0, "aei": 0.0}

    n_fft = min(1024, max(32, 1 << (len(y_arr).bit_length() - 1)))
    S = np.abs(librosa.stft(y_arr, n_fft=n_fft, hop_length=max(1, n_fft // 2))) + 1e-12
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    psd = np.mean(S**2, axis=1)

    nyq = sr * 0.5
    anthro_mask = (freqs >= min(500.0, nyq * 0.1)) & (freqs <= min(2000.0, nyq * 0.45))
    bio_mask = (freqs > min(2000.0, nyq * 0.45)) & (freqs <= min(11000.0, nyq * 0.98))
    anthro = float(np.sum(psd[anthro_mask])) if np.any(anthro_mask) else 1e-9
    bio = float(np.sum(psd[bio_mask])) if np.any(bio_mask) else 1e-9
    ndsi = (bio - anthro) / max(bio + anthro, 1e-12)

    # ADI / AEI across 10 frequency bands up to Nyquist
    n_bands = 10
    edges = np.linspace(0.0, nyq, n_bands + 1)
    band_props = []
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    for b_idx in range(n_bands):
        m = (freqs >= edges[b_idx]) & (freqs <= edges[b_idx + 1])
        if np.any(m):
            prop = float(np.mean(S_db[m, :] > -50.0))
        else:
            prop = 0.0
        band_props.append(prop)
    arr_p = np.asarray(band_props, dtype=np.float64)
    p_sum = float(np.sum(arr_p))
    if p_sum > 0:
        p_norm = arr_p / p_sum
        nz = p_norm[p_norm > 0]
        adi = float(-np.sum(nz * np.log(nz)))
        # Gini index for AEI
        sorted_p = np.sort(arr_p)
        idx_arr = np.arange(1, n_bands + 1)
        aei = float(
            np.sum((2 * idx_arr - n_bands - 1) * sorted_p) / (n_bands * p_sum)
        )
    else:
        adi, aei = 0.0, 0.0

    return {
        **base,
        "ndsi": round(ndsi, 4),
        "adi": round(adi, 4),
        "aei": round(max(0.0, min(1.0, aei)), 4),
    }


def parse_recording_timestamp(
    filename: str, fallback_dt: Optional[datetime] = None
) -> Optional[datetime]:
    """Parse Wildlife Acoustics / AudioMoth / SoundTrap timestamps from filenames."""
    base = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    patterns = [
        (r"(\d{8})[_T-](\d{6})", "%Y%m%d%H%M%S"),
        (r"(\d{4}-\d{2}-\d{2})[_T-](\d{2}[-:]\d{2}[-:]\d{2})", "%Y-%m-%d%H%M%S"),
        (r"(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})", "%y%m%d%H%M%S"),
    ]
    for pat, fmt in patterns:
        m = re.search(pat, base)
        if m:
            raw = "".join(m.groups()).replace("-", "").replace(":", "")
            try:
                return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return fallback_dt


def _lunar_illumination(dt: datetime) -> float:
    ref_new_moon = datetime(2000, 1, 6, 18, 14, tzinfo=timezone.utc)
    days = (dt.astimezone(timezone.utc) - ref_new_moon).total_seconds() / 86400.0
    cycle = 29.53058867
    phase = (days % cycle) / cycle
    return round(0.5 * (1.0 - math.cos(2.0 * math.pi * phase)), 3)


def compute_diel_actogram(records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Build a 24-hour x Date diel activity matrix and lunar illumination summary
    from recording metadata records ({filename, count/activity, optional timestamp_iso}).
    """
    dates_set: set[str] = set()
    grid_map: dict[tuple[str, int], float] = {}
    day_total = 0.0
    night_total = 0.0
    lunar_vals: list[float] = []

    for idx, rec in enumerate(records):
        fname = str(rec.get("filename", f"rec_{idx}.wav"))
        val = float(rec.get("value", 1.0))
        ts_iso = rec.get("timestamp_iso")
        dt: Optional[datetime] = None
        if ts_iso:
            try:
                dt = datetime.fromisoformat(ts_iso)
            except ValueError:
                dt = None
        if dt is None:
            dt = parse_recording_timestamp(fname)
        if dt is None:
            # Spread sequentially across hours if filename has no timestamp
            dt = datetime(2026, 1, 1, idx % 24, 0, tzinfo=timezone.utc)

        day_str = dt.strftime("%Y-%m-%d")
        hour = int(dt.hour)
        dates_set.add(day_str)
        grid_map[(day_str, hour)] = grid_map.get((day_str, hour), 0.0) + val
        if 6 <= hour < 18:
            day_total += val
        else:
            night_total += val
        lunar_vals.append(_lunar_illumination(dt))

    dates = sorted(dates_set)
    hours = list(range(24))
    matrix = [[round(grid_map.get((d, h), 0.0), 2) for h in hours] for d in dates]

    return {
        "dates": dates,
        "hours": hours,
        "matrix": matrix,
        "daytime_total": round(day_total, 2),
        "nighttime_total": round(night_total, 2),
        "mean_lunar_illumination": round(float(np.mean(lunar_vals)), 3) if lunar_vals else 0.0,
    }


def parse_raven_selection_table(
    text: str,
    default_filename: str = "recording.wav",
    campaign: str = "default_campaign",
    dataset: str = "raven_import",
) -> list[dict[str, Any]]:
    """Parse a Cornell Raven Pro TSV/TXT selection table into APLOSE annotation payloads."""
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    rows: list[dict[str, Any]] = []
    for row in reader:
        try:
            t0 = float(row.get("Begin Time (s)") or row.get("Begin Time") or 0.0)
            t1 = float(row.get("End Time (s)") or row.get("End Time") or t0 + 0.1)
            f0 = float(row.get("Low Freq (Hz)") or row.get("Low Freq") or 0.0)
            f1 = float(row.get("High Freq (Hz)") or row.get("High Freq") or 20000.0)
        except ValueError:
            continue
        label = (
            row.get("Annotation")
            or row.get("Species")
            or row.get("Call Type")
            or row.get("Notes")
            or "unlabeled"
        ).strip()
        status = (row.get("Status") or "pending").strip().lower()
        if status not in ("pending", "accepted", "rejected"):
            status = "pending"
        rows.append(
            {
                "campaign": campaign,
                "dataset": dataset,
                "filename": (row.get("Begin File") or default_filename).strip(),
                "start_time": t0,
                "end_time": t1,
                "min_freq": f0,
                "max_freq": f1,
                "label": label or "unlabeled",
                "annotation_type": "strong",
                "annotator": "raven_import",
                "phase": "annotation",
                "confidence": 5,
                "status": status,
                "comment": "Imported from Raven Pro TSV",
            }
        )
    return rows


def parse_aplose_csv(text: str, campaign: str = "default_campaign") -> list[dict[str, Any]]:
    """Parse an OSmOSE APLOSE CSV export back into annotation payloads."""
    reader = csv.DictReader(io.StringIO(text))
    rows: list[dict[str, Any]] = []
    for row in reader:
        if not row.get("label"):
            continue
        rows.append(
            {
                "campaign": campaign,
                "dataset": row.get("dataset") or "aplose_import",
                "filename": row.get("filename") or "recording.wav",
                "start_time": float(row.get("start_time") or 0.0),
                "end_time": float(row.get("end_time") or 0.1),
                "min_freq": float(row.get("min_freq") or 0.0),
                "max_freq": float(row.get("max_freq") or 20000.0),
                "label": row["label"].strip(),
                "annotation_type": row.get("annotation_type") or "strong",
                "annotator": row.get("annotator") or "csv_import",
                "phase": row.get("phase") or "annotation",
                "confidence": int(float(row.get("confidence") or 5)),
                "status": row.get("status") or "pending",
                "comment": row.get("comment") or "",
            }
        )
    return rows


def compute_inter_annotator_agreement(annotations: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Cohen's Kappa and mean time-frequency IoU across annotators in a campaign."""
    annotators = sorted({a.get("annotator", "researcher") for a in annotations})
    if len(annotators) < 2:
        return {
            "annotators": annotators,
            "pair_count": 0,
            "cohens_kappa": None,
            "mean_iou": None,
            "note": "Need at least 2 distinct annotators to compute agreement.",
        }

    a1, a2 = annotators[0], annotators[1]
    list1 = [a for a in annotations if a.get("annotator") == a1]
    list2 = [a for a in annotations if a.get("annotator") == a2]

    ious: list[float] = []
    labels1: list[str] = []
    labels2: list[str] = []

    for b1 in list1:
        best_iou = 0.0
        best_b2: Optional[dict[str, Any]] = None
        for b2 in list2:
            if b1.get("filename") != b2.get("filename"):
                continue
            inter_t = max(0.0, min(b1["end_time"], b2["end_time"]) - max(b1["start_time"], b2["start_time"]))
            inter_f = max(0.0, min(b1["max_freq"], b2["max_freq"]) - max(b1["min_freq"], b2["min_freq"]))
            inter_area = inter_t * inter_f
            if inter_area <= 0:
                continue
            area1 = max(1e-9, (b1["end_time"] - b1["start_time"]) * max(1.0, b1["max_freq"] - b1["min_freq"]))
            area2 = max(1e-9, (b2["end_time"] - b2["start_time"]) * max(1.0, b2["max_freq"] - b2["min_freq"]))
            iou = inter_area / max(1e-9, area1 + area2 - inter_area)
            if iou > best_iou:
                best_iou = iou
                best_b2 = b2
        if best_b2 is not None and best_iou >= 0.1:
            ious.append(best_iou)
            labels1.append(b1.get("label", ""))
            labels2.append(best_b2.get("label", ""))

    if not labels1:
        return {
            "annotators": annotators,
            "pair_count": 0,
            "cohens_kappa": None,
            "mean_iou": 0.0,
            "note": f"No overlapping boxes found between {a1} and {a2}.",
        }

    n = len(labels1)
    po = sum(1 for x, y in zip(labels1, labels2) if x == y) / float(n)
    vocab = sorted(set(labels1) | set(labels2))
    pe = sum((labels1.count(lbl) / n) * (labels2.count(lbl) / n) for lbl in vocab)
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-9 else (1.0 if po == 1.0 else 0.0)

    return {
        "annotators": [a1, a2],
        "pair_count": n,
        "cohens_kappa": round(kappa, 3),
        "mean_iou": round(float(np.mean(ious)), 3),
        "note": f"Compared {n} overlapping box pairs between '{a1}' and '{a2}'.",
    }


def detect_gpl_events(
    y: np.ndarray,
    sr: int,
    fmin_hz: float = 15.0,
    fmax_hz: float = 1200.0,
    nu: float = 2.5,
    snr_db: float = 7.0,
    min_dur_ms: float = 150.0,
) -> dict[str, Any]:
    """
    PAMGuard Generalised Power Law (GPL) Detector:
    Whitens each frequency bin by its median background floor, raises normalized
    magnitude to power `nu`, and integrates across the target band to surface
    faint baleen whale calls and unstructured marine signals in noisy oceans.
    """
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    if len(y_arr) < 128:
        return {"event_count": 0, "events": [], "gpl_curve": {"times": [], "db": []}}

    nyq = sr * 0.5
    lo = max(5.0, min(float(fmin_hz), nyq * 0.45))
    hi = min(float(fmax_hz), nyq * 0.95)
    if hi <= lo + 10.0:
        hi = min(nyq * 0.95, lo + 250.0)

    n_fft = min(2048 if sr >= 8000 else 1024, max(256, len(y_arr)))
    hop = max(64, n_fft // 4)
    S = np.abs(librosa.stft(y_arr, n_fft=n_fft, hop_length=hop, window="hann"))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)

    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        mask = np.ones_like(freqs, dtype=bool)
    band_freqs = freqs[mask]
    band_S = S[mask, :]

    bg_floor = np.median(band_S, axis=1, keepdims=True) + 1e-12
    whitened = (band_S / bg_floor).astype(np.float64)
    gpl_energy = np.sum(np.clip(whitened, 0.0, 1e6) ** max(1.0, float(nu)), axis=0)
    gpl_floor = float(np.median(gpl_energy)) + 1e-12
    gpl_db = 10.0 * np.log10(np.maximum(gpl_energy, 1e-12) / gpl_floor)

    active = gpl_db >= float(snr_db)
    min_frames = max(2, int((min_dur_ms / 1000.0) / (hop / float(sr))))

    events: list[dict[str, Any]] = []
    in_seg = False
    s_i = 0

    def _emit(i0: int, i1: int) -> None:
        if i1 - i0 < min_frames:
            return
        seg_w = whitened[:, i0:i1]
        mean_prof = np.mean(seg_w, axis=1)
        peak_f = float(band_freqs[int(np.argmax(mean_prof))])
        t0 = float(times[i0])
        t1 = float(times[i1 - 1])
        events.append(
            {
                "id": len(events) + 1,
                "start_sec": round(t0, 3),
                "end_sec": round(t1, 3),
                "duration_ms": round((t1 - t0) * 1000.0, 1),
                "peak_freq_hz": round(peak_f, 1),
                "gpl_peak_db": round(float(np.max(gpl_db[i0:i1])), 2),
                "detector": "GPL",
            }
        )

    for idx, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            s_i = idx
        elif not flag and in_seg:
            in_seg = False
            _emit(s_i, idx)
    if in_seg:
        _emit(s_i, len(active))

    step = max(1, len(times) // 240)
    return {
        "event_count": len(events),
        "events": events,
        "fmin_hz": round(lo, 1),
        "fmax_hz": round(hi, 1),
        "nu": float(nu),
        "gpl_curve": {
            "times": [round(float(t), 3) for t in times[::step]],
            "db": [round(float(v), 2) for v in gpl_db[::step]],
        },
    }


def compute_third_octave_bands(
    y: np.ndarray, sr: int, calibration_offset_db: float = 0.0
) -> list[dict[str, Any]]:
    """Compute ANSI/IEC 1/3-octave soundscape band levels up to Nyquist."""
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=0)
    if len(y_arr) < 64:
        return []

    n_fft = min(8192, max(512, len(y_arr)))
    S = np.abs(librosa.stft(y_arr, n_fft=n_fft, hop_length=n_fft // 2))
    psd = np.mean((S / float(n_fft)) ** 2, axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    nyq = sr * 0.5
    # Standard ANSI 1/3-octave indices relative to 1 kHz (k = -16..15 -> 25 Hz .. 31.5 kHz)
    bands: list[dict[str, Any]] = []
    factor = 2.0 ** (1.0 / 6.0)
    for k in range(-16, 17):
        fc = 1000.0 * (2.0 ** (k / 3.0))
        flo = fc / factor
        fhi = fc * factor
        if fhi > nyq:
            break
        mask = (freqs >= flo) & (freqs <= fhi)
        if not np.any(mask):
            continue
        band_power = float(np.sum(psd[mask]))
        spl_db = 10.0 * math.log10(max(band_power, 1e-16)) + float(calibration_offset_db)
        bands.append(
            {
                "center_hz": round(fc, 1),
                "low_hz": round(flo, 1),
                "high_hz": round(fhi, 1),
                "spl_db": round(spl_db, 2),
            }
        )
    return bands


def compute_click_bearings_and_snapshots(
    y_raw: np.ndarray,
    sr: int,
    clicks: list[dict[str, Any]],
    mic_spacing_m: float = 0.5,
    speed_of_sound_mps: float = 1500.0,
    max_clicks: int = 200,
) -> list[dict[str, Any]]:
    """
    Enrich detected clicks with PAMGuard-style individual pulse waveform/spectrum
    snapshots plus per-click GCC-PHAT bearing (for Bearing-Time Display when 2+ channels exist).
    """
    arr = np.asarray(y_raw, dtype=np.float32)
    is_stereo = arr.ndim > 1
    if is_stereo and arr.shape[0] > arr.shape[1] and arr.shape[1] <= 16:
        arr = arr.T
    mono = np.mean(arr, axis=0) if is_stereo else arr
    has_two_ch = is_stereo and arr.shape[0] >= 2

    half_win = max(24, int(sr * 0.0012))
    out: list[dict[str, Any]] = []

    for c in clicks[:max_clicks]:
        c_idx = int(round(float(c["time_sec"]) * sr))
        s_i = max(0, c_idx - half_win)
        e_i = min(len(mono), c_idx + half_win)
        seg = mono[s_i:e_i]

        if len(seg) >= 16:
            spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            spec_db = 20.0 * np.log10(np.maximum(spec, 1e-9) / max(float(np.max(spec)), 1e-9))
            freqs_khz = np.fft.rfftfreq(len(seg), d=1.0 / sr) / 1000.0
            f_step = max(1, len(freqs_khz) // 48)
            w_step = max(1, len(seg) // 64)
            wf = [round(float(v), 4) for v in seg[::w_step]]
            sp_f = [round(float(f), 2) for f in freqs_khz[::f_step]]
            sp_db = [round(float(d), 1) for d in spec_db[::f_step]]
        else:
            wf, sp_f, sp_db = [], [], []

        bearing_deg: Optional[float] = None
        if has_two_ch and (e_i - s_i) >= 16:
            sub_pair = arr[:2, s_i:e_i]
            tdoa = estimate_tdoa_bearing(
                sub_pair, sr, mic_spacing_m=mic_spacing_m, speed_of_sound_mps=speed_of_sound_mps
            )
            if tdoa.get("stereo_available"):
                bearing_deg = tdoa["bearing_deg"]

        out.append(
            {
                **c,
                "bearing_deg": bearing_deg,
                "waveform_snippet": wf,
                "spectrum_khz": sp_f,
                "spectrum_db": sp_db,
            }
        )
    return out


def generate_demo_encounter_wav(preset: str = "hydrophone") -> tuple[bytes, str]:
    """
    Synthesize a realistic, copyright-free multi-signal encounter WAV for instant onboarding:
    - 'hydrophone': 96 kHz dolphin clicks, feeding buzz, upsweep & convex whistles, baleen moan, ocean noise
    - 'avian': 44.1 kHz multi-syllable songbird phrases & rapid trill
    """
    import soundfile as sf

    rng = np.random.default_rng(7)
    if preset == "avian":
        sr = 44100
        dur = 3.5
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        y = rng.normal(0, 0.004, len(t)).astype(np.float32)
        # 3 song phrases + trill
        for start, f0, f1 in [(0.3, 2800, 4400), (1.1, 4600, 3100), (2.0, 3200, 5200)]:
            i0, i1 = int(start * sr), int((start + 0.35) * sr)
            tt = t[i0:i1] - t[i0]
            env = np.hanning(len(tt))
            freq = f0 + (f1 - f0) * (tt / 0.35)
            y[i0:i1] += (0.45 * env * np.sin(2 * np.pi * freq * tt)).astype(np.float32)
        # Rapid trill at 2.6 - 3.2s
        for k in range(8):
            i0 = int((2.6 + k * 0.07) * sr)
            i1 = i0 + int(0.04 * sr)
            tt = t[i0:i1] - t[i0]
            y[i0:i1] += (0.4 * np.hanning(len(tt)) * np.sin(2 * np.pi * (4200 + 800 * (k % 2)) * tt)).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, np.clip(y, -0.98, 0.98), sr, format="WAV")
        return buf.getvalue(), "demo_avian_song_44k.wav"

    # Hydrophone cetacean encounter (96 kHz)
    sr = 96000
    dur = 4.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    y = rng.normal(0, 0.005, len(t)).astype(np.float32)

    # 1. Low-frequency baleen moan (55 -> 42 Hz, 0.2 - 1.1 s)
    i0, i1 = int(0.2 * sr), int(1.1 * sr)
    tt = t[i0:i1] - t[i0]
    y[i0:i1] += (0.28 * np.hanning(len(tt)) * np.sin(2 * np.pi * (55 - 12 * tt) * tt)).astype(np.float32)

    # 2. Upsweep signature whistle (6 -> 15 kHz, 1.0 - 1.7 s)
    i0, i1 = int(1.0 * sr), int(1.7 * sr)
    tt = t[i0:i1] - t[i0]
    y[i0:i1] += (0.35 * np.hanning(len(tt)) * np.sin(2 * np.pi * (6000 + 6500 * tt) * tt)).astype(np.float32)

    # 3. Convex inverted-U whistle (2.1 - 2.8 s)
    i0, i1 = int(2.1 * sr), int(2.8 * sr)
    tt = t[i0:i1] - t[i0]
    f_conv = 9000 + 4500 * np.sin(np.pi * tt / 0.7)
    phase = 2 * np.pi * np.cumsum(f_conv) / sr
    y[i0:i1] += (0.35 * np.hanning(len(tt)) * np.sin(phase)).astype(np.float32)

    # 4. Echolocation click train (0.4 - 1.4 s @ ~55 ms ICI) + terminal feeding buzz (3.0 - 3.45 s @ 7 ms ICI)
    click_times = list(np.arange(0.4, 1.4, 0.055)) + list(np.arange(3.0, 3.45, 0.007))
    pulse_len = int(0.00035 * sr)
    pt = np.linspace(0, pulse_len / sr, pulse_len, endpoint=False)
    click_pulse = (0.75 * np.hanning(pulse_len) * np.sin(2 * np.pi * 36000 * pt)).astype(np.float32)
    for ct in click_times:
        idx = int(ct * sr)
        if idx + pulse_len < len(y):
            y[idx : idx + pulse_len] += click_pulse

    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -0.98, 0.98), sr, format="WAV")
    return buf.getvalue(), "demo_cetacean_encounter_96k.wav"
