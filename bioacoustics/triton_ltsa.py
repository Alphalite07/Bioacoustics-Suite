"""MATLAB-free Python implementation of Triton LTSA (Long-Term Spectral Average) and Soundscape Remoras."""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import welch
from .manifest import sha256_file, write_run_manifest
from .triton_features import apply_bandpass

LOGGER_PATH = os.path.join("annotations", "triton_logger.json")


def _band_spl_series(
    psd_db: np.ndarray, freqs: np.ndarray, lo_hz: float, hi_hz: float
) -> list[float]:
    mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    if not np.any(mask):
        return [round(float(v), 2) for v in np.mean(psd_db, axis=0)]
    return [round(float(v), 2) for v in np.mean(psd_db[mask, :], axis=0)]


def compute_ltsa_from_files(
    file_paths: list[str],
    time_bin_sec: float = 5.0,
    freq_bin_hz: float = 200.0,
    max_freq_hz: Optional[float] = None,
    calibration_offset_db: float = 0.0,
) -> dict[str, Any]:
    """
    Stream one or more hydrophone audio files in constant memory to build a Triton-style LTSA:
      - Averaged PSD spectrogram [freq_bins x time_bins] in dB
      - Soundscape Percentile Curves (5th, 25th, 50th, 75th, 95th)
      - Multi-band SPL time series (Vessel <1 kHz, Whistle 2-20 kHz, Click >20 kHz)
      - File-index map enabling instant zoom-to-raw slice retrieval
    """
    if not file_paths:
        raise ValueError("Provide at least one audio file.")

    time_bin_sec = max(0.5, float(time_bin_sec))
    freq_bin_hz = max(20.0, float(freq_bin_hz))

    all_cols: list[np.ndarray] = []
    time_centers: list[float] = []
    file_map: list[dict[str, Any]] = []
    cumulative_t = 0.0
    target_sr: Optional[int] = None
    target_freqs: Optional[np.ndarray] = None

    for fp in file_paths:
        if not os.path.exists(fp):
            continue
        with sf.SoundFile(fp) as sf_file:
            sr = int(sf_file.samplerate)
            if target_sr is None:
                target_sr = sr
            total_frames = len(sf_file)
            file_dur = total_frames / float(sr)
            nyq = sr / 2.0
            eff_max_freq = min(float(max_freq_hz), nyq) if max_freq_hz else nyq

            if target_freqs is None:
                n_fbins = max(16, int(round(eff_max_freq / freq_bin_hz)))
                target_freqs = np.linspace(0.0, eff_max_freq, num=n_fbins, endpoint=True)

            chunk_samples = max(256, int(round(time_bin_sec * sr)))
            nperseg = min(chunk_samples, max(256, int(round(sr / max(20.0, freq_bin_hz)))))
            # Round nperseg to even/power-friendly size
            nperseg = min(chunk_samples, max(256, min(4096, nperseg)))

            local_offset_sec = 0.0
            while True:
                block = sf_file.read(chunk_samples, dtype="float32", always_2d=True)
                if len(block) == 0:
                    break
                mono = np.mean(block, axis=1)
                if len(mono) < 64:
                    break

                seg_len = min(nperseg, len(mono))
                f_welch, pxx = welch(mono, fs=sr, nperseg=seg_len, noverlap=seg_len // 2)
                pxx_db = 10.0 * np.log10(np.maximum(pxx, 1e-16)) + float(calibration_offset_db)

                # Interpolate onto unified LTSA frequency grid
                col_interp = np.interp(target_freqs, f_welch, pxx_db)
                all_cols.append(col_interp.astype(np.float32))

                actual_dur = len(mono) / float(sr)
                time_centers.append(round(cumulative_t + actual_dur * 0.5, 3))
                file_map.append(
                    {
                        "file_path": fp,
                        "filename": os.path.basename(fp),
                        "global_start": round(cumulative_t, 3),
                        "global_end": round(cumulative_t + actual_dur, 3),
                        "local_start": round(local_offset_sec, 3),
                        "local_end": round(local_offset_sec + actual_dur, 3),
                        "sr": sr,
                    }
                )
                cumulative_t += actual_dur
                local_offset_sec += actual_dur

            if local_offset_sec == 0.0 and file_dur > 0:
                continue

    if not all_cols or target_freqs is None or target_sr is None:
        raise ValueError("Could not extract any spectral time bins from the provided audio.")

    ltsa_matrix = np.column_stack(all_cols)  # [F, T]

    # Soundscape Remora: Percentile PSD curves across deployment
    pcts = np.percentile(ltsa_matrix, [5, 25, 50, 75, 95], axis=1)
    freq_list = [round(float(f), 1) for f in target_freqs]

    nyq_global = target_sr / 2.0
    band_low = _band_spl_series(ltsa_matrix, target_freqs, 20.0, min(1000.0, nyq_global))
    band_mid = _band_spl_series(ltsa_matrix, target_freqs, 2000.0, min(20000.0, nyq_global))
    band_high = _band_spl_series(
        ltsa_matrix, target_freqs, min(20000.0, nyq_global * 0.5), nyq_global
    )

    return {
        "total_duration_sec": round(cumulative_t, 2),
        "sample_rate": target_sr,
        "nyquist_hz": int(target_sr // 2),
        "time_bin_sec": time_bin_sec,
        "freq_bin_hz": freq_bin_hz,
        "num_files": len({m["file_path"] for m in file_map}),
        "num_time_bins": int(ltsa_matrix.shape[1]),
        "num_freq_bins": int(ltsa_matrix.shape[0]),
        "times": time_centers,
        "freqs": freq_list,
        "ltsa_db": np.round(ltsa_matrix, 2).tolist(),
        "percentiles": {
            "freqs": freq_list,
            "p05": [round(float(v), 2) for v in pcts[0]],
            "p25": [round(float(v), 2) for v in pcts[1]],
            "p50": [round(float(v), 2) for v in pcts[2]],
            "p75": [round(float(v), 2) for v in pcts[3]],
            "p95": [round(float(v), 2) for v in pcts[4]],
        },
        "band_levels": {
            "times": time_centers,
            "vessel_low_db": band_low,
            "whistle_mid_db": band_mid,
            "click_high_db": band_high,
        },
        "file_map": file_map,
    }


def save_ltsa_npz(ltsa_result: dict[str, Any], output_path: str) -> str:
    """Save computed LTSA matrix & axes to a compressed .ltsa.npz file."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez_compressed(
        output_path,
        ltsa_db=np.array(ltsa_result["ltsa_db"], dtype=np.float32),
        times=np.array(ltsa_result["times"], dtype=np.float64),
        freqs=np.array(ltsa_result["freqs"], dtype=np.float64),
        sample_rate=np.array([ltsa_result["sample_rate"]], dtype=np.int64),
    )
    inputs = []
    for path in sorted({item["file_path"] for item in ltsa_result.get("file_map", [])}):
        if os.path.isfile(path):
            inputs.append(
                {
                    "path": os.path.realpath(path),
                    "sha256": sha256_file(path),
                    "sample_rate": int(sf.info(path).samplerate),
                }
            )
    write_run_manifest(
        output_path,
        input_audio_path=inputs[0]["path"] if inputs else None,
        input_audio_sha256=inputs[0]["sha256"] if inputs else None,
        sample_rate=inputs[0]["sample_rate"] if inputs else int(ltsa_result["sample_rate"]),
        dsp_parameters={
            "time_bin_sec": ltsa_result.get("time_bin_sec"),
            "freq_bin_hz": ltsa_result.get("freq_bin_hz"),
        },
        extra={"export_type": "ltsa_npz", "input_audio_files": inputs},
    )
    return output_path


def ltsa_npz_bytes(ltsa_result: dict[str, Any]) -> bytes:
    """Serialize LTSA matrix & axes to compressed .ltsa.npz bytes."""
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        ltsa_db=np.array(ltsa_result["ltsa_db"], dtype=np.float32),
        times=np.array(ltsa_result["times"], dtype=np.float64),
        freqs=np.array(ltsa_result["freqs"], dtype=np.float64),
        sample_rate=np.array([ltsa_result["sample_rate"]], dtype=np.int64),
    )
    return buf.getvalue()


def load_ltsa_npz_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Load an existing .ltsa.npz archive and recompute Soundscape Remora percentiles & band SPL."""
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as data:
        ltsa_matrix = np.asarray(data["ltsa_db"], dtype=np.float32)
        times = np.asarray(data["times"], dtype=np.float64)
        freqs = np.asarray(data["freqs"], dtype=np.float64)
        sr_arr = data["sample_rate"] if "sample_rate" in data else np.array([48000])
        target_sr = int(sr_arr[0])

    pcts = np.percentile(ltsa_matrix, [5, 25, 50, 75, 95], axis=1)
    freq_list = [round(float(f), 1) for f in freqs]
    time_list = [round(float(t), 3) for t in times]
    nyq_global = target_sr / 2.0

    band_low = _band_spl_series(ltsa_matrix, freqs, 20.0, min(1000.0, nyq_global))
    band_mid = _band_spl_series(ltsa_matrix, freqs, 2000.0, min(20000.0, nyq_global))
    band_high = _band_spl_series(
        ltsa_matrix, freqs, min(20000.0, nyq_global * 0.5), nyq_global
    )
    dt = float(times[1] - times[0]) if len(times) > 1 else 5.0
    total_dur = float(times[-1] + dt * 0.5) if len(times) > 0 else 0.0

    return {
        "total_duration_sec": round(total_dur, 2),
        "sample_rate": target_sr,
        "nyquist_hz": int(target_sr // 2),
        "time_bin_sec": round(dt, 2),
        "freq_bin_hz": round(float(freqs[1] - freqs[0]), 1) if len(freqs) > 1 else 200.0,
        "num_files": 1,
        "num_time_bins": int(ltsa_matrix.shape[1]),
        "num_freq_bins": int(ltsa_matrix.shape[0]),
        "times": time_list,
        "freqs": freq_list,
        "ltsa_db": np.round(ltsa_matrix, 2).tolist(),
        "percentiles": {
            "freqs": freq_list,
            "p05": [round(float(v), 2) for v in pcts[0]],
            "p25": [round(float(v), 2) for v in pcts[1]],
            "p50": [round(float(v), 2) for v in pcts[2]],
            "p75": [round(float(v), 2) for v in pcts[3]],
            "p95": [round(float(v), 2) for v in pcts[4]],
        },
        "band_levels": {
            "times": time_list,
            "vessel_low_db": band_low,
            "whistle_mid_db": band_mid,
            "click_high_db": band_high,
        },
        "file_map": [],
    }


def zoom_ltsa_window(
    file_map: list[dict[str, Any]],
    start_sec: float,
    end_sec: float,
    n_fft: int = 2048,
    hop_ratio: float = 0.25,
    max_freq_hz: Optional[float] = None,
    min_freq_hz: Optional[float] = None,
    window: str = "hann",
    filter_low_hz: Optional[float] = None,
    filter_high_hz: Optional[float] = None,
    subtract_spectral_mean: bool = False,
) -> dict[str, Any]:
    """
    Triton Zoom-to-Raw drilldown: slice [start_sec, end_sec] directly from underlying
    hydrophone files using SoundFile seek and compute a high-res short-term spectrogram + WAV audio.
    """
    start_sec = max(0.0, float(start_sec))
    end_sec = max(start_sec + 0.05, float(end_sec))
    # Cap interactive zoom window to 30 seconds for crisp browser STFT
    if end_sec - start_sec > 30.0:
        end_sec = start_sec + 30.0

    segments: list[np.ndarray] = []
    out_sr: Optional[int] = None

    for entry in file_map:
        g0, g1 = entry["global_start"], entry["global_end"]
        if g1 <= start_sec or g0 >= end_sec:
            continue
        overlap_start = max(start_sec, g0) - g0 + entry["local_start"]
        overlap_end = min(end_sec, g1) - g0 + entry["local_start"]
        with sf.SoundFile(entry["file_path"]) as sf_file:
            sr = int(sf_file.samplerate)
            if out_sr is None:
                out_sr = sr
            s_idx = max(0, int(round(overlap_start * sr)))
            n_frames = max(1, int(round((overlap_end - overlap_start) * sr)))
            sf_file.seek(s_idx)
            block = sf_file.read(n_frames, dtype="float32", always_2d=True)
            if len(block) > 0:
                segments.append(np.mean(block, axis=1))

    if not segments or out_sr is None:
        raise ValueError("Requested zoom window contains no audio samples.")

    y = np.concatenate(segments)
    if filter_low_hz is not None or filter_high_hz is not None:
        try:
            y = apply_bandpass(y, out_sr, filter_low_hz, filter_high_hz)
        except ValueError as exc:
            raise ValueError(f"Invalid display bandpass: {exc}") from exc
    eff_nfft = min(n_fft, max(256, len(y)))
    if len(y) < eff_nfft:
        y = np.pad(y, (0, eff_nfft - len(y)))
    hop = max(64, int(eff_nfft * hop_ratio))
    if window not in {"hann", "hamming", "blackman", "rect"}:
        raise ValueError("Window must be hann, hamming, blackman, or rect.")
    D = np.abs(librosa.stft(y, n_fft=eff_nfft, hop_length=hop, window=window))
    D_db = librosa.amplitude_to_db(D, ref=np.max)
    if subtract_spectral_mean:
        D_db = D_db - np.mean(D_db, axis=1, keepdims=True)
    freqs = librosa.fft_frequencies(sr=out_sr, n_fft=eff_nfft)
    times = librosa.frames_to_time(np.arange(D.shape[1]), sr=out_sr, hop_length=hop) + start_sec

    if max_freq_hz is not None or min_freq_hz is not None:
        fmask = np.ones_like(freqs, dtype=bool)
        if max_freq_hz is not None:
            fmask &= freqs <= min(float(max_freq_hz), out_sr / 2.0)
        if min_freq_hz is not None:
            fmask &= freqs >= max(0.0, float(min_freq_hz))
        if np.any(fmask):
            freqs = freqs[fmask]
            D_db = D_db[fmask, :]

    t_step = max(1, D_db.shape[1] // 260)
    f_step = max(1, D_db.shape[0] // 160)

    wav_buf = io.BytesIO()
    sf.write(wav_buf, y, out_sr, format="WAV")
    wav_b64 = "data:audio/wav;base64," + base64.b64encode(wav_buf.getvalue()).decode("ascii")

    # Also provide 0.2x time-expanded audio when sr > 24 kHz
    exp_sr = max(8000, min(48000, int(round(out_sr * 0.2))))
    exp_buf = io.BytesIO()
    sf.write(exp_buf, y, exp_sr, format="WAV")
    exp_b64 = "data:audio/wav;base64," + base64.b64encode(exp_buf.getvalue()).decode("ascii")
    spec_nperseg = min(eff_nfft, len(y))
    spec_freqs, spec_psd = welch(
        y,
        fs=out_sr,
        window=window if window != "rect" else "boxcar",
        nperseg=spec_nperseg,
        noverlap=min(spec_nperseg - 1, max(0, spec_nperseg - hop)),
        scaling="density",
    )
    spec_step = max(1, len(spec_freqs) // 500)
    time_step = max(1, len(y) // 2000)

    return {
        "start_sec": round(start_sec, 3),
        "end_sec": round(start_sec + len(y) / float(out_sr), 3),
        "sample_rate": out_sr,
        "audio_b64": wav_b64,
        "expanded_audio_b64": exp_b64,
        "spectrogram": {
            "times": [round(float(t), 3) for t in times[::t_step]],
            "freqs": [round(float(f), 1) for f in freqs[::f_step]],
            "z": np.round(D_db[::f_step, ::t_step], 2).tolist(),
        },
        "timeseries": {
            "times": [round(float(t), 4) for t in (np.arange(len(y))[::time_step] / out_sr + start_sec)],
            "values": np.round(y[::time_step], 6).tolist(),
        },
        "spectrum": {
            "freqs": np.round(spec_freqs[::spec_step], 2).tolist(),
            "psd_db": np.round(10.0 * np.log10(np.maximum(spec_psd[::spec_step], 1e-20)), 2).tolist(),
        },
    }


def load_logger_events(log_path: str = LOGGER_PATH) -> list[dict[str, Any]]:
    """Load Triton Logger Remora timed encounter entries."""
    if not os.path.exists(log_path):
        return []
    with open(log_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def add_logger_event(
    start_sec: float,
    end_sec: float,
    category: str,
    species_or_source: str,
    call_type: str = "",
    notes: str = "",
    deployment: str = "default_deployment",
    log_path: str = LOGGER_PATH,
    min_hz: Optional[float] = None,
    max_hz: Optional[float] = None,
    received_level_db: Optional[float] = None,
) -> dict[str, Any]:
    """Append a Triton Logger Remora encounter record."""
    items = load_logger_events(log_path)
    entry = {
        "id": uuid.uuid4().hex[:8],
        "deployment": deployment or "default_deployment",
        "start_sec": round(min(float(start_sec), float(end_sec)), 2),
        "end_sec": round(max(float(start_sec), float(end_sec)), 2),
        "category": category.strip() or "Biological",
        "species_or_source": species_or_source.strip() or "Unknown",
        "call_type": call_type.strip(),
        "notes": notes.strip(),
        "min_hz": min_hz,
        "max_hz": max_hz,
        "received_level_db": received_level_db,
        "logged_at": datetime.now(timezone.utc).isoformat(),
    }
    items.append(entry)
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
    return entry


def delete_logger_event(event_id: str, log_path: str = LOGGER_PATH) -> bool:
    items = load_logger_events(log_path)
    new_items = [it for it in items if it.get("id") != event_id]
    if len(new_items) == len(items):
        return False
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(new_items, f, indent=2)
    return True


def export_logger_csv(events: list[dict[str, Any]]) -> str:
    """Export Triton Logger Remora events to CSV."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        ["ID", "Deployment", "Start_Sec", "End_Sec", "Category", "Species_Or_Source",
         "Call_Type", "Min_Hz", "Max_Hz", "Received_Level_dB", "Notes", "Logged_At"]
    )
    for ev in events:
        writer.writerow(
            [
                ev.get("id", ""),
                ev.get("deployment", ""),
                ev.get("start_sec", 0.0),
                ev.get("end_sec", 0.0),
                ev.get("category", ""),
                ev.get("species_or_source", ""),
                ev.get("call_type", ""),
                ev.get("min_hz", ""),
                ev.get("max_hz", ""),
                ev.get("received_level_db", ""),
                ev.get("notes", ""),
                ev.get("logged_at", ""),
            ]
        )
    return out.getvalue()
