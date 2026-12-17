"""Pure-Python Triton-compatible deployment, calibration and signal helpers."""

from __future__ import annotations

import os
import re
import struct
import wave
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
from scipy import signal


def parse_deployment_timestamp(
    path: str | os.PathLike[str],
    pattern: str = r"(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})[_.-]?(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})",
) -> datetime | None:
    match = re.search(pattern, Path(path).name)
    if not match:
        return None
    values = match.groupdict()
    try:
        return datetime(
            int(values["year"]), int(values["month"]), int(values["day"]),
            int(values.get("hour", "0")), int(values.get("minute", "0")),
            int(values.get("second", "0")),
        )
    except (ValueError, KeyError):
        return None


def sequence_deployment(
    paths: Iterable[str | os.PathLike[str]],
    pattern: str | None = None,
    gap_pad: bool = True,
) -> list[dict]:
    items = []
    for path in paths:
        path = str(path)
        try:
            timestamp = parse_deployment_timestamp(path, pattern) if pattern else parse_deployment_timestamp(path)
        except re.error as exc:
            raise ValueError(f"Invalid deployment timestamp regex: {exc}") from exc
        if timestamp is not None:
            info = sf.info(path)
            duration = float(info.frames) / float(info.samplerate)
            items.append({"path": path, "timestamp": timestamp, "duration_sec": duration})
    items.sort(key=lambda item: item["timestamp"])
    if gap_pad:
        previous_end = None
        cursor = 0.0
        for item in items:
            gap = (0.0 if previous_end is None else
                   max(0.0, (item["timestamp"] - previous_end).total_seconds()))
            item["gap_sec"] = gap
            cursor += gap
            item["timeline_start_sec"] = cursor
            cursor += item["duration_sec"]
            previous_end = item["timestamp"] + timedelta(seconds=item["duration_sec"])
    return items


def read_xwav(path: str | os.PathLike[str], read_data: bool = True) -> dict:
    path = str(path)
    harp_metadata = {}
    try:
        with open(path, "rb") as source:
            riff = source.read(12)
            if riff.startswith(b"RIFF") and b"WAVE" in riff:
                source.seek(12)
                while True:
                    chunk_header = source.read(8)
                    if len(chunk_header) < 8:
                        break
                    chunk_id, chunk_size = struct.unpack("<4sI", chunk_header)
                    chunk_data = source.read(chunk_size)
                    if chunk_id.lower() == b"harp":
                        harp_metadata = {"harp_chunk_bytes": len(chunk_data), "raw": chunk_data[:128].hex()}
                    if chunk_id in (b"data", b"LIST"):
                        break
                    source.seek(chunk_size & 1, os.SEEK_CUR)
    except OSError:
        pass
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.getnframes()
        width = wf.getsampwidth()
        data = wf.readframes(frames) if read_data else b""
        if width == 2:
            y = (
                np.frombuffer(data, dtype="<i2").reshape(-1, channels)
                if read_data else np.empty((0, channels), dtype=np.int16)
            )
        elif width == 3:
            if read_data:
                raw = np.frombuffer(data, dtype=np.uint8).reshape(-1, channels, 3).astype(np.int32)
                unsigned = raw[:, :, 0] | (raw[:, :, 1] << 8) | (raw[:, :, 2] << 16)
                y = (unsigned ^ 0x800000) - 0x800000
            else:
                y = np.empty((0, channels), dtype=np.int32)
        elif width == 4:
            y = (
                np.frombuffer(data, dtype="<i4").reshape(-1, channels)
                if read_data else np.empty((0, channels), dtype=np.int32)
            )
        else:
            y = (np.frombuffer(data, dtype=np.uint8).reshape(-1, channels).astype(np.float32) - 128
                 if read_data else np.empty((0, channels), dtype=np.float32))
    return {"sample_rate": sr, "channels": channels, "frames": frames, "sample_width": width,
            "data": y, "header": {"format": "XWAV" if path.lower().endswith(".xwav") else "WAV",
                                 "harp": harp_metadata}}


def read_transfer_function(path: str | os.PathLike[str]) -> tuple[np.ndarray, np.ndarray]:
    frequencies = []
    sensitivities = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as source:
        for line in source:
            fields = line.replace(",", " ").replace("\t", " ").split()
            if len(fields) < 2:
                continue
            try:
                frequencies.append(float(fields[0]))
                sensitivities.append(float(fields[1]))
            except ValueError:
                continue
    if not frequencies:
        raise ValueError("Transfer function contains no frequency/sensitivity rows.")
    order = np.argsort(frequencies)
    return np.asarray(frequencies)[order], np.asarray(sensitivities)[order]


def interpolate_transfer_function(tf_path: str | os.PathLike[str], frequencies: Iterable[float]) -> np.ndarray:
    tf_freqs, sensitivities = read_transfer_function(tf_path)
    return np.interp(np.asarray(frequencies, dtype=np.float64), tf_freqs, sensitivities,
                     left=sensitivities[0], right=sensitivities[-1])


def apply_bandpass(y: np.ndarray, sr: int, low_hz: float | None, high_hz: float | None,
                   order: int = 4) -> np.ndarray:
    arr = np.asarray(y)
    if sr <= 0 or arr.shape[0] <= 3 * (2 * order + 1):
        return arr.copy()
    nyquist = sr / 2.0
    low = 0.0 if low_hz is None else max(0.0, float(low_hz)) / nyquist
    high = 1.0 if high_hz is None else min(1.0, float(high_hz) / nyquist)
    if (low <= 0.0 and high >= 1.0) or high <= 0.0 or low >= 1.0 or low >= high:
        return arr.copy()
    if low <= 0.0:
        sos = signal.butter(order, min(0.999, high), btype="lowpass", output="sos")
    elif high >= 1.0:
        sos = signal.butter(order, max(1e-6, min(0.999, low)), btype="highpass", output="sos")
    else:
        lo_w = max(1e-6, min(0.998, low))
        hi_w = max(lo_w + 1e-6, min(0.999, high))
        if lo_w >= hi_w:
            return arr.copy()
        sos = signal.butter(order, [lo_w, hi_w], btype="bandpass", output="sos")
    out = signal.sosfiltfilt(sos, arr, axis=0)
    return out if np.isfinite(out).all() else arr.copy()


def decimate_audio(y: np.ndarray, sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    target_sr = int(target_sr)
    if sr <= 0 or target_sr <= 0 or target_sr >= sr:
        raise ValueError("target_sr must be positive and lower than the input sample rate.")
    factor = sr / target_sr
    resampled = signal.resample_poly(y, up=1, down=max(1, round(factor)), axis=0)
    return resampled, int(round(sr / round(factor)))


def calibrated_spl_db(psd_db: np.ndarray, sensitivity_db: float) -> np.ndarray:
    return np.asarray(psd_db, dtype=np.float64) - float(sensitivity_db)


def compute_noise_statistics(spectrogram_db: np.ndarray) -> dict[str, list[float]]:
    return {
        "L5": np.percentile(spectrogram_db, 5, axis=1).tolist(),
        "L50": np.percentile(spectrogram_db, 50, axis=1).tolist(),
        "L95": np.percentile(spectrogram_db, 95, axis=1).tolist(),
        "mean": np.mean(spectrogram_db, axis=1).tolist(),
        "std": np.std(spectrogram_db, axis=1).tolist(),
    }


def write_ltsa(path: str | os.PathLike[str], ltsa_db: np.ndarray, freqs: np.ndarray,
               times: np.ndarray, sample_rate: int, tave: float, dfreq: float) -> str:
    path = str(path)
    payload = np.asarray(ltsa_db, dtype="<f4")
    freqs = np.asarray(freqs, dtype="<f4")
    times = np.asarray(times, dtype="<f8")
    header = (b"LTSA1" + struct.pack("<ddiii", float(tave), float(dfreq), int(sample_rate),
                                     payload.shape[0], payload.shape[1]) +
              freqs.tobytes(order="C") + times.tobytes(order="C"))
    with open(path, "wb") as output:
        output.write(header)
        output.write(payload.tobytes(order="C"))
    return path


def read_ltsa(path: str | os.PathLike[str]) -> dict:
    path = str(path)
    with open(path, "rb") as source:
        magic = source.read(5)
        if magic != b"LTSA1":
            raise ValueError("Unsupported LTSA format: expected LTSA1 header.")
        fixed = source.read(struct.calcsize("<ddiii"))
        tave, dfreq, sample_rate, nfreq, ntimes = struct.unpack("<ddiii", fixed)
        freqs = np.frombuffer(source.read(nfreq * 4), dtype="<f4").copy()
        times = np.frombuffer(source.read(ntimes * 8), dtype="<f8").copy()
        ltsa_db = np.frombuffer(source.read(nfreq * ntimes * 4), dtype="<f4").copy()
    return {"ltsa_db": ltsa_db.reshape(nfreq, ntimes), "freqs": freqs, "times": times,
            "sample_rate": sample_rate, "tave": tave, "dfreq": dfreq}


def audio_to_flac(input_path: str | os.PathLike[str], output_path: str | os.PathLike[str] | None = None) -> str:
    input_path = str(input_path)
    output_path = str(output_path or os.path.splitext(input_path)[0] + ".flac")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    y, sr = sf.read(input_path, always_2d=True)
    sf.write(output_path, y, sr, format="FLAC")
    return output_path


def flac_to_audio(input_path: str | os.PathLike[str], output_path: str | os.PathLike[str] | None = None) -> str:
    input_path = str(input_path)
    output_path = str(output_path or os.path.splitext(input_path)[0] + ".wav")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    y, sr = sf.read(input_path, always_2d=True)
    sf.write(output_path, y, sr, format="WAV")
    return output_path


def decimate_file(input_path: str | os.PathLike[str], target_sr: int,
                  output_path: str | os.PathLike[str] | None = None) -> str:
    input_path = str(input_path)
    y, sr = sf.read(input_path, always_2d=True)
    decimated, actual_sr = decimate_audio(y, sr, int(target_sr))
    output_path = str(output_path or os.path.splitext(input_path)[0] + f"_decimated_{actual_sr}.wav")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    sf.write(output_path, decimated, actual_sr, format="WAV")
    return output_path
