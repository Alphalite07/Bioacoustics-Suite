"""Deterministic physical verification and real-data validation for Bioacoustics Suite.

The proof checks use synthetic signals with an analytically known answer, so an
examiner can confirm that the calibration arithmetic, the native-rate spectral
pipeline, the TDOA bearing solver, the click timing and the Praat pitch tracker
return the correct physical quantities within a stated tolerance.

The real-data mode runs the same detectors on public recordings supplied by the
user and records physical sanity checks, diagnostic figures and SHA-256 hashes.
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import welch  # noqa: E402

from .benchmark import score_events  # noqa: E402
from .deployment import analyze_audio_file  # noqa: E402
from .indices import compute_indices  # noqa: E402
from .manifest import APP_VERSION, atomic_write_json, atomic_write_text, sha256_file  # noqa: E402
from .pam_suite import calibrate_spl_db, estimate_tdoa_bearing, parse_raven_selection_table  # noqa: E402
from .praat import extract_praat_features  # noqa: E402

AUDIO_SUFFIXES = (".wav", ".flac")

# Tolerances requested by the verification protocol.
TOLERANCES = {
    "spl_db": 0.05,
    "peak_freq_hz": 50.0,
    "bearing_deg": 2.0,
    "ici_ms": 1.0,
    "f0_hz": 1.0,
}

CALIBRATION_SENSITIVITY_DBV = -165.0
CALIBRATION_PRESSURES_PA = (0.01, 0.1, 1.0)
NYQUIST_CASES = ((40_000.0, 96_000), (85_000.0, 192_000))
BEARING_TARGETS_DEG = (30.0, 60.0, 90.0, 135.0)
CLICK_SEARCH_ICI_MS = 50.0
CLICK_BUZZ_ICI_MS = 6.0
PRAAT_F0_HZ = 250.0
SCALABILITY_FILES = 6
SCALABILITY_SECONDS = 30.0


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _tex_escape(text: Any) -> str:
    out = str(text)
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        out = out.replace(old, new)
    return out


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "pass" if value else "FAIL"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "n/a"
        return f"{float(value):.{digits}f}"
    return str(value)


def _rms_for_pressure(pressure_pa: float, sensitivity_dbv: float) -> float:
    """Return the RMS voltage of a pressure for a sensitivity in dB re 1 V/uPa."""
    pressure_upa = float(pressure_pa) / 1e-6
    return pressure_upa * (10.0 ** (float(sensitivity_dbv) / 20.0))


def _spectral_peak_hz(y: np.ndarray, sample_rate: int, n_fft: int = 8192) -> float:
    """Peak frequency of a stationary tone with parabolic interpolation on the log spectrum."""
    signal = np.asarray(y, dtype=np.float64)
    n_fft = int(min(n_fft, 1 << int(math.floor(math.log2(max(64, signal.size))))))
    hop = max(1, n_fft // 2)
    stft = np.abs(librosa.stft(signal, n_fft=n_fft, hop_length=hop, window="hann"))
    if stft.size == 0:
        return 0.0
    spectrum = np.mean(stft, axis=1)
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
    if spectrum.size < 3:
        return float(freqs[int(np.argmax(spectrum))])
    peak = int(np.argmax(spectrum))
    log_spec = np.log(np.maximum(spectrum, 1e-20))
    if 0 < peak < spectrum.size - 1:
        left, centre, right = log_spec[peak - 1], log_spec[peak], log_spec[peak + 1]
        denom = left - 2.0 * centre + right
        offset = 0.5 * (left - right) / denom if abs(denom) > 1e-20 else 0.0
        offset = float(np.clip(offset, -0.5, 0.5))
    else:
        offset = 0.0
    bin_hz = sample_rate / float(n_fft)
    return float(freqs[peak] + offset * bin_hz)


def _synthetic_click(sample_rate: int, frequency_hz: float = 36_000.0, duration_sec: float = 0.00035) -> np.ndarray:
    length = max(4, int(duration_sec * sample_rate))
    local = np.arange(length) / float(sample_rate)
    return (0.7 * np.hanning(length) * np.sin(2.0 * np.pi * frequency_hz * local)).astype(np.float32)


def _click_train(sample_rate: int, duration_sec: float) -> tuple[np.ndarray, list[float]]:
    """Build a search-click train followed by a terminal buzz; return signal and truth times."""
    total = int(duration_sec * sample_rate)
    y = np.zeros(total, dtype=np.float32)
    pulse = _synthetic_click(sample_rate)
    times: list[float] = []
    t = 0.1
    while t < 0.6:
        times.append(round(t, 6))
        t += CLICK_SEARCH_ICI_MS / 1000.0
    t = 0.8
    while t < 0.8 + 8 * CLICK_BUZZ_ICI_MS / 1000.0:
        times.append(round(t, 6))
        t += CLICK_BUZZ_ICI_MS / 1000.0
    rng = np.random.default_rng(11)
    y += rng.normal(0.0, 0.0005, total).astype(np.float32)
    for click_time in times:
        index = int(round(click_time * sample_rate))
        end = min(total, index + pulse.size)
        y[index:end] += pulse[: end - index]
    return y, times


# ---------------------------------------------------------------------------
# Proof checks
# ---------------------------------------------------------------------------


def _check_result(
    check_id: str,
    title: str,
    *,
    unit: str,
    tolerance: float,
    rows: list[dict[str, Any]],
    method: str,
    notes: str = "",
) -> dict[str, Any]:
    measured_rows = [row for row in rows if row.get("error") is not None]
    passed = bool(measured_rows) and all(
        abs(float(row["error"])) <= float(tolerance) for row in measured_rows
    )
    worst = max((abs(float(row["error"])) for row in measured_rows), default=None)
    return {
        "id": check_id,
        "title": title,
        "method": method,
        "unit": unit,
        "tolerance": float(tolerance),
        "worst_abs_error": round(worst, 6) if worst is not None else None,
        "passed": passed,
        "rows": rows,
        "notes": notes,
    }


def check_spl_calibration() -> dict[str, Any]:
    """Convert known RMS pressures to SPL with a -165.0 dBV sensitivity."""
    sample_rate = 96_000
    times = np.arange(int(0.5 * sample_rate)) / float(sample_rate)
    rows: list[dict[str, Any]] = []
    for pressure in CALIBRATION_PRESSURES_PA:
        expected = 20.0 * math.log10(pressure / 1e-6)
        amplitude = math.sqrt(2.0) * _rms_for_pressure(pressure, CALIBRATION_SENSITIVITY_DBV)
        y = (amplitude * np.sin(2.0 * np.pi * 1000.0 * times)).astype(np.float32)
        result = calibrate_spl_db(y, sample_rate, sensitivity_dbv=CALIBRATION_SENSITIVITY_DBV)
        measured = float(result["spl_rms_db"])
        rows.append(
            {
                "label": f"{pressure:g} Pa RMS",
                "expected": round(expected, 4),
                "measured": round(measured, 4),
                "error": round(measured - expected, 4),
            }
        )
    return _check_result(
        "spl_calibration",
        "Hydrophone SPL calibration",
        unit="dB re 1 uPa",
        tolerance=TOLERANCES["spl_db"],
        rows=rows,
        method=(
            "Sine at 1 kHz, 96 kHz sample rate, sensitivity -165.0 dBV re 1 uPa. "
            "Expected level = 20 log10(p / 1 uPa)."
        ),
    )


def check_ultrasonic_nyquist() -> dict[str, Any]:
    """Confirm that pure ultrasonic tones survive the native-rate path without resampling."""
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="biosuite-nyq-") as folder:
        for frequency, sample_rate in NYQUIST_CASES:
            times = np.arange(int(0.5 * sample_rate)) / float(sample_rate)
            y = (0.5 * np.sin(2.0 * np.pi * frequency * times)).astype(np.float32)
            path = os.path.join(folder, f"tone_{int(frequency)}.wav")
            sf.write(path, y, sample_rate, subtype="FLOAT")
            data, read_rate = sf.read(path, dtype="float32", always_2d=False)
            measured = _spectral_peak_hz(np.asarray(data, dtype=np.float64), int(read_rate))
            rows.append(
                {
                    "label": f"{frequency / 1000.0:g} kHz at {sample_rate / 1000.0:g} kHz",
                    "expected": frequency,
                    "measured": round(measured, 3),
                    "error": round(measured - frequency, 3),
                    "sample_rate_read": int(read_rate),
                    "sample_rate_written": int(sample_rate),
                }
            )
    resampled = [row for row in rows if row["sample_rate_read"] != row["sample_rate_written"]]
    notes = "File rate is preserved on read (sr=None path)." if not resampled else "Rate changed on read."
    return _check_result(
        "ultrasonic_nyquist",
        "Ultrasonic Nyquist integrity",
        unit="Hz",
        tolerance=TOLERANCES["peak_freq_hz"],
        rows=rows,
        method="Pure tone written to WAV, read back at the native rate, peak from an 8192-point Hann STFT.",
        notes=notes,
    )


def _fractional_delay(signal: np.ndarray, delay_sec: float, sample_rate: int) -> np.ndarray:
    """Delay a signal by a fraction of a sample with an exact frequency-domain phase ramp."""
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(signal.size, d=1.0 / float(sample_rate))
    return np.fft.irfft(spectrum * np.exp(-2j * np.pi * freqs * delay_sec), n=signal.size)


def check_tdoa_bearing() -> dict[str, Any]:
    """Recover known arrival delays of a two-element array as acoustic bearings."""
    sample_rate = 96_000
    spacing_m = 0.5
    speed_mps = 1500.0
    rng = np.random.default_rng(5)
    noise = rng.normal(0.0, 1.0, int(0.2 * sample_rate))
    rows: list[dict[str, Any]] = []
    for target in BEARING_TARGETS_DEG:
        delay = spacing_m * math.sin(math.radians(target)) / speed_mps
        # Positive delay means channel 0 receives the wave later than channel 1,
        # which is the sign convention of the GCC-PHAT solver.
        left = _fractional_delay(noise, delay, sample_rate)
        right = noise
        stereo = np.vstack([left, right])
        result = estimate_tdoa_bearing(
            stereo, sample_rate, mic_spacing_m=spacing_m, speed_of_sound_mps=speed_mps
        )
        measured = float(result["bearing_deg"])
        # A two-element array cannot separate theta from 180 - theta; compare with the
        # asin-equivalent angle that the documented solver reports.
        asin_target = math.degrees(math.asin(math.sin(math.radians(target))))
        rows.append(
            {
                "label": f"target {target:g} deg",
                "expected": round(asin_target, 3),
                "measured": round(measured, 3),
                "error": round(measured - asin_target, 3),
                "tdoa_ms": result["tdoa_ms"],
            }
        )
    return _check_result(
        "tdoa_bearing",
        "Stereo TDOA bearing",
        unit="deg",
        tolerance=TOLERANCES["bearing_deg"],
        rows=rows,
        method=("GCC-PHAT on a 0.2 s noise burst, 0.5 m spacing, 1500 m/s; tau = t0 - t1, "
                "so a positive tau reports a positive bearing. The 135 deg target arrives with "
                "the same delay as 45 deg, so the asin-equivalent angle is the reference value "
                "for a two-element array."),
    )


def check_click_timing() -> dict[str, Any]:
    """Measure search-click and feeding-buzz inter-click intervals."""
    sample_rate = 96_000
    y, truth = _click_train(sample_rate, 1.2)
    from .dolphin import detect_dolphin_clicks

    result = detect_dolphin_clicks(y, sample_rate, highpass_hz=5000.0, min_ici_ms=2.0, buzz_threshold_ms=12.0)
    icis = [float(value) for value in result.get("icis_ms") or []]
    search_icis = [value for value in icis if 20.0 <= value <= 80.0]
    buzz_icis = [value for value in icis if value <= 12.0]
    rows = [
        {
            "label": f"search train ({CLICK_SEARCH_ICI_MS:g} ms truth)",
            "expected": CLICK_SEARCH_ICI_MS,
            "measured": round(float(np.median(search_icis)), 4) if search_icis else None,
            "error": round(float(np.median(search_icis)) - CLICK_SEARCH_ICI_MS, 4) if search_icis else None,
            "count": len(search_icis),
        },
        {
            "label": f"feeding buzz ({CLICK_BUZZ_ICI_MS:g} ms truth)",
            "expected": CLICK_BUZZ_ICI_MS,
            "measured": round(float(np.median(buzz_icis)), 4) if buzz_icis else None,
            "error": round(float(np.median(buzz_icis)) - CLICK_BUZZ_ICI_MS, 4) if buzz_icis else None,
            "count": len(buzz_icis),
        },
    ]
    check = _check_result(
        "click_timing",
        "Click timing and feeding buzz ICI",
        unit="ms",
        tolerance=TOLERANCES["ici_ms"],
        rows=rows,
        method=(
            f"96 kHz synthetic train: {len(truth)} clicks, {CLICK_SEARCH_ICI_MS:g} ms search "
            f"phase then {CLICK_BUZZ_ICI_MS:g} ms buzz; TKEO detector with default thresholds."
        ),
    )
    check["detected_clicks"] = int(result.get("click_count") or 0)
    return check


def check_praat_harmonic() -> dict[str, Any]:
    """Recover the fundamental of a harmonic signal with the Praat pitch tracker."""
    sample_rate = 44_100
    times = np.arange(int(1.0 * sample_rate)) / float(sample_rate)
    y = np.zeros_like(times)
    for harmonic in range(1, 11):
        y += (1.0 / harmonic) * np.sin(2.0 * np.pi * PRAAT_F0_HZ * harmonic * times)
    y = (0.3 * y / max(float(np.max(np.abs(y))), 1e-9)).astype(np.float32)
    fade = np.ones_like(y)
    ramp = int(0.02 * sample_rate)
    fade[:ramp] = np.linspace(0.0, 1.0, ramp)
    fade[-ramp:] = np.linspace(1.0, 0.0, ramp)
    y = (y * fade).astype(np.float32)
    features = extract_praat_features(y=y, sr=sample_rate, taxon_id="universal")
    measured = float(features["summary"].get("avg_pitch_hz") or 0.0)
    rows = [
        {
            "label": f"{PRAAT_F0_HZ:g} Hz harmonic series",
            "expected": PRAAT_F0_HZ,
            "measured": round(measured, 3),
            "error": round(measured - PRAAT_F0_HZ, 3),
        }
    ]
    return _check_result(
        "praat_harmonic",
        "Praat harmonic ground truth",
        unit="Hz",
        tolerance=TOLERANCES["f0_hz"],
        rows=rows,
        method="10-harmonic complex at 250 Hz, 44.1 kHz, autocorrelation pitch tracker (universal taxon).",
    )


def check_deployment_scalability() -> dict[str, Any]:
    """Time a six-file 96 kHz deployment and record its real-time factor and peak memory."""
    sample_rate = 96_000
    folder = tempfile.mkdtemp(prefix="biosuite-scale-")
    try:
        rng = np.random.default_rng(3)
        pulse = _synthetic_click(sample_rate)
        for index in range(SCALABILITY_FILES):
            total = int(SCALABILITY_SECONDS * sample_rate)
            y = rng.normal(0.0, 0.0015, total).astype(np.float32)
            for click_time in np.arange(0.5, SCALABILITY_SECONDS - 0.5, 0.12):
                start = int(click_time * sample_rate)
                y[start:start + pulse.size] += pulse
            sf.write(
                os.path.join(folder, f"deploy_{index:02d}.wav"),
                y,
                sample_rate,
                subtype="PCM_16",
            )
            del y

        paths = sorted(
            os.path.join(folder, name)
            for name in os.listdir(folder)
            if name.lower().endswith(AUDIO_SUFFIXES)
        )
        tracemalloc.start()
        started = time.perf_counter()
        analyzed = 0
        total_clicks = 0
        for path in paths:
            result = analyze_audio_file(path)
            analyzed += 1
            total_clicks += int(result.get("click_count") or 0)
        runtime = time.perf_counter() - started
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    finally:
        shutil.rmtree(folder, ignore_errors=True)

    audio_seconds = analyzed * SCALABILITY_SECONDS
    rtf = audio_seconds / runtime if runtime > 0 else 0.0
    rows = [
        {"label": "files analyzed", "expected": SCALABILITY_FILES, "measured": analyzed, "error": 0},
        {"label": "audio processed (s)", "expected": audio_seconds, "measured": round(audio_seconds, 2), "error": 0.0},
        {"label": "wall-clock runtime (s)", "expected": None, "measured": round(runtime, 3), "error": None},
        {"label": "real-time factor (audio / runtime)", "expected": None, "measured": round(rtf, 3), "error": None},
        {"label": "peak traced memory (MB)", "expected": None, "measured": round(peak / 1024.0 / 1024.0, 2), "error": None},
        {"label": "clicks detected", "expected": None, "measured": total_clicks, "error": None},
    ]
    check = _check_result(
        "deployment_scalability",
        "Deployment scalability and memory",
        unit="mixed",
        tolerance=0.0,
        rows=rows,
        method=(
            f"{SCALABILITY_FILES} x {SCALABILITY_SECONDS:g} s files at 96 kHz through the full "
            "deployment path (clicks, whistles, GPL, acoustic indices) under tracemalloc."
        ),
        notes="Not a pass/fail accuracy check: it records throughput and peak traced memory.",
    )
    check["passed"] = analyzed == SCALABILITY_FILES
    check["real_time_factor"] = round(rtf, 3)
    check["peak_memory_mb"] = round(peak / 1024.0 / 1024.0, 2)
    return check


PROOF_CHECKS = (
    check_spl_calibration,
    check_ultrasonic_nyquist,
    check_tdoa_bearing,
    check_click_timing,
    check_praat_harmonic,
    check_deployment_scalability,
)


# ---------------------------------------------------------------------------
# Proof rendering
# ---------------------------------------------------------------------------


def _proof_rows(checks: Sequence[dict[str, Any]]) -> list[list[str]]:
    rows: list[list[str]] = []
    for check in checks:
        for row in check["rows"]:
            rows.append(
                [
                    check["title"],
                    str(row.get("label", "")),
                    _fmt(row.get("expected"), 3),
                    _fmt(row.get("measured"), 3),
                    _fmt(row.get("error"), 4),
                    "n/a"
                    if check["unit"] == "mixed"
                    else f"{_fmt(check['tolerance'], 3)} {check['unit']}",
                    _fmt(bool(check["passed"])),
                ]
            )
    return rows


def proof_to_markdown(proof: dict[str, Any]) -> str:
    checks = proof["checks"]
    lines = [
        "# Physical and DSP validation proof",
        "",
        f"Bioacoustics Suite v{proof['app_version']} — generated {proof['generated_at_utc']}.",
        "",
        f"Overall result: **{'PASS' if proof['all_passed'] else 'FAIL'}** "
        f"({sum(1 for check in checks if check['passed'])}/{len(checks)} checks within tolerance).",
        "",
        "| Check | Case | Expected | Measured | Error | Tolerance | Status |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in _proof_rows(checks):
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## Method for each check")
    lines.append("")
    for check in checks:
        lines.append(f"- **{check['title']}** — {check['method']}")
        if check.get("notes"):
            lines.append(f"  Note: {check['notes']}")
    extra = proof.get("scalability")
    if extra:
        lines.extend(
            [
                "",
                "## Deployment throughput",
                "",
                f"- Real-time factor: **{extra['real_time_factor']}x** "
                f"(audio seconds divided by wall-clock seconds).",
                f"- Peak traced memory: **{extra['peak_memory_mb']} MB**.",
                "- Measured inside the process with `tracemalloc`, so the runtime is slightly "
                "pessimistic; compare runs on the same machine only.",
            ]
        )
    environment = proof.get("environment") or {}
    lines.extend(
        [
            "",
            "## Environment",
            "",
            f"- Python {environment.get('python')} on {environment.get('platform')}",
            f"- numpy {environment.get('numpy')}, scipy {environment.get('scipy')}, "
            f"librosa {environment.get('librosa')}",
            "",
            "These checks prove arithmetic and DSP correctness. They do not measure field "
            "detector performance; use `biosuite benchmark --mode real` and "
            "`biosuite validate --real-dir` for that.",
            "",
        ]
    )
    return "\n".join(lines)


def proof_to_tex(proof: dict[str, Any]) -> str:
    rows = _proof_rows(proof["checks"])
    lines = [
        "% Generated by biosuite validate. Requires \\usepackage{booktabs}.",
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\caption{Physical and DSP validation proof, Bioacoustics Suite v"
        + _tex_escape(proof["app_version"])
        + ".}",
        "  \\label{tab:validation-proof}",
        "  \\small",
        "  \\begin{tabular}{llrrrrr}",
        "    \\toprule",
        "    Check & Case & Expected & Measured & Error & Tolerance & Status \\\\",
        "    \\midrule",
    ]
    for row in rows:
        lines.append("    " + " & ".join(_tex_escape(value) for value in row) + " \\\\")
    lines.extend(
        [
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _environment() -> dict[str, Any]:
    import platform
    import sys

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "librosa": librosa.__version__,
        "scipy": __import__("scipy").__version__,
        "executable": sys.executable,
    }


def run_validation_proof(output_dir: str = "benchmarks") -> dict[str, Any]:
    """Run every physical proof check and write JSON, Markdown and LaTeX tables."""
    checks = [check() for check in PROOF_CHECKS]
    proof = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "app_version": APP_VERSION,
        "tolerances": dict(TOLERANCES),
        "checks": checks,
        "all_passed": all(check["passed"] for check in checks),
        "scalability": {
            "real_time_factor": checks[-1].get("real_time_factor"),
            "peak_memory_mb": checks[-1].get("peak_memory_mb"),
        },
        "environment": _environment(),
    }
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "validation_proof.json")
    md_path = os.path.join(output_dir, "validation_proof.md")
    tex_path = os.path.join(output_dir, "validation_proof.tex")
    atomic_write_json(json_path, proof)
    atomic_write_text(md_path, proof_to_markdown(proof))
    atomic_write_text(tex_path, proof_to_tex(proof))
    proof["outputs"] = {"json": json_path, "markdown": md_path, "latex": tex_path}
    return proof


# ---------------------------------------------------------------------------
# Real data validation
# ---------------------------------------------------------------------------


def _audio_sanity(mono: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Physical sanity measures for one real recording: band energy, SNR spread, level."""
    if mono.size < 1024:
        return {
            "in_band_energy_fraction": None,
            "snr_p10_db": None,
            "snr_median_db": None,
            "snr_p90_db": None,
            "rms_dbfs": None,
            "peak_dbfs": None,
        }
    freqs, psd = welch(mono, fs=float(sample_rate), nperseg=int(min(4096, mono.size)))
    nyquist = sample_rate / 2.0
    high = min(11_000.0, nyquist * 0.95)
    band = (freqs >= 1000.0) & (freqs <= high)
    total = float(np.sum(psd)) if psd.size else 0.0
    in_band = float(np.sum(psd[band])) if np.any(band) else 0.0
    fraction = in_band / total if total > 0 else None

    # Frame SNR: per-frame peak bin power over the frame median bin power.
    n_fft = int(min(2048, 1 << int(math.floor(math.log2(max(64, mono.size))))))
    stft = np.abs(librosa.stft(np.asarray(mono, dtype=np.float32), n_fft=n_fft, hop_length=max(1, n_fft // 2)))
    if stft.size:
        frame_median = np.median(stft, axis=0) + 1e-12
        frame_peak = np.max(stft, axis=0)
        frame_snr = 20.0 * np.log10(np.maximum(frame_peak, 1e-12) / frame_median)
        snr = {
            "snr_p10_db": round(float(np.percentile(frame_snr, 10)), 3),
            "snr_median_db": round(float(np.median(frame_snr)), 3),
            "snr_p90_db": round(float(np.percentile(frame_snr, 90)), 3),
        }
    else:
        snr = {"snr_p10_db": None, "snr_median_db": None, "snr_p90_db": None}

    rms = float(np.sqrt(np.mean(np.asarray(mono, dtype=np.float64) ** 2))) + 1e-12
    peak = float(np.max(np.abs(mono))) + 1e-12
    return {
        "in_band_energy_fraction": round(fraction, 4) if fraction is not None else None,
        **snr,
        "rms_dbfs": round(20.0 * math.log10(rms), 2),
        "peak_dbfs": round(20.0 * math.log10(peak), 2),
    }


def _index_bounds(indices: dict[str, Any]) -> dict[str, Any]:
    """Check that acoustic indices sit inside their mathematical bounds."""
    aci = indices.get("aci")
    adi = indices.get("adi")
    aei = indices.get("aei")
    bio = indices.get("bio")
    ndsi = indices.get("ndsi")
    checks = {
        "aci_non_negative": None if aci is None else bool(float(aci) >= 0.0),
        "adi_unit_interval": None if adi is None else bool(0.0 <= float(adi) <= 1.0),
        "aei_unit_interval": None if aei is None else bool(0.0 <= float(aei) <= 1.0),
        "bio_non_negative": None if bio is None else bool(float(bio) >= 0.0),
        "ndsi_unit_interval": None if ndsi is None else bool(-1.0 <= float(ndsi) <= 1.0),
    }
    valid = [value for value in checks.values() if value is not None]
    checks["passed"] = bool(valid) and all(valid)
    return checks


def _ici_summary(clicks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    values = [float(click["ici_ms"]) for click in clicks if click.get("ici_ms") is not None]
    if not values:
        return {"count": 0, "median_ms": None, "p10_ms": None, "p90_ms": None}
    return {
        "count": len(values),
        "median_ms": round(float(np.median(values)), 3),
        "p10_ms": round(float(np.percentile(values, 10)), 3),
        "p90_ms": round(float(np.percentile(values, 90)), 3),
    }


def _spectrogram_figure(
    mono: np.ndarray,
    sample_rate: int,
    *,
    clicks: Sequence[dict[str, Any]],
    whistles: Sequence[dict[str, Any]],
    title: str,
    path: str,
) -> str:
    """Write a 300 DPI diagnostic spectrogram with click and whistle overlays."""
    n_fft = 1024
    hop = max(1, n_fft // 4)
    stft = np.abs(librosa.stft(np.asarray(mono, dtype=np.float32), n_fft=n_fft, hop_length=hop, window="hann"))
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(stft.shape[1]), sr=sample_rate, hop_length=hop)
    # Reference the display to a high percentile, not the single loudest bin, so one
    # loud transient does not compress every other signal below the colour floor.
    reference = float(np.percentile(stft, 99.9)) or float(np.max(stft)) or 1.0
    db = 20.0 * np.log10(np.maximum(stft, 1e-20) / reference)

    figure, axis = plt.subplots(figsize=(10.0, 4.8))
    mesh = axis.pcolormesh(times, freqs / 1000.0, db, shading="auto", cmap="magma", vmin=-70.0, vmax=3.0)
    colourbar = figure.colorbar(mesh, ax=axis, pad=0.01)
    colourbar.set_label("Magnitude (dB re 99.9th percentile)")
    for click in clicks[:400]:
        axis.axvline(float(click["time_sec"]), color="#7dd3fc", alpha=0.45, linewidth=0.5)
    for whistle in whistles:
        contour = whistle.get("contour_hz") or []
        if len(contour) < 2:
            continue
        start = float(whistle["start_sec"])
        stop = float(whistle["end_sec"])
        axis.plot(
            np.linspace(start, stop, len(contour)),
            np.asarray(contour, dtype=float) / 1000.0,
            color="#f472b6",
            linewidth=1.1,
        )
    axis.set_ylim(0.0, min(sample_rate / 2000.0, 48.0))
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Frequency (kHz)")
    axis.set_title(title, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)
    return path


def _score_ground_truth(
    gt_dir: str,
    files: Sequence[dict[str, Any]],
    iou_threshold: float = 0.1,
) -> dict[str, Any]:
    """IoU-match detections against Raven selection tables in ``gt_dir``."""
    tables: list[dict[str, Any]] = []
    for name in sorted(os.listdir(gt_dir)):
        if not name.lower().endswith((".txt", ".tsv")):
            continue
        text = open(os.path.join(gt_dir, name), encoding="utf-8", errors="replace").read()
        tables.extend(parse_raven_selection_table(text, default_filename=name))

    totals = {"true_positives": 0, "false_positives": 0, "false_negatives": 0}
    per_file: list[dict[str, Any]] = []
    duration_total = 0.0
    for entry in files:
        filename = entry["filename"]
        truth = [
            (float(row["start_time"]), float(row["end_time"]))
            for row in tables
            if os.path.basename(str(row.get("filename") or "")) == filename
        ]
        predicted = [(float(c["time_sec"]), float(c["time_sec"]) + 0.01) for c in entry["clicks"]]
        score = score_events(truth, predicted, float(entry["duration_sec"] or 0.0), iou_threshold)
        for key in totals:
            totals[key] += int(score[key])
        duration_total += float(entry["duration_sec"] or 0.0)
        per_file.append({"filename": filename, "truth_count": len(truth), **score})

    tp, fp, fn = totals["true_positives"], totals["false_positives"], totals["false_negatives"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    hours = duration_total / 3600.0
    return {
        "iou_threshold": iou_threshold,
        "reviewed_hours": round(hours, 4),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "false_positives_per_hour": round(fp / hours, 4) if hours else 0.0,
        "per_file": per_file,
    }


def run_real_validation(
    real_dir: str,
    output_dir: str = "benchmarks",
    *,
    gt_dir: Optional[str] = None,
    max_seconds: Optional[float] = 60.0,
    figure_files: int = 6,
) -> dict[str, Any]:
    """Run the full pipeline on real recordings and write sanity, figures and manifests."""
    if not os.path.isdir(real_dir):
        raise ValueError(f"Real-data directory not found: {real_dir}")
    os.makedirs(output_dir, exist_ok=True)
    names = sorted(
        name
        for name in os.listdir(real_dir)
        if name.lower().endswith(AUDIO_SUFFIXES) and os.path.isfile(os.path.join(real_dir, name))
    )
    if not names:
        raise ValueError(f"No .wav or .flac files in {real_dir}")
    if gt_dir is not None and not os.path.isdir(gt_dir):
        raise ValueError(f"Ground-truth directory not found: {gt_dir}")

    entries: list[dict[str, Any]] = []
    manifest_files: list[dict[str, Any]] = []
    figures: list[str] = []
    for index, name in enumerate(names):
        path = os.path.join(real_dir, name)
        result = analyze_audio_file(path, max_seconds=max_seconds)
        # Read only the analysis window so long deployment files stay bounded in memory.
        info = sf.info(path)
        sample_rate = int(info.samplerate)
        frames = -1 if not max_seconds else max(1, int(float(max_seconds) * sample_rate))
        data, _rate = sf.read(path, frames=frames, dtype="float32", always_2d=False)
        array = np.asarray(data, dtype=np.float32)
        if array.ndim > 1:
            array = np.mean(array, axis=1)
        sanity = _audio_sanity(array, int(sample_rate))
        indices = compute_indices(array, int(sample_rate)) if array.size >= 1024 else {}
        entry = {
            "filename": name,
            "sha256": sha256_file(path),
            "sample_rate": int(sample_rate),
            "duration_sec": result.get("duration_sec"),
            "analyzed_sec": result.get("duration_analyzed_sec"),
            "click_count": result.get("click_count"),
            "buzz_count": result.get("buzz_count"),
            "whistle_count": result.get("whistle_count"),
            "gpl_count": result.get("gpl_count"),
            "aci": result.get("aci"),
            "adi": result.get("adi"),
            "aei": result.get("aei"),
            "bio": result.get("bio"),
            "ndsi": result.get("ndsi"),
            "sanity": sanity,
            "ici": _ici_summary(result.get("clicks") or []),
            "index_bounds": _index_bounds(indices),
            "praat_f0_hz": None,
            "error": result.get("error"),
            "clicks": result.get("clicks") or [],
        }
        try:
            praat = extract_praat_features(y=array, sr=int(sample_rate), taxon_id="universal")
            entry["praat_f0_hz"] = praat["summary"].get("avg_pitch_hz")
        except (RuntimeError, ValueError, OSError):
            entry["praat_f0_hz"] = None
        if index < figure_files:
            figure_path = os.path.join(
                output_dir, f"real_spectrogram_{os.path.splitext(name)[0]}.png"
            )
            _spectrogram_figure(
                array,
                int(sample_rate),
                clicks=entry["clicks"],
                whistles=result.get("whistles") or [],
                title=f"{name} — {sample_rate / 1000.0:g} kHz native, clicks and whistle contours",
                path=figure_path,
            )
            figures.append(os.path.basename(figure_path))
        manifest_files.append(
            {
                "filename": name,
                "sha256": entry["sha256"],
                "sample_rate": entry["sample_rate"],
                "duration_sec": entry["duration_sec"],
                "analyzed_sec": entry["analyzed_sec"],
            }
        )
        entries.append(entry)

    ground_truth = _score_ground_truth(gt_dir, entries) if gt_dir else None
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "app_version": APP_VERSION,
        "real_dir": os.path.abspath(real_dir),
        "max_seconds": max_seconds,
        "files": entries,
        "figures": figures,
        "ground_truth": ground_truth,
        "environment": _environment(),
    }
    markdown_path = os.path.join(output_dir, "real_validation.md")
    tex_path = os.path.join(output_dir, "real_validation.tex")
    atomic_write_text(markdown_path, real_validation_to_markdown(report))
    atomic_write_text(tex_path, real_validation_to_tex(report))
    manifest_path = os.path.join(output_dir, "run_manifest.json")
    atomic_write_json(
        manifest_path,
        {
            "schema_version": 1,
            "app_version": APP_VERSION,
            "created_at_utc": report["generated_at_utc"],
            "mode": "real_validation",
            "real_dir": report["real_dir"],
            "max_seconds": max_seconds,
            "ground_truth_iou_threshold": None if ground_truth is None else ground_truth["iou_threshold"],
            "files": manifest_files,
            "figures": figures,
            "outputs": {
                "report_markdown": os.path.basename(markdown_path),
                "report_latex": os.path.basename(tex_path),
            },
        },
    )
    report["outputs"] = {
        "markdown": markdown_path,
        "latex": tex_path,
        "manifest": manifest_path,
        "figures": figures,
    }
    return report


def real_validation_to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Real-data validation",
        "",
        f"Bioacoustics Suite v{report['app_version']} — generated {report['generated_at_utc']}.",
        "",
        f"Input folder: `{report['real_dir']}`. Analysis window: "
        + ("whole file" if not report["max_seconds"] else f"{report['max_seconds']:g} s per file")
        + ".",
        "",
        "Detections come from the default TKEO click, whistle-contour, GPL and acoustic-index "
        "settings. These are physical sanity checks, not field accuracy claims: accuracy needs "
        "human Raven Pro selections and the `--gt-dir` option.",
        "",
        "## Per-file detections and physical sanity",
        "",
        "| File | Rate (kHz) | File length (s) | Analyzed (s) | Clicks | Buzzes | Whistles | GPL | "
        "ACI | ADI | AEI | BIO | NDSI | In-band energy | Median SNR (dB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: |",
    ]
    for entry in report["files"]:
        sanity = entry["sanity"]
        lines.append(
            "| "
            + " | ".join(
                [
                    entry["filename"],
                    _fmt(entry["sample_rate"] / 1000.0, 1),
                    _fmt(entry["duration_sec"], 2),
                    _fmt(entry["analyzed_sec"], 2),
                    _fmt(entry["click_count"]),
                    _fmt(entry["buzz_count"]),
                    _fmt(entry["whistle_count"]),
                    _fmt(entry["gpl_count"]),
                    _fmt(entry["aci"], 3),
                    _fmt(entry["adi"], 3),
                    _fmt(entry["aei"], 3),
                    _fmt(entry["bio"], 2),
                    _fmt(entry["ndsi"], 3),
                    _fmt(sanity["in_band_energy_fraction"], 3),
                    _fmt(sanity["snr_median_db"], 1),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Inter-click interval and index bounds",
            "",
            "| File | ICI count | Median ICI (ms) | ICI p10 (ms) | ICI p90 (ms) | Index bounds |",
            "| :--- | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for entry in report["files"]:
        ici = entry["ici"]
        lines.append(
            f"| {entry['filename']} | {_fmt(ici['count'])} | {_fmt(ici['median_ms'], 2)} | "
            f"{_fmt(ici['p10_ms'], 2)} | {_fmt(ici['p90_ms'], 2)} | "
            f"{'pass' if entry['index_bounds']['passed'] else 'review'} |"
        )

    lines.extend(
        [
            "",
            "Expected bounds: ACI >= 0, 0 <= ADI <= 1, 0 <= AEI <= 1, BIO >= 0, -1 <= NDSI <= +1.",
            "",
        ]
    )
    ground_truth = report.get("ground_truth")
    if ground_truth:
        lines.extend(
            [
                "## IoU-matched event scores against Raven Pro selections",
                "",
                f"IoU threshold {ground_truth['iou_threshold']}, "
                f"{ground_truth['reviewed_hours']} analyzed hours.",
                "",
                "| Precision | Recall | F1 | False positives / hour | TP | FP | FN |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {_fmt(ground_truth['precision'], 3)} | {_fmt(ground_truth['recall'], 3)} | "
                f"{_fmt(ground_truth['f1'], 3)} | {_fmt(ground_truth['false_positives_per_hour'], 2)} | "
                f"{ground_truth['true_positives']} | {ground_truth['false_positives']} | "
                f"{ground_truth['false_negatives']} |",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Ground truth",
                "",
                "No `--gt-dir` was supplied, so no precision, recall or false-positive rate is "
                "reported. Provide Raven Pro selection tables to compute IoU-matched scores.",
                "",
            ]
        )
    if report["figures"]:
        lines.append("## Figures")
        lines.append("")
        for figure in report["figures"]:
            lines.append(f"- `{figure}` (300 DPI, native-rate spectrogram with click and whistle overlays)")
        lines.append("")
    lines.extend(
        [
            "## Provenance",
            "",
            "`run_manifest.json` in this folder records the SHA-256 hash, sample rate and duration "
            "of every input recording, plus the analysis window and the ground-truth threshold.",
            "",
            "Real recordings are not redistributed with this repository. Cite the provider of the "
            "recordings you used, not both: Watkins Marine Mammal Sound Database (Woods Hole "
            "Oceanographic Institution and New Bedford Whaling Museum, www.whalingmuseum.org), "
            "doi:10.1121/2.0000358; or NOAA SanctSound Raw Passive Acoustic Data (NOAA Office of "
            "National Marine Sanctuaries and U.S. Navy), doi:10.25921/saca-sp25, archived by NOAA "
            "NCEI. Also cite the individual deployment and its calibration sheet.",
            "",
        ]
    )
    return "\n".join(lines)


def real_validation_to_tex(report: dict[str, Any]) -> str:
    lines = [
        "% Generated by biosuite validate --real-dir. Requires \\usepackage{booktabs}.",
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\caption{Real-recording detection counts and acoustic indices.}",
        "  \\label{tab:real-validation}",
        "  \\small",
        "  \\begin{tabular}{lrrrrrrrr}",
        "    \\toprule",
        "    File & Rate (kHz) & Clicks & Buzzes & Whistles & GPL & ACI & ADI & NDSI \\\\",
        "    \\midrule",
    ]
    for entry in report["files"]:
        lines.append(
            "    "
            + " & ".join(
                _tex_escape(value)
                for value in (
                    entry["filename"],
                    _fmt(entry["sample_rate"] / 1000.0, 1),
                    _fmt(entry["click_count"]),
                    _fmt(entry["buzz_count"]),
                    _fmt(entry["whistle_count"]),
                    _fmt(entry["gpl_count"]),
                    _fmt(entry["aci"], 3),
                    _fmt(entry["adi"], 3),
                    _fmt(entry["ndsi"], 3),
                )
            )
            + " \\\\"
        )
    lines.extend(["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""])
    ground_truth = report.get("ground_truth")
    if ground_truth:
        lines.extend(
            [
                "\\begin{table}[htbp]",
                "  \\centering",
                f"  \\caption{{Event scores at IoU {_tex_escape(_fmt(ground_truth['iou_threshold'], 2))}.}}",
                "  \\label{tab:real-validation-scores}",
                "  \\begin{tabular}{rrrrrr}",
                "    \\toprule",
                "    Precision & Recall & F1 & FP/hour & TP & FN \\\\",
                "    \\midrule",
                "    "
                + " & ".join(
                    _tex_escape(_fmt(value, 3))
                    for value in (
                        ground_truth["precision"],
                        ground_truth["recall"],
                        ground_truth["f1"],
                        ground_truth["false_positives_per_hour"],
                        ground_truth["true_positives"],
                        ground_truth["false_negatives"],
                    )
                )
                + " \\\\",
                "    \\bottomrule",
                "  \\end{tabular}",
                "\\end{table}",
                "",
            ]
        )
    return "\n".join(lines)
