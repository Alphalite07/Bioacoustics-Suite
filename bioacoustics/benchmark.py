"""Offline event-level PAM benchmarks and deterministic synthetic SNR tests."""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Any, Iterable, Sequence

import numpy as np
import soundfile as sf

from .dolphin import (
    _click_envelope,
    _click_noise_statistics,
    _click_peak_indices,
    detect_dolphin_clicks,
)
from .manifest import atomic_write_json, atomic_write_text, write_run_manifest
from .pam_suite import parse_raven_selection_table


DEFAULT_SNR_LEVELS = (20.0, 10.0, 5.0, 0.0, -5.0, -10.0)


def interval_iou(left: tuple[float, float], right: tuple[float, float]) -> float:
    intersection = max(0.0, min(left[1], right[1]) - max(left[0], right[0]))
    union = max(left[1], right[1]) - min(left[0], right[0])
    return intersection / union if union > 0 else 0.0


def score_events(
    truth: Sequence[tuple[float, float]],
    predicted: Sequence[tuple[float, float]],
    duration_sec: float,
    iou_threshold: float = 0.1,
) -> dict[str, Any]:
    """Greedily match event intervals by IoU and report event-level scores."""
    candidates = sorted(
        (
            (interval_iou(reference, detection), truth_index, pred_index)
            for truth_index, reference in enumerate(truth)
            for pred_index, detection in enumerate(predicted)
        ),
        reverse=True,
    )
    matched_truth: set[int] = set()
    matched_predictions: set[int] = set()
    for overlap, truth_index, pred_index in candidates:
        if overlap < iou_threshold:
            break
        if truth_index not in matched_truth and pred_index not in matched_predictions:
            matched_truth.add(truth_index)
            matched_predictions.add(pred_index)

    tp = len(matched_truth)
    fp = len(predicted) - len(matched_predictions)
    fn = len(truth) - tp
    return _metrics_from_counts(tp, fp, fn, duration_sec)


def _metrics_from_counts(tp: int, fp: int, fn: int, duration_sec: float) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    hours = max(float(duration_sec), 0.0) / 3600.0
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "false_positives_per_hour": round(fp / hours, 4) if hours else 0.0,
    }


def _click_events(y: np.ndarray, sample_rate: int) -> list[tuple[float, float]]:
    signal = np.asarray(y, dtype=np.float32)
    if signal.ndim == 2:
        signal = np.mean(signal, axis=1)
    result = detect_dolphin_clicks(signal, sample_rate)
    return [
        (max(0.0, float(event["time_sec"]) - 0.001), float(event["time_sec"]) + 0.001)
        for event in result["clicks"]
    ]


def _iter_envelope_windows(
    audio_path: str, chunk_frames: int, overlap_frames: int
) -> Iterable[tuple[int, int, int, np.ndarray]]:
    """Yield each non-overlapping core with enough surrounding samples for stable filtering."""
    with sf.SoundFile(audio_path) as source:
        sample_rate = int(source.samplerate)
        total_frames = len(source)
        for core_start in range(0, total_frames, chunk_frames):
            core_end = min(total_frames, core_start + chunk_frames)
            read_start = max(0, core_start - overlap_frames)
            read_end = min(total_frames, core_end + overlap_frames)
            source.seek(read_start)
            frames = source.read(
                read_end - read_start, dtype="float32", always_2d=True
            )
            mono = np.mean(frames, axis=1)
            envelope = _click_envelope(mono, sample_rate)
            yield core_start, core_end, read_start, envelope


def _stream_click_events(
    audio_path: str,
    *,
    chunk_seconds: float = 30.0,
    overlap_seconds: float = 0.25,
) -> list[tuple[float, float]]:
    """Detect click events in bounded-memory windows with shared file-level thresholds."""
    if not np.isfinite(chunk_seconds) or chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be finite and positive.")
    if (
        not np.isfinite(overlap_seconds)
        or overlap_seconds < 0.05
        or overlap_seconds >= chunk_seconds
    ):
        raise ValueError("chunk_overlap_seconds must be at least 0.05 and less than chunk_seconds.")

    info = sf.info(audio_path)
    sample_rate = int(info.samplerate)
    total_frames = int(info.frames)
    if sample_rate <= 0 or total_frames <= 0:
        raise ValueError(f"Audio recording is empty or has invalid stream metadata: {audio_path}")
    chunk_frames = max(1, int(round(chunk_seconds * sample_rate)))
    overlap_frames = max(1, int(round(overlap_seconds * sample_rate)))

    stride = max(1, total_frames // 200_000)
    sampled_parts: list[np.ndarray] = []
    maximum = 0.0
    for core_start, core_end, read_start, envelope in _iter_envelope_windows(
        audio_path, chunk_frames, overlap_frames
    ):
        offset = core_start - read_start
        core = envelope[offset : offset + (core_end - core_start)]
        first_sample = (-core_start) % stride
        sampled_parts.append(core[first_sample::stride])
        maximum = max(maximum, float(np.max(core)))

    samples = np.concatenate(sampled_parts)
    median = float(np.median(samples))
    robust_std = 1.4826 * (float(np.median(np.abs(samples - median))) + 1e-12)

    peak_frames: list[int] = []
    for core_start, core_end, read_start, envelope in _iter_envelope_windows(
        audio_path, chunk_frames, overlap_frames
    ):
        local_peaks = _click_peak_indices(
            envelope,
            sample_rate,
            median=median,
            robust_std=robust_std,
            maximum=maximum,
        )
        absolute_peaks = read_start + local_peaks
        peak_frames.extend(
            int(frame)
            for frame in absolute_peaks
            if core_start <= frame < core_end
        )

    # Core ownership already prevents duplicate windows; the one-frame guard handles
    # a boundary maximum whose filtered position shifts by one sample across contexts.
    unique_frames: list[int] = []
    for frame in sorted(peak_frames):
        if not unique_frames or frame - unique_frames[-1] > 1:
            unique_frames.append(frame)
    return [
        (
            max(0.0, round(frame / sample_rate, 5) - 0.001),
            round(frame / sample_rate, 5) + 0.001,
        )
        for frame in unique_frames[:2000]
    ]


def run_real_benchmark(
    input_dir: str,
    ground_truth_path: str,
    output_dir: str = "benchmarks",
    iou_threshold: float = 0.1,
    target_labels: str = "click,buzz",
    chunk_seconds: float = 30.0,
    chunk_overlap_seconds: float = 0.25,
) -> dict[str, Any]:
    """Run the click detector against Raven Pro selection-table event intervals."""
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Audio folder not found: {input_dir}")
    if not os.path.isfile(ground_truth_path):
        raise FileNotFoundError(f"Ground-truth selection table not found: {ground_truth_path}")

    audio_paths: dict[str, str] = {}
    for root, _, filenames in os.walk(input_dir):
        for filename in filenames:
            if filename.lower().endswith((".wav", ".flac")):
                audio_paths.setdefault(filename.lower(), os.path.join(root, filename))
    try:
        with open(ground_truth_path, "r", encoding="utf-8-sig") as source:
            annotations = parse_raven_selection_table(source.read(), campaign="benchmark")
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        raise ValueError(f"Could not parse Raven selection table: {exc}") from exc
    if not annotations:
        raise ValueError("Raven selection table is empty or contains no valid selection rows.")
    labels = tuple(label.strip().lower() for label in target_labels.split(",") if label.strip())
    grouped_truth: dict[str, list[tuple[float, float]]] = {}
    for annotation in annotations:
        if labels and not any(label in annotation["label"].lower() for label in labels):
            continue
        name = os.path.basename(annotation["filename"]).lower()
        grouped_truth.setdefault(name, []).append(
            (float(annotation["start_time"]), float(annotation["end_time"]))
        )

    if not grouped_truth:
        raise ValueError("The selection table contains no valid events matching --target-labels.")
    missing = sorted(set(grouped_truth) - set(audio_paths))
    if missing:
        raise FileNotFoundError(f"No matching audio files found for Raven entries: {', '.join(missing)}")

    results = []
    total_true_positives = 0
    total_false_positives = 0
    total_false_negatives = 0
    total_duration = 0.0
    for name in sorted(grouped_truth):
        path = audio_paths[name]
        info = sf.info(path)
        sample_rate = int(info.samplerate)
        duration = int(info.frames) / float(sample_rate)
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError(f"Audio recording is empty or has invalid metadata: {path}")
        truth = grouped_truth[name]
        predicted = _stream_click_events(
            path,
            chunk_seconds=chunk_seconds,
            overlap_seconds=chunk_overlap_seconds,
        )
        metrics = score_events(truth, predicted, duration, iou_threshold)
        results.append(
            {
                "file": name,
                "sample_rate": sample_rate,
                "duration_sec": round(duration, 3),
                "metrics": metrics,
            }
        )
        total_true_positives += metrics["true_positives"]
        total_false_positives += metrics["false_positives"]
        total_false_negatives += metrics["false_negatives"]
        total_duration += duration

    return _write_benchmark_reports(
        {
            "mode": "real",
            "detector": "TKEO adaptive-MAD dolphin click detector",
            "iou_threshold": iou_threshold,
            "chunk_seconds": chunk_seconds,
            "chunk_overlap_seconds": chunk_overlap_seconds,
            "target_labels": list(labels),
            "files": results,
            "aggregate": _metrics_from_counts(
                total_true_positives,
                total_false_positives,
                total_false_negatives,
                total_duration,
            ),
        },
        output_dir,
    )


def _add_click(signal: np.ndarray, sample_rate: int, center_sec: float, frequency_hz: float) -> None:
    center = int(round(center_sec * sample_rate))
    half_length = max(8, int(round(sample_rate * 0.00025)))
    start = max(0, center - half_length)
    end = min(len(signal), center + half_length)
    indexes = np.arange(start, end)
    window = np.hanning(max(2, end - start)).astype(np.float32)
    signal[start:end] += 1.6 * window * np.sin(
        2 * np.pi * frequency_hz * (indexes - center) / sample_rate
    ).astype(np.float32)


def _synthetic_scene(
    sample_rate: int, duration_sec: float, snr_db: float, seed: int
) -> tuple[np.ndarray, list[tuple[float, float]], dict[str, int]]:
    if sample_rate < 80_000:
        raise ValueError("Synthetic ultrasonic benchmark requires a sample rate of at least 80 kHz.")
    signal = np.zeros(int(round(sample_rate * duration_sec)), dtype=np.float32)
    truth: list[tuple[float, float]] = []
    click_count = 0
    buzz_pulse_count = 0

    click_times = [0.28, 0.72, 1.16, 1.60, 2.04, 2.48]
    for when in click_times:
        if when + 0.01 < duration_sec:
            _add_click(signal, sample_rate, when, 32_000.0)
            truth.append((max(0.0, when - 0.001), when + 0.001))
            click_count += 1

    buzz_start = min(1.9, max(0.5, duration_sec * 0.62))
    for pulse_index in range(12):
        when = buzz_start + pulse_index * 0.006
        if when + 0.01 < duration_sec:
            _add_click(signal, sample_rate, when, 38_000.0)
            truth.append((when - 0.001, when + 0.001))
            buzz_pulse_count += 1

    whistle_count = 0
    whistle_start = min(0.6, duration_sec * 0.15)
    whistle_duration = min(0.25, max(0.0, duration_sec - whistle_start - 0.2))
    if whistle_duration >= 0.08:
        start = int(whistle_start * sample_rate)
        count = int(whistle_duration * sample_rate)
        t = np.arange(count, dtype=np.float32) / sample_rate
        sweep = np.linspace(20_000.0, 36_000.0, count, dtype=np.float32)
        phase = 2 * np.pi * np.cumsum(sweep) / sample_rate
        signal[start : start + count] += (
            0.25 * np.hanning(count) * np.sin(phase)
        ).astype(np.float32)
        whistle_count = 1

    rng = np.random.default_rng(seed)
    # 1/f^2 ocean ambient noise plus sporadic broadband transients, i.e. the
    # snapping-shrimp and flow-noise clutter that dominates real recordings.
    white = rng.normal(0.0, 1.0, len(signal))
    spectrum = np.fft.rfft(white)
    frequencies = np.fft.rfftfreq(len(white), d=1.0 / sample_rate)
    shaping = 1.0 / np.maximum(frequencies, 20.0)
    ambient = np.fft.irfft(spectrum * shaping, n=len(white))
    ambient = ambient / (np.sqrt(np.mean(ambient**2)) + 1e-12)
    clutter = np.zeros_like(ambient)
    for burst_index, when in enumerate((0.12, 0.58, 1.34, 1.82, 2.26, 2.66)):
        start = int(round(when * sample_rate))
        length = int(round(0.002 * sample_rate))
        if start >= len(clutter) - length:
            continue
        local = np.arange(length) / float(sample_rate)
        decay = np.exp(-local / 0.0003)
        carrier = np.sin(2 * np.pi * (18_000.0 + 2_000.0 * burst_index) * local)
        clutter[start : start + length] += (2.2 * decay * carrier).astype(np.float32)
    unit_noise = ambient + clutter

    band_low, band_high = 2_000.0, min(48_000.0, sample_rate * 0.45)
    clean_spectrum = np.fft.rfft(signal)
    clean_band = (frequencies >= band_low) & (frequencies < band_high)
    noise_spectrum = np.fft.rfft(unit_noise)
    signal_band_power = float(np.sum(np.abs(clean_spectrum[clean_band]) ** 2))
    noise_band_power = float(np.sum(np.abs(noise_spectrum[clean_band]) ** 2)) + 1e-18
    target_noise_band_power = signal_band_power / (10 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_band_power / noise_band_power)
    noise = (unit_noise * scale).astype(np.float32)
    noise_power = float(np.mean(noise**2))
    noise_rms = float(np.sqrt(noise_power))
    measured_snr_db = (
        float(10.0 * np.log10(signal_band_power / (noise_band_power * scale**2)))
        if signal_band_power > 0 and noise_power > 0
        else None
    )
    return signal + noise, truth, {
        "isolated_clicks": click_count,
        "buzz_pulses": buzz_pulse_count,
        "whistles": whistle_count,
        "noise_rms": float(noise_rms),
        "snr_band_hz": [band_low, band_high],
        "measured_snr_db": round(measured_snr_db, 3) if measured_snr_db is not None else None,
    }


def run_snr_benchmark(
    snr_levels: Iterable[float] = DEFAULT_SNR_LEVELS,
    output_dir: str = "benchmarks",
    seed: int = 42,
    sample_rate: int = 96_000,
    duration_sec: float = 3.0,
    iou_threshold: float = 0.1,
) -> dict[str, Any]:
    """Benchmark click-event detection in deterministic mixed synthetic scenes."""
    if duration_sec <= 0:
        raise ValueError("Synthetic benchmark duration must be positive.")
    rows = []
    for index, snr_db in enumerate(snr_levels):
        audio, truth, scene = _synthetic_scene(
            sample_rate, duration_sec, float(snr_db), seed + index
        )
        predicted = _click_events(audio, sample_rate)
        rows.append(
            {
                "snr_db": float(snr_db),
                "sample_rate": int(sample_rate),
                "duration_sec": float(duration_sec),
                "stimuli": scene,
                "metrics": score_events(truth, predicted, duration_sec, iou_threshold),
            }
        )
    return _write_benchmark_reports(
        {
            "mode": "synthetic_snr",
            "detector": "TKEO adaptive-MAD dolphin click detector",
            "seed": int(seed),
            "iou_threshold": iou_threshold,
            "rows": rows,
        },
        output_dir,
    )


def _write_benchmark_reports(result: dict[str, Any], output_dir: str) -> dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "results.json")
    markdown_path = os.path.join(output_dir, "results.md")
    latex_path = os.path.join(output_dir, "results.tex")
    if result["mode"] == "real":
        rows = [("Real dataset aggregate", result["aggregate"])]
    else:
        rows = [(f"{item['snr_db']:g} dB", item["metrics"]) for item in result["rows"]]
    headings = ("Condition", "Precision", "Recall", "F1", "False positives/hour")
    markdown = [
        f"# PAM benchmark results ({result['mode']})",
        "",
        f"Detector: {result['detector']}",
        "",
    ]
    if result["mode"] == "synthetic_snr":
        markdown.append(
            "Synthetic scenes mix dolphin clicks, a buzz and a whistle with 1/f^2 ocean "
            "ambient noise and sporadic broadband transients. SNR is measured in-band "
            "(2 kHz to 0.45 fs), so low-SNR rows model snapping shrimp and flow noise. "
            "Use `biosuite benchmark --mode real` with Raven Pro ground truth for field claims."
        )
        markdown.append("")
    markdown += [
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join("---" for _ in headings) + " |",
    ]
    latex = [
        r"\begin{tabular}{lrrrr}",
        r"\hline",
        "Condition & Precision & Recall & F1 & False positives/hour \\\\",
        r"\hline",
    ]
    for condition, metrics in rows:
        values = (
            condition,
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics["false_positives_per_hour"],
        )
        markdown.append("| " + " | ".join(str(value) for value in values) + " |")
        latex.append(
            f"{condition} & {metrics['precision']:.3f} & {metrics['recall']:.3f} "
            f"& {metrics['f1']:.3f} & {metrics['false_positives_per_hour']:.2f} \\\\"
        )
    latex.extend([r"\hline", r"\end{tabular}"])
    atomic_write_json(json_path, result)
    atomic_write_text(markdown_path, "\n".join(markdown) + "\n")
    atomic_write_text(latex_path, "\n".join(latex) + "\n")
    if result["mode"] == "synthetic_snr":
        _plot_snr_degradation(result, output_dir)
    for output_path in (json_path, markdown_path, latex_path):
        write_run_manifest(
            output_path,
            training_seed=result.get("seed"),
            extra={"benchmark_mode": result["mode"], "detector": result["detector"]},
        )
    return {**result, "outputs": {"json": json_path, "markdown": markdown_path, "latex": latex_path}}


def _plot_snr_degradation(result: dict[str, Any], output_dir: str) -> None:
    """Write a 300-DPI thesis figure of precision/recall/F1 vs in-band SNR."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - matplotlib is an optional plotting extra
        return
    rows = result.get("rows") or []
    if not rows:
        return
    snr = [float(row["snr_db"]) for row in rows]
    precision = [float(row["metrics"]["precision"]) for row in rows]
    recall = [float(row["metrics"]["recall"]) for row in rows]
    f1 = [float(row["metrics"]["f1"]) for row in rows]
    figure, axis = plt.subplots(figsize=(6.4, 4.0), dpi=300)
    axis.plot(snr, precision, marker="o", linewidth=1.4, label="Precision")
    axis.plot(snr, recall, marker="s", linewidth=1.4, label="Recall")
    axis.plot(snr, f1, marker="^", linewidth=1.4, label="F1")
    axis.set_xlabel("In-band SNR (dB)")
    axis.set_ylabel("Score")
    axis.set_ylim(0.0, 1.05)
    axis.set_xlim(min(snr), max(snr))
    axis.grid(True, linewidth=0.4, alpha=0.5)
    axis.legend(frameon=False, fontsize=8)
    axis.set_title("TKEO click detector: SNR degradation (synthetic)", fontsize=9)
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "snr_degradation.png"), dpi=300)
    plt.close(figure)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run offline PAM event-detection benchmarks.")
    parser.add_argument("--mode", choices=("snr", "real"), default="snr")
    parser.add_argument("--input-dir", help="Folder of WAV/FLAC recordings for real mode")
    parser.add_argument("--ground-truth", help="Raven Pro TSV selection table for real mode")
    parser.add_argument("--output-dir", default="benchmarks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--snr-levels", nargs="+", type=float, default=list(DEFAULT_SNR_LEVELS))
    parser.add_argument("--duration-sec", type=float, default=3.0)
    parser.add_argument("--iou-threshold", type=float, default=0.1)
    parser.add_argument("--chunk-seconds", type=float, default=30.0)
    parser.add_argument("--chunk-overlap-seconds", type=float, default=0.25)
    args = parser.parse_args(argv)
    if args.mode == "real":
        if not args.input_dir or not args.ground_truth:
            parser.error("--mode real requires --input-dir and --ground-truth.")
        result = run_real_benchmark(
            args.input_dir,
            args.ground_truth,
            output_dir=args.output_dir,
            iou_threshold=args.iou_threshold,
            chunk_seconds=args.chunk_seconds,
            chunk_overlap_seconds=args.chunk_overlap_seconds,
        )
    else:
        result = run_snr_benchmark(
            args.snr_levels,
            output_dir=args.output_dir,
            seed=args.seed,
            duration_sec=args.duration_sec,
            iou_threshold=args.iou_threshold,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
