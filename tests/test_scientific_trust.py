import json

import numpy as np
import pytest
import soundfile as sf

from bioacoustics.benchmark import (
    _add_click,
    _click_events,
    _stream_click_events,
    _synthetic_scene,
    run_real_benchmark,
    run_snr_benchmark,
    score_events,
)
from bioacoustics.manifest import build_run_manifest, write_run_manifest
from bioacoustics.triton_ltsa import compute_ltsa_from_files, save_ltsa_npz


def test_manifest_records_native_rate_audio_hash_and_utc_timestamp(tmp_path):
    audio_path = tmp_path / "ultrasonic.wav"
    sf.write(audio_path, np.zeros(960, dtype=np.float32), 96_000)
    output_path = tmp_path / "export.csv"

    manifest_path = write_run_manifest(
        str(output_path),
        input_audio_path=str(audio_path),
        dsp_parameters={"n_fft": 2048, "hop_length": 512},
        detector_parameters={"threshold_sigma": 6.0},
        hydrophone_sensitivity_db=-165.0,
    )
    manifest = json.loads(open(manifest_path, encoding="utf-8").read())
    assert manifest["input_audio"]["sample_rate"] == 96_000
    assert len(manifest["input_audio"]["sha256"]) == 64
    assert manifest["dsp_parameters"]["n_fft"] == 2048
    assert manifest["hydrophone_sensitivity_db_re_1uPa"] == -165.0
    assert manifest["created_at_utc"].endswith("+00:00")
    assert build_run_manifest()["input_audio"] is None


def test_ltsa_npz_writer_creates_reproducibility_sidecar(tmp_path):
    audio_path = tmp_path / "recording.wav"
    sf.write(audio_path, np.zeros(96_000, dtype=np.float32), 96_000)
    result = compute_ltsa_from_files(
        [str(audio_path)], time_bin_sec=0.5, freq_bin_hz=2_000, max_freq_hz=48_000
    )
    archive_path = str(tmp_path / "deployment.ltsa.npz")

    save_ltsa_npz(result, archive_path)

    manifest = json.loads(open(f"{archive_path}.run_manifest.json", encoding="utf-8").read())
    assert manifest["input_audio"]["sample_rate"] == 96_000
    assert manifest["dsp_parameters"] == {"time_bin_sec": 0.5, "freq_bin_hz": 2_000.0}
    assert manifest["extra"]["input_audio_files"][0]["sample_rate"] == 96_000


def test_event_matching_reports_false_positives_per_hour():
    metrics = score_events(
        truth=[(1.0, 1.2), (3.0, 3.2)],
        predicted=[(1.02, 1.18), (6.0, 6.2)],
        duration_sec=3600,
        iou_threshold=0.5,
    )

    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["false_positives_per_hour"] == 1.0


def test_snr_benchmark_is_seeded_and_writes_thesis_reports(tmp_path):
    first = run_snr_benchmark(
        snr_levels=[10, 0],
        output_dir=str(tmp_path / "first"),
        seed=17,
        duration_sec=1.5,
    )
    second = run_snr_benchmark(
        snr_levels=[10, 0],
        output_dir=str(tmp_path / "second"),
        seed=17,
        duration_sec=1.5,
    )

    assert [row["metrics"] for row in first["rows"]] == [row["metrics"] for row in second["rows"]]
    assert first["rows"][0]["stimuli"]["whistles"] == 1
    assert first["rows"][0]["stimuli"]["buzz_pulses"] > 0
    assert first["rows"][0]["stimuli"]["measured_snr_db"] == pytest.approx(10.0, abs=0.2)
    assert (tmp_path / "first" / "results.json").is_file()
    assert (tmp_path / "first" / "results.md").is_file()
    assert (tmp_path / "first" / "results.tex").is_file()
    assert (tmp_path / "first" / "results.tex.run_manifest.json").is_file()


def test_synthetic_snr_precision_recall_regression(tmp_path):
    result = run_snr_benchmark(output_dir=str(tmp_path / "stress"))

    # Realistic 1/f^2 ambient noise and transient clutter reduce precision at
    # low SNR instead of the old perfect 1.0/1.0 curve.
    assert all(row["metrics"]["precision"] >= 0.45 for row in result["rows"])
    assert all(row["metrics"]["recall"] >= 0.3 for row in result["rows"])
    assert all(row["metrics"]["f1"] >= 0.35 for row in result["rows"])
    assert result["rows"][0]["metrics"]["f1"] > result["rows"][-1]["metrics"]["f1"]
    assert (tmp_path / "stress" / "snr_degradation.png").is_file()


def test_streaming_benchmark_matches_full_load_and_preserves_boundary_events(
    tmp_path, monkeypatch
):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    audio, truth, _ = _synthetic_scene(96_000, 3.0, 0.0, 42)
    path = audio_dir / "recording.wav"
    sf.write(path, audio, 96_000, subtype="FLOAT")
    saved_audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    expected = score_events(truth, _click_events(saved_audio, sample_rate), 3.0)

    selections = [
        "Selection\tBegin File\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tAnnotation"
    ]
    selections.extend(
        f"{index}\trecording.wav\t{start:.6f}\t{end:.6f}\t20000\t48000\tclick"
        for index, (start, end) in enumerate(truth, start=1)
    )
    raven_path = tmp_path / "selections.txt"
    raven_path.write_text("\n".join(selections) + "\n", encoding="utf-8")

    # Real mode must use SoundFile block reads rather than loading the full recording.
    with monkeypatch.context() as scoped:
        scoped.setattr(
            "bioacoustics.benchmark.sf.read",
            lambda *args, **kwargs: pytest.fail("real benchmark used full-file sf.read"),
        )
        result = run_real_benchmark(
            str(audio_dir),
            str(raven_path),
            output_dir=str(tmp_path / "real"),
            chunk_seconds=0.37,
            chunk_overlap_seconds=0.05,
        )

    assert result["aggregate"] == expected
    assert result["chunk_seconds"] == 0.37
    assert result["chunk_overlap_seconds"] == 0.05

    boundary_audio = np.random.default_rng(7).normal(0, 0.001, 96_000).astype(np.float32)
    _add_click(boundary_audio, 96_000, 0.4, 32_000.0)
    boundary_path = audio_dir / "boundary.wav"
    sf.write(boundary_path, boundary_audio, 96_000, subtype="FLOAT")
    persisted, _ = sf.read(boundary_path, dtype="float32", always_2d=False)
    full_events = _click_events(persisted, 96_000)
    streamed_events = _stream_click_events(
        str(boundary_path), chunk_seconds=0.4, overlap_seconds=0.05
    )
    assert streamed_events == full_events
    assert len(streamed_events) == 1
    assert (streamed_events[0][0] + streamed_events[0][1]) / 2 == pytest.approx(
        0.4, abs=1 / 96_000
    )


@pytest.mark.parametrize(
    "table",
    [
        "",
        "Selection\tBegin File\tBegin Time (s)\tEnd Time (s)\tAnnotation\n",
        "Selection\tBegin File\tBegin Time (s)\tEnd Time (s)\tAnnotation\n"
        "1\trecording.wav\tnot-a-time\t0.3\tclick\n",
    ],
)
def test_real_benchmark_rejects_empty_or_malformed_raven_tables_cleanly(tmp_path, table):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    sf.write(audio_dir / "recording.wav", np.zeros(96_000, dtype=np.float32), 96_000)
    raven_path = tmp_path / "selections.txt"
    raven_path.write_text(table, encoding="utf-8")

    with pytest.raises(ValueError, match="Raven selection table is empty"):
        run_real_benchmark(str(audio_dir), str(raven_path), output_dir=str(tmp_path / "out"))


def test_real_benchmark_reads_raven_ground_truth_offline(tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    sf.write(audio_dir / "recording.wav", np.zeros(96_000, dtype=np.float32), 96_000)
    raven_path = tmp_path / "selections.txt"
    raven_path.write_text(
        "Selection\tBegin File\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tAnnotation\n"
        "1\trecording.wav\t0.2\t0.21\t20000\t48000\tclick\n"
        "2\trecording.wav\t0.5\t0.6\t1000\t2000\tboat\n",
        encoding="utf-8",
    )

    result = run_real_benchmark(
        str(audio_dir),
        str(raven_path),
        output_dir=str(tmp_path / "benchmark"),
    )

    assert result["mode"] == "real"
    assert result["aggregate"]["false_negatives"] == 1
    assert result["target_labels"] == ["click", "buzz"]
