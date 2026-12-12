"""Test the headless deployment batch command ``biosuite analyze``."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import soundfile as sf

from bioacoustics.cli.main import main as cli_main

SAMPLE_RATE = 96_000


def _write_recording(path, seconds=0.5, seed=0):
    rng = np.random.default_rng(seed)
    time = np.arange(int(seconds * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    tone = 0.15 * np.sin(2 * np.pi * 1_200 * time)
    noise = 0.01 * rng.standard_normal(time.size)
    signal = (tone + noise).astype(np.float32)
    # Add three impulsive broadband clicks in the middle of the file.
    for offset in (0.15, 0.25, 0.35):
        start = int(offset * SAMPLE_RATE)
        signal[start : start + 24] += np.linspace(0.8, -0.8, 24, dtype=np.float32)
    sf.write(path, signal, SAMPLE_RATE, subtype="FLOAT")


def test_biosuite_analyze_writes_deployment_outputs(tmp_path, capsys):
    source = tmp_path / "deployment"
    source.mkdir()
    _write_recording(source / "rec_a.wav", seed=1)
    _write_recording(source / "rec_b.wav", seed=2)
    (source / "notes.txt").write_text("not audio", encoding="utf-8")

    out_dir = tmp_path / "analysis"
    cli_main(["analyze", str(source), "--output-dir", str(out_dir)])

    payload = json.loads(capsys.readouterr().out)
    assert payload["file_count"] == 2
    assert payload["output_dir"] == str(out_dir)

    raven_a = out_dir / "rec_a.txt"
    raven_b = out_dir / "rec_b.txt"
    assert raven_a.is_file() and raven_b.is_file()
    header = raven_a.read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("Selection\tView\tChannel\tBegin Time (s)")

    summary_csv = out_dir / "deployment_summary.csv"
    with summary_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["filename"] for row in rows] == ["rec_a.wav", "rec_b.wav"]
    for row in rows:
        assert int(row["sample_rate"]) == SAMPLE_RATE
        assert float(row["duration_sec"]) == pytest.approx(0.5, abs=1e-3)
        for column in ("aci", "adi", "aei", "bio", "ndsi"):
            assert row[column] not in ("", None)
        assert int(row["click_count"]) >= 1
        assert row["error"] == ""

    tex = (out_dir / "deployment_summary.tex").read_text(encoding="utf-8")
    assert "\\begin{tabular}" in tex
    assert "rec\\_a.wav" in tex
    assert "rec\\_b.wav" in tex
    assert "NDSI" in tex

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["extra"]["mode"] == "batch_analyze"
    assert manifest["extra"]["file_count"] == 2
    assert {item["filename"] for item in manifest["extra"]["files"]} == {
        "rec_a.wav",
        "rec_b.wav",
    }
