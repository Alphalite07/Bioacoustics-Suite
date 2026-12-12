"""End-to-end API integration tests for the workbench flows (offline)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import bioacoustics.api as api


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "PROJECT_DB_PATH", str(tmp_path / "projects.db"))
    monkeypatch.setattr(api, "JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setattr(api, "PROJECT_ANALYSES", {})
    monkeypatch.setattr(api, "PROJECT_LTSAS", {})
    with TestClient(api.app) as test_client:
        yield test_client


def _write_click_recording(path, sample_rate=96_000, duration=3.0, click_hz=32_000.0):
    from bioacoustics.benchmark import _add_click

    rng = np.random.default_rng(11)
    frames = int(sample_rate * duration)
    audio = rng.normal(0, 0.0008, frames).astype(np.float32)
    # A whistle sweep and a click train keep every detector populated.
    t = np.arange(frames, dtype=np.float32) / sample_rate
    audio += (0.05 * np.sin(2 * np.pi * (8000 + 4000 * t) * t)).astype(np.float32)
    for offset in np.arange(0.4, min(duration - 0.1, 1.4), 0.045):
        _add_click(audio, sample_rate, float(offset), click_hz)
    sf.write(path, audio, sample_rate, subtype="FLOAT")
    return audio, sample_rate


def _make_deployment(tmp_path, files=3):
    root = tmp_path / "deployment"
    root.mkdir()
    for index in range(files):
        _write_click_recording(root / f"hydrophone_{index + 1:02d}.wav")
    return root


def _open_project(client, root, name="North reef"):
    response = client.post(
        "/api/projects",
        json={"name": name, "root_dir": str(root), "hydrophone_sensitivity_db": -165.0},
    )
    assert response.status_code == 200, response.text
    project = response.json()["project"]
    detail = client.get(f"/api/projects/{project['id']}")
    assert detail.status_code == 200
    return project, detail.json()["audio_files"]


def test_workbench_flow_deployment_ltsa_slice_and_detectors(client, tmp_path):
    root = _make_deployment(tmp_path)
    project, files = _open_project(client, root)
    assert len(files) == 3
    assert {item["sample_rate"] for item in files} == {96_000}
    assert all(len(item["sha256"]) == 64 for item in files)

    start = client.post(
        f"/api/projects/{project['id']}/ltsa",
        json={"time_bin_sec": 0.5, "freq_bin_hz": 1_000.0, "max_freq_hz": 48_000},
    )
    assert start.status_code == 200, start.text
    job_id = start.json()["job_id"]
    payload = {}
    for _ in range(120):
        payload = client.get(f"/api/projects/{project['id']}/ltsa/{job_id}").json()
        if payload.get("status") in ("completed", "failed"):
            break
    assert payload["status"] == "completed", payload
    assert payload["sample_rate"] == 96_000
    assert payload["total_duration_sec"] == pytest.approx(9.0, abs=0.1)
    assert len(payload["ltsa_db"]) == payload["num_freq_bins"]
    assert len(payload["times"]) == payload["num_time_bins"]

    second = sorted(files, key=lambda item: item["filepath"])[1]
    slice_response = client.get(
        f"/api/projects/{project['id']}/files/{second['id']}/slice",
        params={"start_sec": 0.0, "duration_sec": 2.5},
    )
    assert slice_response.status_code == 200
    assert slice_response.headers["content-type"].startswith("audio/wav")
    assert slice_response.headers["x-sample-rate"] == "96000"

    analysis = client.post(
        f"/api/projects/{project['id']}/files/{second['id']}/analyze",
        json={
            "start_sec": 0.0,
            "duration_sec": 2.5,
            "click_highpass_hz": 5000,
            "threshold_sigma": 5.0,
            "min_ici_ms": 2.0,
            "detect_gpl": True,
        },
    )
    assert analysis.status_code == 200, analysis.text
    data = analysis.json()
    assert data["sample_rate"] == 96_000
    assert data["duration_sec"] == pytest.approx(2.5, abs=0.01)
    clicks = data["clicks_analysis"]["clicks"]
    assert isinstance(clicks, list)
    assert data["clicks_analysis"]["click_count"] >= 1
    for click in clicks[:5]:
        assert {"time_sec", "amplitude", "peak_freq_khz", "ici_ms", "type"} <= set(click)
        assert click["click_species_class"]
        assert "bearing_deg" in click
        assert "spectrum_khz" in click and "spectrum_db" in click
    whistles = data["whistles_analysis"]["whistles"]
    assert data["whistles_analysis"]["whistle_count"] == len(whistles)
    if whistles:
        assert whistles[0]["contour_hz"]
        assert {"start_sec", "end_sec", "min_freq_hz", "max_freq_hz"} <= set(whistles[0])
    assert "gpl_analysis" in data
    assert data["detector_parameters"]["threshold_sigma"] == 5.0
    assert data["job_id"]
    assert data["channels"] == 1


def test_workbench_flow_active_learning_probe_and_cnn(client, tmp_path, monkeypatch):
    monkeypatch.setenv("BIOSUITE_ALLOW_WEIGHT_DOWNLOAD", "0")
    root = _make_deployment(tmp_path, files=6)
    project, files = _open_project(client, root, name="Active learning")
    labels = ["click", "buzz"]
    created = 0
    for index, item in enumerate(sorted(files, key=lambda value: value["filepath"])):
        for split in range(2):
            response = client.post(
                f"/api/projects/{project['id']}/annotations",
                json={
                    "file_id": item["id"],
                    "start_sec": 0.3 + split * 0.2,
                    "end_sec": 0.7 + split * 0.2,
                    "min_hz": 2_000,
                    "max_hz": 45_000,
                    "label": labels[(index + split) % 2],
                    "confidence": 0.9,
                    "source": "human",
                    "verified_status": "accepted",
                },
            )
            assert response.status_code == 200, response.text
            created += 1
    assert created == 12

    probe = client.post(
        f"/api/projects/{project['id']}/active-learning/retrain",
        json={"seed": 7, "val_ratio": 0.25, "test_ratio": 0.25, "backbone": "resnet18", "mode": "probe"},
    )
    assert probe.status_code == 200, probe.text
    probe_payload = probe.json()
    metrics = probe_payload["metrics"]
    assert metrics["backend"] == "few_shot_probe"
    assert len(metrics["labels"]) >= 2
    assert len(metrics["confusion_matrix"]) == len(metrics["labels"])
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert metrics["seed"] == 7
    assert probe_payload["split"]["group_ids"]["train"]

    cnn = client.post(
        f"/api/projects/{project['id']}/active-learning/retrain",
        json={
            "seed": 7,
            "val_ratio": 0.25,
            "test_ratio": 0.25,
            "backbone": "resnet18",
            "mode": "cnn",
            "epochs": 1,
        },
    )
    assert cnn.status_code == 200, cnn.text
    cnn_payload = cnn.json()
    cnn_metrics = cnn_payload["metrics"]
    assert cnn_metrics["backend"] == "torch_cnn"
    assert cnn_metrics["epochs"] == 1
    assert len(cnn_metrics["confusion_matrix"]) == len(cnn_metrics["labels"])
    assert cnn_metrics["macro_f1"] is not None
    assert len(cnn_payload["history"]) == 2
    assert cnn_payload["round"] == 2


def test_workbench_flow_exports_and_manifests(client, tmp_path):
    root = _make_deployment(tmp_path)
    project, files = _open_project(client, root, name="Thesis export")
    first = sorted(files, key=lambda item: item["filepath"])[0]
    analysis = client.post(
        f"/api/projects/{project['id']}/files/{first['id']}/analyze",
        json={"start_sec": 0.0, "duration_sec": 2.0, "threshold_sigma": 5.0},
    )
    assert analysis.status_code == 200, analysis.text
    analysis_job = analysis.json()["job_id"]

    created = client.post(
        f"/api/projects/{project['id']}/annotations",
        json={
            "file_id": first["id"],
            "start_sec": 0.4,
            "end_sec": 1.2,
            "min_hz": 20_000,
            "max_hz": 40_000,
            "label": "click",
            "confidence": 0.8,
            "source": "human",
            "verified_status": "accepted",
        },
    )
    assert created.status_code == 200, created.text

    exports = {
        "raven": client.get(f"/api/projects/{project['id']}/export/raven"),
        "textgrid": client.get(f"/api/projects/{project['id']}/export/textgrid"),
        "csv": client.get(f"/api/projects/{project['id']}/export/csv"),
        "job_raven": client.get(f"/api/project-analyses/{analysis_job}/raven"),
        "job_textgrid": client.get(f"/api/project-analyses/{analysis_job}/textgrid"),
        "job_csv": client.get(f"/api/project-analyses/{analysis_job}/clicks.csv"),
    }
    expected_names = {
        "raven": "_raven_selections.txt",
        "textgrid": ".TextGrid",
        "csv": "_annotations.csv",
        "job_raven": "_raven_selections.txt",
        "job_textgrid": ".TextGrid",
        "job_csv": "_clicks.csv",
    }
    for key, response in exports.items():
        assert response.status_code == 200, (key, response.text)
        disposition = response.headers.get("content-disposition", "")
        assert "attachment" in disposition
        assert expected_names[key] in disposition
        manifest_url = response.headers.get("x-run-manifest-url")
        assert manifest_url and manifest_url.startswith("/api/run-manifests/")
        manifest = client.get(manifest_url)
        assert manifest.status_code == 200
        body = manifest.json()
        assert body["app_version"]
        assert body["created_at_utc"].endswith("+00:00")
        assert body["extra"]["export_filename"]

    raven_manifest = client.get(exports["raven"].headers["x-run-manifest-url"]).json()
    hashes = [item["sha256"] for item in raven_manifest["extra"]["audio_files"]]
    assert len(hashes) == 3
    for item in files:
        assert item["sha256"] in hashes
    assert raven_manifest["extra"]["audio_files"][0]["sample_rate"] == 96_000

    textgrid_body = exports["textgrid"].text
    assert 'File type = "ooTextFile"' in textgrid_body
    assert "IntervalTier" in textgrid_body
    assert '"click"' in textgrid_body

    raven_body = exports["raven"].text
    header = raven_body.splitlines()[0].split("\t")
    assert header[:8] == [
        "Selection", "View", "Channel", "Begin File", "Begin Time (s)", "End Time (s)",
        "Low Freq (Hz)", "High Freq (Hz)",
    ]
    assert "Peak Freq (Hz)" in header and "SNR (dB)" in header
    assert len(raven_body.strip().splitlines()) == 2

    job_raven_body = exports["job_raven"].text
    assert "Annotation" in job_raven_body.splitlines()[0]
    assert len(job_raven_body.strip().splitlines()) >= 2
    csv_body = exports["csv"].text
    assert csv_body.splitlines()[0].startswith("annotation_id,file_id,filename")


def test_workbench_flow_video_attachment_and_missing_video(client, tmp_path):
    root = _make_deployment(tmp_path, files=1)
    project, files = _open_project(client, root, name="Video sync")
    missing = client.get(f"/api/projects/{project['id']}/video")
    assert missing.status_code == 404

    video_path = tmp_path / "surface_feed.mp4"
    video_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 2048)
    with video_path.open("rb") as handle:
        response = client.post(
            f"/api/projects/{project['id']}/video",
            files={"file": ("surface_feed.mp4", handle, "video/mp4")},
            data={"video_offset_sec": "12.5"},
        )
    assert response.status_code == 200, response.text
    detail = client.get(f"/api/projects/{project['id']}").json()["project"]
    assert detail["video_offset_sec"] == pytest.approx(12.5)
    assert detail["video_path"]

    streamed = client.get(f"/api/projects/{project['id']}/video")
    assert streamed.status_code == 200
    assert len(streamed.content) > 0

    other_root = tmp_path / "no_video"
    other_root.mkdir()
    _write_click_recording(other_root / "single.wav", duration=1.0)
    other, _ = _open_project(client, other_root, name="No video")
    assert client.get(f"/api/projects/{other['id']}/video").status_code == 404
