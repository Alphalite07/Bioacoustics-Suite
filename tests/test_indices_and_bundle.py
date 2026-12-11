"""Tests for soundscape indices and the thesis export bundle (offline)."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import bioacoustics.api as api
from bioacoustics.indices import compute_indices


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "PROJECT_DB_PATH", str(tmp_path / "projects.db"))
    monkeypatch.setattr(api, "JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setattr(api, "PROJECT_ANALYSES", {})
    monkeypatch.setattr(api, "PROJECT_LTSAS", {})
    with TestClient(api.app) as test_client:
        yield test_client


def _tone(freq, duration=2.0, sample_rate=48_000, amplitude=0.2):
    t = np.arange(int(duration * sample_rate), dtype=np.float32) / sample_rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _write_wav(path, audio, sample_rate=48_000):
    sf.write(path, audio, sample_rate, subtype="FLOAT")
    return path


def test_indices_are_bounded_and_react_to_spectral_content():
    low = compute_indices(np.concatenate([_tone(1200.0), _tone(1200.0)]), 48_000)
    high = compute_indices(np.concatenate([_tone(6000.0), _tone(6000.0)]), 48_000)
    for result in (low, high):
        assert 0.0 <= result["adi"] <= 1.0
        assert 0.0 <= result["aei"] <= 1.0
        assert -1.0 <= result["ndsi"] <= 1.0
        assert result["aci"] >= 0.0
    assert low["ndsi"] < 0.0 < high["ndsi"]
    assert high["bio"] > 0.0


def test_indices_reject_short_audio():
    with pytest.raises(ValueError):
        compute_indices(np.zeros(8, dtype=np.float32), 48_000)


def test_indices_upload_endpoint(client, tmp_path):
    path = _write_wav(tmp_path / "tone.wav", _tone(3000.0))
    with open(path, "rb") as handle:
        response = client.post("/api/indices", files={"file": ("tone.wav", handle, "audio/wav")})
    assert response.status_code == 200, response.text
    payload = response.json()
    for key in ("aci", "adi", "aei", "bio", "ndsi"):
        assert key in payload
    assert payload["band_hz"][0] >= 1000.0


def _open_project(client, root):
    response = client.post(
        "/api/projects",
        json={"name": "Index reef", "root_dir": str(root), "hydrophone_sensitivity_db": -165.0},
    )
    assert response.status_code == 200, response.text
    project = response.json()["project"]
    detail = client.get(f"/api/projects/{project['id']}")
    assert detail.status_code == 200
    return project, detail.json()["audio_files"]


def test_project_indices_and_thesis_bundle_zip(client, tmp_path):
    root = tmp_path / "deployment"
    root.mkdir()
    _write_wav(root / "recording.wav", _tone(1500.0, duration=3.0))
    project, files = _open_project(client, root)
    file_id = files[0]["id"]

    response = client.post(
        f"/api/projects/{project['id']}/indices",
        json={"file_id": file_id, "start_sec": 0.0, "duration_sec": 3.0},
    )
    assert response.status_code == 200, response.text
    assert "aci" in response.json()

    bundle = client.get(f"/api/projects/{project['id']}/export/bundle.zip")
    assert bundle.status_code == 200
    assert bundle.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        names = set(archive.namelist())
        assert {
            "raven_selections.txt", "annotations.TextGrid", "annotations.csv",
            "detections.csv", "acoustic_indices.csv", "run_manifest.json", "summary.tex",
        } <= names
        manifest = json.loads(archive.read("run_manifest.json"))
        assert manifest["extra"]["export_type"] == "thesis_bundle"
        assert manifest["extra"]["project_id"] == project["id"]
        assert "\\begin{table}" in archive.read("summary.tex").decode()
        assert "ACI" in archive.read("acoustic_indices.csv").decode()


def test_quick_analysis_thesis_bundle(client, tmp_path):
    path = _write_wav(tmp_path / "clicks.wav", _tone(6000.0, duration=3.0))
    with open(path, "rb") as handle:
        response = client.post(
            "/api/analyze/dolphin",
            files={"file": ("clicks.wav", handle, "audio/wav")},
        )
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    bundle = client.get(f"/api/dolphin/jobs/{job_id}/bundle.zip")
    assert bundle.status_code == 200, bundle.text
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        names = set(archive.namelist())
        assert {"raven_selections.txt", "clicks.csv", "whistles.csv", "run_manifest.json", "summary.tex"} <= names
        assert json.loads(archive.read("run_manifest.json"))["extra"]["job_id"] == job_id
