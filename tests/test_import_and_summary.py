"""Tests for Raven/TextGrid annotation import and deployment activity summary."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import bioacoustics.api as api
from bioacoustics.deployment import compute_project_summary, summary_to_csv
from bioacoustics.importers import parse_raven_txt, parse_textgrid

ROOT = Path(__file__).resolve().parents[1]

LEGACY_LAUNCHERS = [
    "extract.py",
    "build_ltsa.py",
    "build_local_dataset.py",
    "build_image_dataset.py",
    "generate_dataset.py",
    "hf_to_spectrogram.py",
    "make_dummy_data.py",
    "praat_pipeline.py",
    "train_ai.py",
    "train_behavior.py",
]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "PROJECT_DB_PATH", str(tmp_path / "projects.db"))
    monkeypatch.setattr(api, "JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setattr(api, "PROJECT_ANALYSES", {})
    monkeypatch.setattr(api, "PROJECT_LTSAS", {})
    with TestClient(api.app) as test_client:
        yield test_client


def _deployment(tmp_path, names=("rec_a.wav", "rec_b.wav"), duration=1.0, sample_rate=48_000):
    root = tmp_path / "deployment"
    root.mkdir(parents=True, exist_ok=True)
    time = np.arange(int(duration * sample_rate), dtype=np.float32) / sample_rate
    tone = (0.2 * np.sin(2 * np.pi * 3_000 * time)).astype(np.float32)
    for name in names:
        sf.write(root / name, tone, sample_rate, subtype="FLOAT")
    return root


def _open_project(client, root, name="Deployment"):
    created = client.post("/api/projects", json={"name": name, "root_dir": str(root)})
    assert created.status_code == 200, created.text
    project_id = created.json()["project"]["id"]
    detail = client.get(f"/api/projects/{project_id}").json()
    return project_id, detail["audio_files"]


def _add_annotation(client, project_id, file_id, start, end, low, high, label):
    response = client.post(
        f"/api/projects/{project_id}/annotations",
        json={
            "file_id": file_id,
            "start_sec": start,
            "end_sec": end,
            "min_hz": low,
            "max_hz": high,
            "label": label,
            "source": "human",
        },
    )
    assert response.status_code == 200, response.text


def test_raven_export_import_roundtrip(client, tmp_path):
    root = _deployment(tmp_path, names=("rec_a.wav",))
    project_id, files = _open_project(client, root)
    assert files
    _add_annotation(client, project_id, files[0]["id"], 0.05, 0.15, 1_000, 8_000, "click")
    _add_annotation(client, project_id, files[0]["id"], 0.20, 0.30, 2_000, 9_000, "whistle")

    exported = client.get(f"/api/projects/{project_id}/export/raven")
    assert exported.status_code == 200
    parsed = parse_raven_txt(exported.text, default_filename="rec_a.wav")
    assert len(parsed) == 2
    assert [item["label"] for item in parsed] == ["click", "whistle"]
    assert parsed[0]["filename"] == "rec_a.wav"

    imported = client.post(
        f"/api/projects/{project_id}/import/raven",
        files={"file": ("selections.txt", exported.text, "text/plain")},
    )
    assert imported.status_code == 200, imported.text
    assert imported.json()["imported"] == 2
    stored = client.get(f"/api/projects/{project_id}/annotations").json()["annotations"]
    assert len(stored) == 4
    assert {item["file_id"] for item in stored} == {files[0]["id"]}


def test_textgrid_export_import_roundtrip(client, tmp_path):
    root = _deployment(tmp_path, names=("rec_a.wav",), duration=0.5)
    project_id, files = _open_project(client, root)
    _add_annotation(client, project_id, files[0]["id"], 0.10, 0.20, 1_500, 7_500, "whistle")

    exported = client.get(f"/api/projects/{project_id}/export/textgrid")
    assert exported.status_code == 200
    parsed = parse_textgrid(exported.text)
    assert [item["label"] for item in parsed] == ["whistle"]
    assert parsed[0]["start_sec"] == pytest.approx(0.10, abs=1e-4)

    imported = client.post(
        f"/api/projects/{project_id}/import/textgrid",
        files={"file": ("annotations.TextGrid", exported.text, "text/plain")},
    )
    assert imported.status_code == 200, imported.text
    assert imported.json()["imported"] == 1
    stored = client.get(f"/api/projects/{project_id}/annotations").json()["annotations"]
    assert len(stored) == 2


def test_generic_import_endpoints_parse_both_formats(client):
    raven = (
        "Selection\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tAnnotation\n"
        "1\t0.100\t0.250\t2000\t12000\twhistle\n"
    )
    response = client.post(
        "/api/import/raven", files={"file": ("sel.txt", raven, "text/plain")}
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["count"] == 1
    assert payload["annotations"][0]["label"] == "whistle"
    assert payload["annotations"][0]["max_hz"] == 12_000

    textgrid = (
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        "xmin = 0\n"
        "xmax = 1\n"
        "tiers? <exists>\n"
        "size = 1\n"
        "item []:\n"
        "    item [1]:\n"
        '        class = "IntervalTier"\n'
        '        name = "calls"\n'
        "        xmin = 0\n"
        "        xmax = 1\n"
        "        intervals: size = 2\n"
        "        intervals [1]:\n"
        "            xmin = 0\n"
        "            xmax = 0.25\n"
        '            text = ""\n'
        "        intervals [2]:\n"
        "            xmin = 0.25\n"
        "            xmax = 0.75\n"
        '            text = "whistle"\n'
    )
    response = client.post(
        "/api/import/textgrid", files={"file": ("calls.TextGrid", textgrid, "text/plain")}
    )
    assert response.status_code == 200, response.text
    assert response.json()["count"] == 1
    assert response.json()["annotations"][0]["start_sec"] == 0.25


def test_project_summary_reports_multi_file_activity(client, tmp_path):
    root = _deployment(tmp_path, names=("rec_a.wav", "rec_b.wav"), duration=1.0)
    project_id, files = _open_project(client, root)
    assert len(files) == 2

    response = client.get(
        f"/api/projects/{project_id}/summary", params={"window_sec": 1.0}
    )
    assert response.status_code == 200, response.text
    summary = response.json()
    assert summary["totals"]["file_count"] == 2
    assert len(summary["files"]) == 2
    assert [row["order"] for row in summary["files"]] == [1, 2]
    for row in summary["files"]:
        assert row["duration_sec"] == pytest.approx(1.0, abs=1e-3)
        assert row["click_count"] >= 0
        assert row["buzz_count"] >= 0
        assert row["whistle_count"] >= 0
        assert row["aci"] is not None
        assert row["ndsi"] is not None

    csv_response = client.get(
        f"/api/projects/{project_id}/summary.csv", params={"window_sec": 1.0}
    )
    assert csv_response.status_code == 200
    assert "filename" in csv_response.text
    assert "rec_a.wav" in csv_response.text
    assert "rec_b.wav" in csv_response.text


def test_deployment_summary_helpers(tmp_path):
    root = _deployment(tmp_path, names=("rec_a.wav",), duration=0.5)
    db_path = str(tmp_path / "projects.db")
    from bioacoustics.project import create_project, index_project_audio

    project = create_project("Summary", str(root), db_path=db_path)
    index_project_audio(project["id"], db_path=db_path)
    summary = compute_project_summary(project["id"], db_path=db_path, window_sec=0.5)
    assert summary["totals"]["file_count"] == 1
    text = summary_to_csv(summary)
    assert text.splitlines()[0].startswith("order,file_id,filename")
    assert "rec_a.wav" in text


def test_legacy_launchers_moved_to_scripts_and_still_import():
    for name in LEGACY_LAUNCHERS:
        assert not (ROOT / name).exists(), f"{name} should live in scripts/"
        path = ROOT / "scripts" / name
        assert path.is_file()
        spec = importlib.util.spec_from_file_location(f"legacy_{path.stem}", path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert callable(module.main)
