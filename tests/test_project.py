import hashlib

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

import bioacoustics.api as api
from bioacoustics.project import (
    attach_project_video,
    build_project_ltsa,
    create_project,
    index_project_audio,
    list_audio_files,
    list_projects,
    read_project_ltsa_preview,
    read_audio_slice,
)


def test_project_indexes_native_sample_rates_and_reads_slices(tmp_path):
    root = tmp_path / "field_deployment"
    nested = root / "day_01"
    nested.mkdir(parents=True)
    sources = []
    for sample_rate in (96_000, 192_000):
        path = nested / f"hydrophone_{sample_rate}.wav"
        audio = np.sin(
            2 * np.pi * 24_000 * np.arange(sample_rate // 5, dtype=np.float32) / sample_rate
        ).astype(np.float32)
        sf.write(path, audio, sample_rate)
        sources.append((path, sample_rate))

    project = create_project(
        "North reef", str(root), hydrophone_sensitivity_db=-165.0, db_path=str(tmp_path / "projects.db")
    )
    db_path = str(tmp_path / "projects.db")
    indexed = index_project_audio(project["id"], db_path=db_path)

    assert len(indexed) == 2
    assert {item["sample_rate"] for item in indexed} == {96_000, 192_000}
    assert all(item["sha256"] for item in indexed)
    assert list_projects(db_path=db_path)[0]["audio_file_count"] == 2
    assert len(list_audio_files(project["id"], db_path=db_path)) == 2

    item = next(item for item in indexed if item["sample_rate"] == 192_000)
    source_path = next(path for path, sr in sources if sr == 192_000)
    samples, sr = read_audio_slice(
        project["id"], item["id"], start_sec=0.05, duration_sec=0.1, db_path=db_path
    )
    assert sr == 192_000
    assert len(samples) == 19_200
    assert item["sha256"] == hashlib.sha256(source_path.read_bytes()).hexdigest()


def test_project_slice_rejects_invalid_duration(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    project = create_project("Empty", str(root), db_path=str(tmp_path / "projects.db"))
    try:
        read_audio_slice(project["id"], "missing", 0.0, 31.0, db_path=str(tmp_path / "projects.db"))
    except ValueError as exc:
        assert "duration_sec" in str(exc)
    else:
        raise AssertionError("Oversized slices must be rejected.")


def test_project_video_attachment_persists_offset(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    video_path = root / "deployment.mp4"
    video_path.write_bytes(b"test video bytes")
    db_path = str(tmp_path / "projects.db")
    project = create_project("Synchronized deployment", str(root), db_path=db_path)

    attached = attach_project_video(
        project["id"], str(video_path), video_offset_sec=12.5, db_path=db_path
    )

    assert attached["video_path"] == str(video_path.resolve())
    assert attached["video_offset_sec"] == 12.5


def test_project_ltsa_uses_disk_backed_matrix_and_bounded_preview(tmp_path):
    root = tmp_path / "deployment"
    root.mkdir()
    path = root / "rec.wav"
    sr = 96_000
    sf.write(path, np.zeros(sr, dtype=np.float32), sr)
    db_path = str(tmp_path / "projects.db")
    project = create_project("Deployment", str(root), db_path=db_path)
    indexed = index_project_audio(project["id"], db_path=db_path)
    updates = []

    metadata = build_project_ltsa(
        project["id"],
        str(tmp_path / "ltsa"),
        db_path=db_path,
        time_bin_sec=0.5,
        freq_bin_hz=2_000,
        max_freq_hz=48_000,
        progress_callback=lambda done, total, filename: updates.append((done, total, filename)),
    )
    preview = read_project_ltsa_preview(metadata, max_time_bins=1, max_freq_bins=12)

    assert metadata["num_time_bins"] == 2
    assert metadata["num_freq_bins"] <= 1024
    assert preview["ltsa_db"] and len(preview["ltsa_db"]) <= 12
    assert metadata["matrix_path"].endswith("ltsa_db.npy")
    assert updates[-1][:2] == (2, 2)
    assert metadata["file_map"][0]["file_id"] == indexed[0]["id"]


def test_project_api_indexes_slices_and_reports_ltsa_progress(tmp_path, monkeypatch):
    root = tmp_path / "api_deployment"
    root.mkdir()
    audio_path = root / "recording.wav"
    sr = 96_000
    sf.write(audio_path, np.zeros(sr, dtype=np.float32), sr)
    monkeypatch.setattr(api, "PROJECT_DB_PATH", str(tmp_path / "api_projects.db"))
    monkeypatch.setattr(api, "JOBS_ROOT", str(tmp_path / "jobs"))
    client = TestClient(api.app)

    created = client.post(
        "/api/projects",
        json={"name": "Field site", "root_dir": str(root)},
    )
    assert created.status_code == 200
    project_id = created.json()["project"]["id"]
    attached = client.post(
        f"/api/projects/{project_id}/video",
        files={"file": ("deployment.mp4", b"video bytes", "video/mp4")},
        data={"video_offset_sec": "2.5"},
    )
    assert attached.status_code == 200
    assert attached.json()["project"]["video_offset_sec"] == 2.5
    project_video = client.get(f"/api/projects/{project_id}/video")
    assert project_video.status_code == 200
    assert project_video.content == b"video bytes"

    project_detail = client.get(f"/api/projects/{project_id}").json()
    audio_file = project_detail["audio_files"][0]

    created_annotation = client.post(
        f"/api/projects/{project_id}/annotations",
        json={
            "file_id": audio_file["id"],
            "start_sec": 0.1,
            "end_sec": 0.2,
            "min_hz": 1_000,
            "max_hz": 10_000,
            "label": "call",
            "confidence": 0.2,
            "source": "ai",
        },
    )
    assert created_annotation.status_code == 200
    annotation_id = created_annotation.json()["annotation"]["id"]
    relabeled = client.patch(
        f"/api/projects/{project_id}/annotations/{annotation_id}",
        json={"label": "whistle"},
    )
    assert relabeled.json()["annotation"]["verified_status"] == "relabeled"
    accepted = client.patch(
        f"/api/projects/{project_id}/annotations/{annotation_id}",
        json={"verified_status": "accepted"},
    )
    assert accepted.json()["annotation"]["source"] == "human"
    assert client.get(
        f"/api/projects/{project_id}/annotations?file_id={audio_file['id']}"
    ).json()["annotations"][0]["verified_status"] == "accepted"

    audio_slice = client.get(
        f"/api/projects/{project_id}/files/{audio_file['id']}/slice",
        params={"start_sec": 0.1, "duration_sec": 0.2},
    )
    assert audio_slice.status_code == 200
    assert int(audio_slice.headers["X-Sample-Rate"]) == sr
    assert sf.info(__import__("io").BytesIO(audio_slice.content)).samplerate == sr

    started = client.post(
        f"/api/projects/{project_id}/ltsa",
        json={"time_bin_sec": 0.5, "freq_bin_hz": 4_000, "max_freq_hz": 48_000},
    )
    assert started.status_code == 200
    job_id = started.json()["job_id"]
    with client.websocket_connect(f"/ws/projects/ltsa/{job_id}") as websocket:
        progress = websocket.receive_json()
    assert progress["status"] == "completed"
    result = client.get(f"/api/projects/{project_id}/ltsa/{job_id}")
    assert result.status_code == 200
    assert result.json()["sample_rate"] == sr
    assert "file_path" not in result.json()["file_map"][0]
