"""Security hardening, stationary-tone whistle gating, and concurrent SQLite WAL tests."""

from __future__ import annotations

import concurrent.futures
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from bioacoustics import project as project_store
from bioacoustics.api import app
from bioacoustics.dolphin import extract_whistle_contours


def test_bearer_token_guard_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("BIOSUITE_API_TOKEN", "test-secret-token-123")
    client = TestClient(app)

    # /api/health stays accessible for container healthchecks
    assert client.get("/api/health").status_code == 200

    # Protected /api/* endpoints reject missing or wrong tokens
    assert client.get("/api/status").status_code == 401
    assert client.get("/api/status", headers={"Authorization": "Bearer wrong"}).status_code == 401

    # Valid Bearer token succeeds
    ok = client.get("/api/status", headers={"Authorization": "Bearer test-secret-token-123"})
    assert ok.status_code == 200


def test_path_sandboxing_blocks_system_dirs_and_enforces_data_root(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()

    monkeypatch.setenv("BIOSUITE_DATA_ROOT", str(allowed))
    monkeypatch.setattr("bioacoustics.api.PROJECT_DB_PATH", str(tmp_path / "projects.db"))
    client = TestClient(app)

    # Outside BIOSUITE_DATA_ROOT -> 403 Forbidden
    r_out = client.post("/api/projects", json={"name": "Escape", "root_dir": str(outside)})
    assert r_out.status_code == 403

    # Inside BIOSUITE_DATA_ROOT -> 200 OK
    r_in = client.post("/api/projects", json={"name": "Safe", "root_dir": str(allowed)})
    assert r_in.status_code == 200

    # System directory rejection even without BIOSUITE_DATA_ROOT
    monkeypatch.delenv("BIOSUITE_DATA_ROOT", raising=False)
    sys_dir = r"C:\Windows" if os.name == "nt" else "/etc"
    if os.path.isdir(sys_dir):
        r_sys = client.post("/api/projects", json={"name": "Sys", "root_dir": sys_dir})
        assert r_sys.status_code == 403


def test_cors_restricts_untrusted_origins():
    client = TestClient(app)
    evil = client.options(
        "/api/status",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert evil.headers.get("access-control-allow-origin") is None

    local = client.options(
        "/api/status",
        headers={
            "Origin": "http://127.0.0.1:8000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert local.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"


def test_whistle_detector_rejects_stationary_vessel_tone_but_keeps_modulated_whistle():
    sr = 48000
    t = np.arange(int(sr * 3.0), dtype=np.float32) / sr
    rng = np.random.default_rng(7)
    noise = 0.01 * rng.standard_normal(len(t)).astype(np.float32)

    # Stationary 3.0 kHz continuous line for 2.5 s (vessel/electronic artifact)
    flat_tone = noise.copy()
    mask = (t >= 0.2) & (t <= 2.7)
    flat_tone[mask] += 0.35 * np.sin(2.0 * np.pi * 3000.0 * t[mask])
    res_flat = extract_whistle_contours(flat_tone, sr, fmin_hz=2000.0, fmax_hz=15000.0)
    assert res_flat["whistle_count"] == 0

    # Genuine modulated dolphin whistle sweeping 6 kHz -> 12 kHz over 0.6 s
    whistle = noise.copy()
    wmask = (t >= 0.5) & (t <= 1.1)
    tw = t[wmask] - 0.5
    phase = 2.0 * np.pi * (6000.0 * tw + 0.5 * (6000.0 / 0.6) * (tw ** 2))
    whistle[wmask] += 0.4 * np.sin(phase)
    res_whistle = extract_whistle_contours(whistle, sr, fmin_hz=2000.0, fmax_hz=15000.0)
    assert res_whistle["whistle_count"] >= 1


def test_concurrent_sqlite_wal_and_chunked_multifile_ltsa(tmp_path):
    audio_dir = tmp_path / "deploy"
    audio_dir.mkdir()
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    for i in range(4):
        sig = 0.1 * np.sin(2 * np.pi * (3000 + i * 500) * t)
        sf.write(audio_dir / f"rec_{i:02d}.wav", sig, sr)

    db_path = str(tmp_path / "wal_test.db")
    proj = project_store.create_project("WAL Concurrency", str(audio_dir), db_path=db_path)
    files = project_store.index_project_audio(proj["id"], db_path=db_path)
    assert len(files) == 4

    # Verify WAL journal mode is active
    with project_store._connect(db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

    # Concurrent multi-threaded annotation writes must not fail with 'database is locked'
    def _write_ann(idx: int) -> str:
        ann = project_store.create_project_annotation(
            proj["id"],
            file_id=files[idx % len(files)]["id"],
            start_sec=0.1,
            end_sec=0.4,
            min_hz=2000.0,
            max_hz=8000.0,
            label=f"whistle_{idx % 3}",
            source="human",
            db_path=db_path,
        )
        return ann["id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(_write_ann, range(24)))
    assert len(set(ids)) == 24

    # Chunked multi-file LTSA completes cleanly
    ltsa_meta = project_store.build_project_ltsa(
        proj["id"],
        str(tmp_path / "ltsa_out"),
        db_path=db_path,
        time_bin_sec=1.0,
        freq_bin_hz=250.0,
        max_freq_hz=20000.0,
    )
    assert ltsa_meta["total_duration_sec"] >= 7.9
    assert Path(ltsa_meta["matrix_path"]).is_file()


def test_open_large_audio_streaming_endpoint(tmp_path, monkeypatch):
    import io

    sr = 96000
    t = np.arange(sr, dtype=np.float32) / sr
    sig = 0.2 * np.sin(2 * np.pi * 25000.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV")
    wav_bytes = buf.getvalue()

    monkeypatch.setattr("bioacoustics.api.PROJECT_DB_PATH", str(tmp_path / "large.db"))
    monkeypatch.setattr("bioacoustics.api.JOBS_ROOT", str(tmp_path / "jobs"))
    client = TestClient(app)

    resp = client.post(
        "/api/audio/open-large",
        files={"file": ("big_hydrophone.wav", wav_bytes, "audio/wav")},
        data={"hydrophone_sensitivity_db": "-165", "species_preset": "marine_cetacean"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["file"]["sample_rate"] == 96000
    assert payload["project"]["id"]

    # Stream a 0.5 s slice back from the indexed large file
    sl = client.get(
        f"/api/projects/{payload['project']['id']}/files/{payload['file']['id']}/slice?start_sec=0&duration_sec=0.5"
    )
    assert sl.status_code == 200
    assert len(sl.content) > 44
