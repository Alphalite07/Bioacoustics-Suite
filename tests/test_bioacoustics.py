"""Automated test suite for User-Driven Multi-Taxa Bioacoustics Suite (Birds, Marine Mammals, Wildlife)."""

from __future__ import annotations

import io
import os
import wave

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from bioacoustics.api import app
from bioacoustics.audio import (
    analyze_audio_segments,
    apply_highpass_filter,
    audio_to_pil_spectrogram,
    compute_forensics,
    extract_vocalizations,
)
from bioacoustics.config import discover_vocal_classes
from bioacoustics.dataset import compile_image_dataset, train_acoustic_model, train_behavior_model
from bioacoustics.dolphin import (
    build_raven_selection_table,
    compute_soundscape_indices,
    detect_dolphin_clicks,
    extract_whistle_contours,
    time_expand_audio_b64,
)
from bioacoustics.models import (
    AcousticPredictor,
    BehaviorLSTM,
    estimate_physics_ethogram,
    predict_behavior_timeline,
)
from bioacoustics.praat import (
    analyze_omni_npz_bytes,
    extract_praat_features,
    format_bioacoustic_report,
    load_omni_data,
    save_omni_npz,
)
from bioacoustics.taxa import TAXA_PROFILES, get_taxon_profile
from bioacoustics.vision import list_available_vision_models, summarize_spatial_trajectory


def _make_wav_bytes(freq: float = 440.0, duration: float = 0.8, sr: int = 22050) -> bytes:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = np.zeros_like(t)
    start = int(0.15 * sr)
    end = int(0.65 * sr)
    signal[start:end] = 0.6 * np.sin(2 * np.pi * freq * t[start:end])
    pcm = (signal * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_taxa_profiles_and_empty_vs_custom_class_discovery(tmp_path):
    assert set(["universal", "avian", "marine_cetacean", "marine_baleen", "pinniped", "terrestrial"]).issubset(
        TAXA_PROFILES.keys()
    )
    whale = get_taxon_profile("marine_baleen")
    assert whale.fmin <= 20
    assert whale.praat_pitch_floor <= 20.0

    bird = get_taxon_profile("avian")
    assert bird.fmax >= 12000
    assert bird.min_length_sec <= 0.05

    empty_img = tmp_path / "empty_images"
    empty_img.mkdir()
    assert discover_vocal_classes(raw_images_dir=str(empty_img), raw_audio_dir=str(empty_img), taxon_id="universal") == []

    raw_img = tmp_path / "raw_images"
    (raw_img / "avian" / "owl_hoot").mkdir(parents=True)
    (raw_img / "marine_cetacean" / "clicks").mkdir(parents=True)

    bird_classes = discover_vocal_classes(raw_images_dir=str(raw_img), taxon_id="avian")
    assert bird_classes == ["owl_hoot"]

    all_classes = discover_vocal_classes(raw_images_dir=str(raw_img), taxon_id="universal")
    assert sorted(all_classes) == ["clicks", "owl_hoot"]


def test_audio_to_pil_spectrogram_multi_taxa_and_silence():
    sr = 48000
    t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * 14000 * t)
    img = audio_to_pil_spectrogram(y, sr, cmap="gray", taxon_id="marine_cetacean")
    assert img.mode == "RGB"
    arr = np.array(img)
    assert np.max(np.abs(arr[:, :, 0].astype(int) - arr[:, :, 1].astype(int))) == 0

    silent = np.zeros(4096, dtype=np.float32)
    img_silent = audio_to_pil_spectrogram(silent, 16000, cmap="gray", taxon_id="marine_baleen")
    assert img_silent.size[0] > 0 and img_silent.size[1] > 0


def test_highpass_and_extract_vocalizations(tmp_path):
    wav_path = tmp_path / "bird.wav"
    wav_path.write_bytes(_make_wav_bytes(freq=3200.0, duration=1.0, sr=22050))

    y = np.sin(2 * np.pi * 3200 * np.linspace(0, 0.5, 11025))
    filtered = apply_highpass_filter(y, 22050, cutoff_freq=200.0)
    assert filtered.shape == y.shape

    out_dir = tmp_path / "clips"
    clips = extract_vocalizations(str(wav_path), output_dir=str(out_dir), taxon_id="avian")
    assert len(clips) >= 1
    assert os.path.exists(clips[0])


def test_compile_dataset_train_and_zero_shot(tmp_path):
    user_classes = ["clicks", "notes", "whistles"]
    raw_dir = tmp_path / "raw_images"
    for cls_idx, cls_name in enumerate(user_classes):
        cdir = raw_dir / "marine_cetacean" / cls_name
        cdir.mkdir(parents=True)
        for i in range(4):
            arr = np.full((64, 64, 3), fill_value=50 * (cls_idx + 1), dtype=np.uint8)
            Image.fromarray(arr).save(cdir / f"img_{i}.png")

    # Unconfigured predictor before any data exists
    empty_pred = AcousticPredictor(
        model_path=str(tmp_path / "missing.pth"),
        classes=[],
        taxon_id="marine_cetacean",
    )
    blank = Image.new("RGB", (64, 64), color=(100, 100, 100))
    res_empty = empty_pred.predict_pil(blank)
    assert res_empty["inference_mode"] == "no_classes_configured"
    assert res_empty["prob_dict"] == {}

    ds_dir = tmp_path / "dataset"
    comp = compile_image_dataset(
        raw_dir=str(raw_dir),
        base_out_dir=str(ds_dir),
        classes=user_classes,
        taxon_id="marine_cetacean",
        val_ratio=0.25,
    )
    assert comp["success"] is True
    assert comp["train"] == 9
    assert comp["val"] == 3

    # Zero-shot baseline matching after user uploads baselines
    untrained_pred = AcousticPredictor(
        model_path=str(tmp_path / "missing.pth"),
        classes=user_classes,
        taxon_id="marine_cetacean",
    )
    untrained_pred.load_baseline_pool(raw_images_dir=str(raw_dir), taxon_id="marine_cetacean")
    sample_img = Image.open(raw_dir / "marine_cetacean" / "clicks" / "img_0.png")
    zs = untrained_pred.predict_pil(sample_img)
    assert zs["inference_mode"] == "zero_shot_baseline"
    assert zs["pred_label"] == "clicks"

    # Train supervised ResNet-18 on user classes
    model_out = tmp_path / "cetacean_model.pth"
    res = train_acoustic_model(
        data_dir=str(ds_dir),
        model_path=str(model_out),
        taxon_id="marine_cetacean",
        epochs=1,
        batch_size=4,
    )
    assert os.path.exists(model_out)
    assert sorted(res["classes"]) == sorted(user_classes)

    trained_pred = AcousticPredictor(model_path=str(model_out), taxon_id="marine_cetacean")
    assert trained_pred.is_trained is True
    assert sorted(trained_pred.classes) == sorted(user_classes)
    trained_pred.load_baseline_pool(raw_images_dir=str(raw_dir), taxon_id="marine_cetacean")
    pred = trained_pred.predict_pil(sample_img)
    assert pred["inference_mode"] == "resnet18"
    assert len(pred["features"]) == 512

    pca = trained_pred.compute_pca_galaxy(target_features=pred["features"])
    assert len(pca["points"]) == 13


def test_analyze_audio_segments_and_forensics(tmp_path):
    predictor = AcousticPredictor(model_path=str(tmp_path / "missing.pth"), classes=[], taxon_id="avian")
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False)
    y = np.zeros_like(t, dtype=np.float32)
    y[int(0.15 * sr) : int(0.40 * sr)] = 0.6 * np.sin(2 * np.pi * 2400 * t[int(0.15 * sr) : int(0.40 * sr)])
    y[int(0.55 * sr) : int(0.80 * sr)] = 0.6 * np.sin(2 * np.pi * 2400 * t[int(0.55 * sr) : int(0.80 * sr)])

    seg_res = analyze_audio_segments(
        y, sr, predictor, silence_thresh=25, min_length=0.05, reduce_noise=False, taxon_id="avian"
    )
    assert seg_res["segment_count"] >= 2
    assert seg_res["call_rate_hz"] > 0
    assert seg_res["mean_ici_sec"] is not None

    forensics = compute_forensics(y, sr, taxon_id="avian")
    assert forensics["metrics"]["sample_rate"] == sr
    assert forensics["metrics"]["dominant_freq_hz"] == pytest.approx(2400.0, abs=15.0)
    assert "mean_flatness" in forensics["metrics"]


def test_praat_multi_taxa_and_npz(tmp_path):
    sr = 44100
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    y_whistle = 0.6 * np.sin(2 * np.pi * 5000.0 * t).astype(np.float32)
    feat = extract_praat_features(y=y_whistle, sr=sr, taxon_id="marine_cetacean")
    s = feat["summary"]
    assert s["voiced_percentage"] > 40.0
    assert s["avg_pitch_hz"] == pytest.approx(5000.0, abs=120.0)
    assert s["hnr_classification"] == "Tonal/Whistle"

    sr_low = 8000
    t_low = np.linspace(0, 0.8, int(sr_low * 0.8), endpoint=False)
    y_moan = 0.6 * np.sin(2 * np.pi * 80.0 * t_low).astype(np.float32)
    baleen_feat = extract_praat_features(y=y_moan, sr=sr_low, taxon_id="marine_baleen")
    assert baleen_feat["summary"]["avg_pitch_hz"] == pytest.approx(80.0, abs=10.0)
    assert baleen_feat["summary"]["hnr_classification"] == "Infrasonic/Moan"

    npz_path = tmp_path / "whistle_omni.npz"
    save_omni_npz(feat["raw_arrays"], str(npz_path))
    loaded = load_omni_data(str(npz_path))
    assert loaded["formants"].shape[0] == 3
    assert not np.isnan(loaded["pitch"]).any()

    parsed = analyze_omni_npz_bytes(npz_path.read_bytes(), filename="whistle_omni.npz", taxon_id="marine_cetacean")
    assert "BIOACOUSTIC ANALYSIS REPORT" in parsed["report"]
    report = format_bioacoustic_report("whistle.wav", s, feat["spectrogram_shape"], taxon_id="marine_cetacean")
    assert "Odontocetes" in report


def test_behavior_and_spatial_trajectory(tmp_path):
    stand_seq = np.zeros((45, 17, 2), dtype=np.float32)
    stand_seq[:, :, 0] = 0.5 + np.linspace(-0.08, 0.08, 17)
    stand_seq[:, :, 1] = 0.5 + np.linspace(-0.08, 0.08, 17)

    walk_seq = stand_seq.copy()
    for f in range(45):
        walk_seq[f, :, 0] += f * 0.025

    _, _, s_vel = estimate_physics_ethogram(stand_seq)
    w_id, _, w_vel = estimate_physics_ethogram(walk_seq)
    assert w_vel > s_vel
    assert w_id == 1

    traj = [{"frame": i, "sec": i * 0.1, "cx": 0.1 + i * 0.05, "cy": 0.5, "label": "bird", "track_id": 1} for i in range(10)]
    spatial = summarize_spatial_trajectory(traj)
    assert spatial["detected_classes"]["bird"] == 10
    assert spatial["mean_speed_per_sec"] > 0

    vision_models = list_available_vision_models()
    assert any("yolov8n.pt" in m["id"] for m in vision_models)

    beh_dir = tmp_path / "behavior_data"
    beh_dir.mkdir()
    np.save(beh_dir / "stand.npy", stand_seq)
    np.save(beh_dir / "walk.npy", walk_seq)

    lstm_path = tmp_path / "test_behavior.pth"
    train_res = train_behavior_model(
        behavior_dir=str(beh_dir),
        model_path=str(lstm_path),
        epochs=5,
        sequence_length=30,
    )
    assert os.path.exists(lstm_path)
    assert train_res["chunks"] >= 4

    model = BehaviorLSTM()
    model.load_state_dict(torch.load(lstm_path, map_location="cpu", weights_only=True))
    model.eval()
    lstm_res = predict_behavior_timeline(walk_seq, lstm_model=model, seq_len=30, stride=5, fps=30.0)
    assert lstm_res["mode"] == "lstm"


def test_fastapi_multi_taxa_endpoints_and_websocket():
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert "Bioacoustics Suite" in client.get("/").text

    taxa_resp = client.get("/api/taxa")
    assert taxa_resp.status_code == 200
    taxon_ids = [t["id"] for t in taxa_resp.json()["taxa"]]
    assert "avian" in taxon_ids and "marine_cetacean" in taxon_ids and "marine_baleen" in taxon_ids

    status = client.get("/api/status?taxon_id=avian")
    assert status.status_code == 200
    assert status.json()["taxon"]["id"] == "avian"

    wav_bytes = _make_wav_bytes(freq=2200.0, duration=0.9)
    resp = client.post(
        "/api/analyze/media",
        files={"file": ("bird_note.wav", wav_bytes, "audio/wav")},
        data={"taxon_id": "avian", "silence_thresh": "25", "min_length": "0.05", "min_conf": "0", "reduce_noise": "false", "cmap": "gray"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["taxon"] == "avian"
    assert payload["segment_count"] >= 1
    job_id = payload["job_id"]

    assert "Taxon" in client.get(f"/api/media/jobs/{job_id}/csv").text
    assert len(client.get(f"/api/media/jobs/{job_id}/zip").content) > 50

    for_resp = client.post(
        "/api/analyze/forensics",
        files={"file": ("bird_note.wav", wav_bytes, "audio/wav")},
        data={"taxon_id": "avian", "cmap": "gray"},
    )
    assert for_resp.status_code == 200
    for_json = for_resp.json()
    assert for_json["taxon"] == "avian"
    for_job = for_json["job_id"]

    npz_dl = client.get(f"/api/forensics/jobs/{for_job}/npz")
    assert npz_dl.status_code == 200
    assert "Avian" in client.get(f"/api/forensics/jobs/{for_job}/report").text

    npz_up = client.post(
        "/api/analyze/forensics",
        files={"file": ("bird_omni.npz", npz_dl.content, "application/octet-stream")},
        data={"taxon_id": "avian", "cmap": "gray"},
    )
    assert npz_up.status_code == 200
    assert npz_up.json()["kind"] == "npz"

    batch_resp = client.post(
        "/api/analyze/batch",
        data={"taxon_id": "marine_cetacean"},
        files=[("files", ("a.wav", wav_bytes, "audio/wav"))],
    )
    assert batch_resp.status_code == 200
    batch_json = batch_resp.json()
    assert batch_json["taxon"] == "marine_cetacean"
    batch_id = batch_json["batch_id"]
    assert client.get(f"/api/batch/jobs/{batch_id}/report").status_code == 200
    assert client.get(f"/api/batch/jobs/{batch_id}/npz-zip").status_code == 200
    assert "Taxon" in client.get("/api/batch/dictionary").text

    with client.websocket_connect("/ws/radar") as ws:
        ws.send_json({"type": "config", "taxon_id": "avian", "sample_rate": 22050, "db_threshold": -80})
        chunk = (0.5 * np.sin(2 * np.pi * 2200 * np.linspace(0, 0.6, int(22050 * 0.6)))).astype(np.float32)
        ws.send_bytes(chunk.tobytes())
        assert ws.receive_json()["type"] == "telemetry"
        det = ws.receive_json()
        assert det["type"] == "detection"
        assert det["taxon"] == "avian"

    # Test Dolphin Lab endpoint + Raven / Clicks / Whistles exports
    sr_d = 96000
    t_d = np.linspace(0, 0.5, int(sr_d * 0.5), endpoint=False)
    sig_d = np.zeros_like(t_d, dtype=np.float32)
    # Add 40 kHz click train + 10 kHz upsweep whistle
    for k in range(8):
        idx = int((0.05 + k * 0.015) * sr_d)
        sig_d[idx : idx + 20] += 0.9 * np.sin(2 * np.pi * 35000 * np.linspace(0, 20 / sr_d, 20))
    w_slice = slice(int(0.22 * sr_d), int(0.45 * sr_d))
    t_w = t_d[w_slice] - t_d[w_slice][0]
    sig_d[w_slice] += 0.4 * np.sin(2 * np.pi * (8000 + 8000 * t_w) * t_w)

    pcm_d = (np.clip(sig_d, -1.0, 1.0) * 32767).astype(np.int16)
    d_buf = io.BytesIO()
    with wave.open(d_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr_d)
        wf.writeframes(pcm_d.tobytes())

    d_resp = client.post(
        "/api/analyze/dolphin",
        files={"file": ("dolphin_96k.wav", d_buf.getvalue(), "audio/wav")},
        data={"click_highpass_hz": "20000", "whistle_fmin_hz": "4000", "whistle_fmax_hz": "25000"},
    )
    assert d_resp.status_code == 200
    d_json = d_resp.json()
    assert d_json["sample_rate"] == 96000
    assert d_json["clicks_analysis"]["click_count"] >= 4
    assert d_json["whistles_analysis"]["whistle_count"] >= 1
    d_job = d_json["job_id"]
    assert "Begin Time (s)" in client.get(f"/api/dolphin/jobs/{d_job}/raven").text
    assert "ICI(ms)" in client.get(f"/api/dolphin/jobs/{d_job}/clicks.csv").text
    assert "Sweep_Shape" in client.get(f"/api/dolphin/jobs/{d_job}/whistles.csv").text


def test_dolphin_dsp_tkeo_ici_whistle_and_soundscape():
    sr = 96000
    n = int(sr * 0.4)
    y = np.random.default_rng(42).normal(0, 0.005, n).astype(np.float32)
    # 6 clicks at 10ms intervals (terminal feeding buzz!)
    for i in range(6):
        pos = int((0.05 + i * 0.01) * sr)
        y[pos : pos + 16] += 0.9

    clicks = detect_dolphin_clicks(y, sr, highpass_hz=5000.0, buzz_threshold_ms=12.0)
    assert clicks["click_count"] >= 5
    assert clicks["buzz_count"] >= 3
    assert clicks["mean_ici_ms"] == pytest.approx(10.0, abs=2.0)

    # Upsweep signature whistle 6 kHz -> 14 kHz
    t = np.linspace(0, 0.35, int(sr * 0.35), endpoint=False)
    y_w = (0.5 * np.sin(2 * np.pi * (6000 + 12000 * t) * t)).astype(np.float32)
    whistles = extract_whistle_contours(y_w, sr, fmin_hz=3000.0, fmax_hz=25000.0, snr_percentile=60.0)
    assert whistles["whistle_count"] >= 1
    assert whistles["whistles"][0]["sweep_shape"] == "Upsweep"

    sc = compute_soundscape_indices(y_w, sr)
    assert sc["aci"] > 0
    assert 0.0 <= sc["spectral_entropy"] <= 1.0

    b64 = time_expand_audio_b64(y_w, sr, slowdown_factor=0.2)
    assert b64.startswith("data:audio/wav;base64,")

    raven = build_raven_selection_table(clicks["clicks"], whistles["whistles"], sr=sr)
    assert "Selection\tView\tChannel" in raven
