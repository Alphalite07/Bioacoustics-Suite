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
from bioacoustics.aplose import (
    add_annotation,
    compute_aplose_spectrogram,
    crop_annotations_to_training_set,
    delete_annotation,
    export_aplose_csv,
    export_aplose_raven_tsv,
    list_campaigns,
    load_campaign_annotations,
    rank_active_learning_annotations,
    update_annotation_status,
)
from bioacoustics.audio import (
    analyze_audio_segments,
    apply_highpass_filter,
    audio_to_pil_spectrogram,
    compute_forensics,
    extract_vocalizations,
)
from bioacoustics.config import discover_vocal_classes, get_resource_path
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
    export_praat_textgrid,
    extract_praat_features,
    format_bioacoustic_report,
    load_omni_data,
    save_omni_npz,
)
from bioacoustics.pam_suite import (
    calibrate_spl_db,
    cluster_signature_whistles,
    compute_diel_actogram,
    compute_extended_soundscape_indices,
    compute_inter_annotator_agreement,
    detect_baleen_moans,
    estimate_tdoa_bearing,
    parse_aplose_csv,
    parse_raven_selection_table,
)
from bioacoustics.taxa import TAXA_PROFILES, get_taxon_profile
from bioacoustics.triton_ltsa import (
    compute_ltsa_from_files,
    load_ltsa_npz_bytes,
    ltsa_npz_bytes,
    save_ltsa_npz,
    zoom_ltsa_window,
)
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
    assert os.path.exists(f"{model_out}.run_manifest.json")
    assert sorted(res["classes"]) == sorted(user_classes)
    assert res["evaluation"] is not None
    assert len(res["evaluation"]["confusion_matrix"]) == len(user_classes)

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
    assert os.path.exists(f"{npz_path}.run_manifest.json")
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


def test_triton_ltsa_and_zoom_to_raw(tmp_path):
    sr = 48000
    f1 = tmp_path / "part1.wav"
    f2 = tmp_path / "part2.wav"
    f1.write_bytes(_make_wav_bytes(freq=4500.0, duration=1.2, sr=sr))
    f2.write_bytes(_make_wav_bytes(freq=12000.0, duration=1.2, sr=sr))

    res = compute_ltsa_from_files([str(f1), str(f2)], time_bin_sec=0.6, freq_bin_hz=250.0)
    assert res["num_files"] == 2
    assert res["total_duration_sec"] == pytest.approx(2.4, abs=0.05)
    assert res["num_time_bins"] >= 4
    assert len(res["percentiles"]["p50"]) == res["num_freq_bins"]
    assert len(res["band_levels"]["whistle_mid_db"]) == res["num_time_bins"]

    npz_path = tmp_path / "test.ltsa.npz"
    save_ltsa_npz(res, str(npz_path))
    assert npz_path.exists()
    with np.load(npz_path) as data:
        assert "ltsa_db" in data and "times" in data and "freqs" in data
    assert len(ltsa_npz_bytes(res)) > 100

    zoom = zoom_ltsa_window(res["file_map"], start_sec=0.8, end_sec=1.6, n_fft=512)
    assert zoom["sample_rate"] == sr
    assert zoom["audio_b64"].startswith("data:audio/wav;base64,")
    assert zoom["expanded_audio_b64"].startswith("data:audio/wav;base64,")
    assert len(zoom["spectrogram"]["z"]) > 0


def test_aplose_annotations_exports_and_crop(tmp_path):
    sr = 32000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    y = (0.5 * np.sin(2 * np.pi * 6000.0 * t)).astype(np.float32)

    spec = compute_aplose_spectrogram(y, sr, n_fft=512, overlap=0.75)
    assert spec["sample_rate"] == sr
    assert spec["audio_b64"].startswith("data:audio/wav;base64,")
    assert len(spec["spectrogram"]["z"]) > 0

    ann_dir = str(tmp_path / "annotations")
    entry = add_annotation(
        campaign="dolphins_2026",
        dataset="survey_a",
        filename="rec_01.wav",
        start_time=0.1,
        end_time=0.6,
        min_freq=4000.0,
        max_freq=9000.0,
        label="Signature Whistle",
        confidence=5,
        status="pending",
        base_dir=ann_dir,
    )
    assert entry["label"] == "Signature Whistle"
    assert list_campaigns(base_dir=ann_dir) == ["dolphins_2026"]

    updated = update_annotation_status(
        campaign="dolphins_2026",
        ann_id=entry["id"],
        status="accepted",
        phase="verification",
        base_dir=ann_dir,
    )
    assert updated["status"] == "accepted"
    assert updated["phase"] == "verification"

    anns = load_campaign_annotations("dolphins_2026", base_dir=ann_dir)
    csv_text = export_aplose_csv(anns)
    assert "Signature Whistle" in csv_text and "annotation_type" in csv_text
    raven_text = export_aplose_raven_tsv(anns)
    assert "Begin Time (s)" in raven_text and "accepted" in raven_text

    raw_img_dir = str(tmp_path / "raw_images")
    raw_aud_dir = str(tmp_path / "raw_audio")
    crop_res = crop_annotations_to_training_set(
        y=y,
        sr=sr,
        annotations=anns,
        taxon_id="marine_cetacean",
        raw_images_dir=raw_img_dir,
        raw_audio_dir=raw_aud_dir,
    )
    assert crop_res["exported_count"] == 1
    assert os.path.exists(crop_res["files"][0])

    assert delete_annotation("dolphins_2026", entry["id"], base_dir=ann_dir) is True
    assert load_campaign_annotations("dolphins_2026", base_dir=ann_dir) == []


def test_ltsa_and_aplose_api_endpoints(tmp_path, monkeypatch):
    import bioacoustics.aplose as aplose_mod
    import bioacoustics.api as api_mod

    ann_dir = str(tmp_path / "annotations")
    raw_img_dir = str(tmp_path / "raw_images")
    raw_aud_dir = str(tmp_path / "raw_audio")
    monkeypatch.setattr(aplose_mod, "ANNOTATIONS_DIR", ann_dir)
    monkeypatch.setattr(
        api_mod,
        "load_campaign_annotations",
        lambda campaign="default_campaign": aplose_mod.load_campaign_annotations(campaign, base_dir=ann_dir),
    )
    monkeypatch.setattr(
        api_mod,
        "list_campaigns",
        lambda: aplose_mod.list_campaigns(base_dir=ann_dir),
    )
    monkeypatch.setattr(
        api_mod,
        "add_annotation",
        lambda **kw: aplose_mod.add_annotation(**kw, base_dir=ann_dir),
    )
    monkeypatch.setattr(
        api_mod,
        "update_annotation_status",
        lambda **kw: aplose_mod.update_annotation_status(**kw, base_dir=ann_dir),
    )
    monkeypatch.setattr(
        api_mod,
        "delete_annotation",
        lambda campaign, ann_id: aplose_mod.delete_annotation(campaign, ann_id, base_dir=ann_dir),
    )
    monkeypatch.setattr(api_mod, "JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setattr(
        api_mod,
        "crop_annotations_to_training_set",
        lambda **kw: aplose_mod.crop_annotations_to_training_set(
            **kw, raw_images_dir=raw_img_dir, raw_audio_dir=raw_aud_dir
        ),
    )

    client = TestClient(app)
    wav1 = _make_wav_bytes(freq=4000.0, duration=0.8, sr=24000)
    wav2 = _make_wav_bytes(freq=9000.0, duration=0.8, sr=24000)

    # LTSA build + zoom + npz download
    ltsa_resp = client.post(
        "/api/ltsa/build",
        data={"time_bin_sec": "0.5", "freq_bin_hz": "250"},
        files=[
            ("files", ("h1.wav", wav1, "audio/wav")),
            ("files", ("h2.wav", wav2, "audio/wav")),
        ],
    )
    assert ltsa_resp.status_code == 200
    ltsa_json = ltsa_resp.json()
    assert ltsa_json["num_files"] == 2
    ltsa_job_id = ltsa_json["job_id"]

    zoom_resp = client.post(
        f"/api/ltsa/jobs/{ltsa_job_id}/zoom",
        json={"start_sec": 0.2, "end_sec": 1.2, "n_fft": 512},
    )
    assert zoom_resp.status_code == 200
    assert zoom_resp.json()["audio_b64"].startswith("data:audio/wav;base64,")

    npz_resp = client.get(f"/api/ltsa/jobs/{ltsa_job_id}/npz")
    assert npz_resp.status_code == 200
    assert len(npz_resp.content) > 100

    # APLOSE spectrogram + annotations CRUD + export + crop
    spec_resp = client.post(
        "/api/aplose/spectrogram",
        files={"file": ("aplose_clip.wav", wav1, "audio/wav")},
        data={"n_fft": "512", "overlap": "0.75"},
    )
    assert spec_resp.status_code == 200
    session_id = spec_resp.json()["session_id"]

    add_resp = client.post(
        "/api/aplose/campaigns/test_camp/annotations",
        json={
            "dataset": "hydro_test",
            "filename": "aplose_clip.wav",
            "start_time": 0.15,
            "end_time": 0.65,
            "min_freq": 2000,
            "max_freq": 6000,
            "label": "whistle",
        },
    )
    assert add_resp.status_code == 200
    ann_id = add_resp.json()["annotation"]["id"]

    patch_resp = client.patch(
        f"/api/aplose/campaigns/test_camp/annotations/{ann_id}",
        json={"status": "accepted", "phase": "verification"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["annotation"]["status"] == "accepted"

    csv_export = client.get("/api/aplose/campaigns/test_camp/export/csv")
    assert "whistle" in csv_export.text
    manifest_url = csv_export.headers["X-Run-Manifest-URL"]
    manifest = client.get(manifest_url).json()
    assert manifest["extra"]["export_type"] == "aplose_csv"
    assert manifest["created_at_utc"].endswith("+00:00")
    raven_export = client.get("/api/aplose/campaigns/test_camp/export/raven")
    assert "Begin Time (s)" in raven_export.text
    assert raven_export.headers.get("X-Run-Manifest-URL")

    crop_resp = client.post(
        "/api/aplose/campaigns/test_camp/crop-to-training",
        data={"session_id": session_id, "taxon_id": "marine_cetacean", "filename": "aplose_clip.wav"},
    )
    assert crop_resp.status_code == 200
    assert crop_resp.json()["exported_count"] == 1

    del_resp = client.delete(f"/api/aplose/campaigns/test_camp/annotations/{ann_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True


def test_pam_suite_voice_report_textgrid_and_advanced_api(tmp_path, monkeypatch):
    # 1. Calibrated SPL, Baleen detector, DTW whistle clustering, TDOA, Actogram, Importers, IAA
    sr = 8000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    y_moan = np.zeros_like(t, dtype=np.float32)
    s0, s1 = int(0.3 * sr), int(1.0 * sr)
    y_moan[s0:s1] = 0.6 * np.sin(2 * np.pi * 60.0 * t[s0:s1])

    cal = calibrate_spl_db(y_moan, sr, sensitivity_dbv=-165.0, preamp_gain_db=10.0)
    assert cal["spl_rms_db"] > 100.0
    assert cal["spl_peak_db"] >= cal["spl_rms_db"]

    baleen = detect_baleen_moans(y_moan, sr, fmin_hz=15.0, fmax_hz=300.0, min_dur_ms=200.0, snr_db=4.0)
    assert baleen["moan_count"] >= 1

    # DTW whistle clustering
    w1 = {"id": 1, "sweep_shape": "Upsweep", "mean_freq_hz": 9000.0, "contour_hz": list(np.linspace(6000, 12000, 16))}
    w2 = {"id": 2, "sweep_shape": "Upsweep", "mean_freq_hz": 9500.0, "contour_hz": list(np.linspace(6500, 12500, 16))}
    w3 = {"id": 3, "sweep_shape": "Downsweep", "mean_freq_hz": 9000.0, "contour_hz": list(np.linspace(14000, 5000, 16))}
    cl = cluster_signature_whistles([w1, w2, w3], distance_thresh=0.4)
    assert cl["num_clusters"] >= 2
    assert cl["whistles"][0]["cluster_id"] == cl["whistles"][1]["cluster_id"]

    # Stereo TDOA bearing
    sr_t = 48000
    sig = np.zeros((2, sr_t // 2), dtype=np.float32)
    sig[0, 5000:5060] = np.hanning(60)
    sig[1, 5008:5068] = np.hanning(60)  # 8 samples delayed on ch1
    tdoa = estimate_tdoa_bearing(sig, sr_t, mic_spacing_m=1.0, speed_of_sound_mps=1500.0)
    assert tdoa["stereo_available"] is True
    assert abs(tdoa["tdoa_ms"]) > 0.05
    assert -90.0 <= tdoa["bearing_deg"] <= 90.0

    # Extended soundscape indices
    ext_sc = compute_extended_soundscape_indices(y_moan, sr)
    assert -1.0 <= ext_sc["ndsi"] <= 1.0
    assert ext_sc["adi"] >= 0.0 and 0.0 <= ext_sc["aei"] <= 1.0

    # Actogram + Raven/APLOSE parsers + IAA
    acto = compute_diel_actogram([
        {"filename": "SM4_20260512_021500.wav", "value": 3},
        {"filename": "SM4_20260512_141500.wav", "value": 2},
    ])
    assert acto["dates"] == ["2026-05-12"]
    assert acto["nighttime_total"] == 3.0 and acto["daytime_total"] == 2.0

    raven_txt = "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tAnnotation\n1\tSpectrogram 1\t1\t0.1\t0.5\t4000\t12000\tWhistle\n"
    parsed_r = parse_raven_selection_table(raven_txt, default_filename="rec.wav")
    assert len(parsed_r) == 1 and parsed_r[0]["label"] == "Whistle"

    csv_txt = "dataset,filename,campaign,start_time,end_time,min_freq,max_freq,label\nd,rec.wav,c,0.1,0.5,4000,12000,Whistle\n"
    assert len(parse_aplose_csv(csv_txt)) == 1

    iaa = compute_inter_annotator_agreement([
        {"filename": "a.wav", "start_time": 0.1, "end_time": 0.5, "min_freq": 4000, "max_freq": 8000, "label": "whistle", "annotator": "alice"},
        {"filename": "a.wav", "start_time": 0.12, "end_time": 0.48, "min_freq": 4100, "max_freq": 7900, "label": "whistle", "annotator": "bob"},
    ])
    assert iaa["pair_count"] == 1 and iaa["cohens_kappa"] == 1.0 and iaa["mean_iou"] > 0.7

    # 2. Praat Voice Report metrics + TextGrid export + .ltsa.npz reload
    sr_p = 44100
    t_p = np.linspace(0, 0.5, int(sr_p * 0.5), endpoint=False)
    y_p = (0.5 * np.sin(2 * np.pi * 440.0 * t_p)).astype(np.float32)
    pf = extract_praat_features(y=y_p, sr=sr_p, taxon_id="avian")
    assert "jitter_local_pct" in pf["summary"]
    assert "shimmer_local_pct" in pf["summary"]
    assert "ltas_slope_db" in pf["summary"]

    tg = export_praat_textgrid([{"start_time": 0.1, "end_time": 0.4, "label": "song"}], total_duration=0.5)
    assert 'Object class = "TextGrid"' in tg and '"song"' in tg

    # 3. Advanced FastAPI endpoints
    import bioacoustics.aplose as aplose_mod
    import bioacoustics.api as api_mod
    import bioacoustics.storage as storage_mod

    ann_dir = str(tmp_path / "annotations")
    db_path = str(tmp_path / "history.db")
    monkeypatch.setattr(storage_mod, "DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr(aplose_mod, "ANNOTATIONS_DIR", ann_dir)
    monkeypatch.setattr(api_mod, "load_campaign_annotations", lambda campaign="default_campaign": aplose_mod.load_campaign_annotations(campaign, base_dir=ann_dir))
    monkeypatch.setattr(api_mod, "list_campaigns", lambda: aplose_mod.list_campaigns(base_dir=ann_dir))
    monkeypatch.setattr(api_mod, "add_annotation", lambda **kw: aplose_mod.add_annotation(**kw, base_dir=ann_dir))
    monkeypatch.setattr(api_mod, "update_annotation_status", lambda **kw: aplose_mod.update_annotation_status(**kw, base_dir=ann_dir))
    monkeypatch.setattr(api_mod, "delete_annotation", lambda campaign, ann_id: aplose_mod.delete_annotation(campaign, ann_id, base_dir=ann_dir))
    monkeypatch.setattr(api_mod, "record_job_history", lambda jid, kind, title, summary: storage_mod.record_job_history(jid, kind, title, summary, db_path=db_path))
    monkeypatch.setattr(api_mod, "list_job_history", lambda limit=25: storage_mod.list_job_history(limit=limit, db_path=db_path))

    client = TestClient(app)
    wav_d = _make_wav_bytes(freq=8000.0, duration=0.5, sr=48000)
    d_res = client.post(
        "/api/analyze/dolphin",
        files={"file": ("d.wav", wav_d, "audio/wav")},
        data={"calibrate_spl": "true", "detect_baleen": "true", "cluster_whistles": "true"},
    )
    assert d_res.status_code == 200
    d_json = d_res.json()
    assert d_json["calibrated_spl"]["spl_rms_db"] > 50.0
    assert d_json["baleen_analysis"] is not None
    assert "ndsi" in d_json["soundscape"]

    d_job = d_json["job_id"]
    assert "TextGrid" in client.get(f"/api/dolphin/jobs/{d_job}/textgrid").text

    imp_det = client.post(
        "/api/aplose/campaigns/adv_camp/import-detections",
        json={"source_kind": "dolphin", "job_id": d_job},
    )
    assert imp_det.status_code == 200

    imp_tbl = client.post(
        "/api/aplose/campaigns/adv_camp/import-table",
        files={"file": ("raven.txt", raven_txt.encode("utf-8"), "text/plain")},
    )
    assert imp_tbl.status_code == 200 and imp_tbl.json()["imported_count"] == 1
    assert "TextGrid" in client.get("/api/aplose/campaigns/adv_camp/export/textgrid").text
    assert client.get("/api/aplose/campaigns/adv_camp/agreement").status_code == 200

    # LTSA NPZ reload
    f_wav = tmp_path / "SM4_20260512_030000.wav"
    f_wav.write_bytes(_make_wav_bytes(freq=8000.0, duration=1.2, sr=48000))
    npz_bytes = ltsa_npz_bytes(compute_ltsa_from_files([str(f_wav)], time_bin_sec=0.5, freq_bin_hz=500.0))
    reloaded = load_ltsa_npz_bytes(npz_bytes)
    assert reloaded["num_time_bins"] >= 2

    load_npz_resp = client.post(
        "/api/ltsa/load-npz",
        files={"file": ("dep.ltsa.npz", npz_bytes, "application/octet-stream")},
    )
    assert load_npz_resp.status_code == 200 and load_npz_resp.json()["from_npz"] is True

    assert client.post("/api/pam/baleen", files={"file": ("b.wav", wav_d, "audio/wav")}).status_code == 200
    assert client.post("/api/pam/tdoa", files={"file": ("m.wav", wav_d, "audio/wav")}).status_code == 200
    assert client.post("/api/pam/actogram", json={"records": [{"filename": "SM4_20260512_030000.wav", "value": 2}]}).status_code == 200
    hist = client.get("/api/history")
    assert hist.status_code == 200 and len(hist.json()["history"]) >= 1


def test_universal_ml_photos_zip_hf_and_tabular(tmp_path, monkeypatch):
    import io
    import zipfile
    import pandas as pd
    import bioacoustics.universal_ml as uml
    import bioacoustics.api as api_mod

    photos_dir = str(tmp_path / "raw_photos")
    vis_ds_dir = str(tmp_path / "dataset_visual")
    vis_model_path = str(tmp_path / "visual_classifier.pth")
    tab_dir = str(tmp_path / "tabular_data")
    tab_model_path = str(tmp_path / "tabular_classifier.joblib")
    raw_img_dir = str(tmp_path / "raw_images")
    raw_aud_dir = str(tmp_path / "raw_audio")

    # 1. Visual Photo Classifier (dolphin ID / wildlife pics)
    for idx, cls_name in enumerate(["fin_alpha", "fin_beta"]):
        cdir = tmp_path / "raw_photos" / cls_name
        cdir.mkdir(parents=True)
        for j in range(4):
            arr = np.full((64, 64, 3), fill_value=60 * (idx + 1) + j * 3, dtype=np.uint8)
            Image.fromarray(arr).save(cdir / f"pic_{j}.png")

    vp_zero = uml.VisualPredictor(model_path=vis_model_path, raw_photos_dir=photos_dir)
    q_img = Image.open(tmp_path / "raw_photos" / "fin_alpha" / "pic_0.png")
    zs = vp_zero.predict_pil(q_img)
    assert zs["inference_mode"] == "zero_shot_visual"
    assert zs["pred_label"] == "fin_alpha"

    v_res = uml.train_visual_model(
        raw_photos_dir=photos_dir,
        data_dir=vis_ds_dir,
        model_path=vis_model_path,
        epochs=1,
        batch_size=4,
    )
    assert os.path.exists(vis_model_path)
    assert v_res["evaluation"]["macro_f1"] >= 0.0

    vp_trained = uml.VisualPredictor(model_path=vis_model_path, raw_photos_dir=photos_dir)
    assert vp_trained.is_trained is True
    assert vp_trained.predict_pil(q_img)["inference_mode"] == "resnet18_visual"

    # 2. ZIP dataset ingestion (photos + audio)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        img_buf = io.BytesIO()
        Image.new("RGB", (48, 48), color=(90, 120, 150)).save(img_buf, format="PNG")
        zf.writestr("spinner_dolphin/s1.png", img_buf.getvalue())
        zf.writestr("whistles/w1.wav", _make_wav_bytes(freq=6500.0, duration=0.4, sr=24000))

    zip_res = uml.ingest_zip_dataset(
        zbuf.getvalue(),
        target_modality="auto",
        taxon_id="marine_cetacean",
        raw_images_dir=raw_img_dir,
        raw_audio_dir=raw_aud_dir,
        raw_photos_dir=photos_dir,
        tabular_dir=tab_dir,
    )
    assert zip_res["ingested_count"] == 2
    assert os.path.exists(os.path.join(photos_dir, "spinner_dolphin", "s1.png"))
    assert os.path.exists(os.path.join(raw_aud_dir, "marine_cetacean", "whistles", "w1.wav"))

    # 3. HuggingFace ingestion (mocked offline stream for audio & image)
    import datasets as hf_datasets

    def _fake_load_dataset(ds_id, streaming=True, **kwargs):
        if "img" in ds_id:
            return [
                {"image": Image.new("RGB", (32, 32), color=(10, 20, 30)), "label": "orca"},
                {"image": Image.new("RGB", (32, 32), color=(40, 50, 60)), "label": "beluga"},
            ]
        return [
            {"audio": {"array": np.sin(2 * np.pi * 3000 * np.linspace(0, 0.2, 4800)), "sampling_rate": 24000}, "label": "chirp"},
        ]

    monkeypatch.setattr(hf_datasets, "load_dataset", _fake_load_dataset)
    hf_img_res = uml.ingest_huggingface_dataset(
        "demo/dolphin_img", max_samples=5, raw_photos_dir=photos_dir
    )
    assert hf_img_res["modality"] == "image" and hf_img_res["ingested_count"] == 2

    hf_aud_res = uml.ingest_huggingface_dataset(
        "demo/bird_aud", max_samples=5, taxon_id="avian", raw_images_dir=raw_img_dir, raw_audio_dir=raw_aud_dir
    )
    assert hf_aud_res["modality"] == "audio" and hf_aud_res["ingested_count"] == 1

    # 4. Tabular / Behavior ML
    df = pd.DataFrame({
        "mean_freq_hz": [9000, 9200, 8800, 9100, 8950, 9300, 120, 140, 110, 130, 150, 125],
        "ici_ms": [8.0, 9.5, 7.5, 10.0, 8.2, 9.0, 400.0, 420.0, 390.0, 410.0, 430.0, 405.0],
        "behavior": ["foraging"] * 6 + ["traveling"] * 6,
    })
    tab_res = uml.train_tabular_model(df, target_col="behavior", model_path=tab_model_path)
    assert tab_res["val_acc"] >= 0.8
    assert tab_res["evaluation"]["macro_f1"] >= 0.8

    pred_tab = uml.predict_tabular_df(df[["mean_freq_hz", "ici_ms"]].head(3), model_path=tab_model_path)
    assert pred_tab["count"] == 3
    assert pred_tab["predictions"][0]["predicted"] == "foraging"

    # 5. FastAPI /api/ml/* + resource path
    assert os.path.isdir(get_resource_path("frontend"))
    assert get_resource_path(os.path.join("frontend", "dist")).endswith(os.path.join("frontend", "dist"))

    monkeypatch.setattr(uml, "RAW_PHOTOS_DIR", photos_dir)
    monkeypatch.setattr(uml, "TABULAR_DATA_DIR", tab_dir)
    monkeypatch.setattr(uml, "TABULAR_MODEL_PATH", tab_model_path)
    monkeypatch.setattr(uml, "VISUAL_MODEL_PATH", vis_model_path)
    monkeypatch.setattr(api_mod, "RAW_PHOTOS_DIR", photos_dir)
    monkeypatch.setattr(api_mod, "TABULAR_DATA_DIR", tab_dir)
    monkeypatch.setattr(api_mod, "TABULAR_MODEL_PATH", tab_model_path)
    monkeypatch.setattr(api_mod, "VISUAL_MODEL_PATH", vis_model_path)
    monkeypatch.setattr(api_mod, "VisualPredictor", lambda: uml.VisualPredictor(model_path=vis_model_path, raw_photos_dir=photos_dir))
    monkeypatch.setattr(api_mod, "discover_visual_classes", lambda: uml.discover_visual_classes(photos_dir))
    monkeypatch.setattr(api_mod, "train_tabular_model", lambda d, target_col=None, algorithm="random_forest": uml.train_tabular_model(d, target_col=target_col, algorithm=algorithm, model_path=tab_model_path))
    monkeypatch.setattr(api_mod, "predict_tabular_df", lambda d: uml.predict_tabular_df(d, model_path=tab_model_path))
    api_mod.state.visual_predictor = None

    client = TestClient(app)
    assert client.get("/api/ml/status").status_code == 200

    png_buf = io.BytesIO()
    q_img.save(png_buf, format="PNG")
    vis_pred = client.post(
        "/api/ml/visual/predict",
        files={"file": ("dolphin_test.png", png_buf.getvalue(), "image/png")},
    )
    assert vis_pred.status_code == 200
    assert vis_pred.json()["analysis"]["inference_mode"] == "resnet18_visual"

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    insp = client.post("/api/ml/tabular/inspect", files={"file": ("beh.csv", csv_bytes, "text/csv")})
    assert insp.status_code == 200 and insp.json()["rows"] == 12
    tr_tab = client.post(
        "/api/ml/tabular/train",
        files={"file": ("beh.csv", csv_bytes, "text/csv")},
        data={"target_col": "behavior", "algorithm": "random_forest"},
    )
    assert tr_tab.status_code == 200 and tr_tab.json()["val_acc"] >= 0.8
    pr_tab = client.post("/api/ml/tabular/predict", files={"file": ("beh.csv", csv_bytes, "text/csv")})
    assert pr_tab.status_code == 200 and pr_tab.json()["count"] == 12


def test_gpl_third_octave_click_btd_logger_and_demo(tmp_path, monkeypatch):
    from bioacoustics.pam_suite import (
        compute_click_bearings_and_snapshots,
        compute_third_octave_bands,
        detect_gpl_events,
        generate_demo_encounter_wav,
    )
    from bioacoustics.triton_ltsa import (
        add_logger_event,
        delete_logger_event,
        export_logger_csv,
        load_logger_events,
    )
    import bioacoustics.api as api_mod
    import bioacoustics.triton_ltsa as ltsa_mod

    # 1. Demo encounter WAV generator + GPL + 1/3-octave + click snapshots
    demo_bytes, demo_name = generate_demo_encounter_wav("hydrophone")
    assert demo_name.endswith(".wav") and len(demo_bytes) > 10000

    import librosa
    y, sr = librosa.load(io.BytesIO(demo_bytes), sr=None)
    assert sr == 96000
    gpl = detect_gpl_events(y, sr, fmin_hz=20.0, fmax_hz=1200.0, snr_db=5.0)
    assert gpl["event_count"] >= 1

    octs = compute_third_octave_bands(y, sr)
    assert len(octs) >= 15

    clicks = detect_dolphin_clicks(y, sr, highpass_hz=10000.0)
    assert clicks["click_count"] >= 10
    assert clicks["buzz_count"] >= 5

    # Stereo click BTD snapshots
    stereo = np.stack([y[:48000], np.roll(y[:48000], 6)], axis=0)
    enriched = compute_click_bearings_and_snapshots(stereo, sr, clicks["clicks"][:5], mic_spacing_m=0.5)
    assert len(enriched) == 5
    assert len(enriched[0]["waveform_snippet"]) > 0
    assert enriched[0]["bearing_deg"] is not None

    # 2. Triton Logger Remora
    log_path = str(tmp_path / "triton_logger.json")
    monkeypatch.setattr(ltsa_mod, "LOGGER_PATH", log_path)
    monkeypatch.setattr(api_mod, "load_logger_events", lambda: ltsa_mod.load_logger_events(log_path))
    monkeypatch.setattr(api_mod, "add_logger_event", lambda **kw: ltsa_mod.add_logger_event(**kw, log_path=log_path))
    monkeypatch.setattr(api_mod, "delete_logger_event", lambda eid: ltsa_mod.delete_logger_event(eid, log_path=log_path))

    ev = add_logger_event(0.5, 3.0, "Biological", "Tursiops", "Whistle+Buzz", log_path=log_path)
    assert len(load_logger_events(log_path)) == 1
    assert "Tursiops" in export_logger_csv(load_logger_events(log_path))
    assert delete_logger_event(ev["id"], log_path=log_path) is True

    # 3. API checks: /api/demo/wav, /api/ltsa/logger, /api/analyze/dolphin GPL + 1/3-octave, /ws/radar waterfall
    client = TestClient(app)
    d_wav = client.get("/api/demo/wav?preset=avian")
    assert d_wav.status_code == 200 and len(d_wav.content) > 5000

    log_post = client.post("/api/ltsa/logger", json={"start_sec": 1.0, "end_sec": 4.0, "species_or_source": "Orca"})
    assert log_post.status_code == 200
    assert "Orca" in client.get("/api/ltsa/logger/export").text

    d_resp = client.post(
        "/api/analyze/dolphin",
        files={"file": ("demo.wav", demo_bytes, "audio/wav")},
        data={"detect_gpl": "true", "detect_baleen": "true"},
    )
    assert d_resp.status_code == 200
    dj = d_resp.json()
    assert dj["gpl_analysis"] is not None
    assert len(dj["third_octave_bands"]) >= 10
    assert len(dj["clicks_analysis"]["clicks"][0]["spectrum_db"]) > 0

    with client.websocket_connect("/ws/radar") as ws:
        ws.send_json({"type": "config", "taxon_id": "avian", "sample_rate": 22050, "db_threshold": -80})
        chunk = (0.4 * np.sin(2 * np.pi * 2200 * np.linspace(0, 0.3, int(22050 * 0.3)))).astype(np.float32)
        ws.send_bytes(chunk.tobytes())
        tel = ws.receive_json()
        assert tel["type"] == "telemetry"
        assert "spectrum_db" in tel and "tkeo_clicks" in tel


def test_unified_pipeline_and_modern_backbones(tmp_path, monkeypatch):
    import json
    from bioacoustics.models import build_image_backbone
    from bioacoustics.pam_suite import generate_demo_encounter_wav

    # 1. Verify YOLO26 / YOLO11 / YOLOv8 presets + modern torchvision backbones
    vmodels = list_available_vision_models()
    vids = {m["id"] for m in vmodels}
    assert {"yolo26n.pt", "yolo26n-pose.pt", "yolo11n.pt", "yolov8n.pt"}.issubset(vids)

    dummy = torch.randn(1, 3, 224, 224)
    for b_name in ("convnext_tiny", "efficientnet_b0", "mobilenet_v3_large"):
        mdl, ext = build_image_backbone(b_name, num_classes=3, pretrained=False)
        mdl.eval()
        ext.eval()
        with torch.no_grad():
            assert mdl(dummy).shape == (1, 3)
            feat = ext(dummy)
            assert feat.ndim == 2 and feat.shape[0] == 1 and feat.shape[1] >= 256

    # 2. Verify /api/status supported_backbones and /api/pipeline/run in isolated annotations dir
    import bioacoustics.aplose as apl_mod
    import bioacoustics.api as api_mod

    ann_dir = str(tmp_path / "annotations")
    monkeypatch.setattr(apl_mod, "ANNOTATIONS_DIR", ann_dir)
    monkeypatch.setattr(api_mod, "JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setattr(api_mod, "record_job_history", lambda *a, **kw: None)

    client = TestClient(app)
    st = client.get("/api/status").json()
    assert "convnext_tiny" in st["models"]["supported_backbones"]

    demo_bytes, _ = generate_demo_encounter_wav("hydrophone")
    cfg = {
        "taxon_id": "marine_cetacean",
        "click_rule": "all",
        "enable_clicks": True,
        "enable_whistles": True,
        "enable_gpl": True,
        "enable_ltsa": True,
        "enable_praat": True,
        "enable_slicer": True,
        "enable_aplose": True,
        "auto_send_to_aplose": True,
        "aplose_campaign": "test_pipeline_camp",
    }
    resp = client.post(
        "/api/pipeline/run",
        files={"file": ("single_upload.wav", demo_bytes, "audio/wav")},
        data={"pipeline_config": json.dumps(cfg)},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["dolphin"] is not None
    assert body["forensics"] is not None
    assert body["media"] is not None
    assert body["ltsa"] is not None
    assert body["aplose"] is not None
    assert body["click_classifier"]["total_raw_clicks"] >= 5
    assert body["imported_aplose"] >= 1

    # Verify downstream export endpoints work immediately from that single pipeline run
    d_id = body["dolphin"]["job_id"]
    assert client.get(f"/api/dolphin/jobs/{d_id}/raven").status_code == 200
    f_id = body["forensics"]["job_id"]
    assert client.get(f"/api/forensics/jobs/{f_id}/textgrid").status_code == 200


def test_large_audio_streaming_and_peak_window(tmp_path, monkeypatch):
    import json
    import time
    import soundfile as sf
    import bioacoustics.aplose as apl_mod
    import bioacoustics.api as api_mod

    monkeypatch.setattr(apl_mod, "ANNOTATIONS_DIR", str(tmp_path / "annotations"))
    monkeypatch.setattr(api_mod, "JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setattr(api_mod, "record_job_history", lambda *a, **kw: None)

    # Create a 90s recording (well over 60s threshold) with an active signal burst at t=50..60s
    sr = 48000
    dur = 90.0
    rng = np.random.default_rng(11)
    y = rng.normal(0, 0.002, int(sr * dur)).astype(np.float32)
    s0, s1 = int(50 * sr), int(60 * sr)
    t_seg = np.linspace(0, 10.0, s1 - s0, endpoint=False)
    y[s0:s1] += 0.4 * np.sin(2 * np.pi * 6000.0 * t_seg).astype(np.float32)
    wav_path = tmp_path / "long_recording.wav"
    sf.write(str(wav_path), y, sr)

    client = TestClient(app)
    t_start = time.perf_counter()
    with open(wav_path, "rb") as f:
        resp = client.post(
            "/api/pipeline/run",
            files={"file": ("long_recording.wav", f, "audio/wav")},
            data={"pipeline_config": json.dumps({"taxon_id": "marine_cetacean"})},
        )
    elapsed = time.perf_counter() - t_start
    assert resp.status_code == 200
    assert elapsed < 30.0
    body = resp.json()
    assert body["analysis_scope"]["mode"] == "peak_window"
    assert body["analysis_scope"]["full_duration_sec"] == pytest.approx(90.0, abs=0.5)
    assert body["ltsa"]["total_duration_sec"] == pytest.approx(90.0, abs=0.5)
    # Audio fields must be lightweight HTTP streaming URLs (not giant base64 blobs)
    assert body["dolphin"]["native_audio_b64"].startswith("/api/dolphin/jobs/")
    assert body["aplose"]["audio_b64"].startswith("/api/aplose/sessions/")
    assert body["media"]["clean_audio_b64"].startswith("/api/media/jobs/")
    assert client.get(body["dolphin"]["native_audio_b64"]).status_code == 200
    assert client.get(body["aplose"]["audio_b64"]).status_code == 200
    assert client.get(body["media"]["clean_audio_b64"]).status_code == 200
