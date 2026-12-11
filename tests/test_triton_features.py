from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
from scipy import signal
from fastapi.testclient import TestClient
import io
import json

from bioacoustics.api import app
from bioacoustics.remoras.detectors import detect_impulses
from bioacoustics.remoras.soundscape import compute_decidecade_bands
from bioacoustics.triton_features import (
    apply_bandpass,
    audio_to_flac,
    decimate_audio,
    interpolate_transfer_function,
    read_ltsa,
    read_xwav,
    sequence_deployment,
    write_ltsa,
)


def test_ltsa_binary_round_trip(tmp_path):
    db = np.arange(20, dtype=np.float32).reshape(4, 5)
    freqs = np.arange(4, dtype=np.float32) * 100
    times = np.arange(5, dtype=np.float64) * 5
    path = tmp_path / "test.ltsa"
    write_ltsa(path, db, freqs, times, 48000, 5.0, 100.0)
    loaded = read_ltsa(path)
    np.testing.assert_allclose(loaded["ltsa_db"], db)
    np.testing.assert_allclose(loaded["freqs"], freqs)
    np.testing.assert_allclose(loaded["times"], times)
    assert loaded["sample_rate"] == 48000


def test_deployment_sequence_and_gap_padding(tmp_path):
    first = tmp_path / "HYDROPHONE_20240101_120000.wav"
    second = tmp_path / "HYDROPHONE_20240101_120500.wav"
    sf.write(first, np.zeros(8000), 8000)
    sf.write(second, np.zeros(8000), 8000)
    sequence = sequence_deployment([second, first], gap_pad=True)
    assert sequence[0]["path"] == str(first)
    assert sequence[1]["gap_sec"] == 299.0


def test_transfer_function_interpolation(tmp_path):
    tf = tmp_path / "hydrophone.tf"
    tf.write_text("100 -160\n200 -150\n300 -140\n", encoding="utf-8")
    values = interpolate_transfer_function(tf, [100, 150, 300])
    np.testing.assert_allclose(values, [-160, -155, -140])


def test_xwav_reader_handles_24_bit_and_header_only(tmp_path):
    source = tmp_path / "source.wav"
    xwav = tmp_path / "deployment.xwav"
    waveform = np.column_stack((np.linspace(-0.5, 0.5, 256), np.linspace(0.5, -0.5, 256)))
    sf.write(source, waveform, 24000, subtype="PCM_24")
    source.replace(xwav)
    parsed = read_xwav(xwav)
    assert parsed["sample_rate"] == 24000
    assert parsed["channels"] == 2
    np.testing.assert_allclose(parsed["data"] / (2 ** 23), waveform, atol=1e-6)
    header = read_xwav(xwav, read_data=False)
    assert header["frames"] == len(waveform)
    assert header["data"].shape == (0, 2)


def test_bandpass_and_decimation():
    sr = 48000
    t = np.arange(sr // 10) / sr
    y = np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 10000 * t)
    filtered = apply_bandpass(y, sr, low_hz=5000, high_hz=20000)
    decimated, actual_sr = decimate_audio(y[:, None], sr, 12000)
    assert filtered.shape == y.shape
    assert actual_sr == 12000
    assert len(decimated) < len(y)
    with pytest.raises(ValueError, match="target_sr"):
        decimate_audio(y, sr, sr)


def test_flac_conversion_and_detector(tmp_path):
    sr = 48000
    y = np.zeros(sr, dtype=np.float32)
    y[sr // 2:] = np.sin(2 * np.pi * 10000 * np.arange(sr // 2) / sr)
    wav = tmp_path / "input.wav"
    sf.write(wav, y, sr)
    flac = audio_to_flac(wav)
    assert flac.endswith(".flac")
    result = detect_impulses(y, sr, low_hz=5000, threshold_sigma=3.0)
    assert "detections" in result and "ici_sec" in result


def test_decidecade_soundscape():
    freqs = np.linspace(20, 20000, 200)
    psd = np.full_like(freqs, -100.0)
    result = compute_decidecade_bands(psd, freqs)
    assert np.isclose(result["broadband_db"], -56.99, atol=0.1)
    assert result["percentiles"]["L50"] == -100.0
    assert len(result["bands"]) > 10
    assert any(item["level_db"] is not None for item in result["bands"])


def test_frontend_fallback_and_remora_registry():
    client = TestClient(app)
    response = client.get("/api/remoras")
    assert response.status_code == 200
    assert "logger" in {item["id"] for item in response.json()["remoras"]}
    root = client.get("/")
    assert root.status_code == 200


def _wav_upload(y, sr):
    buffer = io.BytesIO()
    sf.write(buffer, y, sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_soundscape_api_uses_calibrated_welch_and_returns_valid_levels():
    client = TestClient(app)
    sr = 48000
    t = np.arange(sr * 2) / sr
    left = 0.2 * np.sin(2 * np.pi * 2000 * t)
    stereo = np.column_stack((left, np.zeros_like(left)))
    response = client.post(
        "/api/remoras/soundscape",
        files={
            "file": ("tone.wav", _wav_upload(stereo, sr), "audio/wav"),
            "tf_file": ("hydrophone.tf", b"0 -160\n24000 -160\n", "text/plain"),
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["calibrated"] is True
    assert np.isfinite(result["broadband_db"])
    assert result["broadband_db"] > 0
    freqs, psd = signal.welch(
        left / 2,
        fs=sr,
        window="hann",
        nperseg=8192,
        noverlap=4096,
        detrend="constant",
        scaling="density",
    )
    expected_broadband = 10 * np.log10(np.sum(psd) * (freqs[1] - freqs[0])) + 160
    assert np.isclose(result["broadband_db"], expected_broadband, atol=0.1)
    assert all(np.isfinite(value) for value in result["percentiles"].values())
    band = next(item for item in result["bands"] if item["low_hz"] == 2000)
    assert band["level_db"] is not None and np.isfinite(band["level_db"])
    assert band["level_db"] > 0


def test_click_detector_api_finds_multichannel_impulses():
    client = TestClient(app)
    sr = 48000
    mono = np.zeros(sr, dtype=np.float32)
    for center in (sr // 4, sr // 2, 3 * sr // 4):
        mono[center:center + 8] = 0.9
    stereo = np.column_stack((mono, np.zeros_like(mono)))
    response = client.post(
        "/api/triton/detect-clicks",
        data={"low_hz": "5000", "high_hz": "20000", "threshold_sigma": "3"},
        files={"file": ("clicks.wav", _wav_upload(stereo, sr), "audio/wav")},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["sample_rate"] == sr
    assert len(result["detections"]) >= 2
    assert result["click_density_per_sec"] > 0
    assert result["ici_sec"]
    assert all(0 < event["peak_frequency_hz"] < sr / 2 for event in result["detections"])


def test_transfer_function_interpolation_api_upload():
    client = TestClient(app)
    response = client.post(
        "/api/triton/transfer-function/interpolate",
        data={"frequencies_hz": json.dumps([100, 150, 300])},
        files={"file": ("hydrophone.tf", b"100 -160\n200 -150\n300 -140\n", "text/plain")},
    )
    assert response.status_code == 200, response.text
    assert response.json()["sensitivity_db"] == [-160.0, -155.0, -140.0]


def test_deployment_sequence_api_reports_recording_off_gap(tmp_path):
    client = TestClient(app)
    sr = 8000
    samples = np.zeros(sr, dtype=np.float32)
    for name in ("deployment_20260101_000000.wav", "deployment_20260101_000500.wav"):
        sf.write(tmp_path / name, samples, sr)
    response = client.post("/api/triton/deployment/sequence",
                           params={"folder_path": str(tmp_path), "gap_pad": "true"})
    assert response.status_code == 200, response.text
    files = response.json()["files"]
    assert len(files) == 2
    assert files[0]["gap_sec"] == 0
    assert files[1]["gap_sec"] == 299.0
    assert files[1]["timeline_start_sec"] == 300.0


def test_deployment_sequence_api_rejects_path_traversal(tmp_path):
    client = TestClient(app)
    response = client.post("/api/triton/deployment/sequence",
                           params={"folder_path": str(tmp_path / "..")})
    assert response.status_code == 400
