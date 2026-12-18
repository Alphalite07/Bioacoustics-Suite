"""Regression tests for Phase 1-3 scientific, DSP, edge-case and Zenodo release audit fixes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from bioacoustics.dolphin import detect_dolphin_clicks, extract_whistle_contours
from bioacoustics.indices import compute_indices
from bioacoustics.pam_suite import (
    calibrate_spl_db,
    compute_extended_soundscape_indices,
    detect_baleen_moans,
    estimate_tdoa_bearing,
)
from bioacoustics.praat import extract_praat_features
from bioacoustics.remoras.detectors import detect_impulses
from bioacoustics.triton_features import apply_bandpass

ROOT = Path(__file__).resolve().parents[1]


def test_calibrate_spl_db_handles_empty_and_non_finite():
    empty = calibrate_spl_db(np.array([], dtype=np.float32), sr=96000, sensitivity_dbv=-165.0)
    assert empty["sensitivity_dbv"] == -165.0
    assert math.isfinite(empty["spl_rms_db"])
    assert math.isfinite(empty["spl_peak_db"])

    dirty = np.array([0.0, np.nan, np.inf, -np.inf, 0.1, -0.1], dtype=np.float32)
    res = calibrate_spl_db(dirty, sr=96000, sensitivity_dbv=-165.0)
    assert math.isfinite(res["spl_rms_db"])
    assert math.isfinite(res["spl_peak_db"])


def test_estimate_tdoa_bearing_silent_and_nan_degrade_cleanly():
    silent = np.zeros((2, 4096), dtype=np.float32)
    res_silent = estimate_tdoa_bearing(silent, sr=96000)
    assert res_silent["stereo_available"] is True
    assert res_silent["bearing_deg"] == 0.0
    assert res_silent["tdoa_ms"] == 0.0
    assert res_silent["confidence"] == 0.0

    dirty = np.full((2, 256), np.nan, dtype=np.float32)
    res_dirty = estimate_tdoa_bearing(dirty, sr=96000)
    assert math.isfinite(res_dirty["bearing_deg"])
    assert 0.0 <= res_dirty["confidence"] <= 1.0

    mono = np.zeros(2048, dtype=np.float32)
    res_mono = estimate_tdoa_bearing(mono, sr=96000)
    assert res_mono["stereo_available"] is False


def test_apply_bandpass_and_baleen_clamp_nyquist_on_44k_and_short_clips():
    sr = 44100
    y = np.sin(2 * np.pi * 1000.0 * np.arange(sr // 2) / sr).astype(np.float32)
    # Ultrasonic cutoffs above 44.1 kHz Nyquist must not raise ValueError
    out = apply_bandpass(y, sr, low_hz=25000.0, high_hz=80000.0)
    assert out.shape == y.shape
    assert np.isfinite(out).all()

    short = np.zeros(16, dtype=np.float32)
    out_short = apply_bandpass(short, sr, low_hz=100.0, high_hz=5000.0)
    assert out_short.shape == short.shape

    moans = detect_baleen_moans(short, sr=8000)
    assert moans["moan_count"] == 0


def test_indices_and_extended_indices_silent_dc_and_channels_first_stereo():
    sr = 48000
    silent = np.zeros(sr, dtype=np.float32)
    idx_silent = compute_indices(silent, sr)
    for key in ("aci", "adi", "aei", "bio", "ndsi"):
        assert idx_silent[key] == 0.0

    ext_silent = compute_extended_soundscape_indices(silent, sr)
    assert ext_silent["adi"] == 0.0
    assert ext_silent["aei"] == 0.0
    assert ext_silent["ndsi"] == 0.0

    # Channels-first stereo (2, N) should average across channels, not time
    t = np.arange(sr, dtype=np.float32) / sr
    stereo = np.stack([np.sin(2 * np.pi * 3500.0 * t), np.sin(2 * np.pi * 3500.0 * t)], axis=0)
    idx_stereo = compute_indices(stereo, sr)
    assert all(math.isfinite(idx_stereo[k]) for k in ("aci", "adi", "aei", "bio", "ndsi"))
    assert idx_stereo["ndsi"] > 0.0

    # Impulse detector channels-first stereo + low cutoff
    imp = detect_impulses(stereo, sr, low_hz=0.5, high_hz=15000.0)
    assert "detections" in imp and "click_density_per_sec" in imp


def test_dolphin_and_praat_handle_nan_and_short_clips():
    sr = 96000
    dirty = np.zeros(4096, dtype=np.float32)
    dirty[100] = np.nan
    dirty[200] = np.inf
    clicks = detect_dolphin_clicks(dirty, sr)
    assert clicks["click_count"] == 0

    short_whistles = extract_whistle_contours(np.zeros(32, dtype=np.float32), sr)
    assert short_whistles["whistle_count"] == 0

    praat_res = extract_praat_features(audio_path=None, y=dirty, sr=44100, taxon_id="universal")
    assert "summary" in praat_res


def test_zenodo_citation_sole_author_and_no_zenodo_json():
    assert not (ROOT / ".zenodo.json").exists(), "Do not create .zenodo.json; Zenodo uses CITATION.cff"
    data = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert data["version"] == "1.0.0"
    assert data["date-released"] == "2026-12-18"
    assert data["url"] == "https://alphalite07.github.io/Bioacoustics-Suite/"
    assert len(data["authors"]) == 1
    author = data["authors"][0]
    assert author["given-names"] == "Anbu"
    assert author["family-names"] == "Saravanan"
    assert author["alias"] == "Alphalite07"
    assert author["email"] == "anbuvetri22@gmail.com"
    assert author["orcid"] == "https://orcid.org/0009-0009-1770-7700"
    assert (ROOT / "docs" / "RELEASE_NOTES.md").exists()
