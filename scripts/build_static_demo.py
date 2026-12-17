"""Generate precomputed static demo assets (WAV + real Python JSON) for GitHub Pages."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from bioacoustics.api import app

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "frontend" / "public" / "demo"
IMG_DIR = ROOT / "frontend" / "public" / "images"

PRESETS = {
    "dolphin": {
        "api_preset": "cetacean",
        "filename": "cetacean_96_kHz_Dolphin.wav",
        "taxon_id": "marine_cetacean",
        "sensitivity_dbv": -165.0,
        "highpass_hz": 5000.0,
        "whistle_fmin_hz": 2000.0,
        "whistle_fmax_hz": 30000.0,
        "max_freq_hz": 48000,
    },
    "avian": {
        "api_preset": "avian",
        "filename": "avian_Avian_Song.wav",
        "taxon_id": "avian",
        "sensitivity_dbv": -165.0,
        "highpass_hz": 500.0,
        "whistle_fmin_hz": 1000.0,
        "whistle_fmax_hz": 12000.0,
        "max_freq_hz": 12000,
    },
}

SHOWCASE_IMAGES = [
    (ROOT / "docs" / "images" / "workbench_raven_pro.png", "workbench_raven_pro.png"),
    (ROOT / "docs" / "images" / "workbench_triton.png", "workbench_triton.png"),
    (ROOT / "docs" / "images" / "workbench_pamguard.png", "workbench_pamguard.png"),
    (ROOT / "docs" / "images" / "workbench_ai_forensics.png", "workbench_ai_forensics.png"),
    (ROOT / "docs" / "images" / "dolphin_telemetry.png", "dolphin_telemetry.png"),
    (ROOT / "benchmarks" / "snr_degradation.png", "snr_degradation.png"),
]


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    for src, dst_name in SHOWCASE_IMAGES:
        if src.exists():
            shutil.copy2(src, IMG_DIR / dst_name)

    client = TestClient(app)

    for key, cfg in PRESETS.items():
        wav_resp = client.get(f"/api/demo/wav?preset={cfg['api_preset']}")
        wav_resp.raise_for_status()
        wav_bytes = wav_resp.content
        wav_path = DEMO_DIR / f"{key}.wav"
        wav_path.write_bytes(wav_bytes)

        # 1. Dolphin/Cetacean/PAMGuard detectors (clicks, buzzes, whistles, GPL, TDOA, SPL)
        det_resp = client.post(
            "/api/analyze/dolphin",
            files={"file": (cfg["filename"], wav_bytes, "audio/wav")},
            data={
                "click_highpass_hz": str(cfg["highpass_hz"]),
                "min_ici_ms": "2",
                "threshold_sigma": "6",
                "buzz_threshold_ms": "12",
                "sensitivity_dbv": str(cfg["sensitivity_dbv"]),
                "calibrate_spl": "true",
                "whistle_fmin_hz": str(cfg["whistle_fmin_hz"]),
                "whistle_fmax_hz": str(cfg["whistle_fmax_hz"]),
                "snr_percentile": "82",
                "detect_gpl": "true",
                "gpl_nu": "2.5",
                "cluster_whistles": "true",
            },
        )
        det_resp.raise_for_status()
        analysis = det_resp.json()
        # Strip server-only job_id and bulky base64 audio payloads so static JSON stays tiny
        analysis.pop("job_id", None)
        analysis.pop("expanded_audio_b64", None)
        analysis.pop("native_audio_b64", None)
        if isinstance(analysis.get("clicks_analysis"), dict):
            analysis["clicks_analysis"].pop("waveform_preview", None)
        if isinstance(analysis.get("whistles_analysis"), dict):
            analysis["whistles_analysis"].pop("spectrogram", None)

        # 2. Praat voice physics forensics
        praat_resp = client.post(
            "/api/analyze/forensics",
            files={"file": (cfg["filename"], wav_bytes, "audio/wav")},
            data={"taxon_id": cfg["taxon_id"]},
        )
        praat_resp.raise_for_status()
        praat_payload = praat_resp.json()
        for drop_key in ("job_id", "composite_image_b64", "mel_spectrogram", "mfcc", "waveform", "spectral_centroid"):
            praat_payload.pop(drop_key, None)

        # 3. Ecological soundscape indices (ACI, ADI, AEI, BIO, NDSI)
        idx_resp = client.post(
            "/api/indices",
            files={"file": (cfg["filename"], wav_bytes, "audio/wav")},
        )
        idx_resp.raise_for_status()
        indices = idx_resp.json()

        # 4. Triton LTSA
        ltsa_resp = client.post(
            "/api/ltsa/build",
            files={"files": (cfg["filename"], wav_bytes, "audio/wav")},
            data={
                "time_bin_sec": "0.5",
                "freq_bin_hz": "200",
                "max_freq_hz": str(cfg["max_freq_hz"]),
            },
        )
        ltsa_resp.raise_for_status()
        ltsa_payload = ltsa_resp.json()
        ltsa_payload.pop("job_id", None)

        bundle = {
            "preset": key,
            "filename": cfg["filename"],
            "analysis": analysis,
            "forensics": praat_payload,
            "indices": indices,
            "ltsa": ltsa_payload,
        }
        out_json = DEMO_DIR / f"{key}.json"
        out_json.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
        print(
            f"Generated {key}: wav={len(wav_bytes)/1024:.1f} KB, "
            f"json={out_json.stat().st_size/1024:.1f} KB, "
            f"clicks={analysis.get('clicks_analysis', {}).get('click_count', 0)}, "
            f"whistles={analysis.get('whistles_analysis', {}).get('whistle_count', 0)}"
        )


if __name__ == "__main__":
    main()
