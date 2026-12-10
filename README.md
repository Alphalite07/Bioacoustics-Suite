<div align="center">

<img src="docs/images/hero_workbench.png" alt="Bioacoustics Suite Dark Studio Workbench — 96 kHz Native Spectrogram, Whistle Contours & Click Telemetry" width="100%" />

# Bioacoustics Suite

**All-in-one marine & wildlife bioacoustics workbench — uniting PAMGuard, Triton LTSA, OSmOSE APLOSE, Praat Forensics, Raven Pro workflows, and modern PyTorch/YOLO26 AI in one dark/light studio app.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI_%2B_WebSocket-009688?style=flat-square&logo=fastapi&logoColor=white)](bioacoustics/api.py)
[![React](https://img.shields.io/badge/Frontend-React_%2B_Vite_%2B_Plotly-20232A?style=flat-square&logo=react&logoColor=61DAFB)](frontend/)
[![PyTorch](https://img.shields.io/badge/Deep_Learning-PyTorch_%2B_Torchvision-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](bioacoustics/models.py)
[![Ultralytics](https://img.shields.io/badge/Vision-YOLO26_%2F_YOLO11_%2B_ByteTrack-111F68?style=flat-square)](bioacoustics/vision.py)
[![Praat](https://img.shields.io/badge/Physics-Praat_%2B_Librosa-6D28D9?style=flat-square)](bioacoustics/praat.py)
[![Tests](https://img.shields.io/badge/Tests-16%2F16_Passing-16A34A?style=flat-square)](tests/test_bioacoustics.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=flat-square)](LICENSE)

`#bioacoustics` · `#marine-mammals` · `#dolphin-echolocation` · `#pamguard` · `#triton-ltsa` · `#aplose` · `#praat` · `#raven-pro` · `#pytorch` · `#yolo26`

[Quick Start](#-quick-start) · [How It Works](#-upload-audio-once--analyze-everything) · [Workspaces](#-workspaces-at-a-glance) · [AI Studio](#-teach-the-ai-from-any-data) · [Feature Comparison](#-how-it-compares) · [CLI & EXE](#-cli--windows-executables)

</div>

---

## Why Bioacoustics Suite?

Bioacoustics researchers normally have to juggle **5 separate tools**: MATLAB for **Triton LTSA**, Java for **PAMGuard**, Docker/PostgreSQL for **OSmOSE APLOSE**, **Praat** for voice physics, **Raven Pro** for selection tables, and Python notebooks for **PyTorch / YOLO** training.

**Bioacoustics Suite replaces that fragmented setup with one beginner-friendly app:**

- **Zero MATLAB or coding required** — launch as a Windows `.exe`, desktop window, or local web studio with dark & light modes.
- **Upload audio once (`sr=None` preserved)** — analyze ultrasonic **96–500 kHz** hydrophone recordings or **44.1 kHz** avian/wildlife audio across every tool automatically without re-uploading per tab.
- **Built-in interactive demos & field tutorial** — test everything in seconds using the built-in **96 kHz Dolphin Encounter** and **Avian Song** generators and the step-by-step **Tutorial & Field Guide** tab.

---

## Upload Audio Once — Analyze Everything

<div align="center">
  <img src="docs/images/pipeline_architecture.svg" alt="PAMGuard-Style 5-Stage Data Model · Single Audio Upload Architecture" width="100%" />
</div>

Instead of forcing you to upload the same file over and over across different windows, Bioacoustics Suite uses a **PAMGuard-style 5-stage Data Model (`PipelineTab`)** backed by a shared session cache:

1. **Upload Once (`Upload Audio Once` in Top Bar / Overview / Pipeline)** — choose Mono Mix or Stereo Array (`TDOA` bearing) and optional hydrophone SPL sensitivity (`dB re 1 µPa`).
2. **Conditioning & Triton LTSA** — noise subtraction, configurable high-pass filtering, percentile curves (`p05`–`p95`), and constant-memory Long-Term Spectral Averages.
3. **Detectors & Click Classifier Band Rules** — TKEO echolocation clicks, terminal feeding buzzes (`ICI <= 12 ms`), whistle contour tracking + DTW clustering, PAMGuard **GPL** energy detection, and **baleen whale moans**. Automatically classifies clicks by spectral rule:
   - `Delphinid (20–80 kHz)` · `NBHF Porpoise (>100 kHz)` · `Sperm Whale (<15 kHz)`
4. **Forensics & Neural Model Mapping** — Praat (`F0`, Jitter, Shimmer, HNR, `F1–F3`), Audio Slicer, and PyTorch spectrogram classification (`ResNet-18`, `ConvNeXt-Tiny`, `EfficientNet-B0`, `MobileNetV3`, `ResNet-50`).
5. **APLOSE Review & Exports** — auto-import AI detections into APLOSE verification boxes, inspect results across every tab immediately, and export **Raven Pro (`.txt`)**, **Praat (`.TextGrid`)**, **`.ltsa.npz`**, **`*_omni.npz`**, and **CSV** tables.

<div align="center">
  <img src="docs/images/dolphin_telemetry.png" alt="Real-Signal Telemetry: Inter-Click Interval Dynamics, Signature Whistle Contours & 1/3-Octave Band Energy" width="100%" />
</div>

---

## Quick Start

### 1. Fast Launch (Windows)
- **Web App:** Double-click [`Run_Server.bat`](Run_Server.bat) (opens automatically in your browser).
- **Desktop Window:** Double-click [`Run_Desktop.bat`](Run_Desktop.bat).
- **Standalone Windows `.exe`:** Run `python build_exe.py --mode both` (or [`Build_EXE.bat`](Build_EXE.bat)) to package `dist/BioacousticsSuite_Server/BioacousticsSuite_Server.exe` and `dist/BioacousticsSuite_Desktop/BioacousticsSuite_Desktop.exe`.

### 2. Install & Run from Source (Windows / macOS / Linux)
Requires **Python 3.10 – 3.12** and **FFmpeg** on `PATH` *(Node.js 20+ only if editing the React frontend)*.

```bash
git clone https://github.com/Alphalite07/Bioacoustics-Suite.git
cd Bioacoustics-Suite

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python server.py --open
```

Or launch as a standalone desktop GUI window:
```bash
python launch_desktop.py
```

### 3. Try It in 3 Clicks (No Recording Required)
1. Open **Overview & Demo** and click **Demo Dolphin Encounter (96 kHz)**.
2. Watch the unified pipeline automatically run LTSA, Click/Buzz detection, Whistle contours, Praat forensics, and APLOSE boxes.
3. Click any sidebar tab — every chart, table, and audio player is already populated and ready to explore.

---

## Workspaces at a Glance

| Section | Workspace | What You Can Do |
| :--- | :--- | :--- |
| **Workspace** | **Overview & Demo** | System hardware check, recent SQLite runs, instant synthetic Dolphin / Avian demos, 1-click upload. |
| **Workspace** | **Tutorial & Field Guide** | Beginner walkthroughs, interactive glossary (`TKEO`, `ICI`, `GPL`, `HNR`, `NDSI`), and keyboard shortcuts. |
| **Marine & PAM** | **Data Model & Pipeline** | PAMGuard-style 5-stage module wiring, click species band rules, presets, and 1-pass multi-tab execution. |
| **Marine & PAM** | **Triton LTSA & Logger** | Multi-file deployment LTSAs, 5th–95th PSD percentiles, vessel/whistle/click SPL timelines, Logger Remora & Zoom-to-Raw (`0.2x`). |
| **Marine & PAM** | **PAMGuard Workbench** | TKEO clicks, terminal buzzes, ROCCA whistle metrics + DTW clusters, Bearing-Time Display (`TDOA`), GPL & baleen moans, 1/3-octave SPL, Raven/TextGrid exports. |
| **Marine & PAM** | **Live Radar** | Real-time microphone / hydrophone WebSocket (`/ws/radar`) oscilloscope, live spectrogram waterfall, dBFS meter & impulse detector. |
| **Annotation & Physics** | **APLOSE Studio** | Draw & verify time-frequency bounding boxes (`A`/`R` shortcuts), AI uncertainty sorting, Raven/CSV import, and 1-click crop to training set. |
| **Annotation & Physics** | **Praat Forensics** | Fundamental pitch (`F0`), Jitter, Shimmer, HNR, intensity, Burg formants (`F1–F3`), MFCCs, `.TextGrid` & `*_omni.npz` reports. |
| **Annotation & Physics** | **Slicer & Classifier** | Strip video/audio into vocalization clips, compute call rate & ICI, classify calls, and explore the **3D PCA Neural Space**. |
| **Scale, Vision & AI** | **Batch & Actograms** | Bulk folder/multi-file acoustic processing + 24-hour diel & lunar presence heatmaps (`ZIP` + Data Dictionary export). |
| **Scale, Vision & AI** | **Kinematic Sentinel** | Track animals in video with **YOLO26 / YOLO26-Pose / YOLO11 / YOLOv8 + ByteTrack**, export H.264 MP4s & correlate velocity with calls. |
| **Scale, Vision & AI** | **AI Studio & Data** | Train custom acoustic models, dolphin dorsal-fin / wildlife Photo ID, stream HuggingFace datasets, upload ZIPs & train CSV behavior ML. |

---

## Teach the AI From Any Data

In **AI Studio & Data**, you can train models without writing any training code:

- **Acoustic Spectrogram Classifier:** Create custom classes (`clicks`, `whistles`, `burst_pulses`, `songs`), upload audio or spectrograms, pick your backbone (`resnet18`, `convnext_tiny`, `efficientnet_b0`, `mobilenet_v3_large`, or `resnet50`), and inspect the validation **Confusion Matrix** + F1 score. Zero-shot embedding matching works automatically even before full training!
- **Dolphin & Wildlife Photo ID:** Upload dorsal fin photos or animal species photos under `raw_photos/` to train a custom visual ID classifier (`models/visual_classifier.pth`).
- **HuggingFace Hub & ZIP Importer:** Stream labeled audio, image, or tabular datasets directly from any HuggingFace repo ID, or drop a structured `.zip` archive.
- **Tabular & Behavior ML (CSV) + Behavior LSTM:** Upload any feature or sensor CSV, pick any target column, and train a Random Forest / Gradient Boosting / Logistic model — or train a temporal `BehaviorLSTM` on skeletal `.npy` trajectories.

---

## How It Compares

```mermaid
flowchart LR
    A[Single Audio Upload<br/>44.1 – 500 kHz WAV / FLAC / MP4] --> B[5-Stage Data Model Pipeline<br/>Stereo TDOA · SPL · High-Pass]
    B --> C[Triton LTSA & Logger<br/>Percentiles · Actograms · Zoom-to-Raw]
    B --> D[PAMGuard Workbench<br/>TKEO Clicks · Rules · Whistles · GPL]
    B --> E[Praat Forensics & Slicer<br/>F0 · Jitter · HNR · F1-F3 · 3D PCA]
    B --> F[APLOSE Studio<br/>Verify Boxes -> Crop to PyTorch Dataset]
    G[Field / Aerial Video] --> H[Kinematic Sentinel<br/>YOLO26 / YOLO11 / YOLOv8 + ByteTrack]
```

| Capability | Bioacoustics Suite | PAMGuard | Triton | OSmOSE APLOSE | Raven Pro | BirdNET |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native High Sample Rate (`sr=None`, Ultrasonic)** | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ (48 kHz cap) |
| **Upload Once Across All Modules** | ✅ | Partial | ❌ | ❌ | ❌ | ❌ |
| **TKEO Clicks, Buzzes, BTD & GPL Baleen** | ✅ | ✅ | Partial | ❌ | Partial | ❌ |
| **Whistle Contours + DTW Clustering** | ✅ | ✅ (ROCCA) | ❌ | ❌ | Partial | ❌ |
| **Triton LTSA + Diel Actograms + Logger** | ✅ | Partial | ✅ (MATLAB) | ❌ | ❌ | ❌ |
| **Collaborative Box Verify + Crop to Training** | ✅ | ❌ | ❌ | ✅ (Docker/PG) | ❌ | ❌ |
| **Time-Expanded Ultrasonic Playback (`0.2x`/`0.1x`)** | ✅ | ❌ | ❌ | ❌ | Partial | ❌ |
| **Praat Physics (`F0`, Jitter, Shimmer, HNR, `TextGrid`)** | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| **Custom CNN + Photo ID + HF Stream + YOLO26** | ✅ | ❌ | ❌ | ❌ | ❌ | Pretrained Avian |

---

## Technical Reference (Expandable)

<details>
<summary><strong>Taxon Calibration Profiles (Click to Expand)</strong></summary>

Switch the global **Taxon** dropdown in the top bar at any time to recalibrate frequency bounds, STFT windows, high-pass filters, and Praat $F_0$ limits:

| Taxon ID | Profile | Frequency Band | Min Segment | Praat $F_0$ Range |
| :--- | :--- | :--- | :--- | :--- |
| `marine_cetacean` | Odontocetes (Dolphins, Orcas, Belugas) | 200 Hz – 24+ kHz (up to Nyquist) | 30 ms | 200 – 12,000 Hz |
| `marine_baleen` | Mysticetes (Baleen Whales) | 10 Hz – 4 kHz | 250 ms | 15 – 1,500 Hz |
| `pinniped` | Pinnipeds (Seals & Sea Lions) | 40 Hz – 8 kHz | 120 ms | 40 – 3,000 Hz |
| `avian` | Avian (Songbirds, Raptors, Owls) | 150 Hz – 14 kHz | 40 ms | 150 – 8,000 Hz |
| `terrestrial` | Terrestrial Mammals | 40 Hz – 8 kHz | 150 ms | 50 – 3,000 Hz |
| `universal` | Universal / Custom | 20 Hz – 16 kHz | 80 ms | 40 – 6,000 Hz |

</details>

<details>
<summary><strong>CLI Power-User Tools &amp; Windows Executables (Click to Expand)</strong></summary>

```bash
# Slice vocalizations from an encounter recording
python extract.py encounter.wav --taxon marine_cetacean --output-dir extracted_clips

# Batch Praat extraction (.npz matrices, CSV, report, data dictionary)
python praat_pipeline.py --input-dir raw_audio --taxon marine_cetacean --out-dir praat_output

# Build a Triton-style Long-Term Spectral Average (.ltsa.npz)
python build_ltsa.py --input-dir raw_audio --time-bin 5.0 --freq-bin 200 --out deployment.ltsa.npz --recursive

# Compile uploaded spectrograms and train acoustic CNN
python build_image_dataset.py --taxon marine_cetacean
python train_ai.py --taxon marine_cetacean --epochs 15

# Package standalone Windows Server & Desktop .exe bundles
python build_exe.py --mode both
```

</details>

<details>
<summary><strong>Project Layout (Click to Expand)</strong></summary>

```text
Bioacoustics-Suite/
├── bioacoustics/
│   ├── taxa.py          # Taxon calibration profiles (cetaceans, baleen, pinnipeds, avian, universal)
│   ├── config.py        # Dynamic class discovery, checkpoint resolution, hardware helpers
│   ├── dolphin.py       # TKEO click detector, ICI/buzzes, whistle contours, soundscape indices, Raven export
│   ├── pam_suite.py     # Calibrated SPL, baleen moans, GPL detector, DTW clustering, TDOA bearing, actograms
│   ├── triton_ltsa.py   # MATLAB-free Triton LTSA streaming, percentile curves, band SPL, .ltsa.npz & zoom-to-raw
│   ├── aplose.py        # OSmOSE APLOSE annotation, verification, active learning, CSV/Raven export & cropper
│   ├── audio.py         # Native-sr spectrograms, segmentation, ICI/call rate, librosa forensics
│   ├── praat.py         # Praat (parselmouth): F0, Jitter/Shimmer, HNR, Formants, TextGrid, *_omni.npz
│   ├── models.py        # ResNet-18/50, ConvNeXt-Tiny, EfficientNet-B0, MobileNetV3, 3D PCA, BehaviorLSTM
│   ├── dataset.py       # Stratified ImageFolder compiler, Confusion Matrix eval, CNN & LSTM trainers
│   ├── vision.py        # Multi-species YOLO26/YOLO11/YOLOv8 + ByteTrack trajectories + audio-visual fusion
│   ├── universal_ml.py  # Photo ID CNN, HuggingFace Hub streaming, ZIP ingest & Tabular/Behavior ML
│   ├── storage.py       # Lightweight SQLite history persistence (runs/suite_history.db)
│   └── api.py           # FastAPI REST + Unified Pipeline (/api/pipeline/run) + WebSocket (/ws/radar)
├── frontend/            # React + Vite + Tailwind + Plotly.js Dark/Light UI (12 workspaces)
├── docs/images/         # README banner and workflow illustrations
├── annotations/         # Saved APLOSE campaign JSON annotation files
├── raw_images/          # User-created classes & spectrogram PNGs
├── raw_audio/           # User-created classes & raw audio files
├── models/              # Trained .pth checkpoints & uploaded .pt YOLO weights
├── behavior_data/       # Harvested .npy movement sequences
├── server.py            # Web server launcher
├── launch_desktop.py    # Desktop PyWebView wrapper
├── build_exe.py         # PyInstaller Server + Desktop EXE packager
└── tests/               # Automated pytest suite
```

</details>

---

## Running Automated Tests

```bash
.venv\Scripts\python.exe -m pytest -v
```

*(Verified with 16/16 passing integration & unit tests covering multi-taxa DSP, Triton LTSA, APLOSE, Praat Forensics, Universal ML, YOLO26/ConvNeXt/EfficientNet models, and the unified single-audio pipeline.)*

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) if using this software in academic publications.
