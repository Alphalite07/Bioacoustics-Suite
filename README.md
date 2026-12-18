<div align="center">

<img src="docs/images/workbench_raven_pro.png" alt="Bioacoustics Suite v1.0 Raven Pro workbench — 96 kHz native spectrogram, selection table and click telemetry" width="100%" />

# Bioacoustics Suite

**Marine & Ultrasonic Passive Acoustic Monitoring (PAM) for 96–500 kHz hydrophone recordings, with native-rate analysis, multi-file deployment workspaces, and reproducible research outputs.** Terrestrial/Avian presets and optional multimodal audio–video sync are available alongside the core workflow.

[![Version](https://img.shields.io/badge/Version-v1.0-6D28D9?style=flat-square)](CITATION.cff)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25373271.svg)](https://doi.org/10.5281/zenodo.25373271)
[![Live Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-0EA5E9?style=flat-square)](https://alphalite07.github.io/Bioacoustics-Suite/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI_%2B_WebSocket-009688?style=flat-square&logo=fastapi&logoColor=white)](bioacoustics/api.py)
[![React](https://img.shields.io/badge/Frontend-React_%2B_Vite_%2B_Canvas_2D-20232A?style=flat-square&logo=react&logoColor=61DAFB)](frontend/)
[![PyTorch](https://img.shields.io/badge/Deep_Learning-PyTorch_%2B_Torchvision-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](bioacoustics/models.py)
[![Ultralytics](https://img.shields.io/badge/Vision-YOLO26_%2F_YOLO11_%2B_ByteTrack-111F68?style=flat-square)](bioacoustics/multimodal/vision.py)
[![Praat](https://img.shields.io/badge/Physics-Praat_%2B_Librosa-6D28D9?style=flat-square)](bioacoustics/praat.py)
[![CI](https://github.com/Alphalite07/Bioacoustics-Suite/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphalite07/Bioacoustics-Suite/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=flat-square)](LICENSE)

`#bioacoustics` · `#marine-mammals` · `#dolphin-echolocation` · `#pamguard` · `#triton-ltsa` · `#aplose` · `#praat` · `#raven-pro` · `#pytorch` · `#yolo26`

[Live Website & Demo](https://alphalite07.github.io/Bioacoustics-Suite/) · [Quick Start](#quick-start) · [Workbench Presets](#workbench-presets) · [AI Studio](#teach-the-ai-from-any-data) · [Deployment Workspace](#deployment-workspace) · [Documentation](#documentation) · [Methods](#methods) · [Feature Comparison](#how-it-compares) · [Technical Reference](#technical-reference-expandable)

</div>

---

## Why Bioacoustics Suite?

Bioacoustics researchers normally have to juggle **5 separate tools**: MATLAB for **Triton LTSA**, Java for **PAMGuard**, Docker/PostgreSQL for **OSmOSE APLOSE**, **Praat** for voice physics, **Raven Pro** for selection tables, and Python notebooks for **PyTorch / YOLO** training.

**Bioacoustics Suite centers a single local workbench on marine and ultrasonic PAM:**

- **Marine & ultrasonic first** — inspect 96–500 kHz recordings without implicit downsampling; choose Terrestrial or Avian presets where appropriate.
- **Zero MATLAB required** — launch as a Windows `.exe`, desktop window, local web studio, or Docker service.
- **Upload audio once (`sr=None` preserved, 500 MB–2 GB+ streaming)** — analyze ultrasonic **96–500 kHz** hydrophone recordings or **44.1 kHz** avian/wildlife audio across every tool automatically without re-uploading per tab; files over 150 MB automatically stream in 4 MB chunks with live progress, constant-memory LTSA construction, and lazy native-rate slicing.
- **Built-in interactive demos** — test the workbench in seconds with the built-in **96 kHz Dolphin Encounter** and **Avian Song** generators, then switch between the five workbench presets.
- **Interoperable annotation exchange** — import existing Raven Pro `.txt` selection tables and Praat `.TextGrid` files, edit them on the canvas, and export them back with a run manifest.

---

## Inside the v1.0 Workbench

<div align="center">
  <img src="docs/images/workbench_triton.png" alt="Triton LTSA pick-and-zoom workspace with the deployment timeline" width="100%" />
</div>

Bioacoustics Suite v1.0 is one local canvas workbench with five presets that share a single loaded recording. Load audio once, then switch presets without uploading again:

1. **Raven Pro** — drag numbered selection boxes on the spectrogram, measure peak frequency and SNR in Python, and edit the bottom selection table. `Space` plays the active box; **Filter to box** isolates its `Low Freq – High Freq` band with a Web Audio bandpass, time-expansion compensated.
2. **Triton LTSA** — build a constant-memory deployment LTSA (`tave`, `dfreq`), click the timeline to load a native-rate slice, and read the **Deployment Activity Timeline** with per-file clicks, buzzes, whistles and ACI/NDSI.
3. **PAMGuard** — follow the module chain, inspect TKEO clicks by band (`Delphinid 20–80 kHz`, `NBHF Porpoise >100 kHz`, `Sperm Whale <15 kHz`), see feeding buzzes (`ICI ≤ 12 ms`), whistle contours and GPL events.
4. **AI & Forensics** — accept or reject an uncertainty-first APLOSE review queue, run Praat physics (`F0`, jitter, shimmer, HNR, `F1–F3`), compute acoustic indices (`ACI`, `ADI`, `AEI`, `BIO`, `NDSI`), and retrain the few-shot probe or a PyTorch CNN.
5. **Full Studio** — combine the LTSA, waveform, Bearing–Time display, inspector and selection table into one custom layout.

**File → Import Annotations** reads a Raven Pro `.txt` selection table or a Praat `.TextGrid` interval tier. Imported boxes draw on the canvas at once, fill the selection table, and are written to the project SQLite store when a deployment project is open. Exports cover **Raven Pro (`.txt`)**, **Praat (`.TextGrid`)**, **CSV**, **`.ltsa.npz`**, **`*_omni.npz`**, and a **Thesis Bundle `.zip`** with figures, tables and `run_manifest.json`.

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
Requires **Python 3.11+** and **FFmpeg** on `PATH`. Build the frontend from source with **Node.js 20+**:

```bash
git clone https://github.com/Alphalite07/Bioacoustics-Suite.git
cd Bioacoustics-Suite

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
npm --prefix frontend ci
npm --prefix frontend run build
biosuite serve --open
```

Or launch as a standalone desktop GUI window:
```bash
biosuite desktop
```

Use the compatibility launchers `python server.py --open` and `python launch_desktop.py` if needed.

### 3. Try It in 3 Clicks (No Recording Required)
1. Click **96 kHz Dolphin** in the top toolbar (or **File → Quick demo · 96 kHz Dolphin**).
2. The canvas workbench draws the waveform, native-rate spectrogram, power spectrum and click train immediately.
3. Drag a box on the spectrogram to create a Raven selection, then open the **Triton LTSA**, **PAMGuard**, **AI & Forensics** and **Full Studio** presets.

---

## Workbench Presets

The workbench is an IDE-style shell with docked panes, a compact scientific toolbar, monospace cursor readouts, and resizable scrollable docks. Use the preset tabs in the top bar:

| Preset | Layout | What You Can Do |
| :--- | :--- | :--- |
| **Raven Pro** | Synchronized waveform + high-resolution spectrogram + instant power spectrum slice + bottom selection table | Drag numbered selection boxes, edit the Raven columns, press `Space` to play the selected box, and read the linked `t = … s · f = … · -38.4 dB re 1 µPa` cursor. |
| **Triton LTSA** | Full-width deployment LTSA on top + pick-and-zoom spectrogram below + Triton control panel | Click the LTSA to lazy-load that slice, shift-drag a viewport box, set `tave`/`dfreq`, brightness and contrast, and log species effort. |
| **PAMGuard** | Module chain on the left + Bearing–Time display and whistle spectrogram in the centre + click inspector on the right | Enable/disable processing modules, inspect TKEO clicks by band (`Delphinid`, `NBHF`, `Sperm Whale`, `Buzz`), and view click waveform, spectrum and ICI histogram (`ICI ≤ 12 ms`). |
| **AI & Forensics** | Spectrogram + APLOSE uncertainty-first review queue + Praat panel + AI Studio metrics | Accept/reject with `A`/`R`, relabel with `E`, run 1-click active learning retrain, and inspect the confusion matrix and round history. |
| **Full Studio** | Toggleable LTSA, waveform, BTDisplay, inspector and selection table | Build a custom multi-pane view and export any composition. |

**Display controls** redraw on the client canvas at 60 fps: brightness, contrast, colormap (`Grayscale` Raven, `Inverted Grayscale`, `Viridis`, `Magma`, `Inferno`, `Jet` Triton), FFT size (`256–4096`), window (`Hann`, `Hamming`, `Blackman`), overlap (`50%`, `75%`, `90%`), time/frequency zoom buttons, mouse-wheel zoom and drag pan. Overlay layers toggle Raven selections, AI detections, whistle contours, TKEO clicks and Praat pitch/formants.

**Theme** switches between **Classic Scientific Light** (crisp light grey, grayscale spectrogram, ideal for thesis figures) and **Dark Studio Pro**. **Export Thesis Figure** writes the active canvas at **300 DPI PNG** or **SVG**, including axes, colourbar, overlays and scale bars.

![Raven Pro workbench](docs/images/workbench_raven_pro.png)

![PAMGuard BTDisplay and Python detector stats](docs/images/workbench_pamguard.png)

![Triton LTSA pick-and-zoom](docs/images/workbench_triton.png)

![AI and forensics with Praat metrics and acoustic indices](docs/images/workbench_ai_forensics.png)

All detectors, the LTSA, Praat forensics, soundscape indices and selection measurements run in the Python backend. The browser only rasterizes spectra, applies brightness/contrast/colormap LUTs, draws Raven boxes and plays audio.

Ultrasonic playback uses the Web Audio API with `1.0×`, `0.5×`, `0.25×` and `0.1×` time expansion, plus loop-selection, so 96–500 kHz calls become audible. Enable **Filter to box** to pass the active selection through a Raven Pro style bandpass; the centre frequency follows the time-expansion rate. WAV files are parsed in the browser at their native sample rate; they are never resampled on load.

---

## Teach the AI From Any Data

In **AI Studio & Data**, you can train models without writing any training code:

- **Acoustic Spectrogram Classifier:** Create custom classes (`clicks`, `whistles`, `burst_pulses`, `songs`), upload audio or spectrograms, pick your backbone (`resnet18`, `convnext_tiny`, `efficientnet_b0`, `mobilenet_v3_large`, or `resnet50`), and inspect the validation **Confusion Matrix** + F1 score. Zero-shot embedding matching works automatically even before full training!
- **Dolphin & Wildlife Photo ID:** Upload dorsal fin photos or animal species photos under `raw_photos/` to train a custom visual ID classifier (`models/visual_classifier.pth`).
- **HuggingFace Hub & ZIP Importer:** Stream labeled audio, image, or tabular datasets directly from any HuggingFace repo ID, or drop a structured `.zip` archive.
- **Tabular & Behavior ML (CSV) + Behavior LSTM:** Upload any feature or sensor CSV, pick any target column, and train a Random Forest / Gradient Boosting / Logistic model — or train a temporal `BehaviorLSTM` on skeletal `.npy` trajectories.

### Active Learning from APLOSE

For a multi-file project, index verified human annotations in SQLite, sort uncertain predictions first, then choose **Retrain Few-Shot Probe**. Training exports accepted/relabeled slices with a deterministic file-grouped train/validation/test split, records the seed, and stores the embedding-probe checkpoint, per-class metrics, confusion matrix, and round history. If a recording is the only source for a class, it remains in training rather than leaking into evaluation.

---

## Deployment Workspace

Open **Project → Open / index deployment folder** to create a project from a local audio directory. WAV/FLAC headers and SHA-256 hashes are indexed in place; no audio is copied. The deployment LTSA is disk-backed, and clicking its timeline loads a bounded native-sample-rate slice for APLOSE or PAMGuard. Optional video can be attached with `video_offset_sec`; clicking the acoustic timeline seeks the video, and the optional YOLO/ByteTrack action produces annotated playback.

The Triton preset adds a **Deployment Activity Timeline** for any multi-file project. It reads `GET /api/projects/{id}/summary` and plots per-file clicks, buzzes, whistles and ACI/NDSI, with a 300 DPI PNG export and a CSV download. The same endpoint accepts `window_sec` to bound how much of each file is analysed.

## Triton Docked Workstation

The **Triton LTSA & Logger** workspace provides a left-side Plot Options and DSP control dock, a synchronized center plot stack, a Logger/Soundscape/Click Detector drawer, and a collapsible timestamped console. LTSA time-frequency selections load that exact audio interval into the spectrogram, waveform, and Welch PSD panes. The `.tf` transfer function can calibrate Soundscape Metrics; display filtering is applied only to the selected playback/visualization segment and does not change source audio.

The Remora drawer can log picks and effort intervals, export Logger CSV or Raven selection tables, compute calibrated decidecade levels, and run an impulse-click detector. The Tools panel exposes audio-to-FLAC, FLAC-to-WAV, anti-aliased decimation, LTSA construction, and timestamped deployment sequencing. Existing AI Lab, APLOSE, Praat, and Sentinel workspaces remain available from both the main navigation and Remora drawer.

The following local API routes back these controls:

- `POST /api/remoras/soundscape` — upload `file` and optional `.tf` as `tf_file`; Welch PSD uses density scaling and decidecade/broadband levels are integrated in linear power before conversion to dB.
- `POST /api/triton/detect-clicks` — upload `file`; optional `low_hz`, `high_hz`, and `threshold_sigma` form values.
- `POST /api/triton/transfer-function/interpolate` — upload `.tf` as `file` and a JSON array in `frequencies_hz`.
- `POST /api/triton/deployment/sequence?folder_path=...` — sequences audio in a server-visible folder and reports off-duty gaps using file durations.
- `POST /api/ltsa/jobs/{job_id}/zoom` — returns spectrogram, waveform, and Welch PSD data for the requested interval.

Keyboard shortcuts in the workstation: **← / →** step through the selected interval, **+ / -** zoom, **Space** toggle playback, and **L** log the current pick. Shortcuts are disabled while editing a form control. Deployment paths must be visible to the server process; uploaded audio and calibration files are stored only in temporary per-request folders and cleaned after processing.

---

## Documentation

| Document | What it contains |
| :--- | :--- |
| [docs/METHODS.md](docs/METHODS.md) | Equations, units, default parameters, module paths and citations for every measurement |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Examiner guide: environment, validation proof, public dataset download, real-data evaluation and bundle verification |
| [docs/REFERENCES.bib](docs/REFERENCES.bib) | BibTeX library for every reference used by the project |
| [CITATION.cff](CITATION.cff) | Software citation metadata and upstream references |
| [docs/RELEASE_NOTES.md](docs/RELEASE_NOTES.md) | Release notes for v1.0 with validation summary and Zenodo DOI |
| [CHANGELOG.md](CHANGELOG.md) | Release history for v1.0 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Dev setup, checks, and how to add a detector or preset |

The in-app **Help → About & Citations** dialog shows the same key references and
copies the BibTeX with one click.

---

## Methods

The full scientific reference is in **[docs/METHODS.md](docs/METHODS.md)**. It gives the equations, units, default parameters, implementation modules and peer-reviewed citations for native ultrasonic preservation, hydrophone SPL calibration, TDOA bearings, Triton LTSA, TKEO clicks and buzz thresholds, whistle contours and DTW, GPL detection, Praat acoustics, soundscape indices, active-learning splits and `run_manifest.json` reproducibility.

---

## Reproducibility and Benchmarks

Exports and trained checkpoints include a `*.run_manifest.json` sidecar (or an `X-Run-Manifest-URL` response header for in-memory API downloads). Manifests record version, Git revision when available, UTC time, native audio sample rate and SHA-256 when available, DSP/detector settings, calibration, model hash, and training seed. No optional model weights are downloaded during tests.

The offline synthetic benchmark is run with:

```bash
biosuite benchmark
```

The physical validation proof checks calibration, ultrasonic Nyquist integrity, TDOA bearings, click and buzz timing and Praat F0 against known answers, and measures deployment throughput and memory:

```bash
biosuite validate --output-dir benchmarks
```

It writes [`benchmarks/validation_proof.md`](benchmarks/validation_proof.md) and `.tex`. To validate real recordings and, optionally, Raven Pro ground truth:

```bash
biosuite validate --real-dir path/to/recordings --gt-dir path/to/raven_tables
```

This writes `benchmarks/real_validation.md`, `real_validation.tex`, 300 DPI diagnostic spectrograms and a `run_manifest.json` with the SHA-256 hash of every input file. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for public dataset links and attribution.

Example run on four NOAA SanctSound 15-minute recordings (60 s analyzed per file): two 96 kHz files from the Hawaiian Islands Humpback Whale sanctuary and two 48 kHz files, from the public bucket `gs://noaa-passive-bioacoustic`. Native rates were preserved, ADI stayed at 0.71–0.74 and NDSI at −0.62 to −0.81, and the 96 kHz files produced 18–22 clicks per minute. These are physical sanity checks, not field accuracy numbers.

> Recordings: NOAA Office of National Marine Sanctuaries and U.S. Navy, *SanctSound Raw Passive Acoustic Data*, NOAA NCEI, doi:10.25921/saca-sp25. These files are not included in this repository.

The Watkins Marine Mammal Sound Database (`https://cis.whoi.edu/science/B/whalesounds/index.cfm`) is the companion source. Its site showed an "under maintenance" page on 2026-12-12, so this example used SanctSound. Cite Watkins as *Watkins Marine Mammal Sound Database / New Bedford Whaling Museum* (`www.whalingmuseum.org`), doi:10.1121/2.0000358.

By default it uses deterministic 96 kHz mixed click/buzz/whistle scenes at 20, 10, 5, 0, -5, and -10 dB SNR, writing JSON, Markdown, and LaTeX tables to `benchmarks/`. For a real dataset and Raven Pro TSV:

```bash
biosuite benchmark --mode real --input-dir path/to/recordings --ground-truth path/to/selections.txt --output-dir benchmarks
```

### Benchmark Results

Default synthetic run, seed 42, 3-second scenes; in-band SNR (2 kHz to 0.45 fs) is within 0.01 dB of target. Scenes combine dolphin clicks, a buzz and a whistle with 1/f^2 ocean ambient noise and sporadic broadband transients that model snapping shrimp and flow noise. Precision drops as the clutter competes with clicks, and recall collapses at -10 dB. These are synthetic detector limits, not field performance: run `--mode real` with Raven Pro ground truth before making field claims.

| SNR | Precision | Recall | F1 | False positives/hour |
| ---: | ---: | ---: | ---: | ---: |
| 20 dB | 1.000 | 1.000 | 1.000 | 0.00 |
| 10 dB | 0.947 | 1.000 | 0.973 | 1,200 |
| 5 dB | 0.750 | 1.000 | 0.857 | 7,200 |
| 0 dB | 0.750 | 1.000 | 0.857 | 7,200 |
| -5 dB | 0.750 | 1.000 | 0.857 | 7,200 |
| -10 dB | 0.500 | 0.333 | 0.400 | 7,200 |

![SNR degradation curve](benchmarks/snr_degradation.png)

The exact generated tables are [`benchmarks/results.md`](benchmarks/results.md), [`benchmarks/results.tex`](benchmarks/results.tex), and [`benchmarks/results.json`](benchmarks/results.json).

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
# Start the local workbench or desktop UI
biosuite serve --open
biosuite desktop

# Build an LTSA, extract Praat features, build a dataset, and train
biosuite ltsa raw_audio --out deployment.ltsa.npz --recursive
biosuite praat recording.wav --taxon marine_cetacean
biosuite dataset build --taxon marine_cetacean
biosuite train --taxon marine_cetacean --epochs 15

# Default synthetic benchmark, or evaluate against a Raven table
biosuite benchmark
biosuite benchmark --mode real --input-dir recordings --ground-truth selections.txt

# Physical validation proof, then real-data validation with Raven ground truth
biosuite validate --output-dir benchmarks
biosuite validate --real-dir recordings --gt-dir raven_tables

# Headless folder analysis: Raven tables, CSV, LaTeX table and run manifest
biosuite analyze <input_dir> --output-dir <out_dir>
# Optional: --max-seconds N (first N seconds of each file) and --sensitivity-dbv DBV

# Package standalone Windows Server & Desktop .exe bundles
python build_exe.py --mode both
```

Containerized deployment:

```bash
docker compose up --build
```

Compose binds to `127.0.0.1` by default. The API is intended for a trusted local workstation and has no authentication; do not bind it to a public interface without adding access controls.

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
│   ├── project.py       # SQLite deployment indexing, slices, annotations, and model runs
│   ├── importers.py     # Raven Pro .txt and Praat .TextGrid annotation import
│   ├── deployment.py    # Per-file deployment activity summary and CSV export
│   ├── learning.py      # Deterministic grouped splits, few-shot embeddings, and thesis metrics
│   ├── manifest.py      # SHA-256 reproducibility sidecars for exports and model checkpoints
│   ├── benchmark.py     # Raven-grounded real benchmark and offline synthetic SNR harness
│   ├── validation.py    # Physical validation proof, real-data sanity checks and diagnostics
│   ├── multimodal/      # Optional video sync, YOLO/ByteTrack tracking, and behavior interfaces
│   ├── cli/             # Unified biosuite CLI and importable compatibility modules
│   ├── universal_ml.py  # Photo ID CNN, HuggingFace Hub streaming, ZIP ingest & Tabular/Behavior ML
│   ├── storage.py       # Lightweight SQLite history persistence (runs/suite_history.db)
│   └── api.py           # FastAPI REST + Unified Pipeline (/api/pipeline/run) + WebSocket (/ws/radar)
├── frontend/            # React + Vite + Canvas 2D workbench (5 presets, light/dark)
├── docs/                # METHODS.md scientific reference and README images
├── docs/images/         # README banner and workbench screenshots
├── annotations/         # Saved APLOSE campaign JSON annotation files
├── raw_images/          # User-created classes & spectrogram PNGs
├── raw_audio/           # User-created classes & raw audio files
├── models/              # Trained .pth checkpoints & uploaded .pt YOLO weights
├── behavior_data/       # Harvested .npy movement sequences
├── server.py            # Web server launcher
├── launch_desktop.py    # Desktop PyWebView wrapper
├── build_exe.py         # PyInstaller Server + Desktop EXE packager
├── scripts/             # Legacy single-task launchers (python scripts/extract.py, ...)
└── tests/               # Automated pytest suite
```

</details>

---

## Running Automated Tests

```bash
.venv\Scripts\python.exe -m pytest -v
```

The suite runs offline with no model-weight downloads. The live count is on the [CI badge](https://github.com/Alphalite07/Bioacoustics-Suite/actions/workflows/ci.yml) so it never goes stale. Tests cover multi-taxa DSP, Triton LTSA, APLOSE, Praat forensics, annotation import round-trips, deployment summaries, Universal ML and the YOLO models.

## How to Cite

If you use Bioacoustics Suite in a thesis or paper, cite the software release
(`doi:10.5281/zenodo.25373271`, [https://doi.org/10.5281/zenodo.25373271](https://doi.org/10.5281/zenodo.25373271))
and the methods it implements. The BibTeX entry below is also in
[`docs/REFERENCES.bib`](docs/REFERENCES.bib) as `saravanan2026bioacoustics`.

```bibtex
@software{saravanan2026bioacoustics,
  author  = {Saravanan, Anbu},
  title   = {Bioacoustics Suite},
  version = {1.0.0},
  year    = {2026},
  doi     = {10.5281/zenodo.25373271},
  url     = {https://doi.org/10.5281/zenodo.25373271},
  note    = {GitHub: https://github.com/Alphalite07/Bioacoustics-Suite. ORCID: https://orcid.org/0009-0009-1770-7700. MIT license. Marine and ultrasonic passive acoustic monitoring workbench.}
}
```

Machine-readable metadata is in [CITATION.cff](CITATION.cff). Cite each method
you rely on as well; the mapping is in [docs/METHODS.md](docs/METHODS.md).

## References & Acknowledgements

The scientific basis of this project comes from published tools and methods:

- **Triton / LTSA** — Wiggins & Hildebrand (2007), doi:10.1109/UT.2007.370760; Wiggins, Roch & Hildebrand (2010), doi:10.1121/1.3508074. Official pages: [cetus.ucsd.edu](https://www.cetus.ucsd.edu/technologies_triton.html) and [Triton on GitHub](https://github.com/MarineBioAcousticsRC/Triton).
- **PAMGuard** — Gillespie et al. (2008), *Proc. Inst. Acoust.* 30(5), 54–62; Gillespie & Mellinger (2009), doi:10.1121/1.4808713; Gillespie, Macaulay, Oswald & Roch (2026), doi:10.1121/10.0042245. Official site: [pamguard.org](https://www.pamguard.org/).
- **Raven Pro** — K. Lisa Yang Center for Conservation Bioacoustics, Cornell Lab of Ornithology (Version 1.6.5), [ravensoundsoftware.com](https://www.ravensoundsoftware.com/); Charif, Waack & Strickman (2010), *Raven Pro 1.4 User's Manual*.
- **OSmOSE APLOSE** — Keribin, Morin & Vovard (ENSTA, Lab-STICC UMR CNRS 6285), [APLOSE on GitHub](https://github.com/Project-OSmOSE/APLOSE).
- **Praat & Parselmouth** — Boersma (1993); Boersma & Weenink, [praat.org](https://praat.org); Jadoul, Thompson & de Boer (2018), doi:10.1016/j.wocn.2018.07.001.
- **TKEO click detection** — Kaiser (1990), doi:10.1109/ICASSP.1990.115702; Kandia & Stylianou (2006), doi:10.1016/j.apacoust.2006.05.007.
- **Whistle contours** — Roch et al. (2011), doi:10.1121/1.3624821.
- **Generalised power-law detector** — Helble et al. (2012), doi:10.1121/1.3685790.
- **Soundscape indices** — Pieretti, Farina & Morri (2011); Villanueva-Rivera et al. (2011); Boelman et al. (2007); Kasten et al. (2012).
- **Reference datasets** — Sayigh et al. (2016), Watkins Marine Mammal Sound Database, [cis.whoi.edu](https://cis.whoi.edu/science/B/whalesounds/index.cfm) (Woods Hole Oceanographic Institution and New Bedford Whaling Museum, [whalingmuseum.org](https://www.whalingmuseum.org/)); NOAA NCEI Passive Acoustic Data Collection, doi:10.25921/PF0H-SQ72; SanctSound Raw Passive Acoustic Data, doi:10.25921/saca-sp25.
- **Deep learning and audio** — He et al. (2016), doi:10.1109/CVPR.2016.90; Liu et al. (2022), doi:10.1109/CVPR52688.2022.01167; Tan & Le (2019), PMLR 97, 6105–6114; Howard et al. (2019), doi:10.1109/ICCV.2019.00140; Zhang et al. (2022), doi:10.1007/978-3-031-20047-2_1; Paszke et al. (2019), doi:10.48550/arXiv.1912.01703; McFee et al. (2015), doi:10.25080/Majora-7b98e3ed-003.

Full entries with DOIs are in [docs/REFERENCES.bib](docs/REFERENCES.bib). Thanks
to the maintainers of Triton, PAMGuard, Raven Pro, APLOSE, Praat, Parselmouth,
PyTorch, torchvision, librosa, FastAPI and React, whose open work this project
builds on.

## License & Citation

Released under the [MIT License](LICENSE). Author and maintainer: **Anbu Saravanan** ([Alphalite07](https://github.com/Alphalite07) · [ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700)). See [CITATION.cff](CITATION.cff) if using this software in academic publications. Current release: **v1.0** (semver `1.0.0`). Live demo: [alphalite07.github.io/Bioacoustics-Suite](https://alphalite07.github.io/Bioacoustics-Suite/).
