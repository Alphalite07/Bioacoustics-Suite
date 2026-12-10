# Bioacoustics Suite

A modular, user-trainable bioacoustics & wildlife monitoring workbench built for **dolphins & marine mammals**, **birds (avian)**, and **general terrestrial bioacoustics**.

Upload your own hydrophone or field recordings, define custom acoustic classes (`clicks`, `notes`, `whistles`, `burst_pulses`, `songs`, etc.), inspect high-sample-rate signals without downsampling loss, and train custom PyTorch classifiers directly from the web interface or CLI.

---

## Architecture Overview

```mermaid
flowchart LR
    A[Hydrophone / Field Audio<br/>44.1 – 500 kHz WAV / FLAC] --> B[Upload Once & Unified Pipeline<br/>5-Stage PAMGuard Data Model]
    B --> C[Dolphin DSP Engine<br/>TKEO Clicks · Rules · Whistles · GPL]
    B --> D[Triton LTSA + Praat Forensics<br/>F0 · HNR · F1-F3 · .NPZ]
    B --> E[Slicer & Neural Classifier<br/>ResNet/ConvNeXt/EfficientNet · 3D PCA]
    F[Live Mic / Hydrophone] -->|WebSocket PCM| E
    G[Field / Aerial Video] --> H[Kinematic Sentinel<br/>YOLO26 / YOLO11 / YOLOv8 + ByteTrack]

    C --> I[Raven Pro .TXT · Clicks CSV · Whistles CSV · Time-Expanded Audio]
    D --> J[Omni .NPZ Archive · Forensic Report .TXT]
    E --> K[Labeled Segments ZIP · Dataset CSV]
```

---

## Why This Suite for Dolphin & Marine Bioacoustics?

Standard terrestrial audio tools (like default speech pipelines or **BirdNET**, which downsamples/truncates for avian bands) lose ultrasonic dolphin clicks and warp high-frequency whistles. This suite preserves your recording's native sampling rate (`sr=None`) and provides dedicated cetacean signal processing inspired by **PAMGuard**, **ROCCA**, **Ketos**, and **scikit-maad**:

```mermaid
flowchart TD
    S[Raw Hydrophone Signal] --> HP[4th-Order Butterworth High-Pass<br/>Strips wave & vessel rumble]
    HP --> TKEO[Teager-Kaiser Energy Operator<br/>psi = x_n^2 - x_n-1 * x_n+1]
    TKEO --> MAD[Adaptive MAD Thresholding<br/>Finds broadband echolocation clicks]
    MAD --> ICI[Inter-Click Interval Analysis<br/>Flags Terminal Feeding Buzzes <= 12 ms]

    S --> STFT[High-Res STFT 2–30+ kHz<br/>Preserves harmonic whistle bands]
    STFT --> RIDGE[Ridge Tracking + Median Filter<br/>Isolates signature whistle F0 contour]
    RIDGE --> ROCCA[ROCCA Metrics<br/>Min/Max/Range · Inflections · Sweep Shape]
```

### Feature Comparison with Ecosystem Tools

| Capability | Bioacoustics Suite | PAMGuard | BirdNET | Ketos / OpenSoundscape | scikit-maad |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Native High Sample Rate (`sr=None`)** | ✅ | ✅ | ❌ (48 kHz cap) | ✅ | ✅ |
| **TKEO Click, Buzz & Baleen Moan Detectors** | ✅ | ✅ | ❌ | Custom CNN | Partial |
| **Whistle Contour + DTW Individual Clustering** | ✅ | ✅ (ROCCA) | ❌ | Custom CNN | ❌ |
| **Stereo/Array TDOA Bearing + Calibrated SPL** | ✅ | ✅ | ❌ | ❌ | ❌ |
| **Triton LTSA + Diel Actograms + Zoom-to-Raw** | ✅ | Partial | ❌ | Partial | ❌ |
| **Time-Expanded Ultrasonic Playback (`0.2x` / `0.1x`)** | ✅ | ❌ | ❌ | ❌ | ❌ |
| **Soundscape Indices (`ACI`, `NDSI`, `ADI`, `AEI`, `Ht`, `Hf`, `BI`)** | ✅ | Partial | ❌ | Partial | ✅ |
| **Praat Physics (`F0`, `Jitter`, `Shimmer`, `HNR`, `F1–F3`, `.TextGrid`)** | ✅ | ❌ | ❌ | ❌ | ❌ |
| **OSmOSE APLOSE Verification + Active Learning** | ✅ | Desktop Java | CLI / GUI | Python Notebooks | Python Library |
| **Raven Pro `.txt` Import/Export + Audio-Visual Fusion** | ✅ | ✅ | ✅ | Partial | ❌ |

---

## Workspace Guide (Interactive Modules)

### 0. Data Model & Unified Pipeline (`PipelineTab`)
PAMGuard-inspired 5-stage module wiring & single-upload session cache:
- **Upload Audio Once**: Load any recording in the persistent top bar or Overview/Pipeline and analyze it across all enabled tabs in one request (`POST /api/pipeline/run`) without re-uploading.
- **Click Classifier Band Rules**: Annotate & filter detections into `Delphinid (20-80 kHz)`, `NBHF Porpoise (>100 kHz)`, or `Sperm Whale (<15 kHz)`.
- **Configurable Neural Backbones**: Choose between `resnet18`, `convnext_tiny`, `efficientnet_b0`, `mobilenet_v3_large`, and `resnet50` for acoustic spectrograms and dorsal-fin/wildlife photo ID, plus `yolo26n.pt`, `yolo26n-pose.pt`, `yolo11n.pt`, and `yolov8n.pt` in **Kinematic Sentinel**.

### 1. Dolphin Lab (`DolphinTab`)
Built specifically for cetacean hydrophone analysis:
- **Quick Presets & Advanced Controls**: Start in 1 click with species presets (`Dolphin Clicks & Whistles`, `Feeding Buzz Hunt`, `Baleen Whale & Seal Moans`) or expand advanced PAMGuard/ROCCA tuning.
- **Echolocation Click, ICI & Baleen Moan Detectors**: Applies high-pass + **TKEO + MAD** click detection (`ICI <= 12 ms` buzz flagging) and an optional low-frequency **Baleen Whale / Pinniped** detector (`15–600 Hz`, 20 Hz fin pulses, mysticete moans).
- **Signature Whistle Contour & DTW Clustering**: Tracks whistle contours, counts slope inflections, classifies sweep shapes, and groups repeated individual whistles via **Dynamic Time Warping (DTW)** clustering.
- **Calibrated SPL (`dB re 1 µPa`) & Multi-Channel TDOA Bearing**: Optional hydrophone sensitivity + gain calibration and stereo/array **GCC-PHAT TDOA** azimuth estimation.
- **Soundscape Indices & Exports**: Computes `ACI`, `Ht`, `Hf`, `BI`, `NDSI`, `ADI`, and `AEI`; exports **Raven Pro (`.txt`)**, **Praat (`.TextGrid`)**, **Clicks CSV**, **Whistles CSV**, or sends detections directly to **APLOSE Annotator** for verification.

### 2. Triton LTSA (`LtsaTab`)
MATLAB-free Long-Term Spectral Average & Soundscape Remora workspace inspired by Scripps **Triton**:
- **Constant-Memory Streaming**: Streams multi-file hydrophone deployments (`.wav`/`.flac`/`.ogg`) or local directories into a unified `[freq × time]` LTSA matrix and exports compressed `.ltsa.npz` archives.
- **Soundscape Remoras**: Plots deployment-wide spectral percentile curves (5th, 25th, 50th, 75th, 95th) and multi-band SPL time series (Vessel `<1 kHz`, Whistle `2–20 kHz`, Click `>20 kHz`).
- **Zoom-to-Raw Inspector**: Click or box-select any LTSA region to seek directly into the underlying files and compute a high-resolution STFT spectrogram with native and `0.2x` time-expanded audio playback.

### 3. APLOSE Annotator (`AploseTab`)
Lightweight Python implementation of **OSmOSE APLOSE** collaborative spectrogram annotation and verification:
- **Interactive Box & Weak Annotation**: Drag time-frequency bounding boxes directly on native-rate spectrograms (with configurable `N_FFT`, overlap, and frequency limits) and attach labels, confidence scores (1–5), and comments.
- **Verification Queue**: Filter annotations by status (`pending`, `accepted`, `rejected`), verify detections in one click, and export **APLOSE CSV** or **Cornell Raven Pro TSV** selection tables.
- **Direct-to-Training Crop**: Slice verified bounding boxes into band-cropped grayscale spectrograms (`raw_images/`) and WAV clips (`raw_audio/`) ready for ResNet-18 training.

### 4. Slicer & Classifier (`AnalyzerTab`)
- Upload `.wav`, `.mp3`, `.flac`, `.ogg`, `.mp4`, `.mov`, `.avi`, or spectrogram `.png`/`.jpg`.
- Strips video audio cleanly, applies stationary noise reduction, segments calls/clicks/notes, computes **Call Rate (`/s`)** and **Mean Inter-Call Interval (ICI)**, and classifies each segment using your trained **ResNet-18** (or automatic **Zero-Shot Baseline Matching**).
- Highlights each segment in the interactive **3D PCA Neural Feature Space** and exports labeled WAV ZIPs + CSVs.

### 5. Forensics (`ForensicsTab`)
- Dual **Librosa + Praat (`parselmouth`)** signal inspector: Waveform, Mel-Spectrogram, MFCCs (1–13), Spectral Centroid, **Bandwidth**, **Spectral Flatness (Wiener Entropy)**, **Pitch ($F_0$)**, **Harmonicity (HNR)**, **Intensity (dB)**, and **Burg Formants ($F_1, F_2, F_3$)**.
- Inspects existing `*_omni.npz` archives and exports `*_omni.npz` + structured `.txt` bioacoustic reports.

### 6. Batch Processor (`BatchTab`)
- Analyze dozens of recordings via multi-file upload or recursive local directory scan.
- Exports `bioacoustics_dataset.csv`, `batch_report.txt`, `omni_features.zip` (`*_omni.npz`), and `README_Data_Dictionary.md`.

### 7. Live Radar (`RadarTab`)
- Streams live microphone or hydrophone interface audio over WebSocket (`/ws/radar`) with real-time oscilloscope, dBFS meter, peak frequency readout, and auto-triggered vocalization detection.

### 8. Kinematic & Spatial Sentinel (`SentinelTab`)
- Upload video to track birds, marine mammals, or wildlife using `yolo26n.pt` (latest), `yolo26n-pose.pt`, `yolo11n.pt`, `yolov8n.pt`, or any custom `.pt` YOLO weights you upload (`Upload .pt`).
- Outputs browser-playable annotated H.264 MP4 video, **2D spatial movement trajectories**, **locomotion velocity breakdowns**, and `.npy` coordinate matrices.

### 9. Models & Data (`LabTab`)
- **Acoustic Signals (ResNet-18)**: Create custom classes, upload `.wav`/`.mp3`/`.flac`/`.png`, train taxon-specific classifiers, and inspect the validation **Confusion Matrix** + per-class Precision/Recall/F1.
- **Dolphin & Wildlife Photos (Visual ID)**: Upload dolphin dorsal fin / species / behavior photos under `raw_photos/`, train `models/visual_classifier.pth`, and identify any photo with zero-shot or ResNet-18 similarity matching.
- **HuggingFace & ZIP Bulk Importer**: Stream any HuggingFace dataset (`audio`, `image`, or `tabular`) or upload a labeled `.zip` archive directly from the web UI with optional 1-click auto-training.
- **Tabular & Behavior ML (CSV)**: Feed any CSV (Praat features, sensor tags, behavioral observations), auto-encode features, train Random Forest / Gradient Boosting / Logistic classifiers, inspect feature importances, and predict on new CSVs.
- **Behavior LSTM**: Train temporal skeletal behavior models on `behavior_data/*.npy`.

---

## Taxon Calibration Profiles

Switch the global **Taxon** selector in the top bar at any time to recalibrate frequency bands, STFT windows, high-pass filters, and Praat pitch bounds:

| Taxon ID | Profile | Frequency Band | Min Segment | Praat $F_0$ Range |
| :--- | :--- | :--- | :--- | :--- |
| `marine_cetacean` | Odontocetes (Dolphins, Orcas, Belugas) | 200 Hz – 24+ kHz (up to Nyquist) | 30 ms | 200 – 12,000 Hz |
| `marine_baleen` | Mysticetes (Baleen Whales) | 10 Hz – 4 kHz | 250 ms | 15 – 1,500 Hz |
| `pinniped` | Pinnipeds (Seals & Sea Lions) | 40 Hz – 8 kHz | 120 ms | 40 – 3,000 Hz |
| `avian` | Avian (Songbirds, Raptors, Owls) | 150 Hz – 14 kHz | 40 ms | 150 – 8,000 Hz |
| `terrestrial` | Terrestrial Mammals | 40 Hz – 8 kHz | 150 ms | 50 – 3,000 Hz |
| `universal` | Universal / Custom | 20 Hz – 16 kHz | 80 ms | 40 – 6,000 Hz |

---

## Quick Start

### 1. Prerequisites
- **Python 3.10 – 3.12**
- **FFmpeg** installed on `PATH` (for video audio extraction & H.264 MP4 encoding)
- *(Optional)* **Node.js 20+** (only needed if modifying the React UI in `frontend/`)

### 2. Install & Launch
```bash
git clone https://github.com/Alphalite07/Bioacoustics-Suite.git
cd Bioacoustics-Suite

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
python server.py --open
```

Or launch as a standalone desktop window:
```bash
python launch_desktop.py
```

Or double-click `Run_Server.bat` / `Run_Desktop.bat` on Windows, or package standalone Windows `.exe` bundles with PyInstaller:
```bash
python build_exe.py --mode both
```

### 3. Typical Dolphin Research Workflow
1. Open **Dolphin Lab**, upload a hydrophone `.wav`/`.flac`, inspect **TKEO Clicks**, **ICI / Terminal Buzzes**, and **Whistle Contours**, listen via **0.2x Time-Expansion**, and export a **Raven Pro Selection Table (`.txt`)**.
2. Open **Models & Data**, set Taxon to `Marine — Odontocetes`, create classes (`clicks`, `whistles`, `burst_pulses`), upload your labeled clips, and click **Train ResNet-18**.
3. Use **Slicer & Classifier** or **Batch** to automatically segment and classify full field surveys.

### 4. CLI Pipelines
```bash
# Slice vocalizations from an encounter recording
python extract.py encounter.wav --taxon marine_cetacean --output-dir extracted_clips

# Batch Praat extraction (.npz matrices, CSV, report, data dictionary)
python praat_pipeline.py --input-dir raw_audio --taxon marine_cetacean --out-dir praat_output

# Build a Triton-style Long-Term Spectral Average (.ltsa.npz)
python build_ltsa.py --input-dir raw_audio --time-bin 5.0 --freq-bin 200 --out deployment.ltsa.npz --recursive

# Compile uploaded spectrograms and train ResNet-18
python build_image_dataset.py --taxon marine_cetacean
python train_ai.py --taxon marine_cetacean --epochs 15
```

---

## Project Layout

```text
Bioacoustics-Suite/
├── bioacoustics/
│   ├── taxa.py          # Taxon calibration profiles (cetaceans, baleen, pinnipeds, avian, universal)
│   ├── config.py        # Dynamic class discovery, checkpoint resolution, hardware helpers
│   ├── dolphin.py       # TKEO click detector, ICI/buzzes, whistle contours, soundscape indices, Raven export
│   ├── pam_suite.py     # Calibrated SPL, baleen moans, DTW whistle clustering, TDOA bearing, actograms, IAA
│   ├── triton_ltsa.py   # MATLAB-free Triton LTSA streaming, percentile curves, band SPL, .ltsa.npz & zoom-to-raw
│   ├── aplose.py        # OSmOSE APLOSE annotation, verification, active learning, CSV/Raven export & cropper
│   ├── audio.py         # Native-sr spectrograms, segmentation, ICI/call rate, librosa forensics
│   ├── praat.py         # Praat (parselmouth): F0, Jitter/Shimmer, HNR, Formants, TextGrid, *_omni.npz
│   ├── models.py        # ResNet-18 / ConvNeXt / EfficientNet / MobileNetV3, zero-shot matcher, 3D PCA, BehaviorLSTM
│   ├── dataset.py       # Stratified ImageFolder compiler, Confusion Matrix eval, CNN & LSTM trainers
│   ├── vision.py        # Multi-species YOLO26/YOLO11/YOLOv8 + ByteTrack trajectories + multimodal audio-visual fusion
│   ├── universal_ml.py  # Photo ID CNN, HuggingFace Hub streaming, ZIP ingest & Tabular/Behavior ML
│   ├── storage.py       # Lightweight SQLite history persistence (runs/suite_history.db)
│   └── api.py           # FastAPI REST + WebSocket (/ws/radar) + SPA serving
├── frontend/            # React + Vite + Tailwind + Plotly.js UI (9 workspaces)
├── annotations/         # Saved APLOSE campaign JSON annotation files
├── raw_images/          # User-created classes & spectrogram PNGs
├── raw_audio/           # User-created classes & raw audio files
├── models/              # Trained .pth checkpoints & uploaded .pt YOLO weights
├── behavior_data/       # Harvested .npy movement sequences
├── server.py            # Web server launcher
├── launch_desktop.py    # Desktop PyWebView wrapper
├── build_ltsa.py        # CLI Triton-style LTSA (.ltsa.npz) builder
├── praat_pipeline.py    # CLI batch Praat pipeline
├── extract.py           # CLI vocalization slicer
├── train_ai.py          # CLI ResNet-18 trainer
├── train_behavior.py    # CLI BehaviorLSTM trainer
└── tests/               # Automated pytest suite
```

## Tests
```bash
pytest -v
```

## License
MIT License — see [LICENSE](LICENSE).
