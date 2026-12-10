# Bioacoustics Suite

A modular, user-trainable bioacoustics & wildlife monitoring workbench built for **dolphins & marine mammals**, **birds (avian)**, and **general terrestrial bioacoustics**.

Upload your own hydrophone or field recordings, define custom acoustic classes (`clicks`, `notes`, `whistles`, `burst_pulses`, `songs`, etc.), inspect high-sample-rate signals without downsampling loss, and train custom PyTorch classifiers directly from the web interface or CLI.

---

## Architecture Overview

```mermaid
flowchart LR
    A[Hydrophone / Field Audio<br/>44.1 – 500 kHz WAV / FLAC] --> B[Native-Rate Loader<br/>sr=None preserved]
    B --> C[Dolphin DSP Engine<br/>TKEO Clicks · ICI · Whistles · ACI]
    B --> D[Acoustic & Praat Forensics<br/>F0 · HNR · Intensity · F1-F3 · .NPZ]
    B --> E[Slicer & Classifier<br/>ResNet-18 · Zero-Shot MSE · 3D PCA]
    F[Live Mic / Hydrophone] -->|WebSocket PCM| E
    G[Field / Aerial Video] --> H[Kinematic Sentinel<br/>YOLO + ByteTrack · 2D Trajectory]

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
| **TKEO Click & Terminal Buzz Detector** | ✅ | ✅ | ❌ | Custom CNN | Partial |
| **Signature Whistle Contour + Inflections** | ✅ | ✅ | ❌ | Custom CNN | ❌ |
| **Time-Expanded Ultrasonic Playback (`0.2x` / `0.1x`)** | ✅ | ❌ | ❌ | ❌ | ❌ |
| **Soundscape Indices (`ACI`, `Ht`, `Hf`, `BI`)** | ✅ | Partial | ❌ | Partial | ✅ |
| **Praat Physics (`F0`, `HNR`, `F1–F3`, `*_omni.npz`)** | ✅ | ❌ | ❌ | ❌ | ❌ |
| **Interactive Upload-and-Train Web UI + Live Radar** | ✅ | Desktop Java | CLI / GUI | Python Notebooks | Python Library |
| **Raven Pro Selection Table Export (`.txt`)** | ✅ | ✅ | ✅ | Partial | ❌ |

---

## Workspace Guide (7 Interactive Tabs)

### 1. Dolphin Lab (`DolphinTab`)
Built specifically for cetacean hydrophone analysis:
- **Echolocation Click & ICI Detector**: Applies a high-pass filter + **Teager-Kaiser Energy Operator (TKEO)** + **Median Absolute Deviation (MAD)** noise floor to locate clicks and calculate **Inter-Click Intervals (ICI in ms)**. Automatically flags dense **Terminal Feeding Buzzes / Burst-Pulses** (`ICI <= 12 ms`) and measures per-click peak/centroid frequency (kHz).
- **Signature Whistle Contour Tracker**: Runs high-resolution STFT ridge tracking with median smoothing to trace whistle contours, count **slope inflection points**, and classify contour shapes (`Upsweep`, `Downsweep`, `Concave U-Shape`, `Convex Inverted-U`, `Flat`, `Modulated`).
- **Time-Expanded Audible Playback**: Plays ultrasonic clicks and whistles slowed down (`0.5x`, `0.2x`, `0.1x`) so they are clearly audible on standard speakers.
- **Soundscape Indices**: Computes **Acoustic Complexity Index (ACI)**, **Temporal Entropy ($H_t$)**, **Spectral Entropy ($H_f$)**, and **Bioacoustic Index (BI)**.
- **Scientific Exports**: Download **Raven Pro / PAMGuard Selection Tables (`.txt`)**, **Clicks CSV**, and **Whistles CSV**.

### 2. Slicer & Classifier (`AnalyzerTab`)
- Upload `.wav`, `.mp3`, `.flac`, `.ogg`, `.mp4`, `.mov`, `.avi`, or spectrogram `.png`/`.jpg`.
- Strips video audio cleanly, applies stationary noise reduction, segments calls/clicks/notes, computes **Call Rate (`/s`)** and **Mean Inter-Call Interval (ICI)**, and classifies each segment using your trained **ResNet-18** (or automatic **Zero-Shot Baseline Matching**).
- Highlights each segment in the interactive **3D PCA Neural Feature Space** and exports labeled WAV ZIPs + CSVs.

### 3. Forensics (`ForensicsTab`)
- Dual **Librosa + Praat (`parselmouth`)** signal inspector: Waveform, Mel-Spectrogram, MFCCs (1–13), Spectral Centroid, **Bandwidth**, **Spectral Flatness (Wiener Entropy)**, **Pitch ($F_0$)**, **Harmonicity (HNR)**, **Intensity (dB)**, and **Burg Formants ($F_1, F_2, F_3$)**.
- Inspects existing `*_omni.npz` archives and exports `*_omni.npz` + structured `.txt` bioacoustic reports.

### 4. Batch Processor (`BatchTab`)
- Analyze dozens of recordings via multi-file upload or recursive local directory scan.
- Exports `bioacoustics_dataset.csv`, `batch_report.txt`, `omni_features.zip` (`*_omni.npz`), and `README_Data_Dictionary.md`.

### 5. Live Radar (`RadarTab`)
- Streams live microphone or hydrophone interface audio over WebSocket (`/ws/radar`) with real-time oscilloscope, dBFS meter, peak frequency readout, and auto-triggered vocalization detection.

### 6. Kinematic & Spatial Sentinel (`SentinelTab`)
- Upload video to track birds, marine mammals, or wildlife using `yolov8n.pt` or any custom `.pt` YOLO weights you upload (`Upload .pt`).
- Outputs browser-playable annotated H.264 MP4 video, **2D spatial movement trajectories**, **locomotion velocity breakdowns**, and `.npy` coordinate matrices.

### 7. Models & Data (`LabTab`)
- Zero pre-baked data: create your own classes (e.g., `clicks`, `whistles`, `burst_pulses`, `notes`, `songs`), upload `.wav`/`.mp3`/`.flac`/`.png`/`.jpg` samples, and train `models/bioacoustics_classifier.pth` or taxon-specific checkpoints (`models/acoustic_<taxon>.pth`) with live epoch loss/accuracy curves.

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
│   ├── audio.py         # Native-sr spectrograms, segmentation, ICI/call rate, librosa forensics
│   ├── praat.py         # Praat (parselmouth): Pitch F0, HNR, Intensity, Formants, *_omni.npz, reports
│   ├── models.py        # ResNet-18 classifier, zero-shot matcher, 3D PCA, BehaviorLSTM
│   ├── dataset.py       # Stratified ImageFolder compiler, ResNet-18 & LSTM trainers
│   ├── vision.py        # Multi-species YOLO detection/pose + ByteTrack + 2D trajectory analytics
│   └── api.py           # FastAPI REST + WebSocket (/ws/radar) + SPA serving
├── frontend/            # React + Vite + Tailwind + Plotly.js UI (7 workspaces)
├── raw_images/          # User-created classes & spectrogram PNGs
├── raw_audio/           # User-created classes & raw audio files
├── models/              # Trained .pth checkpoints & uploaded .pt YOLO weights
├── behavior_data/       # Harvested .npy movement sequences
├── server.py            # Web server launcher
├── launch_desktop.py    # Desktop PyWebView wrapper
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
