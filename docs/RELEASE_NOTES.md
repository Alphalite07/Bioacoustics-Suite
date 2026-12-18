# Bioacoustics Suite v1.0 Release Notes

**Release:** `v1.0` (`1.0.0`) · **Date:** 2026-12-18 · **License:** MIT  
**Author & Maintainer:** Anbu Saravanan ([Alphalite07](https://github.com/Alphalite07) · [ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700))  
**Live Website & Interactive Demo:** [https://alphalite07.github.io/Bioacoustics-Suite/](https://alphalite07.github.io/Bioacoustics-Suite/)  
**Archive DOI:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25373271.svg)](https://doi.org/10.5281/zenodo.25373271) (`10.5281/zenodo.25373271`)

---

## Highlights

Bioacoustics Suite **v1.0** is a local, MATLAB-free Passive Acoustic Monitoring (PAM) workbench engineered for **96–500 kHz** marine and ultrasonic hydrophone recordings alongside terrestrial/avian presets and optional multimodal audio–video tracking.

### Five-Preset Canvas 2D Workbench
Load a recording once (`sr=None` native sample rate preserved end-to-end; files over `150 MB` up to `2 GB+` automatically stream via 4 MB chunks with live progress, constant-memory LTSA, and lazy native-rate slicing) and switch seamlessly across five docked presets in **Classic Scientific Light** or **Dark Studio Pro**:
- **Raven Pro** — Synchronized waveform, 60 fps Canvas 2D spectrogram, power spectrum slice, drag-to-draw numbered Raven selection boxes, **Filter to box** time-expansion-compensated Web Audio bandpass playback (`1.0×`, `0.5×`, `0.25×`, `0.1×`), and bidirectional **Raven Pro `.txt`** / **Praat `.TextGrid`** import & export.
- **Triton LTSA** — Constant-memory deployment Long-Term Spectral Average (`tave`, `dfreq`), click-to-zoom native-rate slicing, `.tf` hydrophone transfer-function calibration, and the **Deployment Activity Timeline** (`GET /api/projects/{id}/summary`).
- **PAMGuard** — Modular processing chain, calibrated hydrophone presets (`SoundTrap ST300/ST600`, `HARP`, `C57`, `Custom`), `[-90°, +90°]` GCC-PHAT Bearing–Time display (`BTDisplay`), TKEO adaptive-MAD click detector with band classification (`Delphinid`, `NBHF Porpoise`, `Sperm Whale`, `Buzz` at `ICI ≤ 12 ms`), whistle contour tracking with stationary narrowband tone rejection, and Generalized Power-Law (GPL) detector.
- **AI & Forensics** — OSmOSE APLOSE uncertainty-first verification queue, deterministic file-grouped active learning (`resnet18`, `convnext_tiny`, `efficientnet_b0`, `mobilenet_v3_large`, `resnet50`), Praat (`parselmouth`) voice physics (`F0`, jitter, shimmer, HNR, `F1–F3`), and ecological soundscape indices (`ACI`, `ADI`, `AEI`, `BIO`, `NDSI`).
- **Full Studio** — Customizable multi-pane layout with 300 DPI PNG / SVG thesis figure export and one-click **Thesis Export Bundle (`.zip`)** containing figures, Raven/TextGrid/CSV tables, LaTeX summary, and SHA-256 `run_manifest.json`.

### Security & Engineering Hardening
- Default loopback binding (`127.0.0.1`), explicit local CORS origins (`allow_credentials=False`), optional `BIOSUITE_API_TOKEN` Bearer-token middleware on `/api/*`, strict `Path.resolve()` sandboxing (`BIOSUITE_DATA_ROOT` jail + OS system directory blocking), and SQLite `WAL` mode (`busy_timeout=5000`) for lock-free concurrent access.

### Unified `biosuite` CLI
```bash
biosuite serve --open                                        # Launch local web workbench
biosuite desktop                                             # Launch native PyWebView desktop window
biosuite ltsa <input_dir> --out deployment.ltsa.npz          # Constant-memory LTSA builder
biosuite praat <audio_file> --taxon marine_cetacean          # Praat forensics + TextGrid + *_omni.npz
biosuite analyze <input_dir> --output-dir <out_dir>          # Headless batch PAM analysis
biosuite benchmark --output-dir benchmarks                   # Offline synthetic SNR benchmark
biosuite validate --output-dir benchmarks                    # Deterministic physical & DSP proof
```

---

## Physical & DSP Validation Proof (`biosuite validate`)

All **6/6** deterministic physical and DSP validation checks pass within strict analytical tolerances (`benchmarks/validation_proof.md`):

| Check | Case | Expected | Measured | Error | Tolerance | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| Hydrophone SPL calibration | `0.01 Pa` / `0.1 Pa` / `1 Pa` RMS (`-165 dBV re 1 µPa`) | `80` / `100` / `120 dB` | `80.000` / `100.000` / `120.000 dB` | `0.0000 dB` | `±0.050 dB` | PASS |
| Ultrasonic Nyquist integrity | `40 kHz @ 96 kHz` & `85 kHz @ 192 kHz` | `40000` / `85000 Hz` | `40000.155` / `84999.675 Hz` | `+0.155` / `-0.325 Hz` | `±50.000 Hz` | PASS |
| Stereo TDOA bearing (GCC-PHAT) | `30°`, `60°`, `90°`, `135°` (`45°` equiv.) | `30°`, `60°`, `90°`, `45°` | `30.00°`, `61.04°`, `90.00°`, `45.95°` | `≤ 1.04°` | `±2.000°` | PASS |
| Click timing & feeding buzz ICI | `50 ms` search train / `6 ms` feeding buzz | `50.000` / `6.000 ms` | `49.990` / `5.990 ms` | `-0.010 ms` | `±1.000 ms` | PASS |
| Praat harmonic ground truth | `250 Hz` 10-harmonic complex (`44.1 kHz`) | `250.000 Hz` | `250.000 Hz` | `0.0000 Hz` | `±1.000 Hz` | PASS |
| Deployment throughput & memory | `6 × 30 s` files at `96 kHz` (`180 s` audio) | `6 files`, `180 s` | `37.5×` real-time · `122.44 MB` peak · `1452 clicks` | — | Audited | PASS |

### Real-Data Sanity Check (NOAA SanctSound)
Validated on four public 15-minute NOAA SanctSound recordings (`doi:10.25921/saca-sp25`, 60 s analyzed per file; recordings not redistributed):
- **2 × 96 kHz** recordings (`sanctsound_hi01_01_20181115T000002Z.flac`, `...T003002Z.flac`): native `96.0 kHz` preserved, `18–22` clicks/min, `ADI 0.741`, `NDSI -0.617` to `-0.618`, all index bounds passed.
- **2 × 48 kHz** recordings (`sanctsound_pm01_01_200331103927.flac`, `...110927.flac`): native `48.0 kHz` preserved, `36–38` clicks/min, `ADI 0.710–0.728`, `NDSI -0.805` to `-0.813`, all index bounds passed.
- Full tables, 300 DPI diagnostic spectrograms, and SHA-256 provenance manifest are recorded in [`benchmarks/real_validation.md`](../benchmarks/real_validation.md).

---

## Quick Start (Windows `.exe`, Source & Docker)

### Windows Standalone Executables
Build both standalone bundles locally:
```bash
python build_exe.py --mode both
```
- **Server EXE:** `dist/BioacousticsSuite_Server/BioacousticsSuite_Server.exe`
- **Desktop EXE:** `dist/BioacousticsSuite_Desktop/BioacousticsSuite_Desktop.exe`

### From Source (Python 3.11+ & Node.js 20+)
```bash
git clone https://github.com/Alphalite07/Bioacoustics-Suite.git
cd Bioacoustics-Suite
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
npm --prefix frontend ci
npm --prefix frontend run build
biosuite serve --open
```

### Docker
```bash
docker compose up --build
```
*(Binds to `127.0.0.1` by default; set `BIOSUITE_API_TOKEN` when exposing to a non-loopback interface.)*

---

## Documentation & Citation

- [Live Website & Demo](https://alphalite07.github.io/Bioacoustics-Suite/) — Academic project page + interactive static workbench demo
- [README.md](../README.md) — Overview, workbench presets, CLI, and feature comparison
- [docs/METHODS.md](METHODS.md) — Mathematical equations, physical units, parameters, and peer-reviewed citations
- [docs/REPRODUCIBILITY.md](REPRODUCIBILITY.md) — Examiner & reviewer reproduction guide
- [docs/REFERENCES.bib](REFERENCES.bib) — Complete BibTeX library (`saravanan2026bioacoustics`)
- [CITATION.cff](../CITATION.cff) — Zenodo-compatible CFF 1.2.0 citation metadata (ORCID: `0009-0009-1770-7700`)
- [CHANGELOG.md](../CHANGELOG.md) — Detailed change history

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
