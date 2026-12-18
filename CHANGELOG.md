# Changelog

All notable changes to Bioacoustics Suite are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-18

### Added

- **Five-preset Canvas 2D Workbench**: Raven Pro, Triton LTSA, PAMGuard, AI &
  Forensics, and Full Studio presets sharing a single native-sample-rate
  (`96–500 kHz`, `sr=None`) recording with Classic Scientific Light and Dark
  Studio Pro themes.
- **Bidirectional Annotation Exchange**: `POST /api/import/raven`,
  `POST /api/import/textgrid`, project-scoped variants, `Begin File` multi-file
  mapping, and client-side Raven `.txt` export.
- **Web Audio Ultrasonic Playback & Bandpass**: `1.0× / 0.5× / 0.25× / 0.1×`
  time expansion, loop-selection, **Filter to box** `BiquadFilterNode` bandpass
  with rate-scaled center frequency and `Q`, and `AudioBuffer` fallback for
  extreme ultrasonic sample rates (`> 384 kHz`).
- **Triton LTSA & Deployment Workspace**: SQLite-backed multi-file indexing in
  place (`WAL` journal mode, `busy_timeout=5000`), constant-memory LTSA, `.tf`
  transfer-function calibration, `GET /api/projects/{id}/summary` Deployment
  Activity Timeline, Remora soundscape/impulse tools, and automatic 4 MB chunked
  streaming (`POST /api/audio/open-large`) so 500 MB–2 GB+ WAV/FLAC files open
  directly from **Open audio** with live upload/LTSA progress and lazy slicing.
- **PAMGuard & Praat Analytics**: TKEO adaptive-MAD click detector, feeding buzz
  flagging (`ICI <= 12 ms`), ROCCA whistle contour tracking with stationary
  narrowband tone rejection, Generalized Power-Law (GPL) detector, GCC-PHAT
  stereo TDOA bearing (`-90°` to `+90°`), hydrophone SPL calibration presets
  (`dB re 1 µPa`), Praat (`parselmouth`) voice physics (`F0`, jitter, shimmer,
  HNR, `F1–F3`), and ecological indices (`ACI`, `ADI`, `AEI`, `BIO`, `NDSI`).
- **OSmOSE APLOSE & Active Learning**: Uncertainty-first verification queue,
  deterministic file-grouped splits, few-shot embedding probe & PyTorch CNN
  retraining (`resnet18`, `convnext_tiny`, `efficientnet_b0`,
  `mobilenet_v3_large`, `resnet50`), Photo ID, HuggingFace/ZIP ingest, and
  optional YOLO/ByteTrack audio–video sync.
- **Unified `biosuite` CLI & Packaging**: `serve`, `desktop`, `ltsa`, `praat`,
  `dataset`, `train`, `analyze`, `benchmark`, and `validate` subcommands, plus
  standalone Windows `.exe` (`build_exe.py`) and Docker Compose packaging.
- **GitHub Pages Live Website & Static Demo**: Academic landing page +
  precomputed Python Workbench demo (`VITE_STATIC_DEMO=true`) deployed to
  `https://alphalite07.github.io/Bioacoustics-Suite/`.
- **Reproducibility & Validation**: `docs/METHODS.md`, `docs/REPRODUCIBILITY.md`,
  `docs/REFERENCES.bib`, Zenodo-compatible `CITATION.cff` with sole author
  ORCID (`https://orcid.org/0009-0009-1770-7700`), `run_manifest.json` SHA-256
  provenance sidecars, offline synthetic SNR benchmark, 6/6 analytical
  `biosuite validate` proof, NOAA SanctSound (`doi:10.25921/saca-sp25`) sanity
  check, and Playwright E2E test suite.

### Changed

- Standardized package, UI, API, citation, and documentation metadata cleanly to
  `v1.0` (`1.0.0`) with sole author Anbu Saravanan (`Alphalite07`).
- Restricted CORS to explicit local origins (`127.0.0.1` / `localhost` or
  `BIOSUITE_CORS_ORIGINS`) with `allow_credentials=False`.

### Security

- Added `BIOSUITE_API_TOKEN` optional Bearer-token middleware on `/api/*`
  (exempting `/api/health`) and non-loopback startup warnings in `biosuite serve`.
- Enforced strict `Path.resolve()` path sandboxing (`BIOSUITE_DATA_ROOT` jail
  and OS system directory blocking) on deployment indexing, video attachment,
  and sequence endpoints.

### Fixed

- Fixed frontend one-sided FFT bin count (`size / 2 + 1` at Nyquist),
  `SpectrogramPlot` selection-box vertical orientation and frequency zoom crop,
  `LtsaPlot` leftward Shift-drag anchor, and `BTDisplay` `[-90°, +90°]` axis.
- Hardened backend DSP, indices, Praat, and APLOSE storage against `NaN`/`inf`,
  silence, short clips, Nyquist boundary cutoffs, and non-atomic JSON writes.

[1.0.0]: https://github.com/Alphalite07/Bioacoustics-Suite/releases/tag/v1.0
