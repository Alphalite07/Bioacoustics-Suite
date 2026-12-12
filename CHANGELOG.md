# Changelog

All notable changes to Bioacoustics Suite are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-12-11

### Added

- Five-preset Canvas 2D workbench: Raven Pro, Triton LTSA, PAMGuard, AI &
  Forensics, Full Studio, with Classic Scientific Light and Dark Studio Pro
  themes.
- Bidirectional annotation exchange: `POST /api/import/raven`,
  `POST /api/import/textgrid` and project-scoped variants, plus
  **File → Import Annotations** in the workbench. Project imports write to the
  SQLite `annotations` table.
- `Begin File` column in the project Raven Pro export so multi-file imports map
  each box to the right recording.
- **Filter to box** playback: Web Audio `BiquadFilterNode` bandpass matched to
  the active selection and scaled by the time-expansion rate.
- `GET /api/projects/{id}/summary` and `summary.csv`: per-file clicks, buzzes,
  whistles, ACI and NDSI, and the **Deployment Activity Timeline** panel with
  300 DPI PNG export in the Triton preset.
- `docs/METHODS.md` scientific reference, `docs/REFERENCES.bib` BibTeX
  library, and `docs/REPRODUCIBILITY.md` examiner guide.
- In-app **Help → About & Citations** modal with one-click BibTeX copy.
- `biosuite analyze <input_dir> --output-dir <out_dir>`: headless batch analysis
  of a folder of WAV/FLAC recordings, with Raven tables, CSV, a LaTeX table and
  a run manifest. Optional `--max-seconds` and `--sensitivity-dbv`.
- Hydrophone calibration presets in the PAMGuard Sound Acquisition module
  (Uncalibrated, SoundTrap ST300/ST600, HARP, C57, Custom), with a manual
  sensitivity field.
- NOAA SanctSound real-data validation on four public 15-minute recordings
  (two at 96 kHz, two at 48 kHz): `benchmarks/real_validation.md`,
  `real_validation.tex`, diagnostic spectrograms and `run_manifest.json`.
- Offline synthetic SNR benchmark, thesis export bundle, and `run_manifest.json`
  SHA-256 provenance sidecars.
- pytest coverage for annotation import round-trips, deployment summaries,
  legacy launcher moves, and citation file validity.

### Changed

- Project version is `1.2.0` in `pyproject.toml`, `frontend/package.json`,
  `CITATION.cff`, `bioacoustics/__init__.py`, the FastAPI app and run
  manifests.
- README: fixed Table of Contents anchors, removed the stale test-count badge,
  new v1.2 workbench hero image, documentation links, How to Cite section and
  references.
- Moved the 10 legacy launcher scripts into `scripts/`. Root keeps `server.py`,
  `launch_desktop.py`, `build_exe.py` and the `.bat` helpers.
- CI installs frontend dependencies and builds the bundle before pytest, so a
  fresh clone no longer needs a prebuilt `frontend/dist`.
- Workbench presets read detection, LTSA, Praat and measurement results from the
  Python backend; the browser only rasterizes spectra and draws overlays.

### Fixed

- Workbench detector runs now send the signed hydrophone sensitivity (dB re
  1 V/µPa, for example `-165 dBV`) and the calibration flag, so near-zero SPL
  values no longer come back uncalibrated.
- `ADI` and `AEI` returned 0 on unscaled spectra because of an absolute `-50 dB`
  threshold. Both indices now use the share of linear power in each 1 kHz band.
- Diagnostic spectrograms were near black. They are now scaled to the 99.9th
  percentile magnitude (`-70` to `+3 dB`) so loud transients do not hide the
  rest of the recording.
- PAMGuard preset dark theme coverage and Triton frequency zoom clipping in the
  documentation screenshots.
- Annotation bounds are clamped to the recording duration and Nyquist limit on
  import instead of failing the whole file.

## [1.1.0] - 2026-06-15

### Added

- Triton docked workstation: plot options, DSP dock, logger and soundscape
  drawer.
- Remora drawer: pick logging, effort intervals, Raven CSV export, calibrated
  decidecade levels, impulse detector.
- `.tf` transfer-function interpolation, FLAC and decimation tools, deployment
  sequencing.
- APLOSE review queue with uncertainty-first sampling and one-click active
  learning retrain.
- Photo ID classifier, HuggingFace streaming, ZIP ingest and tabular ML.
- YOLO/ByteTrack kinematic sentinel with optional audio–video sync.

### Changed

- Unified `biosuite` CLI replaces the separate launcher scripts, which stay
  available as compatibility wrappers.

## [1.0.0] - 2026-01-20

### Added

- First public release: multi-taxa taxon profiles, TKEO click detection,
  whistle contours, Triton LTSA, PAMGuard GPL detection, Praat forensics and
  Raven Pro / Praat / CSV export.
- FastAPI backend, React frontend and Windows desktop/EXE packaging.
- Offline synthetic benchmark harness and pytest suite.

[1.2.0]: https://github.com/Alphalite07/Bioacoustics-Suite/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/Alphalite07/Bioacoustics-Suite/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Alphalite07/Bioacoustics-Suite/releases/tag/v1.0.0
