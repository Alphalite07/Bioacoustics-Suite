---
title: 'Bioacoustics Suite: A Native-Rate, MATLAB-Free Passive Acoustic Monitoring Workbench for Marine and Ultrasonic Bioacoustics'
tags:
  - Python
  - React
  - bioacoustics
  - passive acoustic monitoring
  - marine mammals
  - ultrasonic audio
  - signal processing
  - deep learning
authors:
  - name: Anbu Saravanan
    orcid: 0009-0009-1770-7700
    corresponding: true
    affiliation: 1
affiliations:
  - name: Independent Researcher, India
    index: 1
date: 18 December 2026
bibliography: paper.bib
---

# Summary

`Bioacoustics Suite` is an open-source, MATLAB-free passive acoustic monitoring (PAM) workbench designed for analyzing marine and ultrasonic hydrophone recordings (96–500 kHz) alongside terrestrial and avian audio. Implemented with a Python/FastAPI scientific backend and a high-frame-rate React/Canvas 2D frontend, it consolidates five historically fragmented workflows into a single local application: interactive spectrogram annotation and selection tables (Raven Pro workflow), constant-memory Long-Term Spectral Averages (Triton LTSA workflow), modular odontocete and mysticete signal detection (PAMGuard workflow), acoustic voice physics (Praat/Parselmouth), and uncertainty-first human-in-the-loop verification with active learning (OSmOSE APLOSE workflow).

Recordings are loaded once at their native sample rate (`sr=None`) without implicit downsampling, ensuring ultrasonic echolocation clicks and burst-pulses remain intact across every module. The platform ships as a unified command-line interface (`biosuite`), a local web server, a Docker container, standalone Windows executables, and a static precomputed browser demo hosted on GitHub Pages. Every analytical export and trained checkpoint is accompanied by a SHA-256 `run_manifest.json` provenance sidecar to support reproducible research and thesis workflows.

![The Bioacoustics Suite v1.0 Raven Pro workbench displaying a 96 kHz native-rate dolphin encounter spectrogram, synchronized waveform, power spectrum slice, and interactive selection table.\label{fig:workbench}](figure1_workbench.png)

# Statement of need

Passive acoustic monitoring is a primary methodology for studying cetaceans, pinnipeds, and terrestrial wildlife across multi-day to multi-year deployments. In practice, however, bioacoustics researchers routinely assemble brittle multi-tool pipelines spanning proprietary or heavy-runtime software: MATLAB for Triton LTSA [@wiggins2007harp; @wiggins2010triton], Java for PAMGuard [@gillespie2008pamguard; @gillespie2026pamguard], licensed desktop installations of Raven Pro [@ravenpro], Docker/PostgreSQL stacks for OSmOSE APLOSE [@aplose], standalone Praat scripts for harmonic and formant physics [@praat; @jadoul2018parselmouth], and separate PyTorch notebooks for neural classification [@paszke2019pytorch].

This fragmentation creates four recurring bottlenecks: (1) licensing and setup friction that impedes students and field biologists; (2) repeated file conversion and silent resampling in terrestrial-oriented audio tools (e.g., 48 kHz caps that alias or discard 50–150 kHz odontocete clicks); (3) disconnected annotation formats that complicate auditing and dataset curation; and (4) temporal data leakage when researchers split overlapping audio clips from the same deployment file across training and evaluation sets. `Bioacoustics Suite` addresses these problems by providing a single, locally deployable, native-sample-rate workbench with interoperable Raven Pro `.txt` and Praat `.TextGrid` exchange, deterministic physical validation proofs, and file-grouped active learning.

# State of the field

Several mature tools serve individual segments of the bioacoustics ecosystem, each with distinct trade-offs:

- **Triton** [@wiggins2010triton] pioneered constant-memory Long-Term Spectral Averages (LTSA) and transfer-function calibration for HARP deployments [@wiggins2007harp], but depends on a proprietary MATLAB runtime.
- **PAMGuard** [@gillespie2008pamguard; @gillespie2009pamguard; @gillespie2026pamguard] is the gold standard for real-time cetacean detection, localization, and click-train classification, but operates as a complex Java desktop suite without integrated Praat voice physics or modern PyTorch active-learning workflows.
- **Raven Pro** [@ravenpro; @charif2010raven] provides gold-standard interactive spectrogram inspection and selection tables, but requires a commercial/academic license and lacks built-in LTSA deployment indexing and neural active learning.
- **OSmOSE APLOSE** [@aplose] enables collaborative web-based box annotation and verification, but requires deploying a multi-service web/database infrastructure.
- **Praat** [@praat] and **Parselmouth** [@jadoul2018parselmouth] offer rigorous pitch ($F_0$), Harmonics-to-Noise Ratio (HNR), jitter/shimmer, and Burg formant analysis [@boersma1993f0], but are not designed for ultrasonic multi-file PAM deployments.

**Build vs. contribute rationale.** Rather than modifying one legacy runtime (e.g., adding PyTorch to Java PAMGuard or replacing MATLAB inside Triton), `Bioacoustics Suite` was built as a unified Python + Web Canvas 2D platform so that native-rate DSP (`scipy`, `librosa`, `soundfile`), Praat (`parselmouth`), deep learning (`torch`/`torchvision`), and interactive visualization share a single SQLite-backed project schema and provenance layer. Crucially, `Bioacoustics Suite` interoperates with existing tools via bidirectional Raven Pro `.txt` and Praat `.TextGrid` import/export rather than locking researchers into a proprietary format.

# Software design

`Bioacoustics Suite` separates scientific computation from interactive rendering through a strict backend/frontend architecture:

1. **Native-Rate Python DSP Core (`bioacoustics/`):** All audio reads preserve native sampling rates (`sr=None`), and every Butterworth filter clamps normalized cutoffs strictly inside $(0, f_s/2)$ for Nyquist safety. Odontocete clicks are detected via the Teager–Kaiser Energy Operator (TKEO) with adaptive Median Absolute Deviation (MAD) thresholds [@kaiser1990tkeo; @kandia2006tkeo], flagging terminal feeding buzzes at inter-click intervals $\text{ICI} \le 12\text{ ms}$. Tonal whistles use high-resolution STFT ridge tracking [@roch2011whistle] with a stationary narrowband tone gate (`duration > 1500 ms` and `freq_range < 60 Hz`) to suppress continuous vessel/electronic ridges, paired with Dynamic Time Warping (DTW) clustering. Mysticete and tonal calls are additionally covered by a Generalized Power-Law (GPL) detector [@helble2012gpl]. Calibrated sound pressure levels (`dB re 1 µPa`), GCC-PHAT stereo Time Difference of Arrival (TDOA) bearings ($[-90^\circ, +90^\circ]$), Praat harmonic forensics, and five ecoacoustic indices—ACI [@pieretti2011aci], ADI and AEI [@villanuevarivera2011adi], BIO [@boelman2007bio], and NDSI [@kasten2012ndsi]—run exclusively in Python.
2. **Field-Scale Deployment & Large-File Streaming (`bioacoustics/project.py`):** Multi-file deployments are indexed in place via SQLite (`PRAGMA journal_mode=WAL`, `busy_timeout=5000`) with SHA-256 hashes and lazy window slicing, avoiding copying gigabytes of WAV/FLAC audio. Single recordings exceeding 150 MB (500 MB–2 GB+ hydrophone files) automatically stream to disk in 4 MB chunks (`POST /api/audio/open-large`), build a disk-backed constant-memory LTSA via NumPy memory maps, and stream bounded native-rate slices to the browser without exhausting client RAM. Security controls enforce loopback-only binding by default, restricted local CORS, optional `BIOSUITE_API_TOKEN` Bearer authentication, and `Path.resolve()` filesystem sandboxing.
3. **60 fps Canvas 2D Workbench & Web Audio (`frontend/`):** The browser client rasterizes spectra, applies colormap/contrast LUTs, draws Raven selection boxes, and provides time-expanded ultrasonic playback ($1.0\times$ to $0.1\times$) with a rate-compensated Web Audio `BiquadFilterNode` bandpass ("Filter to box") and an `AudioBuffer` fallback for sample rates above 384 kHz.
4. **Leakage-Proof Active Learning (`bioacoustics/learning.py`):** Verified APLOSE annotations are partitioned using deterministic file-grouped train/validation/test splits so overlapping vocalizations from the same recording never leak across evaluation sets, supporting few-shot embedding probes and PyTorch CNN fine-tuning (`ResNet` [@he2016resnet], `ConvNeXt` [@liu2022convnext], `EfficientNet` [@tan2019efficientnet], `MobileNetV3` [@howard2019mobilenetv3]).

# Research impact statement

`Bioacoustics Suite` v1.0 is archived on Zenodo (`doi:10.5281/zenodo.25373271`) with an interactive zero-install demonstration at [https://alphalite07.github.io/Bioacoustics-Suite/](https://alphalite07.github.io/Bioacoustics-Suite/). To provide auditable numerical verification for thesis and peer-review use, the package includes an offline physical validation suite (`biosuite validate`) and a synthetic SNR benchmark (`biosuite benchmark`):

| Validation Check | Test Case | Expected | Measured | Error | Tolerance |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Hydrophone SPL calibration | 0.01 / 0.1 / 1 Pa RMS (`-165 dBV`) | 80 / 100 / 120 dB | 80.000 / 100.000 / 120.000 dB | 0.0000 dB | $\pm 0.050$ dB |
| Ultrasonic Nyquist integrity | 40 kHz @ 96 kHz; 85 kHz @ 192 kHz | 40,000 / 85,000 Hz | 40,000.155 / 84,999.675 Hz | $\le 0.325$ Hz | $\pm 50.0$ Hz |
| Stereo TDOA bearing | $30^\circ, 60^\circ, 90^\circ, 135^\circ$ ($45^\circ$ equiv.) | $30^\circ, 60^\circ, 90^\circ, 45^\circ$ | $30.00^\circ, 61.04^\circ, 90.00^\circ, 45.95^\circ$ | $\le 1.04^\circ$ | $\pm 2.00^\circ$ |
| Click & feeding buzz ICI | 50 ms search / 6 ms buzz | 50.000 / 6.000 ms | 49.990 / 5.990 ms | $-0.010$ ms | $\pm 1.00$ ms |
| Praat harmonic $F_0$ | 250 Hz 10-harmonic series | 250.000 Hz | 250.000 Hz | 0.0000 Hz | $\pm 1.00$ Hz |
| Deployment scalability | $6 \times 30$ s @ 96 kHz (180 s) | 6 files, 180 s | $37.5\times$ real-time, 122.4 MB peak | 1,452 clicks | Audited |

The pipeline was additionally exercised on four public 15-minute NOAA SanctSound recordings (`doi:10.25921/saca-sp25`; two 96 kHz HI01 and two 48 kHz PM01 recordings, 60 s analyzed per file), confirming native-rate preservation, bounded ecoacoustic indices (`ADI` 0.710–0.741, `NDSI` $-0.813$ to $-0.617$), and reproducible SHA-256 provenance manifests. Software quality is continuously verified by 86 automated tests in GitHub Actions—covering DSP physics, security hardening, concurrent SQLite WAL scalability, large-file streaming, citation metadata, and two live Chromium Playwright end-to-end tests.

# AI usage disclosure

Generative AI coding and writing assistants (Google Antigravity / Gemini) were used during development to accelerate boilerplate implementation, refactoring, unit/end-to-end test generation, and drafting of documentation and this manuscript. All scientific scope, mathematical formulations, DSP parameter choices, architectural trade-offs, verification runs, and final code and manuscript reviews were directed, audited, and verified by the sole human author (Anbu Saravanan), who takes full responsibility for the software and paper.

# Acknowledgements

This project builds on the open scientific literature and community standards established by the authors and maintainers of Triton, PAMGuard, Raven Pro, OSmOSE APLOSE, Praat, Parselmouth, PyTorch, librosa [@mcfee2015librosa], FastAPI, and React. Public marine acoustic validation recordings were accessed via the NOAA NCEI SanctSound archive (`doi:10.25921/saca-sp25`).

# References
