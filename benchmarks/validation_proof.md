# Physical and DSP validation proof

Bioacoustics Suite v1.2.0 — generated 2026-12-12T21:15:37.487806+00:00.

Overall result: **PASS** (6/6 checks within tolerance).

| Check | Case | Expected | Measured | Error | Tolerance | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| Hydrophone SPL calibration | 0.01 Pa RMS | 80.000 | 80.000 | 0.0000 | 0.050 dB re 1 uPa | pass |
| Hydrophone SPL calibration | 0.1 Pa RMS | 100.000 | 100.000 | 0.0000 | 0.050 dB re 1 uPa | pass |
| Hydrophone SPL calibration | 1 Pa RMS | 120.000 | 120.000 | 0.0000 | 0.050 dB re 1 uPa | pass |
| Ultrasonic Nyquist integrity | 40 kHz at 96 kHz | 40000.000 | 40000.155 | 0.1550 | 50.000 Hz | pass |
| Ultrasonic Nyquist integrity | 85 kHz at 192 kHz | 85000.000 | 84999.675 | -0.3250 | 50.000 Hz | pass |
| Stereo TDOA bearing | target 30 deg | 30.000 | 30.000 | 0.0000 | 2.000 deg | pass |
| Stereo TDOA bearing | target 60 deg | 60.000 | 61.040 | 1.0400 | 2.000 deg | pass |
| Stereo TDOA bearing | target 90 deg | 90.000 | 90.000 | 0.0000 | 2.000 deg | pass |
| Stereo TDOA bearing | target 135 deg | 45.000 | 45.950 | 0.9500 | 2.000 deg | pass |
| Click timing and feeding buzz ICI | search train (50 ms truth) | 50.000 | 49.990 | -0.0100 | 1.000 ms | pass |
| Click timing and feeding buzz ICI | feeding buzz (6 ms truth) | 6.000 | 5.990 | -0.0100 | 1.000 ms | pass |
| Praat harmonic ground truth | 250 Hz harmonic series | 250.000 | 250.000 | 0.0000 | 1.000 Hz | pass |
| Deployment scalability and memory | files analyzed | 6 | 6 | 0 | n/a | pass |
| Deployment scalability and memory | audio processed (s) | 180.000 | 180.000 | 0.0000 | n/a | pass |
| Deployment scalability and memory | wall-clock runtime (s) | n/a | 5.019 | n/a | n/a | pass |
| Deployment scalability and memory | real-time factor (audio / runtime) | n/a | 35.867 | n/a | n/a | pass |
| Deployment scalability and memory | peak traced memory (MB) | n/a | 122.440 | n/a | n/a | pass |
| Deployment scalability and memory | clicks detected | n/a | 1452 | n/a | n/a | pass |

## Method for each check

- **Hydrophone SPL calibration** — Sine at 1 kHz, 96 kHz sample rate, sensitivity -165.0 dBV re 1 uPa. Expected level = 20 log10(p / 1 uPa).
- **Ultrasonic Nyquist integrity** — Pure tone written to WAV, read back at the native rate, peak from an 8192-point Hann STFT.
  Note: File rate is preserved on read (sr=None path).
- **Stereo TDOA bearing** — GCC-PHAT on a 0.2 s noise burst, 0.5 m spacing, 1500 m/s; tau = t0 - t1, so a positive tau reports a positive bearing. The 135 deg target arrives with the same delay as 45 deg, so the asin-equivalent angle is the reference value for a two-element array.
- **Click timing and feeding buzz ICI** — 96 kHz synthetic train: 18 clicks, 50 ms search phase then 6 ms buzz; TKEO detector with default thresholds.
- **Praat harmonic ground truth** — 10-harmonic complex at 250 Hz, 44.1 kHz, autocorrelation pitch tracker (universal taxon).
- **Deployment scalability and memory** — 6 x 30 s files at 96 kHz through the full deployment path (clicks, whistles, GPL, acoustic indices) under tracemalloc.
  Note: Not a pass/fail accuracy check: it records throughput and peak traced memory.

## Deployment throughput

- Real-time factor: **35.867x** (audio seconds divided by wall-clock seconds).
- Peak traced memory: **122.44 MB**.
- Measured inside the process with `tracemalloc`, so the runtime is slightly pessimistic; compare runs on the same machine only.

## Environment

- Python 3.11.9 on Windows-10-10.0.26200-SP0
- numpy 2.4.6, scipy 1.17.1, librosa 0.11.0

These checks prove arithmetic and DSP correctness. They do not measure field detector performance; use `biosuite benchmark --mode real` and `biosuite validate --real-dir` for that.
