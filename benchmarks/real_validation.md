# Real-data validation

Bioacoustics Suite v1.2.0 — generated 2026-12-12T21:16:19.173756+00:00.

Input folder: `X:\Git_Work\Bioacoustics-Suite\tmp_real_watkins`. Analysis window: 60 s per file.

Detections come from the default TKEO click, whistle-contour, GPL and acoustic-index settings. These are physical sanity checks, not field accuracy claims: accuracy needs human Raven Pro selections and the `--gt-dir` option.

## Per-file detections and physical sanity

| File | Rate (kHz) | File length (s) | Analyzed (s) | Clicks | Buzzes | Whistles | GPL | ACI | ADI | AEI | BIO | NDSI | In-band energy | Median SNR (dB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sanctsound_hi01_01_20181115T000002Z.flac | 96.0 | 900.02 | 60.00 | 18 | 0 | 1 | 3 | 351.390 | 0.741 | 0.463 | 298.80 | -0.617 | 0.345 | 49.9 |
| sanctsound_hi01_01_20181115T003002Z.flac | 96.0 | 900.02 | 60.00 | 22 | 0 | 1 | 13 | 357.786 | 0.741 | 0.463 | 428.03 | -0.618 | 0.350 | 51.1 |
| sanctsound_pm01_01_200331103927.flac | 48.0 | 899.96 | 60.00 | 36 | 1 | 119 | 22 | 338.635 | 0.710 | 0.425 | 452.52 | -0.813 | 0.012 | 50.3 |
| sanctsound_pm01_01_200331110927.flac | 48.0 | 900.03 | 60.00 | 38 | 0 | 121 | 23 | 338.886 | 0.728 | 0.448 | 404.07 | -0.805 | 0.009 | 50.2 |

## Inter-click interval and index bounds

| File | ICI count | Median ICI (ms) | ICI p10 (ms) | ICI p90 (ms) | Index bounds |
| :--- | ---: | ---: | ---: | ---: | :---: |
| sanctsound_hi01_01_20181115T000002Z.flac | 17 | 2643.24 | 664.49 | 6883.17 | pass |
| sanctsound_hi01_01_20181115T003002Z.flac | 21 | 1154.26 | 196.23 | 8593.06 | pass |
| sanctsound_pm01_01_200331103927.flac | 35 | 866.00 | 142.96 | 3530.00 | pass |
| sanctsound_pm01_01_200331110927.flac | 37 | 1061.00 | 182.89 | 3581.46 | pass |

Expected bounds: ACI >= 0, 0 <= ADI <= 1, 0 <= AEI <= 1, BIO >= 0, -1 <= NDSI <= +1.

## Ground truth

No `--gt-dir` was supplied, so no precision, recall or false-positive rate is reported. Provide Raven Pro selection tables to compute IoU-matched scores.

## Figures

- `real_spectrogram_sanctsound_hi01_01_20181115T000002Z.png` (300 DPI, native-rate spectrogram with click and whistle overlays)
- `real_spectrogram_sanctsound_hi01_01_20181115T003002Z.png` (300 DPI, native-rate spectrogram with click and whistle overlays)
- `real_spectrogram_sanctsound_pm01_01_200331103927.png` (300 DPI, native-rate spectrogram with click and whistle overlays)
- `real_spectrogram_sanctsound_pm01_01_200331110927.png` (300 DPI, native-rate spectrogram with click and whistle overlays)

## Provenance

`run_manifest.json` in this folder records the SHA-256 hash, sample rate and duration of every input recording, plus the analysis window and the ground-truth threshold.

Real recordings are not redistributed with this repository. Cite the provider of the recordings you used, not both: Watkins Marine Mammal Sound Database (Woods Hole Oceanographic Institution and New Bedford Whaling Museum, www.whalingmuseum.org), doi:10.1121/2.0000358; or NOAA SanctSound Raw Passive Acoustic Data (NOAA Office of National Marine Sanctuaries and U.S. Navy), doi:10.25921/saca-sp25, archived by NOAA NCEI. Also cite the individual deployment and its calibration sheet.
