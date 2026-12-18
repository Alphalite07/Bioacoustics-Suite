# Methods — Scientific Reference (Bioacoustics Suite v1.0)

This document defines the quantities that Bioacoustics Suite computes, their
units, the default parameters, the module that implements each method, and the
reference to cite. Every citation matches an entry in
[`docs/REFERENCES.bib`](REFERENCES.bib).

| Quantity | Symbol | Unit | Module |
| :--- | :--- | :--- | :--- |
| Sample rate | `fs` | Hz | `bioacoustics/audio.py` |
| Pressure level | `L_p` | dB re 1 µPa | `bioacoustics/pam_suite.py` |
| Bearing | `θ` | degrees, -90 to +90 | `bioacoustics/pam_suite.py` |
| LTSA bin | `tave`, `dfreq` | s, Hz | `bioacoustics/triton_ltsa.py` |
| TKEO energy | `ψ[n]` | dimensionless | `bioacoustics/dolphin.py` |
| Inter-click interval | `ICI` | ms | `bioacoustics/dolphin.py` |
| Acoustic Complexity Index | `ACI` | dimensionless | `bioacoustics/indices.py` |
| Normalised Difference Soundscape Index | `NDSI` | −1 to +1 | `bioacoustics/indices.py` |

---

## 1. Native ultrasonic preservation and STFT parameters

Audio is opened with `sr=None` and is never resampled on load. For a recording
at sampling rate `f_s`, the representable band is

```
f_Nyquist = f_s / 2,        f_s >= 2 * f_max
```

Bioacoustics Suite accepts `f_s` up to 1 MHz, so the analysed band can reach
500 kHz (Nyquist). The browser decodes WAV files at their stored sample rate
(`frontend/src/workbench/dsp.js`); the Python backend reads slices with
`sr=None` (`bioacoustics/project.py`, `bioacoustics/audio.py`). Filters are
applied to a copy for display or playback only; the source samples are not
changed.

Spectrogram defaults: Hann window, FFT size 1024 samples, 75% overlap, one
sided magnitude converted to `20 * log10(|X|)`. The UI exposes FFT sizes 256 to
4096, windows Hann, Hamming and Blackman, and 50/75/90% overlap. The
time-frequency tile is a rendering transform; all detections and measurements
come from the Python backend.

Citations: `wiggins2007harp` (broad-band, long-term hydrophone recording),
`wiggins2010triton` (large passive acoustic data sets).

## 2. Hydrophone calibration and sound pressure level

Sensitivity `S` is stored as `dB re 1 V/µPa`. The calibrated band level of a
signal with RMS voltage `V_rms` is

```
L_p = 20 * log10(V_rms) - S + 10 * log10(B)      [dB re 1 µPa]
```

where `B` is the analysis bandwidth in Hz when a power spectral density is
integrated. Power is integrated in linear units and converted to dB only at the
end. Sensitivity follows the underwater convention `dB re 1 V/µPa`, so a
SoundTrap ST300/ST600 at `-176 dB` or an HARP at `-168 dB` is entered as a
negative number. The default is the signed value `-165 dBV`; a user-supplied
broadband offset shifts uncalibrated recordings, and the value is recorded in
the run manifest. `biosuite validate` confirms this arithmetic against known
RMS pressures of 0.01, 0.1 and 1.0 Pa.

Implementation: `calibrate_spl_db`, `compute_third_octave_bands` and
`compute_decidecade_bands` in `bioacoustics/pam_suite.py`; decidecade bands in
`bioacoustics/remoras/soundscape.py`. The reference pressure for underwater
sound is 1 µPa. No external citation is used for this arithmetic; the
calibration value comes from the hydrophone datasheet.

## 3. Stereo TDOA bearing

For a two-element array with spacing `d` and sound speed `c`, a source at angle
`θ` from broadside gives the arrival delay

```
τ = (d / c) * sin(θ),        θ = asin(c * τ / d)
```

`τ` is estimated from the cross-correlation peak of the two channels in a
window around each detected click, with `τ = t_0 - t_1`, so a positive `τ`
means channel 0 receives the wave later than channel 1. Bearings are reported in
degrees from broadside (0–180°); a negative delay mirrors the bearing. A
two-element array cannot separate `θ` from `180° - θ`, so the reported angle is
the `asin`-equivalent value; use three or more elements to resolve the side.
Default spacing `mic_spacing_m = 0.5` and `c = 1500 m/s`; both are editable and
recorded in the run manifest.

Implementation: `estimate_tdoa_bearing` and
`compute_click_bearings_and_snapshots` in `bioacoustics/pam_suite.py`.

## 4. Constant-memory Triton-style LTSA

A long-term spectral average is a sequence of Welch spectra averaged over
`tave` seconds:

```
LTSA(t, f) = 10 * log10( (1 / N_t) * Σ P_welch(f, t_i) )    [dB]
```

`tave = N_t * hop / f_s`. Defaults are `tave = 5 s` and `dfreq = 200 Hz`. The
matrix is written to a disk-backed `npy` file and read with memory mapping, so
working RAM does not grow with deployment length. A bounded preview downsamples
to at most 800 time and 300 frequency bins for display.

Implementation: `build_project_ltsa` and `read_project_ltsa_preview` in
`bioacoustics/project.py`; `compute_ltsa_from_files` and `zoom_ltsa_window` in
`bioacoustics/triton_ltsa.py`.

Citations: `wiggins2007harp`, `wiggins2010triton`.

## 5. TKEO click detection, ICI buzz rule and spectral band rules

The Teager–Kaiser energy operator for a discrete signal `x[n]` is

```
ψ[n] = x[n]^2 - x[n-1] * x[n+1]
```

Clicks are local maxima of `ψ` above a robust threshold:

```
threshold = median(ψ) + k * 1.4826 * MAD(ψ)
```

Defaults: `k = 6` (`threshold_sigma`), click high-pass `5000 Hz`, minimum
`ICI = 2 ms`. Spectral band rules label each click from its peak frequency
`f_peak`:

| Class | Rule |
| :--- | :--- |
| Delphinid | `20 kHz <= f_peak < 100 kHz` |
| NBHF porpoise | `f_peak >= 100 kHz` |
| Sperm whale | `0 < f_peak <= 15 kHz` |
| Buzz / burst | `ICI <= 12 ms`, or broadband burst morphology |

`ICI = t[i] - t[i-1]` in milliseconds. A terminal feeding buzz is a run of
clicks with `ICI <= 12 ms` (`buzz_threshold_ms = 12`). The 12 ms rule is the
software default for delphinid terminal buzzes; it is configurable in the
PAMGuard preset and recorded in the run manifest.

Implementation: `detect_dolphin_clicks` in `bioacoustics/dolphin.py`; the band
rule is applied by `_apply_click_classifier_rule` in `bioacoustics/api.py`.

Citation: `kaiser1990tkeo` (the energy operator), `kandia2006tkeo` (click
detection with the operator).

## 6. Whistle contours, DTW and GPL events

Whistle contours are tracked as the ridge of maximum SNR per STFT frame inside
`[f_min, f_max]` (default `2000–30000 Hz`). A contour is kept when it lasts at
least 80 ms. To reduce false positives from continuous narrowband vessel or
electronic tonal lines (such as stationary 1–4 kHz ridges), segments persisting
longer than `1500 ms` with total frequency modulation `< 60 Hz` are rejected by
default (`reject_stationary_tones=True`), while genuine modulated whistles and
short flat calls are preserved. Contour pairs are compared with dynamic time
warping:

```
D(i, j) = |f_i - g_j| + min( D(i-1, j), D(i, j-1), D(i-1, j-1) )
```

Normalised `D` is clustered to group signature whistles, with start, end, min,
max frequency and sweep shape stored per contour.

Tonal and baleen events use the generalised power-law (GPL) detector, a
likelihood-ratio test on the periodogram with exponent `ν` (default `2.5`):

```
λ = 10 * (ν - 1) * log10(P_bin / P_background)
```

Implementation: `extract_whistle_contours`, `cluster_signature_whistles` and
`detect_gpl_events` in `bioacoustics/dolphin.py` and
`bioacoustics/pam_suite.py`.

Citations: `roch2011whistle` (ROCCA-style contour extraction and metrics),
`helble2012gpl`, `gillespie2008pamguard`, `gillespie2009pamguard`,
`gillespie2026pamguard`.

## 7. Praat acoustic forensics

Praat measurements use `parselmouth` on the same native-rate slice:

- `F0` from the autocorrelation pitch tracker inside the taxon pitch range
  (default 80–1800 Hz for `universal`; 200–12000 Hz for `marine_cetacean`).
- Jitter (local, %) from the mean absolute period difference.
- Shimmer (local, %) from the mean absolute amplitude difference.
- HNR (dB) from the harmonic-to-noise ratio of the autocorrelation.
- `F1–F3` from LPC formant tracking.

Implementation: `extract_praat_features` and `export_praat_textgrid` in
`bioacoustics/praat.py`. The TextGrid export is a standard `ooTextFile`
IntervalTier and can be read back with **File → Import Annotations**.

Citations: `boersma1993f0` (pitch and harmonics-to-noise method), `praat`,
`jadoul2018parselmouth`.

## 8. Ecological soundscape indices

The spectrogram is a Hann-windowed STFT with magnitude `A(f, t)`. Let `I(f, t)`
be the magnitude in band `f`, and let `N` be the number of frequency bins.

**Acoustic Complexity Index** (relative change of adjacent bins):

```
ACI = Σ_t Σ_f | I(f, t) - I(f, t+1) | / Σ_f I(f, t)
```

**Acoustic Diversity Index** (Shannon entropy over 1 kHz bands):

```
H' = - Σ p_i * ln(p_i),        ADI = H' / ln(N_bands)
```

**Acoustic Evenness Index** (Gini evenness of the same band proportions):

```
AEI = 1 - Gini(p_1 ... p_N)
```

`p_i` is the share of linear spectral power in 1 kHz band `i` between 1 kHz and
`f_high`. Power shares need no absolute dB reference, so the values do not
change with recording gain or with a 16- or 24-bit file.

**Bioacoustic Index** (area under mean band power between 2 kHz and `f_high`).

**Normalised Difference Soundscape Index**:

```
NDSI = (P_bio - P_anthro) / (P_bio + P_anthro)      [-1, +1]
```

with `P_bio` the power in 2 kHz–`f_high` and `P_anthro` the power in
`f_low`–2 kHz. Defaults: `f_low = 1000 Hz`, `f_high = min(11000 Hz, 0.95 *
f_Nyquist)`.

Implementation: `acoustic_complexity_index`, `acoustic_diversity_index`,
`acoustic_evenness_index`, `bioacoustic_index`,
`normalized_difference_soundscape_index` and `compute_indices` in
`bioacoustics/indices.py`.

Citations: `pieretti2011aci`, `villanuevarivera2011adi`, `boelman2007bio`,
`kasten2012ndsi`.

## 9. Active learning, splits and reproducibility

Verified annotations are split by **file group**, not by crop, so a recording
never appears in both training and evaluation. Splits are deterministic for a
given `seed` (default 42), and the seed is stored with the run.

The few-shot probe compares L2-normalised embeddings `z` with class prototypes

```
c_k = mean(z_i : y_i = k),        ŷ = argmax_k  cos(z, c_k)
```

PyTorch CNNs (`ResNet-18/50`, `ConvNeXt-Tiny`, `EfficientNet-B0`,
`MobileNetV3`) are trained on spectrogram crops with the same split. Metrics are
macro-F1, per-class F1, accuracy and the confusion matrix (PR-AUC for the probe).

Every export and checkpoint writes `run_manifest.json` with the app version,
Git commit when available, UTC time, native sample rate, audio SHA-256, DSP and
detector settings, calibration, model hash and training seed. The manifest hash
makes a figure or table traceable to the exact input and parameters.

Implementation: `bioacoustics/learning.py`, `bioacoustics/dataset.py`,
`bioacoustics/models.py` and `bioacoustics/manifest.py`.

Citations: `he2016resnet`, `liu2022convnext`, `tan2019efficientnet`,
`howard2019mobilenetv3`, `paszke2019pytorch`, `mcfee2015librosa`.

## 10. Reference datasets

The Watkins Marine Mammal Sound Database is the recommended public source for
real-world detector evaluation. Recordings are not redistributed with this
repository; download them from the provider and keep the Raven Pro ground truth
separate.

For long deployments, the NOAA NCEI Passive Acoustic Data Collection and the
SanctSound archive provide calibrated hydrophone recordings with documented
sample rates and instrument metadata.

Citations: `sayigh2016watkins`, `noaa2017pad`, `noaa2020sanctsound`.

## 11. Physical validation proof

`biosuite validate` re-derives known answers from synthetic signals and fails if
a tolerance is exceeded:

| Check | Signal | Tolerance |
| :--- | :--- | :--- |
| SPL calibration | 0.01, 0.1, 1.0 Pa RMS at `-165.0 dBV` | 0.05 dB |
| Ultrasonic Nyquist | 40 kHz at 96 kHz, 85 kHz at 192 kHz | 50 Hz |
| Stereo TDOA bearing | 30°, 60°, 90°, 135° delays | 2.0° |
| Click timing | 50 ms search train, 6 ms buzz | 1.0 ms |
| Praat harmonic F0 | 250 Hz harmonic series | 1.0 Hz |
| Deployment throughput | 6 × 30 s at 96 kHz | real-time factor and memory |

The same command with `--real-dir` runs the full pipeline on user-supplied
recordings and reports physical sanity checks. It is a correctness test, not a
field performance claim.

Implementation: `bioacoustics/validation.py`.
