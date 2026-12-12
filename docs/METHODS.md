# Methods — Scientific Reference (Bioacoustics Suite v1.2)

This document defines the quantities that Bioacoustics Suite computes, their
units, the module that implements each method, and the standard references to
cite in a thesis or report. Symbols follow the source references.

| Quantity | Symbol | Unit | Module |
| :--- | :--- | :--- | :--- |
| Sample rate | `fs` | Hz | `bioacoustics/audio.py` |
| Pressure level | `L_p` | dB re 1 µPa | `bioacoustics/pam_suite.py` |
| Bearing | `θ` | degrees, 0–180 | `bioacoustics/pam_suite.py` |
| LTSA bin | `tave`, `dfreq` | s, Hz | `bioacoustics/triton_ltsa.py` |
| TKEO energy | `ψ[n]` | dimensionless | `bioacoustics/dolphin.py` |
| Inter-click interval | `ICI` | ms | `bioacoustics/dolphin.py` |
| Acoustic Complexity Index | `ACI` | dimensionless | `bioacoustics/indices.py` |
| Normalised Difference Soundscape Index | `NDSI` | −1 to +1 | `bioacoustics/indices.py` |

---

## 1. Native ultrasonic preservation

Audio is opened with `sr=None` and never resampled on load. For a recording at
sampling rate `f_s`, the representable band is

```
f_Nyquist = f_s / 2,        f_s >= 2 * f_max
```

Bioacoustics Suite accepts `f_s` up to 1 MHz, so the analysed band can reach
500 kHz (Nyquist). The browser decodes WAV files at their stored sample rate
(`frontend/src/workbench/dsp.js`), and the Python backend reads slices with
`sr=None` (`bioacoustics/project.py`, `bioacoustics/audio.py`). Any narrow-band
filter is applied to a copy for display or playback only; the source samples are
not changed.

* Nyquist, H. (1928). Certain topics in telegraph transmission theory. *Transactions of the AIEE*, 47(2), 617–644.
* Au, W. W. L., & Hastings, M. C. (2008). *Principles of Marine Bioacoustics*. Springer.

## 2. Hydrophone calibration and sound pressure level

Sensitivity `S` is stored as `dB re 1 V/µPa` (or the equivalent
`dB re 1 µPa/V`). The calibrated band level of a signal with RMS voltage `V_rms`
is

```
L_p = 20 * log10(V_rms) - S + 10 * log10(B)      [dB re 1 µPa]
```

where `B` is the analysis bandwidth in Hz when a power spectral density is
integrated. Power is integrated in linear units and converted to dB only at the
end. A user-supplied broadband offset (default `165 dB`) shifts uncalibrated
recordings and is recorded in the run manifest.

Implementation: `calibrate_spl_db`, `compute_third_octave_bands` and
`compute_decidecade_bands` in `bioacoustics/pam_suite.py`, and
`bioacoustics/remoras/soundscape.py`. The reference pressure for underwater
sound is 1 µPa; for airborne sound it is 20 µPa.

* ISO 18405:2017. *Underwater acoustics — Terminology*. ISO.
* Merchant, N. D., Fristrup, K. M., Johnson, M. P., Tyack, P. L., Witt, M. J., Blondel, P., & Parks, S. E. (2015). Measuring acoustic habitats. *Methods in Ecology and Evolution*, 6(3), 257–265.

## 3. Stereo TDOA bearing

For a two-element array with spacing `d` and sound speed `c`, a source at angle
`θ` from broadside gives the arrival delay

```
τ = (d / c) * sin(θ),        θ = asin(c * τ / d)
```

`τ` is estimated from the cross-correlation peak of the two channels in a
window around each detected click. Bearings are reported in degrees from
broadside (0–180°). A negative delay mirrors the bearing to the other side.

Implementation: `estimate_tdoa_bearing` and
`compute_click_bearings_and_snapshots` in `bioacoustics/pam_suite.py`.

* Johnson, D. H., & Dudgeon, D. E. (1993). *Array Signal Processing: Concepts and Techniques*. Prentice Hall.
* Urick, R. J. (1983). *Principles of Underwater Sound* (3rd ed.). McGraw-Hill.

## 4. Constant-memory Triton-style LTSA

A long-term spectral average is a sequence of Welch spectra averaged over
`tave` seconds, with frequency resolution `dfreq`:

```
LTSA(t, f) = 10 * log10( (1 / N_t) * Σ P_welch(f, t_i) )    [dB]
```

`tave = N_t * hop / f_s`. The matrix is written to a disk-backed `npy` file and
read with memory mapping, so working RAM does not grow with deployment length.
A bounded preview downsamples to at most 800 time and 300 frequency bins for
display. `dfreq` sets the interpolation grid on the Welch frequency axis.

Implementation: `build_project_ltsa` and `read_project_ltsa_preview` in
`bioacoustics/project.py`; `compute_ltsa_from_files` and `zoom_ltsa_window` in
`bioacoustics/triton_ltsa.py`.

* Wiggins, S. M., & Hildebrand, J. A. (2007). High-frequency Acoustic Recording Package (HARP) for broad-band, long-term marine mammal monitoring. *IEEE Underwater Technology*, 1–7.

## 5. TKEO click detection and buzz classification

The Teager–Kaiser energy operator for a discrete signal `x[n]` is

```
ψ[n] = x[n]^2 - x[n-1] * x[n+1]
```

Clicks are local maxima of `ψ` above a threshold set as

```
threshold = median(ψ) + k * 1.4826 * MAD(ψ)
```

with `k` the user threshold sigma (default 6). Spectral band rules then label
each click from its peak frequency `f_peak`:

| Class | Rule |
| :--- | :--- |
| Delphinid | `20 kHz <= f_peak < 100 kHz` |
| NBHF porpoise | `f_peak >= 100 kHz` |
| Sperm whale | `0 < f_peak <= 15 kHz` |
| Buzz / burst | `ICI <= 12 ms`, or broadband burst morphology |

`ICI = t[i] - t[i-1]` in milliseconds. A terminal feeding buzz is a run of
clicks with `ICI <= 12 ms`.

Implementation: `detect_dolphin_clicks` in `bioacoustics/dolphin.py`; the
classifier rule is applied in `bioacoustics/api.py`
(`_apply_click_classifier_rule`).

* Kaiser, J. F. (1990). On a simple algorithm to calculate the 'energy' of a signal. *Proc. ICASSP*, 381–384.
* Johnson, M., Madsen, P. T., Zimmer, W. M. X., de Soto, N. A., & Tyack, P. L. (2004). Beaked whales echolocate on prey. *Proceedings of the Royal Society B*, 271, S383–S386.
* Møhl, B., Wahlberg, M., Madsen, P. T., Heerfordt, A., & Lund, A. (2003). The monopulsed nature of sperm whale clicks. *JASA*, 114(2), 1143–1154.

## 6. Whistle contours, DTW and GPL events

Whistle contours are tracked as the ridge of maximum SNR per STFT frame inside
`[f_min, f_max]`. A contour is kept when it lasts at least 80 ms. Contour pairs
are compared with dynamic time warping:

```
D(i, j) = |f_i - g_j| + min( D(i-1, j), D(i, j-1), D(i-1, j-1) )
```

Normalised `D` is clustered to group signature whistles (ROCCA-style metrics:
start, end, min, max frequency and sweep shape).

Baleen and tonal events are detected with the PAMGuard generalised power-law
(GPL) detector, a likelihood-ratio test on the periodogram with exponent `ν`
(default 2.5):

```
λ = 10 * (ν - 1) * log10(P_bin / P_background)
```

Implementation: `extract_whistle_contours`, `cluster_signature_whistles` and
`detect_gpl_events` in `bioacoustics/dolphin.py` and
`bioacoustics/pam_suite.py`.

* Janik, V. M., & Slater, P. J. B. (1998). Context-specific use suggests that bottlenose dolphin signature whistles are cohesion calls. *Animal Behaviour*, 56(4), 829–838.
* Sakoe, H., & Chiba, S. (1978). Dynamic programming algorithm optimization for spoken word recognition. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 26(1), 43–49.
* Gillespie, D., Mellinger, D. K., Gordon, J., McLaren, D., Redmond, P., McHugh, B., & Thode, A. (2009). PAMGUARD: Semiautomated, open source software for real-time acoustic detection and localization of cetaceans. *JASA*, 125(4), 2547.

## 7. Praat acoustics

Praat measurements use `parselmouth` on the same native-rate slice:

* `F0` from the autocorrelation pitch tracker inside the taxon pitch range.
* Jitter (local, %) from the mean absolute period difference.
* Shimmer (local, %) from the mean absolute amplitude difference.
* HNR (dB) from the harmonic-to-noise ratio of the autocorrelation.
* `F1–F3` from LPC formant tracking.

Implementation: `extract_praat_features` and `export_praat_textgrid` in
`bioacoustics/praat.py`. The TextGrid export is a standard `ooTextFile`
IntervalTier and can be read back with **File → Import Annotations**.

* Boersma, P., & Weenink, D. (2024). *Praat: doing phonetics by computer* [Computer program].
* Jadoul, Y., Thompson, B., & de Boer, B. (2018). Introducing Parselmouth: A Python interface to the Praat software. *Journal of Phonetics*, 71, 94–100.

## 8. Ecological soundscape indices

The spectrogram is a Hann-windowed STFT with magnitude `A(f, t)`. Let `I(f, t)`
be the magnitude in band `f`, and let `N` be the number of frequency bins.

**Acoustic Complexity Index** (relative change of adjacent bins):

```
ACI = Σ_t Σ_f | I(f, t) - I(f, t+1) | / Σ_f I(f, t)
```

**Acoustic Diversity Index** (Shannon entropy over 1 kHz bands, relative
energy above a threshold):

```
H' = - Σ p_i * ln(p_i),        ADI = H' / ln(N_bands)
```

**Acoustic Evenness Index** (Gini evenness of the same band proportions):

```
AEI = Gini(p_1 ... p_N)
```

**Bioacoustic Index** (area under mean band power between 2 kHz and `f_high`).

**Normalised Difference Soundscape Index**:

```
NDSI = (P_bio - P_anthro) / (P_bio + P_anthro)      [-1, +1]
```

with `P_bio` the power in 2 kHz–`f_high` and `P_anthro` the power in
`f_low`–2 kHz.

Implementation: `acoustic_complexity_index`, `acoustic_diversity_index`,
`acoustic_evenness_index`, `bioacoustic_index`,
`normalized_difference_soundscape_index` and `compute_indices` in
`bioacoustics/indices.py`.

* Pieretti, N., Farina, A., & Morri, D. (2011). A new methodology to infer the singing activity of an avian community: the Acoustic Complexity Index (ACI). *Ecological Indicators*, 11(3), 868–873.
* Pijanowski, B. C., Villanueva-Rivera, L. J., Dumyahn, S. L., Farina, A., Krause, B. L., Napoletano, B. M., Gage, S. H., & Pieretti, N. (2011). Soundscape ecology: the science of sound in the landscape. *BioScience*, 61(3), 203–216.
* Boelman, N. T., Asner, G. P., Hart, P. J., & Martin, R. E. (2007). Multi-trophic invasion resistance in Hawaii: bioacoustics, field surveys, and airborne remote sensing. *Ecological Applications*, 17(8), 2137–2144.
* Kasten, E. P., Gage, S. H., Fox, J., & Joo, W. (2012). The remote environmental assessment laboratory's acoustic library. *Ecological Informatics*, 8, 12–24.

## 9. Active learning, splits and reproducibility

Verified annotations are split by **file group**, not by crop, so a recording
never appears in both training and evaluation (`file-grouped split`). Splits are
deterministic for a given `seed`; the seed is stored with the run.

The few-shot probe compares L2-normalised embeddings `z` with class prototypes

```
c_k = mean(z_i : y_i = k),        ŷ = argmax_k  cos(z, c_k)
```

PyTorch CNNs (`ResNet-18/50`, `ConvNeXt-Tiny`, `EfficientNet-B0`,
`MobileNetV3`) are trained on spectrogram crops with the same split. Metrics
are macro-F1, per-class F1, accuracy and the confusion matrix (PR-AUC for the
probe).

Every export and checkpoint writes `run_manifest.json` with the app version,
Git revision when available, UTC time, native sample rate, audio SHA-256, DSP
and detector settings, calibration, model hash and seed. The manifest hash makes
a figure or table traceable to the exact input and parameters.

Implementation: `bioacoustics/learning.py`, `bioacoustics/dataset.py`,
`bioacoustics/models.py`, and `bioacoustics/manifest.py`.

* Snell, J., Swersky, K., & Zemel, R. (2017). Prototypical networks for few-shot learning. *Advances in Neural Information Processing Systems*, 30.
* Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 1–21.
* He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*, 770–778.
* Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *CVPR*, 11976–11986.
* Tan, M., & Le, Q. V. (2019). EfficientNet: rethinking model scaling for convolutional neural networks. *ICML*, 6105–6114.
