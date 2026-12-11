# PAM benchmark results (synthetic_snr)

Detector: TKEO adaptive-MAD dolphin click detector

Synthetic scenes mix dolphin clicks, a buzz and a whistle with 1/f^2 ocean ambient noise and sporadic broadband transients. SNR is measured in-band (2 kHz to 0.45 fs), so low-SNR rows model snapping shrimp and flow noise. Use `biosuite benchmark --mode real` with Raven Pro ground truth for field claims.

| Condition | Precision | Recall | F1 | False positives/hour |
| --- | --- | --- | --- | --- |
| 20 dB | 1.0 | 1.0 | 1.0 | 0.0 |
| 10 dB | 0.947368 | 1.0 | 0.972973 | 1200.0 |
| 5 dB | 0.75 | 1.0 | 0.857143 | 7200.0 |
| 0 dB | 0.75 | 1.0 | 0.857143 | 7200.0 |
| -5 dB | 0.75 | 1.0 | 0.857143 | 7200.0 |
| -10 dB | 0.5 | 0.333333 | 0.4 | 7200.0 |
