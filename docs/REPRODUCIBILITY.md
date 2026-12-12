# Reproducibility Guide (Bioacoustics Suite v1.2)

This guide lets a thesis examiner or reviewer rebuild every figure, table and
metric from a clean clone. Commands use bash syntax; on Windows run them in Git
Bash or adjust the paths for PowerShell.

Tests and benchmarks run fully offline. No model weights are downloaded.

---

## 1. Environment setup

### From source

```bash
git clone https://github.com/Alphalite07/Bioacoustics-Suite.git
cd Bioacoustics-Suite
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
npm --prefix frontend ci
npm --prefix frontend run build
```

Check the install:

```bash
biosuite --help
python -m pytest -q
```

For a full check, run both suites:

```bash
python -m pytest -q
npm --prefix frontend run build
```

The CI workflow `.github/workflows/ci.yml` runs the frontend build before
pytest, because a fresh clone has no `frontend/dist`.

### Docker

```bash
docker compose up --build
```

The service binds to `127.0.0.1` and has no authentication. Do not expose it
to a public network.

### Record the software version

```bash
git rev-parse HEAD                         # commit used for the thesis
.venv/bin/python -c "import bioacoustics; print(bioacoustics.__version__)"
```

`biosuite` is version `1.2.0` (tag `v1.2`). Cite it with the entry in
`docs/REFERENCES.bib` key `bioacoustics_suite_v1_2`.

---

## 2. Synthetic SNR benchmark

The synthetic benchmark builds deterministic 96 kHz scenes (clicks, a buzz and
a whistle) over 1/f² ocean noise with sporadic broadband transients, then runs
the detectors at several SNR levels.

```bash
biosuite benchmark --output-dir benchmarks
```

Outputs:

| File | Content |
| :--- | :--- |
| `benchmarks/results.json` | Machine-readable metrics per SNR |
| `benchmarks/results.md` | Markdown table for the thesis appendix |
| `benchmarks/results.tex` | LaTeX table, ready for `\input` |
| `benchmarks/snr_degradation.png` | Precision/recall curve |
| `benchmarks/*.run_manifest.json` | Version, git revision, UTC time, seed, settings |

Default seed is `42`; scenes are 3 s. The run manifest lets you confirm that
the table came from this exact code revision.

---

## 3. Physical validation proof

The proof re-derives known answers from synthetic signals. It runs offline and
takes about ten seconds, mostly for the 6 × 30 s deployment timing check.

```bash
biosuite validate --output-dir benchmarks
```

| File | Content |
| :--- | :--- |
| `benchmarks/validation_proof.json` | Every measurement, error, tolerance and verdict |
| `benchmarks/validation_proof.md` | Table for the appendix |
| `benchmarks/validation_proof.tex` | LaTeX table (`booktabs`) ready for `\\input` |

A run where any error exceeds its tolerance exits with a failing status and
`"all_passed": false` in the JSON. Tolerances: 0.05 dB (SPL), 50 Hz (peak
frequency), 2.0° (bearing), 1.0 ms (inter-click interval), 1.0 Hz (F0).

The real-time factor is `audio seconds / wall-clock seconds` for a six-file,
96 kHz, 30 s deployment. Peak memory is `tracemalloc`'s peak traced allocation.
Compare runs on the same machine only: tracing, CPU model and library versions
change both numbers.

---

## 4. Public recordings for real-data validation

Real recordings are not redistributed. Download them from the provider, then
point `biosuite validate --real-dir` at the folder.

### Watkins Marine Mammal Sound Database

Provider: Woods Hole Oceanographic Institution and New Bedford Whaling Museum
(`https://www.whalingmuseum.org/`). Cite Sayigh et al. (2016),
doi:10.1121/2.0000358, and keep the required academic, non-commercial
attribution "Watkins Marine Mammal Sound Database / New Bedford Whaling Museum".

1. Open `https://cis.whoi.edu/science/B/whalesounds/index.cfm`.
2. Choose a species and use its download links to save the WAV files.
3. The site does not publish stable per-file URLs, so save the files by hand
   into `data/real/`. Record the species and the date you downloaded them.

### NOAA SanctSound (NCEI)

Provider: NOAA Office of National Marine Sanctuaries and U.S. Navy, archived by
NOAA NCEI. Cite the dataset: doi:10.25921/saca-sp25.

The public Google Cloud Storage bucket is `gs://noaa-passive-bioacoustic`.
Browse it or copy one deployment folder:

```bash
# List the SanctSound audio tree
curl -s "https://storage.googleapis.com/storage/v1/b/noaa-passive-bioacoustic/o?prefix=sanctsound/audio/&delimiter=/" | head -c 4000

# Copy one deployment (swap the site and deployment IDs for your own)
gsutil -m cp -r "gs://noaa-passive-bioacoustic/sanctsound/audio/fk01/sanctsound_fk01_01" data/real/fk01
```

Equivalent HTTPS download of a single object:

```bash
curl -L -o data/real/sample.wav \
  "https://storage.googleapis.com/noaa-passive-bioacoustic/sanctsound/audio/fk01/sanctsound_fk01_01/<file>.wav"
```

You can also request files with the NCEI Passive Acoustic Data map
(`https://www.ncei.noaa.gov/maps/passive-acoustic-data/`). The project-level
collection DOI is doi:10.25921/PF0H-SQ72.

SanctSound deployments record at 48 kHz or lower; they are useful for detector
and index behaviour but do not exercise the ultrasonic band. Use a 96–192 kHz
hydrophone recording (or the built-in Triton/PAMGuard presets) for Nyquist
checks.

---

## 5. Run the real-data validation

```bash
biosuite validate \
  --output-dir benchmarks \
  --real-dir data/real \
  --max-seconds 60
```

Outputs:

| File | Content |
| :--- | :--- |
| `benchmarks/real_validation.md` | Detections, indices, physical sanity checks |
| `benchmarks/real_validation.tex` | LaTeX tables |
| `benchmarks/real_spectrogram_*.png` | 300 DPI native-rate spectrograms with click and whistle overlays |
| `benchmarks/run_manifest.json` | SHA-256, sample rate and duration of every input |

With human Raven Pro selections, add the ground-truth folder:

```bash
biosuite validate --output-dir benchmarks/real --real-dir data/real --gt-dir data/raven
```

Selection tables must use the standard Raven Pro tab-delimited columns, and the
`Begin File` value must match the recording file name. Scores are IoU-matched
with a 0.1 threshold and reported as precision, recall, F1 and false
positives per analyzed hour. State which files and which threshold produced a
published number.

Check the hashes before you quote a table:

```bash
python -c "import json,pathlib;m=json.loads(pathlib.Path('benchmarks/run_manifest.json').read_text());print([f['sha256'][:16] for f in m['files']])"
```

---

## 6. Real-world dataset evaluation

Use real recordings plus a human-made Raven Pro selection table as ground
truth. Download the recordings as described in section 4; they are not
redistributed with this repository. This path runs the synthetic-style benchmark
harness, while `biosuite validate --real-dir` (section 5) runs the full workbench
pipeline and writes diagnostic figures.

```bash
biosuite benchmark \
  --mode real \
  --input-dir /data/watkins_subset \
  --ground-truth /data/watkins_subset/raven_selections.txt \
  --output-dir benchmarks/real
```

`--ground-truth` accepts the standard Raven Pro tab-delimited format
(`Begin Time (s)`, `End Time (s)`, `Low Freq (Hz)`, `High Freq (Hz)`,
`Annotation`). Selections with `Begin File` are matched to the recording of the
same name.

Report the detector settings, sample rate, file hashes and seed from the run
manifest. Do not compare synthetic and field numbers; state which mode produced
each table.

---

## 7. Verify the Thesis Export Bundle

1. Open the workbench and load a project or a single recording.
2. Choose **File → Export Thesis Bundle (.zip)** (or **Project → Export Thesis
   Bundle** for a deployment).
3. Unzip it and inspect:

```bash
unzip -o thesis_bundle.zip -d thesis_bundle
find thesis_bundle -maxdepth 2 -type f | sort
```

The bundle contains the figures (300 DPI PNG/SVG), the Raven `.txt` and Praat
`.TextGrid` tables, CSV tables, `summary.tex`, and `run_manifest.json`.

Verify the manifest:

```bash
python - <<'PY'
import json, pathlib, hashlib
manifest = json.loads(pathlib.Path("thesis_bundle/run_manifest.json").read_text())
print(manifest["app_version"], manifest["created_at_utc"], manifest["git_commit"])
for audio in manifest["extra"].get("audio_files", []):
    print(audio["filepath"], audio["sha256"][:16], audio["sample_rate"])
PY
```

Recompute a file hash and compare it with the manifest entry:

```bash
sha256sum /data/recording.wav
```

If the hashes differ, the audio changed since export. Re-export instead of
reusing the old figures.

---

## 8. Reproducing a specific thesis figure

1. Note the figure number, the `run_manifest.json` hash and the git revision.
2. Check out that revision: `git checkout <revision>`.
3. Rebuild the frontend: `npm --prefix frontend run build`.
4. Start the app: `biosuite serve --open`.
5. Load the same audio and apply the settings recorded in
   `detector_parameters` and `dsp_parameters`.
6. Export the canvas at 300 DPI.

Each export writes a fresh manifest and an `X-Run-Manifest-URL` header, so the
new figure is traceable in the same way.

---

## 9. Determinism notes

- Detectors use fixed thresholds from the UI or API; no random state.
- CNN training is seeded (`seed` field, default 42) and split by file group, so
  a recording never appears in both training and evaluation.
- The few-shot probe is deterministic after the embedding pass.
- Benchmark scenes use a fixed seed and fixed synthesis code.
- Filesystem ordering is sorted before hashing or indexing.

Small floating-point differences can appear across CPU, CUDA and library
versions. Report the platform, Python version and `torch` version with the
results.

---

## 10. References

All scientific references are in `docs/REFERENCES.bib`. The mathematical
definitions are in `docs/METHODS.md`. Software citation metadata is in
`CITATION.cff`.
