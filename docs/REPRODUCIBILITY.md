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

## 3. Real-world dataset evaluation

Use real recordings plus a human-made Raven Pro selection table as ground
truth. The Watkins Marine Mammal Sound Database (Sayigh et al., 2016) and DCLDE
workshop datasets are suitable public sources. Download them yourself; they are
not redistributed with this repository.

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

## 4. Verify the Thesis Export Bundle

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

## 5. Reproducing a specific thesis figure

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

## 6. Determinism notes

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

## 7. References

All scientific references are in `docs/REFERENCES.bib`. The mathematical
definitions are in `docs/METHODS.md`. Software citation metadata is in
`CITATION.cff`.
