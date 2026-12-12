# Contributing to Bioacoustics Suite

Thanks for helping. This guide covers setup, the checks every change must pass,
and the two extension points contributors use most: detectors and workbench
presets.

## Before you start

- Target Python 3.11+ and Node.js 20+.
- Keep scientific defaults backward compatible. If you change a threshold, band
  rule or window, record it in `docs/METHODS.md` and the changelog.
- Do not add model weights or large audio to the repository. Tests must run
  offline.

## Development setup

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

Run the app from source:

```bash
biosuite serve --open
```

## Checks before you open a pull request

```bash
python -m pytest -q
npm --prefix frontend run build
```

CI runs the same two commands, and it builds the frontend before pytest because
a fresh clone has no `frontend/dist`. Add or update a test with every behaviour
change. Keep the suite offline.

If you edit `CITATION.cff`, `docs/REFERENCES.bib` or `docs/METHODS.md`, run:

```bash
python -m pytest tests/test_citation_files.py -q
```

## Add a detector

1. Put the pure signal-processing function in `bioacoustics/dolphin.py`,
   `bioacoustics/pam_suite.py` or `bioacoustics/triton_features.py`. It must
   take a numpy array and a sample rate, and must not touch the network.
2. Return plain dicts and lists, never numpy arrays. JSON must round-trip.
3. Expose it through `bioacoustics/api.py`. Add a request model with validated
   fields and clamp every bound to the recording duration and Nyquist limit.
4. Record the settings in the run manifest via `detector_parameters`.
5. Add a pytest case in `tests/` using synthetic audio and one expected value.
6. Document the equation, units and default parameters in `docs/METHODS.md`,
   and add the citation to `docs/REFERENCES.bib`.

## Add or change a workbench preset

1. Add the layout component in `frontend/src/workbench/workspaces.jsx` and the
   state it needs in `frontend/src/workbench/Workbench.jsx`.
2. Register the preset in `PRESETS` in `Workbench.jsx` and add its route in the
   `<main>` block.
3. All detection, measurement and export work must stay in the Python backend.
   The browser only rasterizes spectra, draws overlays and plays audio.
4. Support both themes. Use `wb.palette` for colours; do not hard-code theme
   colours.
5. Rebuild the frontend and include a screenshot in the pull request when the
   layout changes.

## Code style

- Python: type hints on public functions, `from __future__ import annotations`,
  no wildcard imports. Keep functions small and testable.
- JavaScript: functional components, hooks, no new runtime dependencies without
  a reason.
- Never commit credentials, absolute local paths, `runs/`, `models/` weights or
  audio data. `.gitignore` covers the generated folders.

## Commit messages

Use Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`). One
logical change per commit. Say why the change is needed in the body.

Commits must not carry AI attribution trailers. Do not add `Co-Authored-By`
lines for tools, "Generated with" lines or robot emoji. The author and
committer are the repository owner only.

## Reporting bugs

Use the issue template in `.github/ISSUE_TEMPLATE/bug_report.md`. Include:

- version and commit (top bar `v1.2`, `CITATION.cff`, or `git rev-parse HEAD`),
- operating system, Python and Node versions,
- the smallest audio file that reproduces the problem,
- the exact settings and the error text or console log.

## References

Every scientific claim must point to an entry in `docs/REFERENCES.bib`. Do not
invent DOIs. If you cannot verify a source, cite the software URL instead.
