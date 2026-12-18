"""Validation proof, real-data validation and citation integrity checks."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from bioacoustics.manifest import sha256_file
from bioacoustics.validation import (
    TOLERANCES,
    run_real_validation,
    run_validation_proof,
)

ROOT = Path(__file__).resolve().parents[1]
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")


def _write_tone(path: Path, *, sample_rate: int, frequency: float, seconds: float = 1.5) -> None:
    times = np.arange(int(sample_rate * seconds)) / float(sample_rate)
    rng = np.random.default_rng(4)
    y = (0.25 * np.sin(2.0 * np.pi * frequency * times) + rng.normal(0.0, 0.002, times.size)).astype(np.float32)
    sf.write(path, y, sample_rate, subtype="PCM_16")


def test_validation_proof_passes_every_tolerance(tmp_path):
    proof = run_validation_proof(str(tmp_path))

    assert proof["all_passed"] is True
    assert proof["tolerances"] == TOLERANCES
    assert len(proof["checks"]) == 6

    checks = {check["id"]: check for check in proof["checks"]}
    assert set(checks) == {
        "spl_calibration",
        "ultrasonic_nyquist",
        "tdoa_bearing",
        "click_timing",
        "praat_harmonic",
        "deployment_scalability",
    }
    for check in checks.values():
        assert check["passed"], f"{check['id']} failed: {check['rows']}"

    spl = checks["spl_calibration"]
    assert [row["expected"] for row in spl["rows"]] == [80.0, 100.0, 120.0]
    for row in spl["rows"]:
        assert abs(row["error"]) <= 0.05

    nyquist = checks["ultrasonic_nyquist"]
    for row in nyquist["rows"]:
        assert abs(row["error"]) <= 50.0
        assert row["sample_rate_read"] == row["sample_rate_written"]

    for row in checks["tdoa_bearing"]["rows"]:
        assert abs(row["error"]) <= 2.0

    for row in checks["click_timing"]["rows"]:
        assert row["measured"] is not None
        assert abs(row["error"]) <= 1.0

    assert abs(checks["praat_harmonic"]["rows"][0]["error"]) <= 1.0

    scalability = checks["deployment_scalability"]
    assert scalability["real_time_factor"] > 0
    assert scalability["peak_memory_mb"] > 0

    for name in ("validation_proof.json", "validation_proof.md", "validation_proof.tex"):
        assert (tmp_path / name).is_file(), f"missing {name}"

    markdown = (tmp_path / "validation_proof.md").read_text(encoding="utf-8")
    assert "| Check | Case | Expected | Measured | Error | Tolerance | Status |" in markdown
    assert "PASS" in markdown
    latex = (tmp_path / "validation_proof.tex").read_text(encoding="utf-8")
    assert "\\begin{tabular}" in latex and "\\label{tab:validation-proof}" in latex
    stored = json.loads((tmp_path / "validation_proof.json").read_text(encoding="utf-8"))
    assert stored["all_passed"] is True


def test_real_validation_writes_report_figure_and_manifest(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    _write_tone(real_dir / "rec_a.wav", sample_rate=96_000, frequency=12_000.0)
    _write_tone(real_dir / "rec_b.wav", sample_rate=48_000, frequency=4_000.0)
    (real_dir / "notes.txt").write_text("ignored", encoding="utf-8")

    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    header = "Begin File\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tAnnotation\n"
    (gt_dir / "selections.txt").write_text(
        header + "rec_a.wav\t0.100\t0.200\t1000\t20000\twhistle\n", encoding="utf-8"
    )

    output_dir = tmp_path / "out"
    report = run_real_validation(str(real_dir), str(output_dir), gt_dir=str(gt_dir), max_seconds=1.0)

    assert len(report["files"]) == 2
    for name in ("real_validation.md", "real_validation.tex", "run_manifest.json"):
        assert (output_dir / name).is_file(), f"missing {name}"

    figures = sorted(output_dir.glob("real_spectrogram_*.png"))
    assert len(figures) == 2
    assert figures[0].stat().st_size > 10_000

    manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "real_validation"
    hashes = {item["filename"]: item["sha256"] for item in manifest["files"]}
    assert set(hashes) == {"rec_a.wav", "rec_b.wav"}
    assert hashes["rec_a.wav"] == sha256_file(str(real_dir / "rec_a.wav"))

    markdown = (output_dir / "real_validation.md").read_text(encoding="utf-8")
    assert "## Per-file detections and physical sanity" in markdown
    assert "IoU-matched event scores" in markdown

    ground_truth = report["ground_truth"]
    assert ground_truth is not None
    assert 0.0 <= ground_truth["precision"] <= 1.0
    assert 0.0 <= ground_truth["recall"] <= 1.0
    assert 0.0 <= ground_truth["f1"] <= 1.0
    assert ground_truth["false_positives_per_hour"] >= 0.0

    for entry in report["files"]:
        assert entry["sha256"] and len(entry["sha256"]) == 64
        assert entry["index_bounds"]["passed"] is True
        assert entry["sample_rate"] in (48_000, 96_000)


def _bib_entries(text: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    cursor = text.find("@")
    while cursor >= 0:
        open_index = text.find("{", cursor)
        if open_index < 0:
            break
        depth = 0
        index = open_index
        while index < len(text):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    break
            index += 1
        assert depth == 0, f"unbalanced BibTeX braces near offset {cursor}"
        body = text[open_index + 1:index]
        entries.append((body.split(",", 1)[0].strip(), body))
        cursor = text.find("@", index + 1)
    return entries


def test_global_citation_integrity():
    bib_text = (ROOT / "docs" / "REFERENCES.bib").read_text(encoding="utf-8")
    entries = _bib_entries(bib_text)
    keys = [key for key, _ in entries]
    assert len(keys) == len(set(keys)), "duplicate BibTeX citekeys"

    dois: list[str] = []
    urls: list[str] = []
    for key, body in entries:
        for match in re.finditer(r"doi\s*=\s*\{([^}]+)\}", body):
            doi = match.group(1).strip()
            assert DOI_RE.match(doi), f"{key} has a malformed DOI: {doi}"
            dois.append(doi)
        urls.extend(match.group(1).strip() for match in re.finditer(r"url\s*=\s*\{([^}]+)\}", body))
    assert len(dois) == len(set(dois)), "duplicate DOI across entries"
    for url in urls:
        assert url.startswith("https://"), f"insecure URL: {url}"
    assert all(" " not in url for url in urls), "URL contains a space"

    required_dois = {
        "10.1109/UT.2007.370760",
        "10.1121/1.3508074",
        "10.1121/1.4808713",
        "10.1121/10.0042245",
        "10.1016/j.wocn.2018.07.001",
        "10.1109/ICASSP.1990.115702",
        "10.1016/j.apacoust.2006.05.007",
        "10.1121/1.3624821",
        "10.1121/1.3685790",
        "10.1016/j.ecolind.2010.11.005",
        "10.1007/s10980-011-9636-9",
        "10.1890/07-0004.1",
        "10.1016/j.ecoinf.2012.08.001",
        "10.1121/2.0000358",
        "10.25921/PF0H-SQ72",
        "10.25921/saca-sp25",
        "10.1109/CVPR.2016.90",
        "10.1109/CVPR52688.2022.01167",
        "10.1109/ICCV.2019.00140",
        "10.1007/978-3-031-20047-2_1",
        "10.48550/arXiv.1912.01703",
        "10.25080/Majora-7b98e3ed-003",
    }
    missing = required_dois - set(dois)
    assert not missing, f"missing verified DOIs: {sorted(missing)}"

    for expected in (
        "https://www.cetus.ucsd.edu/technologies_triton.html",
        "https://github.com/MarineBioAcousticsRC/Triton",
        "https://www.pamguard.org/",
        "https://www.ravensoundsoftware.com/",
        "https://github.com/Project-OSmOSE/APLOSE",
        "https://praat.org",
        "https://www.fon.hum.uva.nl/praat/",
        "https://cis.whoi.edu/science/B/whalesounds/index.cfm",
        "https://www.whalingmuseum.org/",
        "https://www.ncei.noaa.gov/maps/passive-acoustic-data/",
        "https://proceedings.mlr.press/v97/tan19a.html",
    ):
        assert expected in bib_text, f"missing verified URL {expected}"

    for stale in ("www.praat.org", "https://ravensoundsoftware.com/", "pamguard.org.uk"):
        assert stale not in bib_text, f"stale URL still present: {stale}"

    cff_text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    cff = yaml.safe_load(cff_text)
    assert cff["cff-version"] == "1.2.0"
    assert cff["version"] == "1.0.0"
    references = cff["references"]
    assert isinstance(references, list) and len(references) >= 20
    reference_dois = {item.get("doi") for item in references if item.get("doi")}
    assert required_dois <= reference_dois, f"CITATION.cff misses {sorted(required_dois - reference_dois)}"
    for item in references:
        assert item.get("title")
        assert item.get("type") in {"software", "article", "book", "conference-paper", "dataset"}

    methods = (ROOT / "docs" / "METHODS.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    citations = (ROOT / "frontend" / "src" / "workbench" / "citations.js").read_text(encoding="utf-8")
    for document in (methods, readme, citations):
        for stale in ("www.praat.org", "https://ravensoundsoftware.com/"):
            assert stale not in document, f"stale URL {stale} in a user-facing document"

    for key in ("kaiser1990tkeo", "roch2011whistle", "gillespie2026pamguard", "boersma1993f0"):
        assert f"`{key}`" in methods, f"METHODS.md does not cite {key}"
    for doi in ("10.1121/10.0042245", "10.1121/1.3624821", "10.25921/saca-sp25"):
        assert doi in citations, f"UI citations miss {doi}"
