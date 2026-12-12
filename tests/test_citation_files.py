"""Validate citation metadata, the BibTeX library and the academic docs."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_BIB_KEYS = {
    "wiggins2007harp",
    "wiggins2010triton",
    "gillespie2008pamguard",
    "gillespie2009pamguard",
    "ravenpro",
    "aplose",
    "praat",
    "jadoul2018parselmouth",
    "kandia2006tkeo",
    "helble2012gpl",
    "pieretti2011aci",
    "villanuevarivera2011adi",
    "boelman2007bio",
    "kasten2012ndsi",
    "sayigh2016watkins",
    "he2016resnet",
    "liu2022convnext",
    "tan2019efficientnet",
    "howard2019mobilenetv3",
    "zhang2022bytetrack",
    "paszke2019pytorch",
    "mcfee2015librosa",
    "bioacoustics_suite_v1_2",
}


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
            char = text[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    break
            index += 1
        assert depth == 0, f"Unbalanced braces in BibTeX entry near offset {cursor}"
        body = text[open_index + 1:index]
        key = body.split(",", 1)[0].strip()
        entries.append((key, body))
        cursor = text.find("@", index + 1)
    return entries


def test_references_bib_is_balanced_and_complete():
    text = (ROOT / "docs" / "REFERENCES.bib").read_text(encoding="utf-8")
    entries = _bib_entries(text)
    keys = [key for key, _body in entries]
    assert len(keys) == len(set(keys)), "BibTeX keys must be unique"
    assert EXPECTED_BIB_KEYS <= set(keys)
    for key, body in entries:
        assert "title" in body, f"{key} has no title field"
    assert "@inproceedings{gillespie2008pamguard" in text
    assert "10.1121/1.3508074" in text
    assert "10.1016/j.apacoust.2006.05.007" in text


def test_citation_cff_is_valid_yaml_and_complete():
    data = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert data["cff-version"] == "1.2.0"
    assert data["version"] == "1.2.0"
    assert data["type"] == "software"
    assert data["license"] == "MIT"
    assert data["repository-code"].endswith("Bioacoustics-Suite")
    assert data["authors"]
    assert data["keywords"] and "bioacoustics" in data["keywords"]
    assert data["date-released"]
    references = data["references"]
    assert isinstance(references, list) and len(references) >= 6
    titles = " ".join(item.get("title", "") for item in references).lower()
    for needle in ("praat", "parselmouth", "pamguard", "triton", "raven", "pytorch"):
        assert needle in titles, f"CITATION.cff references are missing {needle}"
    for item in references:
        assert item.get("type") in {"software", "article", "book", "conference-paper", "dataset"}


def test_methods_document_cites_verified_keys():
    methods = (ROOT / "docs" / "METHODS.md").read_text(encoding="utf-8")
    for key in (
        "wiggins2007harp",
        "wiggins2010triton",
        "gillespie2008pamguard",
        "gillespie2009pamguard",
        "kandia2006tkeo",
        "helble2012gpl",
        "pieretti2011aci",
        "villanuevarivera2011adi",
        "boelman2007bio",
        "kasten2012ndsi",
        "praat",
        "jadoul2018parselmouth",
        "sayigh2016watkins",
        "paszke2019pytorch",
    ):
        assert f"`{key}`" in methods, f"METHODS.md does not cite {key}"
    assert "sr=None" in methods
    assert "dB re 1 µPa" in methods
    assert "<= 12 ms" in methods


def test_academic_and_oss_documents_exist_and_are_linked():
    expected = [
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "docs/METHODS.md",
        "docs/REPRODUCIBILITY.md",
        "docs/REFERENCES.bib",
        ".github/ISSUE_TEMPLATE/bug_report.md",
        ".github/ISSUE_TEMPLATE/feature_request.md",
        "frontend/src/workbench/citations.js",
    ]
    for relative in expected:
        assert (ROOT / relative).is_file(), f"Missing {relative}"

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for link in (
        "docs/METHODS.md",
        "docs/REPRODUCIBILITY.md",
        "docs/REFERENCES.bib",
        "CHANGELOG.md",
    ):
        assert link in readme
    assert "How to Cite" in readme
    assert "## References & Acknowledgements" in readme
    assert "hero_workbench.png" not in readme
    assert "Tests-48_Passing" not in readme
    assert "](#-" not in readme
    assert "PipelineTab" not in readme
    assert "Tutorial & Field Guide" not in readme

    citations = (ROOT / "frontend/src/workbench/citations.js").read_text(encoding="utf-8")
    assert "PROJECT_BIBTEX" in citations
    assert "bioacoustics_suite_v1_2" in citations


def test_changelog_follows_keep_a_changelog():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert changelog.startswith("# Changelog")
    assert "## [1.2.0]" in changelog
    assert "## [1.1.0]" in changelog
    assert "## [1.0.0]" in changelog
    assert "### Added" in changelog and "### Changed" in changelog
