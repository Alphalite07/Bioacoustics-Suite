"""Import Raven Pro selection tables and Praat TextGrids into one annotation schema.

Both parsers return a list of dicts with the same keys so the API and the
workbench can treat imported boxes identically:

    filename, start_sec, end_sec, min_hz, max_hz, label, confidence, status

Times are seconds from the start of the recording. Frequencies are Hz and are
0 when the source format has no frequency axis (Praat interval tiers).
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any, Optional

_UNIFIED_KEYS = (
    "filename",
    "start_sec",
    "end_sec",
    "min_hz",
    "max_hz",
    "label",
    "confidence",
    "status",
)

_STATUSES = {"pending", "accepted", "rejected", "relabeled"}


def _as_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        number = float(text)
    except ValueError:
        return default
    if number != number or number in (float("inf"), float("-inf")):
        return default
    return number


def _entry(
    *,
    filename: str,
    start_sec: float,
    end_sec: float,
    min_hz: float,
    max_hz: float,
    label: str,
    confidence: Optional[float] = None,
    status: str = "pending",
) -> dict[str, Any]:
    clean_status = (status or "pending").strip().lower()
    if clean_status not in _STATUSES:
        clean_status = "pending"
    return {
        "filename": (filename or "").strip(),
        "start_sec": round(max(0.0, float(start_sec)), 6),
        "end_sec": round(max(0.0, float(end_sec)), 6),
        "min_hz": round(max(0.0, float(min_hz)), 3),
        "max_hz": round(max(0.0, float(max_hz)), 3),
        "label": (label or "unlabelled").strip() or "unlabelled",
        "confidence": confidence,
        "status": clean_status,
    }


def parse_raven_txt(text: str, default_filename: str = "") -> list[dict[str, Any]]:
    """Parse a Raven Pro tab-delimited selection table.

    Column names follow Raven 1.0 exports ("Begin Time (s)", "Low Freq (Hz)").
    Missing frequency columns fall back to the full band (0 Hz and 0 Hz, which
    the caller widens to Nyquist).
    """
    cleaned = text.lstrip("\ufeff")
    if not cleaned.strip():
        raise ValueError("Raven import file is empty.")
    reader = csv.DictReader(io.StringIO(cleaned), delimiter="\t")
    if not reader.fieldnames:
        raise ValueError("Raven import file has no header row.")
    rows: list[dict[str, Any]] = []
    for row in reader:
        if not row:
            continue
        values = {
            (key or "").strip(): value for key, value in row.items() if key is not None
        }
        start = _as_float(values.get("Begin Time (s)"), _as_float(values.get("Begin Time"), None))
        if start is None:
            continue
        end = _as_float(values.get("End Time (s)"), _as_float(values.get("End Time"), None))
        if end is None or end <= start:
            delta = _as_float(values.get("Delta Time (s)"), None)
            end = start + (delta if delta and delta > 0 else 0.05)
        low = _as_float(values.get("Low Freq (Hz)"), _as_float(values.get("Low Freq"), 0.0)) or 0.0
        high = _as_float(values.get("High Freq (Hz)"), _as_float(values.get("High Freq"), 0.0)) or 0.0
        label = (
            values.get("Annotation")
            or values.get("Species")
            or values.get("Call Type")
            or values.get("Notes")
            or "unlabelled"
        )
        filename = values.get("Begin File") or values.get("File") or default_filename
        confidence = _as_float(values.get("Confidence"), None)
        rows.append(
            _entry(
                filename=str(filename),
                start_sec=start,
                end_sec=end,
                min_hz=low,
                max_hz=max(high, low),
                label=str(label),
                confidence=confidence,
                status=str(values.get("Status") or "pending"),
            )
        )
    if not rows:
        raise ValueError("No valid Raven selections were found.")
    return rows


_TIER_RE = re.compile(r'^\s*class\s*=\s*"?(IntervalTier|TextTier)"?')
_NAME_RE = re.compile(r'^\s*name\s*=\s*"(.*)"\s*$')
_INTERVAL_RE = re.compile(r"^\s*intervals\s*\[\d+\]\s*:")
_XMIN_RE = re.compile(r"^\s*xmin\s*=\s*([-+0-9.eE]+)")
_XMAX_RE = re.compile(r"^\s*xmax\s*=\s*([-+0-9.eE]+)")
_TEXT_RE = re.compile(r'^\s*text\s*=\s*"(.*)"\s*$')


def parse_textgrid(text: str) -> list[dict[str, Any]]:
    """Parse Praat TextGrid interval tiers into label-only time intervals.

    TextGrids carry no frequency axis, so ``min_hz`` and ``max_hz`` are 0 and
    the caller widens them to the recording's Nyquist frequency. Empty
    intervals and point tiers are skipped.
    """
    if not text or "TextGrid" not in text:
        raise ValueError("This file is not a Praat TextGrid.")
    rows: list[dict[str, Any]] = []
    tier_name = ""
    in_interval_tier = False
    current: Optional[dict[str, Any]] = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        start = current.get("xmin")
        end = current.get("xmax")
        if start is not None and end is not None and end > start:
            label = (current.get("text") or "").strip()
            if label and label != "silence":
                rows.append(
                    _entry(
                        filename="",
                        start_sec=start,
                        end_sec=end,
                        min_hz=0.0,
                        max_hz=0.0,
                        label=label,
                    )
                )
        current = None

    for line in text.splitlines():
        tier_match = _TIER_RE.match(line)
        if tier_match:
            flush()
            in_interval_tier = tier_match.group(1) == "IntervalTier"
            continue
        name_match = _NAME_RE.match(line)
        if name_match:
            tier_name = name_match.group(1)
            continue
        if _INTERVAL_RE.match(line):
            flush()
            current = {"tier": tier_name}
            continue
        if current is None or not in_interval_tier:
            continue
        xmin_match = _XMIN_RE.match(line)
        if xmin_match:
            current["xmin"] = _as_float(xmin_match.group(1))
            continue
        xmax_match = _XMAX_RE.match(line)
        if xmax_match:
            current["xmax"] = _as_float(xmax_match.group(1))
            continue
        text_match = _TEXT_RE.match(line)
        if text_match:
            current["text"] = text_match.group(1)
    flush()
    if not rows:
        raise ValueError("No labelled TextGrid intervals were found.")
    return rows


def parse_annotations(kind: str, text: str) -> list[dict[str, Any]]:
    """Dispatch on ``"raven"`` or ``"textgrid"``."""
    key = (kind or "").strip().lower()
    if key == "raven":
        return parse_raven_txt(text)
    if key == "textgrid":
        return parse_textgrid(text)
    raise ValueError(f"Unsupported annotation import format: {kind}")
