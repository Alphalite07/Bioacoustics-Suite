from __future__ import annotations

import csv
import io
import json
import xml.etree.ElementTree as ET
from typing import Iterable


def export_raven_table(events: Iterable[dict]) -> str:
    output = io.StringIO()
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(["Selection", "View", "Channel", "Begin Time (s)", "End Time (s)",
                     "Low Freq (Hz)", "High Freq (Hz)", "Species", "Call Type", "Notes"])
    for index, event in enumerate(events, 1):
        writer.writerow([index, "LTSA/Spectrogram", 1, event.get("start_sec", 0),
                         event.get("end_sec", 0), event.get("min_hz", ""), event.get("max_hz", ""),
                         event.get("species_or_source", ""), event.get("call_type", ""),
                         event.get("notes", "")])
    return output.getvalue()


def export_tethys(events: Iterable[dict]) -> str:
    root = ET.Element("TethysAcousticEvents")
    for event in events:
        item = ET.SubElement(root, "Event")
        for key in ("species_or_source", "call_type", "start_sec", "end_sec", "min_hz", "max_hz", "notes"):
            ET.SubElement(item, key).text = str(event.get(key, ""))
    return ET.tostring(root, encoding="unicode", xml_declaration=True)
