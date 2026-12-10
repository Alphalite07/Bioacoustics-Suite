"""Taxon-specific acoustic, Praat, and temporal calibration profiles for birds, marine mammals, and wildlife."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TaxonProfile:
    id: str
    name: str
    group: str
    description: str
    suggested_classes: tuple[str, ...]
    fmin: int
    fmax: int
    n_mels: int
    highpass_hz: float
    silence_thresh_db: float
    min_length_sec: float
    praat_pitch_floor: float
    praat_pitch_ceiling: float
    praat_max_formant: float
    praat_window_length: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TAXA_PROFILES: dict[str, TaxonProfile] = {
    "universal": TaxonProfile(
        id="universal",
        name="Universal / Custom",
        group="All Taxa",
        description="User-defined classes across birds, marine mammals, and terrestrial bioacoustics.",
        suggested_classes=("clicks", "notes", "whistles", "calls", "songs"),
        fmin=20,
        fmax=16000,
        n_mels=128,
        highpass_hz=30.0,
        silence_thresh_db=25.0,
        min_length_sec=0.08,
        praat_pitch_floor=40.0,
        praat_pitch_ceiling=6000.0,
        praat_max_formant=6500.0,
        praat_window_length=0.025,
    ),
    "avian": TaxonProfile(
        id="avian",
        name="Avian (Songbirds, Raptors, Owls)",
        group="Birds",
        description="High temporal resolution for bird notes, trills, songs, alarms, and hoots (150 Hz – 14 kHz).",
        suggested_classes=("notes", "songs", "trills", "calls", "alarms", "hoots"),
        fmin=150,
        fmax=14000,
        n_mels=128,
        highpass_hz=180.0,
        silence_thresh_db=22.0,
        min_length_sec=0.04,
        praat_pitch_floor=150.0,
        praat_pitch_ceiling=8000.0,
        praat_max_formant=8000.0,
        praat_window_length=0.015,
    ),
    "marine_cetacean": TaxonProfile(
        id="marine_cetacean",
        name="Marine — Odontocetes (Dolphins, Orcas, Belugas)",
        group="Marine Mammals",
        description="Wideband hydrophone profile for echolocation clicks, whistles, and burst-pulses (up to Nyquist).",
        suggested_classes=("clicks", "whistles", "burst_pulses", "calls"),
        fmin=200,
        fmax=24000,
        n_mels=128,
        highpass_hz=200.0,
        silence_thresh_db=20.0,
        min_length_sec=0.03,
        praat_pitch_floor=200.0,
        praat_pitch_ceiling=12000.0,
        praat_max_formant=8000.0,
        praat_window_length=0.015,
    ),
    "marine_baleen": TaxonProfile(
        id="marine_baleen",
        name="Marine — Mysticetes (Baleen Whales)",
        group="Marine Mammals",
        description="Low-frequency / infrasonic profile for whale songs, moans, upcalls, and pulses (10 Hz – 4 kHz).",
        suggested_classes=("upcalls", "moans", "songs", "pulses"),
        fmin=10,
        fmax=4000,
        n_mels=128,
        highpass_hz=10.0,
        silence_thresh_db=22.0,
        min_length_sec=0.25,
        praat_pitch_floor=15.0,
        praat_pitch_ceiling=1500.0,
        praat_max_formant=3500.0,
        praat_window_length=0.05,
    ),
    "pinniped": TaxonProfile(
        id="pinniped",
        name="Marine — Pinnipeds (Seals & Sea Lions)",
        group="Marine Mammals",
        description="Amphibious acoustic profile for underwater trills, calls, roars, and pup vocalizations (40 Hz – 8 kHz).",
        suggested_classes=("trills", "calls", "roars", "pup_calls"),
        fmin=40,
        fmax=8000,
        n_mels=128,
        highpass_hz=40.0,
        silence_thresh_db=24.0,
        min_length_sec=0.12,
        praat_pitch_floor=40.0,
        praat_pitch_ceiling=3000.0,
        praat_max_formant=5000.0,
        praat_window_length=0.03,
    ),
    "terrestrial": TaxonProfile(
        id="terrestrial",
        name="Terrestrial Mammals",
        group="Terrestrial Wildlife",
        description="General terrestrial mammal vocalization bandwidth (40 Hz – 8 kHz).",
        suggested_classes=("calls", "notes", "pulses", "tonal"),
        fmin=40,
        fmax=8000,
        n_mels=128,
        highpass_hz=60.0,
        silence_thresh_db=25.0,
        min_length_sec=0.15,
        praat_pitch_floor=50.0,
        praat_pitch_ceiling=3000.0,
        praat_max_formant=5000.0,
        praat_window_length=0.03,
    ),
}


def get_taxon_profile(taxon_id: str | None = None) -> TaxonProfile:
    """Return a TaxonProfile by ID, falling back to universal."""
    if not taxon_id:
        return TAXA_PROFILES["universal"]
    return TAXA_PROFILES.get(taxon_id.lower().strip(), TAXA_PROFILES["universal"])
