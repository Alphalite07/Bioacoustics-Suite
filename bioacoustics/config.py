"""Shared configuration constants, dynamic class discovery, and hardware helpers."""

from __future__ import annotations

import os
import sys
import torch

from .taxa import TAXA_PROFILES, get_taxon_profile


def get_resource_path(rel_path: str) -> str:
    """Resolve bundled read-only assets cleanly in both source and PyInstaller frozen .exe mode."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, rel_path)

BEHAVIOR_CLASSES = ["stand", "walk", "sit", "roll"]
BEHAVIOR_CLASS_MAP = {name: idx for idx, name in enumerate(BEHAVIOR_CLASSES)}

ETHOGRAM_MAP = {
    0: "STATIONARY / UPRIGHT",
    1: "LOCOMOTION / TRANSIT",
    2: "PERCHED / CROUCHED",
    3: "RESTING / PRONE",
}

ETHOGRAM_BADGES = {
    0: "UPRIGHT",
    1: "TRANSIT",
    2: "PERCHED",
    3: "RESTING",
}

MODELS_DIR = "models"
ACOUSTIC_MODEL_PATH = os.path.join(MODELS_DIR, "bioacoustics_classifier.pth")
BEHAVIOR_MODEL_PATH = os.path.join(MODELS_DIR, "behavior_lstm.pth")
DEFAULT_VISION_MODEL = "yolov8n.pt"

SEQUENCE_LENGTH = 30
DEFAULT_SAMPLE_RATE = 22050


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model_path_for_taxon(taxon_id: str = "universal") -> str:
    """Resolve the classifier checkpoint path for a given taxon."""
    tid = get_taxon_profile(taxon_id).id
    if tid == "universal":
        return ACOUSTIC_MODEL_PATH
    taxon_path = os.path.join(MODELS_DIR, f"acoustic_{tid}.pth")
    if os.path.exists(taxon_path):
        return taxon_path
    return taxon_path


def discover_vocal_classes(
    raw_images_dir: str = "raw_images",
    raw_audio_dir: str = "raw_audio",
    taxon_id: str = "universal",
) -> list[str]:
    """
    Discover user-created vocalization class folders dynamically.

    Supports both flat `<dir>/<class>/` and taxon-scoped `<dir>/<taxon>/<class>/`.
    Returns an empty list if no classes have been created yet.
    """
    profile = get_taxon_profile(taxon_id)
    discovered: set[str] = set()

    for root_dir in (raw_images_dir, raw_audio_dir):
        if not os.path.exists(root_dir):
            continue
        for entry in sorted(os.listdir(root_dir)):
            full = os.path.join(root_dir, entry)
            if not os.path.isdir(full):
                continue
            subdirs = [
                d for d in sorted(os.listdir(full)) if os.path.isdir(os.path.join(full, d))
            ]
            if subdirs:
                if profile.id == "universal" or entry.lower() == profile.id:
                    for sub in subdirs:
                        discovered.add(sub.lower())
            else:
                if profile.id == "universal" or entry.lower() in profile.suggested_classes or entry.lower() not in TAXA_PROFILES:
                    if entry.lower() not in TAXA_PROFILES:
                        discovered.add(entry.lower())

    return sorted(discovered)
