"""Multi-Taxa Bioacoustics Suite core package (Birds, Marine Mammals, Wildlife)."""

__version__ = "1.2.0"

from .config import (
    ACOUSTIC_MODEL_PATH,
    BEHAVIOR_CLASSES,
    BEHAVIOR_MODEL_PATH,
    DEFAULT_VISION_MODEL,
    ETHOGRAM_MAP,
    SEQUENCE_LENGTH,
    discover_vocal_classes,
    get_device,
    get_model_path_for_taxon,
)
from .taxa import TAXA_PROFILES, TaxonProfile, get_taxon_profile

__all__ = [
    "ACOUSTIC_MODEL_PATH",
    "BEHAVIOR_CLASSES",
    "BEHAVIOR_MODEL_PATH",
    "DEFAULT_VISION_MODEL",
    "ETHOGRAM_MAP",
    "SEQUENCE_LENGTH",
    "TAXA_PROFILES",
    "TaxonProfile",
    "discover_vocal_classes",
    "get_device",
    "get_model_path_for_taxon",
    "get_taxon_profile",
]
