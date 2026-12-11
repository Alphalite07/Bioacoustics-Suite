"""Extensible Triton-style Remora plugin registry."""

from __future__ import annotations

from typing import Callable

_REGISTRY: dict[str, Callable] = {}


def register_remora(name: str, factory: Callable) -> Callable:
    _REGISTRY[name] = factory
    return factory


def get_remora(name: str) -> Callable:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown Remora: {name}")
    return _REGISTRY[name]


def list_remoras() -> list[str]:
    return sorted(_REGISTRY)


register_remora("logger", lambda: __import__("bioacoustics.remoras.logger", fromlist=["*"]))
register_remora("soundscape", lambda: __import__("bioacoustics.remoras.soundscape", fromlist=["*"]))
register_remora("detectors", lambda: __import__("bioacoustics.remoras.detectors", fromlist=["*"]))
register_remora("ai_lab", lambda: None)
register_remora("aplose", lambda: None)
register_remora("sentinel", lambda: None)
