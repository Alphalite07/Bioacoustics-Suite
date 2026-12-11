"""Compatibility exports for the optional multimodal vision module."""

from .multimodal.vision import (
    analyze_video_kinematics,
    correlate_audio_and_kinematics,
    list_available_vision_models,
    summarize_spatial_trajectory,
)

__all__ = [
    "analyze_video_kinematics",
    "correlate_audio_and_kinematics",
    "list_available_vision_models",
    "summarize_spatial_trajectory",
]
