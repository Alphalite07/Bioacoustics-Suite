"""Optional behavior-model interfaces kept compatible with the core dataset APIs."""

from ..dataset import load_behavior_sequences, train_behavior_model
from ..models import (
    BehaviorLSTM,
    predict_behavior_timeline,
)

__all__ = [
    "BehaviorLSTM",
    "load_behavior_sequences",
    "predict_behavior_timeline",
    "train_behavior_model",
]
