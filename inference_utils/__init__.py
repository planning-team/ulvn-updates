"""Inference wrappers for ViNT, NoMaD, FlowNav, and LoGoNav local navigation models."""

from .vint_nomad import (
    BaseInferenceTrainer,
    InferenceFlowNavTrainer,
    InferenceLoGoNavTrainer,
    InferenceNoMaDTrainer,
    InferenceViNTTrainer,
)

MODEL_REGISTRY = {
    "nomad": InferenceNoMaDTrainer,
    "vint": InferenceViNTTrainer,
    "flownav": InferenceFlowNavTrainer,
    "logonav": InferenceLoGoNavTrainer,
}

__all__ = [
    "BaseInferenceTrainer",
    "InferenceFlowNavTrainer",
    "InferenceLoGoNavTrainer",
    "InferenceNoMaDTrainer",
    "InferenceViNTTrainer",
    "MODEL_REGISTRY",
]
