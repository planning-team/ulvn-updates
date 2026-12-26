"""Inference wrappers for ViNT, NoMaD, and FlowNav local navigation models."""

from .vint_nomad import (
    BaseInferenceTrainer,
    InferenceFlowNavTrainer,
    InferenceNoMaDTrainer,
    InferenceViNTTrainer,
)

MODEL_REGISTRY = {
    "nomad": InferenceNoMaDTrainer,
    "vint": InferenceViNTTrainer,
    "flownav": InferenceFlowNavTrainer,
}

__all__ = [
    "BaseInferenceTrainer",
    "InferenceFlowNavTrainer",
    "InferenceNoMaDTrainer",
    "InferenceViNTTrainer",
    "MODEL_REGISTRY",
]
