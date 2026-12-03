"""Checkpoint I/O using tensor-only deserialization and atomic writes."""

import os
from pathlib import Path
import uuid

import torch


def save_checkpoint(checkpoint, path):
    """Replace a checkpoint only after its new contents have been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    created = False
    try:
        with temporary_path.open("xb") as handle:
            created = True
            torch.save(checkpoint, handle)
        os.replace(temporary_path, path)
    finally:
        if created:
            temporary_path.unlink(missing_ok=True)


def load_checkpoint(path, map_location="cpu"):
    """Load a workflow checkpoint without allowing arbitrary pickle objects."""
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("A checkpoint must contain a dictionary.")
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint has no model_state_dict (or state_dict).")
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()):
        raise ValueError("Model state must contain named tensors.")
    checkpoint.setdefault("model_state_dict", state)
    checkpoint.setdefault("state_dict", state)
    return checkpoint
