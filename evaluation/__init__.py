"""Evaluation utilities for binary image detection (real=0, fake=1)."""

from .evaluator import evaluate_model
from .metrics import compute_all_metrics

__all__ = ["evaluate_model", "compute_all_metrics"]
