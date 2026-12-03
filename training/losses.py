"""Loss functions for models that return one binary logit per image."""

import torch
from torch import nn
from torch.nn import functional as F


class SmoothBCELoss(nn.Module):
    """Binary cross entropy, with targets optionally smoothed toward 0.5."""

    def __init__(self, smoothing=0.05):
        super().__init__()
        self.smoothing = float(smoothing)
        if not 0.0 <= self.smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1).")

    def forward(self, logits, targets):
        logits = logits.reshape(-1)
        targets = targets.to(device=logits.device, dtype=logits.dtype).reshape(-1)
        if logits.shape != targets.shape:
            raise ValueError("The model must return one logit per image.")
        if not torch.isfinite(targets).all() or not ((targets == 0) | (targets == 1)).all():
            raise ValueError("Labels must be binary: real=0, fake=1.")
        smoothed = targets * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy_with_logits(logits, smoothed)
