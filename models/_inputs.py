"""Shared normalization adapter for image-domain frequency calculations."""

import torch
from torch import nn


class RGBInputAdapter(nn.Module):
    """Recover RGB from loader-normalized tensors before spectral analysis."""

    def __init__(self, input_normalized=True, normalize_mean=None, normalize_std=None):
        super().__init__()
        mean = torch.tensor(normalize_mean if normalize_mean is not None else [0.485, 0.456, 0.406])
        std = torch.tensor(normalize_std if normalize_std is not None else [0.229, 0.224, 0.225])
        if mean.numel() != 3 or std.numel() != 3 or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("RGB normalization requires three finite means and positive standard deviations.")
        self.input_normalized = bool(input_normalized)
        self.register_buffer("normalize_mean", mean.reshape(1, 3, 1, 1))
        self.register_buffer("normalize_std", std.reshape(1, 3, 1, 1))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected an RGB tensor with shape [batch, 3, height, width].")
        if self.input_normalized:
            return x * self.normalize_std.to(dtype=x.dtype) + self.normalize_mean.to(dtype=x.dtype)
        return x
