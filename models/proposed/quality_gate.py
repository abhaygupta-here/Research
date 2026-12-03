import torch
import torch.nn as nn
from preprocessing.frequency_transforms import compute_spectral_features


class FrequencyQualityGate(nn.Module):
    """
    Frequency Quality & Compression Gate (FQ-Gate).
    Learns a scalar fusion weight from high-frequency energy and entropy.
    The weight is learned, rather than a calibrated compression/quality score.
    """
    def __init__(self, in_features=2, hidden_dim=16):
        super(FrequencyQualityGate, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x_rgb):
        """
        Input: unnormalized RGB x_rgb [B, 3, H, W]
        Returns:
            gamma: [B, 1, 1, 1] gating tensor in range [0, 1]
            spectral_metrics: [B, 2] tensor (E_HF, H_spectral)
        """
        # CUDA FFT in float16 only supports power-of-two spatial sizes.
        # Compute descriptors in float32 even for mixed-precision inference.
        with torch.autocast(device_type=x_rgb.device.type, enabled=False):
            spectral_metrics = compute_spectral_features(x_rgb.float())
        gamma_scalar = self.mlp(spectral_metrics.to(dtype=self.mlp[0].weight.dtype))
        gamma = gamma_scalar.unsqueeze(-1).unsqueeze(-1)    # [B, 1, 1, 1]
        return gamma, spectral_metrics
