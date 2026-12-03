import torch
import torch.nn as nn
import torchvision.models as models
from preprocessing.frequency_transforms import DWT2DHaar
from .._inputs import RGBInputAdapter


class FrequencyBaseline(nn.Module):
    """
    Custom Haar-wavelet high-frequency baseline with a ResNet-18 backbone.
    Decomposes RGB image into high-frequency DWT wavelet subbands (LH, HL, HH)
    and processes them exclusively without RGB spatial context.
    """
    def __init__(self, in_subband_channels=9, dropout_rate=0.2,
                 input_normalized=True, normalize_mean=None, normalize_std=None):
        super(FrequencyBaseline, self).__init__()
        if in_subband_channels != 9:
            raise ValueError("RGB Haar high-frequency subbands require 9 channels.")
        self.rgb_adapter = RGBInputAdapter(input_normalized, normalize_mean, normalize_std)
        self.dwt = DWT2DHaar()
        
        # Convolutional frontend mapping 9 subband channels to standard 3-channel input
        self.freq_stem = nn.Sequential(
            nn.Conv2d(in_subband_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 3, kernel_size=1)
        )
        
        # ResNet backbone
        self.backbone = models.resnet18(weights=None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 128),
            nn.GELU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        # x: [B, 3, H, W]
        _, high_subbands = self.dwt(self.rgb_adapter(x))  # [B, 9, H/2, W/2]
        stem_out = self.freq_stem(high_subbands)  # [B, 3, H/2, W/2]
        feat = self.backbone(stem_out)  # [B, 512]
        logit = self.classifier(feat)
        return logit.squeeze(-1)
