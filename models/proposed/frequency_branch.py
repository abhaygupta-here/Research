import torch
import torch.nn as nn
import torch.nn.functional as F
from preprocessing.frequency_transforms import DWT2DHaar


class FrequencyResidualBlock(nn.Module):
    """
    Residual block tailored for high-frequency wavelet subband feature processing.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(FrequencyResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        res = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act(out + res)
        return out


class FrequencyBranch(nn.Module):
    """
    Directional Wavelet Residual Stream (DWT-ResStream) for DDCAR-Net.
    Extracts high-frequency directional subband representations (LH, HL, HH).
    """
    def __init__(self, in_subband_channels=9, out_dim=512):
        super(FrequencyBranch, self).__init__()
        if in_subband_channels != 9:
            raise ValueError("RGB Haar high-frequency subbands require 9 channels.")
        self.dwt = DWT2DHaar()
        
        # Stem: [B, 9, H/2, W/2] -> [B, 64, H/4, W/4]
        self.stem = nn.Sequential(
            nn.Conv2d(in_subband_channels, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU()
        )
        
        # Residual stages matching spatial resolution
        self.stage1 = FrequencyResidualBlock(64, 128, stride=2)    # -> [B, 128, H/8, W/8]
        self.stage2 = FrequencyResidualBlock(128, 256, stride=2)   # -> [B, 256, H/16, W/16]
        self.stage3 = FrequencyResidualBlock(256, 512, stride=2)   # -> [B, 512, H/32, W/32]
        
        self.proj = nn.Sequential(
            nn.Conv2d(512, out_dim, kernel_size=1),
            nn.BatchNorm2d(out_dim),
            nn.GELU()
        )

    def forward(self, x):
        # x: [B, 3, H, W]
        _, high_subbands = self.dwt(x)  # [B, 9, H/2, W/2]
        out = self.stem(high_subbands)
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        feat = self.proj(out)  # [B, out_dim, H', W']
        return feat
