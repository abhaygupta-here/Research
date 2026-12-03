import torch
import torch.nn as nn
import torchvision.models as models


class SpatialBranch(nn.Module):
    """
    Spatial Feature Extraction Stream for DDCAR-Net.
    Extracts multi-scale dense feature maps from RGB images while preserving spatial topography.
    """
    def __init__(self, out_dim=512, pretrained=False):
        super(SpatialBranch, self).__init__()
        # ResNet-34 convolutional feature extractor.
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        resnet = models.resnet34(weights=weights)
        
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )
        self.layer1 = resnet.layer1  # 64 channels
        self.layer2 = resnet.layer2  # 128 channels
        self.layer3 = resnet.layer3  # 256 channels
        self.layer4 = resnet.layer4  # 512 channels
        
        # Projector to standardized embed_dim
        self.proj = nn.Sequential(
            nn.Conv2d(512, out_dim, kernel_size=1),
            nn.BatchNorm2d(out_dim),
            nn.GELU()
        )

    def forward(self, x):
        # x: [B, 3, H, W]
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # [B, 512, H/32, W/32] or [B, 512, 7, 7] for 224x224
        feat = self.proj(x)
        return feat
