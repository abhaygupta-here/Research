import torch
import torch.nn as nn
import torchvision.models as models


class ResNet50Baseline(nn.Module):
    """
    ResNet-50 binary RGB classifier with a custom MLP classification head.
    """
    def __init__(self, pretrained=False, dropout_rate=0.2):
        super(ResNet50Baseline, self).__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        # x: [B, 3, H, W]
        feat = self.backbone(x)  # [B, 2048]
        logit = self.classifier(feat)  # [B, 1]
        return logit.squeeze(-1)
