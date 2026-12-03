import torch
import torch.nn as nn
import torchvision.models as models


class EfficientNetBaseline(nn.Module):
    """
    EfficientNet-B4 binary RGB classifier with a custom MLP head.
    """
    def __init__(self, pretrained=False, dropout_rate=0.2):
        super(EfficientNetBaseline, self).__init__()
        weights = models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b4(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 256),
            nn.SiLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        feat = self.backbone(x)
        logit = self.classifier(feat)
        return logit.squeeze(-1)
