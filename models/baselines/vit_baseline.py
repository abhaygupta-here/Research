import torch
import torch.nn as nn
import torchvision.models as models


class ViTBaseline(nn.Module):
    """
    Torchvision ViT-B/16 binary classifier with a custom MLP head.
    """
    def __init__(self, pretrained=False, dropout_rate=0.2, image_size=224):
        super(ViTBaseline, self).__init__()
        weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        if image_size < 16 or image_size % 16:
            raise ValueError("ViT image_size must be a positive multiple of 16.")
        if pretrained and image_size != 224:
            raise ValueError("Pretrained ViT-B/16 requires image_size=224.")
        self.backbone = models.vit_b_16(weights=weights, image_size=image_size)
        in_features = self.backbone.heads.head.in_features
        self.backbone.heads = nn.Identity()
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        feat = self.backbone(x)
        logit = self.classifier(feat)
        return logit.squeeze(-1)
