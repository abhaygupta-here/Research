import torch
import torch.nn as nn
import torch.nn.functional as F
from .spatial_branch import SpatialBranch
from .frequency_branch import FrequencyBranch
from .cross_attention import BidirectionalCrossAttention
from .quality_gate import FrequencyQualityGate
from .._inputs import RGBInputAdapter


class DDCARNet(nn.Module):
    """
    Dual-Domain Cross-Attention Residual Network (DDCAR-Net).
    Unifies Spatial Semantic Representations and Directional Wavelet Residuals
    via Bidirectional Cross-Attention and Dynamic Frequency Quality Gating.
    """
    def __init__(self, 
                 embed_dim=512, 
                 num_heads=8, 
                 dropout=0.2, 
                 use_spatial=True, 
                 use_wavelet=True, 
                 use_cross_attention=True, 
                 use_quality_gate=True,
                 pretrained=False,
                 input_normalized=True,
                 normalize_mean=None,
                 normalize_std=None):
        super(DDCARNet, self).__init__()
        if not use_spatial and not use_wavelet:
            raise ValueError("At least one stream (spatial or wavelet) must be enabled.")
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive.")
        self.rgb_adapter = RGBInputAdapter(input_normalized, normalize_mean, normalize_std)
        
        self.use_spatial = use_spatial
        self.use_wavelet = use_wavelet
        self.use_cross_attention = use_cross_attention
        self.use_quality_gate = use_quality_gate
        self.embed_dim = embed_dim
        
        # 1. Spatial Feature Stream
        if self.use_spatial:
            self.spatial_branch = SpatialBranch(out_dim=embed_dim, pretrained=pretrained)
        else:
            self.spatial_branch = None

        # 2. Wavelet Frequency Stream
        if self.use_wavelet:
            self.frequency_branch = FrequencyBranch(in_subband_channels=9, out_dim=embed_dim)
        else:
            self.frequency_branch = None

        # 3. Frequency Quality & Compression Gate
        if self.use_quality_gate and self.use_wavelet:
            self.quality_gate = FrequencyQualityGate()
        else:
            self.quality_gate = None

        # 4. Cross-Attention Fusion
        if self.use_spatial and self.use_wavelet:
            if self.use_cross_attention:
                self.cross_attention = BidirectionalCrossAttention(dim=embed_dim, num_heads=num_heads, attn_drop=dropout, proj_drop=dropout)
            else:
                # Static concatenation linear projector
                self.static_proj = nn.Sequential(
                    nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1),
                    nn.BatchNorm2d(embed_dim),
                    nn.GELU()
                )
        
        # 5. Global Pooling & Classifier
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 1)
        )

    def forward(self, x, return_attention=False):
        """
        Input: normalized x [B, 3, H, W] by default. Spectral streams recover
        RGB using configured mean/std; the spatial stream uses loader tensors.
        Returns:
            logit: [B] binary classification logit
            (optional) extras: dict containing gate gamma, attention maps, intermediate features
        """
        B, C, H, W = x.shape
        rgb = self.rgb_adapter(x)
        gamma = x.new_ones(B, 1, 1, 1)
        attn_map = None
        
        # 1. Spatial Stream
        feat_s = self.spatial_branch(x) if self.use_spatial else None
        
        # 2. Wavelet Stream
        feat_w = self.frequency_branch(rgb) if self.use_wavelet else None
        if feat_s is not None and feat_w is not None and feat_s.shape[-2:] != feat_w.shape[-2:]:
            # Haar floors odd dimensions while the ResNet stem rounds upward.
            feat_w = F.interpolate(feat_w, size=feat_s.shape[-2:], mode="bilinear", align_corners=False)
        
        # 3. Dynamic Quality Gate
        if self.quality_gate is not None:
            gamma, _ = self.quality_gate(rgb)
        
        # 4. Fusion Logic
        if self.use_spatial and self.use_wavelet:
            if self.use_cross_attention:
                inter_feat, attn_map = self.cross_attention(feat_s, feat_w)
                # Dynamic residual scaling: F_fused = F_S + gamma * F_inter
                fused_feat = feat_s + gamma * inter_feat
            else:
                concat_feat = torch.cat([feat_s, gamma * feat_w], dim=1)
                fused_feat = self.static_proj(concat_feat)
        elif self.use_spatial:
            fused_feat = feat_s
        elif self.use_wavelet:
            fused_feat = gamma * feat_w
        else:
            raise ValueError("At least one stream (spatial or wavelet) must be enabled.")

        # 5. Classifier Head
        pooled = self.pool(fused_feat).flatten(1)  # [B, embed_dim]
        logit = self.classifier(pooled).squeeze(-1)  # [B]

        if return_attention:
            return logit, {
                'gamma': gamma.flatten(),
                'attention_weights': attn_map,
                'feat_spatial': feat_s,
                'feat_wavelet': feat_w,
                'feat_fused': fused_feat
            }
        return logit
