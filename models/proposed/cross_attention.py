import torch
import torch.nn as nn
import torch.nn.functional as F


class BidirectionalCrossAttention(nn.Module):
    """
    Bidirectional Spatial-Spectral Cross-Attention (BSS-CA) Module.
    Allows spatial feature tokens to attend to frequency anomaly tokens and vice versa.
    """
    def __init__(self, dim=512, num_heads=8, qkv_bias=False, attn_drop=0.1, proj_drop=0.1):
        super(BidirectionalCrossAttention, self).__init__()
        if dim <= 0 or num_heads <= 0 or dim % num_heads:
            raise ValueError("Attention dimension must be positive and divisible by num_heads.")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Spatial-to-Wavelet queries, keys, values
        self.q_spatial = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_wavelet = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_wavelet = nn.Linear(dim, dim, bias=qkv_bias)

        # Wavelet-to-Spatial queries, keys, values
        self.q_wavelet = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_spatial = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_spatial = nn.Linear(dim, dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_spatial = nn.Linear(dim, dim)
        self.proj_wavelet = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
        self.norm_s = nn.LayerNorm(dim)
        self.norm_w = nn.LayerNorm(dim)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, feat_s, feat_w):
        """
        Inputs:
            feat_s: Spatial feature map [B, C, H, W]
            feat_w: Wavelet feature map [B, C, H, W]
        Returns:
            fused_inter: Cross-attended interaction tokens [B, C, H, W]
            attn_weights: Attention maps for explainability [B, num_heads, N, N]
        """
        if feat_s.shape != feat_w.shape or feat_s.shape[1] != self.dim:
            raise ValueError("Cross-attention requires feature maps of equal shape and configured dimension.")
        B, C, H, W = feat_s.shape
        N = H * W

        # Flatten spatial dimensions to token sequences [B, N, C]
        s_tokens = feat_s.flatten(2).transpose(1, 2)  # [B, N, C]
        w_tokens = feat_w.flatten(2).transpose(1, 2)  # [B, N, C]

        s_norm = self.norm_s(s_tokens)
        w_norm = self.norm_w(w_tokens)

        # 1. Spatial queries Wavelet (S <- W)
        q_s = self.q_spatial(s_norm).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k_w = self.k_wavelet(w_norm).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v_w = self.v_wavelet(w_norm).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn_s2w = (q_s @ k_w.transpose(-2, -1)) * self.scale
        attn_s2w = F.softmax(attn_s2w, dim=-1)
        attn_s2w = self.attn_drop(attn_s2w)
        out_s2w = (attn_s2w @ v_w).permute(0, 2, 1, 3).reshape(B, N, C)
        out_s2w = self.proj_drop(self.proj_spatial(out_s2w))

        # 2. Wavelet queries Spatial (W <- S)
        q_w = self.q_wavelet(w_norm).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k_s = self.k_spatial(s_norm).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v_s = self.v_spatial(s_norm).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn_w2s = (q_w @ k_s.transpose(-2, -1)) * self.scale
        attn_w2s = F.softmax(attn_w2s, dim=-1)
        attn_w2s = self.attn_drop(attn_w2s)
        out_w2s = (attn_w2s @ v_s).permute(0, 2, 1, 3).reshape(B, N, C)
        out_w2s = self.proj_drop(self.proj_wavelet(out_w2s))

        # Bidirectional fusion
        fused_tokens = self.norm_out(out_s2w + out_w2s)

        # Reshape back to 2D feature map [B, C, H, W]
        fused_map = fused_tokens.transpose(1, 2).reshape(B, C, H, W)
        return fused_map, attn_s2w
