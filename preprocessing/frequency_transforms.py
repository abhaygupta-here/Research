import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DWT2DHaar(nn.Module):
    def __init__(self):
        super(DWT2DHaar, self).__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)

        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer("filters", filters)

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        x_reshaped = x.view(B * C, 1, H, W)
        subbands = F.conv2d(x_reshaped, self.filters, stride=2, padding=0)
        subbands = subbands.view(B, C, 4, H // 2, W // 2)
        
        ll = subbands[:, :, 0, :, :]
        lh = subbands[:, :, 1, :, :]
        hl = subbands[:, :, 2, :, :]
        hh = subbands[:, :, 3, :, :]
        
        high_subbands = torch.cat([lh, hl, hh], dim=1)
        return ll, high_subbands


class DWT2DDaubechies(nn.Module):
    """Four-tap Daubechies transform (db2 / D4), including odd input sizes."""
    def __init__(self):
        super(DWT2DDaubechies, self).__init__()
        h0 = (1 + np.sqrt(3)) / (4 * np.sqrt(2))
        h1 = (3 + np.sqrt(3)) / (4 * np.sqrt(2))
        h2 = (3 - np.sqrt(3)) / (4 * np.sqrt(2))
        h3 = (1 - np.sqrt(3)) / (4 * np.sqrt(2))
        
        g0 = h3
        g1 = -h2
        g2 = h1
        g3 = -h0
        
        h_low = np.array([h0, h1, h2, h3], dtype=np.float32)
        h_high = np.array([g0, g1, g2, g3], dtype=np.float32)
        
        ll = torch.from_numpy(np.outer(h_low, h_low)).unsqueeze(0).unsqueeze(0)
        lh = torch.from_numpy(np.outer(h_high, h_low)).unsqueeze(0).unsqueeze(0)
        hl = torch.from_numpy(np.outer(h_low, h_high)).unsqueeze(0).unsqueeze(0)
        hh = torch.from_numpy(np.outer(h_high, h_high)).unsqueeze(0).unsqueeze(0)
        
        filters = torch.cat([ll, lh, hl, hh], dim=0)
        self.register_buffer("filters", filters)

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        x_reshaped = x.view(B * C, 1, H, W)
        x_padded = F.pad(x_reshaped, (1, 2, 1, 2), mode="reflect")
        subbands = F.conv2d(x_padded, self.filters, stride=2)
        subbands = subbands.view(B, C, 4, subbands.shape[-2], subbands.shape[-1])
        
        ll = subbands[:, :, 0, :, :]
        lh = subbands[:, :, 1, :, :]
        hl = subbands[:, :, 2, :, :]
        hh = subbands[:, :, 3, :, :]
        
        high_subbands = torch.cat([lh, hl, hh], dim=1)
        return ll, high_subbands


def compute_spectral_features(x_tensor: torch.Tensor, hf_cutoff: float = 0.35, num_bins: int = 10) -> torch.Tensor:
    B, C, H, W = x_tensor.shape
    device = x_tensor.device
    
    fft_val = torch.fft.fft2(x_tensor)
    fft_shift = torch.fft.fftshift(fft_val, dim=(-2, -1))
    magnitude_spectrum = torch.abs(fft_shift) + 1e-8
    power_spectrum = magnitude_spectrum ** 2
    
    cy, cx = H // 2, W // 2
    y_coords, x_coords = torch.meshgrid(
        torch.arange(H, device=device) - cy,
        torch.arange(W, device=device) - cx,
        indexing="ij"
    )
    radius = torch.sqrt(y_coords.float()**2 + x_coords.float()**2)
    max_radius = torch.sqrt(torch.tensor(cy**2 + cx**2, dtype=torch.float32, device=device))
    norm_radius = radius / max_radius
    
    hf_mask = (norm_radius > hf_cutoff).unsqueeze(0).unsqueeze(0).float()
    total_power = torch.sum(power_spectrum, dim=(-2, -1), keepdim=True) + 1e-8
    hf_power = torch.sum(power_spectrum * hf_mask, dim=(-2, -1), keepdim=True)
    
    e_hf = torch.mean(hf_power / total_power, dim=1).view(B, 1)
    
    bin_powers = []
    for b in range(num_bins):
        r_min = b / num_bins
        r_max = (b + 1) / num_bins
        bin_mask = ((norm_radius >= r_min) & (norm_radius < r_max)).unsqueeze(0).unsqueeze(0).float()
        bin_p = torch.sum(power_spectrum * bin_mask, dim=(-2, -1), keepdim=True)
        bin_powers.append(bin_p)
    
    bin_powers = torch.cat(bin_powers, dim=-1)
    norm_bin_p = bin_powers / (torch.sum(bin_powers, dim=-1, keepdim=True) + 1e-8)
    entropy = -torch.sum(norm_bin_p * torch.log2(norm_bin_p + 1e-8), dim=-1)
    h_spectral = torch.mean(entropy, dim=1).view(B, 1)
    
    max_entropy = np.log2(num_bins)
    h_spectral_norm = h_spectral / max_entropy
    
    return torch.cat([e_hf, h_spectral_norm], dim=1)


def extract_fft_magnitude_spectrum(img_tensor: torch.Tensor) -> np.ndarray:
    import cv2
    if isinstance(img_tensor, torch.Tensor):
        if img_tensor.dim() == 4:
            img_tensor = img_tensor[0]
        if img_tensor.shape[0] == 3:
            gray = 0.2989 * img_tensor[0] + 0.5870 * img_tensor[1] + 0.1140 * img_tensor[2]
        else:
            gray = img_tensor[0]
        img_np = gray.cpu().numpy()
    else:
        img_np = np.array(img_tensor)
        if img_np.ndim == 3:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
    f = np.fft.fft2(img_np)
    fshift = np.fft.fftshift(f)
    magnitude = np.log(1 + np.abs(fshift))
    mag_norm = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-8)
    return mag_norm
