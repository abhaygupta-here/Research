import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SRMFilterBank(nn.Module):
    def __init__(self, truncate_threshold: float = 3.0):
        super(SRMFilterBank, self).__init__()
        self.truncate_threshold = truncate_threshold

        k1 = np.array([
            [0,  0, 0, 0, 0],
            [0,  0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0,  0, 0, 0, 0],
            [0,  0, 0, 0, 0]
        ], dtype=np.float32)

        k2 = np.array([
            [0,  0,  1,  0, 0],
            [0,  1, -2,  1, 0],
            [1, -2,  4, -2, 1],
            [0,  1, -2,  1, 0],
            [0,  0,  1,  0, 0]
        ], dtype=np.float32) / 4.0

        k3 = np.array([
            [-1,  2, -2,  2, -1],
            [ 2, -6,  8, -6,  2],
            [-2,  8, -12, 8, -2],
            [ 2, -6,  8, -6,  2],
            [-1,  2, -2,  2, -1]
        ], dtype=np.float32) / 12.0

        filters = torch.tensor(np.stack([k1, k2, k3]), dtype=torch.float32).unsqueeze(1)
        self.register_buffer("filters", filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        lum = 0.2989 * x[:, 0:1, :, :] + 0.5870 * x[:, 1:2, :, :] + 0.1140 * x[:, 2:3, :, :]
        residuals = F.conv2d(lum, self.filters, padding=2)
        
        if self.truncate_threshold > 0:
            residuals = torch.clamp(residuals, -self.truncate_threshold, self.truncate_threshold)
            
        return residuals


def apply_laplacian_residual(img_np: np.ndarray) -> np.ndarray:
    import cv2
    if img_np.ndim == 3:
        gray = cv2.cvtColor(img_np.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = img_np.astype(np.uint8)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return lap
