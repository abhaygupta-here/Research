import os
import cv2
import numpy as np
from PIL import Image
import torch
from preprocessing.frequency_transforms import compute_spectral_features
from preprocessing.data_loader import select_balanced_records


def compute_radial_psd(magnitude_spectrum: np.ndarray, num_bins: int = 50) -> tuple:
    """Average a centered, linear FFT power spectrum in radial annuli."""
    if num_bins < 1:
        raise ValueError("num_bins must be positive.")
    h, w = magnitude_spectrum.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx)**2 + (y - cy)**2)
    
    max_r = int(min(cx, cy))
    if max_r < 1:
        raise ValueError("A radial spectrum needs at least a 2x2 image.")
    selected = r < max_r
    r_int = np.floor(r[selected] / max_r * num_bins).astype(np.int32)
    tbin = np.bincount(r_int, magnitude_spectrum[selected], minlength=num_bins)
    nr = np.bincount(r_int, minlength=num_bins)
    radial_profile = tbin / np.maximum(nr, 1)
    radii = (np.arange(num_bins) + 0.5) / num_bins
    return radii, radial_profile


def compute_spectral_eda_metrics(records: list, max_samples: int = 150) -> dict:
    subset = select_balanced_records(records, max_samples)
    generator_spectral_data = {}
    
    for r in subset:
        path = r.get("path", "")
        gen = r.get("generator", "unknown")
        if not os.path.exists(path):
            continue
        try:
            img = Image.open(path).convert("RGB").resize((224, 224))
            img_tensor = torch.from_numpy(np.array(img, dtype=np.float32).transpose(2, 0, 1) / 255.0).unsqueeze(0)
            
            feats = compute_spectral_features(img_tensor).numpy()[0]
            e_hf = float(feats[0])
            h_entropy = float(feats[1])
            
            if gen not in generator_spectral_data:
                generator_spectral_data[gen] = {"e_hf": [], "entropy": []}
                
            generator_spectral_data[gen]["e_hf"].append(e_hf)
            generator_spectral_data[gen]["entropy"].append(h_entropy)
        except Exception:
            continue

    summary = {}
    for gen, data in generator_spectral_data.items():
        summary[gen] = {
            "sample_count": len(data["e_hf"]),
            "mean_e_hf": float(np.mean(data["e_hf"])),
            "std_e_hf": float(np.std(data["e_hf"])),
            "mean_entropy": float(np.mean(data["entropy"])),
            "std_entropy": float(np.std(data["entropy"]))
        }

    return summary
