import os
import cv2
import numpy as np
from PIL import Image
import torch
from preprocessing.srm_filters import SRMFilterBank, apply_laplacian_residual
from preprocessing.data_loader import select_balanced_records


def analyze_noise_residuals(records: list, max_samples: int = 150) -> dict:
    subset = select_balanced_records(records, max_samples)
    srm_bank = SRMFilterBank(truncate_threshold=3.0)
    generator_residuals = {}

    for r in subset:
        path = r.get("path", "")
        gen = r.get("generator", "unknown")
        if not os.path.exists(path):
            continue
        try:
            img = Image.open(path).convert("RGB").resize((224, 224))
            img_np = np.array(img, dtype=np.float32)
            
            lap = apply_laplacian_residual(img_np)
            lap_var = float(np.var(lap))
            
            img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1) / 255.0).unsqueeze(0)
            srm_res = srm_bank(img_tensor).numpy()[0]
            srm_power = float(np.mean(srm_res ** 2))
            
            if gen not in generator_residuals:
                generator_residuals[gen] = {"laplacian_var": [], "srm_power": []}
                
            generator_residuals[gen]["laplacian_var"].append(lap_var)
            generator_residuals[gen]["srm_power"].append(srm_power)
        except Exception:
            continue

    summary = {}
    for gen, data in generator_residuals.items():
        summary[gen] = {
            "sample_count": len(data["srm_power"]),
            "mean_laplacian_var": float(np.mean(data["laplacian_var"])),
            "std_laplacian_var": float(np.std(data["laplacian_var"])),
            "mean_srm_power": float(np.mean(data["srm_power"])),
            "std_srm_power": float(np.std(data["srm_power"]))
        }

    return summary
