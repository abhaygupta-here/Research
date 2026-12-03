import os
import numpy as np
from PIL import Image
import torch
from preprocessing.frequency_transforms import DWT2DHaar
from preprocessing.data_loader import select_balanced_records


def analyze_wavelet_subbands(records: list, max_samples: int = 150) -> dict:
    subset = select_balanced_records(records, max_samples)
    dwt = DWT2DHaar()
    gen_subband_energies = {}

    for r in subset:
        path = r.get("path", "")
        gen = r.get("generator", "unknown")
        if not os.path.exists(path):
            continue
        try:
            img = Image.open(path).convert("RGB").resize((224, 224))
            img_tensor = torch.from_numpy(np.array(img, dtype=np.float32).transpose(2, 0, 1) / 255.0).unsqueeze(0)
            
            ll, high = dwt(img_tensor)
            
            lh = high[:, 0:3, :, :]
            hl = high[:, 3:6, :, :]
            hh = high[:, 6:9, :, :]
            
            e_ll = float(torch.sum(ll ** 2))
            e_lh = float(torch.sum(lh ** 2))
            e_hl = float(torch.sum(hl ** 2))
            e_hh = float(torch.sum(hh ** 2))
            total_e = e_ll + e_lh + e_hl + e_hh + 1e-8
            
            ratios = {
                "ll_ratio": e_ll / total_e,
                "lh_ratio": e_lh / total_e,
                "hl_ratio": e_hl / total_e,
                "hh_ratio": e_hh / total_e,
                "high_ratio": (e_lh + e_hl + e_hh) / total_e
            }
            
            if gen not in gen_subband_energies:
                gen_subband_energies[gen] = []
            gen_subband_energies[gen].append(ratios)
        except Exception:
            continue

    summary = {}
    for gen, items in gen_subband_energies.items():
        summary[gen] = {
            "sample_count": len(items),
            "mean_ll": float(np.mean([x["ll_ratio"] for x in items])),
            "mean_lh": float(np.mean([x["lh_ratio"] for x in items])),
            "mean_hl": float(np.mean([x["hl_ratio"] for x in items])),
            "mean_hh": float(np.mean([x["hh_ratio"] for x in items])),
            "mean_high_freq_total": float(np.mean([x["high_ratio"] for x in items]))
        }

    return summary
