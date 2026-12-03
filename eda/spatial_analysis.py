import os
import numpy as np
from PIL import Image
from scipy import stats
from preprocessing.data_loader import select_balanced_records


def analyze_spatial_distributions(records: list, max_samples: int = 150) -> dict:
    subset = select_balanced_records(records, max_samples)
    
    real_pixels = {"r": [], "g": [], "b": []}
    fake_pixels = {"r": [], "g": [], "b": []}
    
    real_corrs = []
    fake_corrs = []

    for r in subset:
        path = r.get("path", "")
        if not os.path.exists(path):
            continue
        try:
            img = Image.open(path).convert("RGB")
            img_np = np.array(img, dtype=np.float32) / 255.0
            
            r_ch = img_np[:, :, 0].flatten()
            g_ch = img_np[:, :, 1].flatten()
            b_ch = img_np[:, :, 2].flatten()
            
            stacked = np.stack([r_ch, g_ch, b_ch], axis=0)
            corr_mat = np.corrcoef(stacked)
            rg_corr = corr_mat[0, 1]
            
            if r.get("label", 0) == 0:
                real_pixels["r"].extend(r_ch[::16])
                real_pixels["g"].extend(g_ch[::16])
                real_pixels["b"].extend(b_ch[::16])
                real_corrs.append(rg_corr)
            else:
                fake_pixels["r"].extend(r_ch[::16])
                fake_pixels["g"].extend(g_ch[::16])
                fake_pixels["b"].extend(b_ch[::16])
                fake_corrs.append(rg_corr)
        except Exception:
            continue

    def compute_stats(arr):
        arr = np.array(arr)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "skewness": float(stats.skew(arr)),
            "kurtosis": float(stats.kurtosis(arr))
        }

    results = {
        "real": {
            "sample_count": len(real_corrs),
            "r": compute_stats(real_pixels["r"]),
            "g": compute_stats(real_pixels["g"]),
            "b": compute_stats(real_pixels["b"]),
            "rg_correlation": float(np.mean(real_corrs)) if real_corrs else 0.0
        },
        "fake": {
            "sample_count": len(fake_corrs),
            "r": compute_stats(fake_pixels["r"]),
            "g": compute_stats(fake_pixels["g"]),
            "b": compute_stats(fake_pixels["b"]),
            "rg_correlation": float(np.mean(fake_corrs)) if fake_corrs else 0.0
        }
    }

    return results
