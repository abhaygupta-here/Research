import numpy as np
import pandas as pd


def compute_generator_forensic_matrix(spectral_summary: dict, wavelet_summary: dict, noise_summary: dict) -> pd.DataFrame:
    all_gens = sorted(list(set(list(spectral_summary.keys()) + list(wavelet_summary.keys()) + list(noise_summary.keys()))))
    rows = []
    for g in all_gens:
        spec = spectral_summary.get(g, {})
        wav = wavelet_summary.get(g, {})
        noise = noise_summary.get(g, {})
        
        rows.append({
            "Generator": g,
            "Sample Count": spec.get("sample_count", 0),
            "HF Energy Ratio (E_HF)": spec.get("mean_e_hf", 0.0),
            "Spectral Entropy (H_spec)": spec.get("mean_entropy", 0.0),
            "Wavelet High-Band Ratio": wav.get("mean_high_freq_total", 0.0),
            "Wavelet HH (Diagonal)": wav.get("mean_hh", 0.0),
            "Laplacian Noise Var": noise.get("mean_laplacian_var", 0.0),
            "SRM Residual Power": noise.get("mean_srm_power", 0.0)
        })
        
    df = pd.DataFrame(rows)
    return df
