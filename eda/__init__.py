"""
Forensic Exploratory Data Analysis (EDA) Package
Contains comprehensive profiling, spatial, spectral FFT, wavelet DWT,
noise residual analysis, cross-generator comparisons, and visualizers.
"""

from .dataset_profiler import profile_dataset_distributions, generate_dataset_summary_table
from .spatial_analysis import analyze_spatial_distributions
from .spectral_analysis import compute_spectral_eda_metrics, compute_radial_psd
from .wavelet_analysis import analyze_wavelet_subbands
from .noise_residual_analysis import analyze_noise_residuals
from .generator_comparison import compute_generator_forensic_matrix
from .visualizer import ForensicVisualizer

__all__ = [
    "profile_dataset_distributions", "generate_dataset_summary_table",
    "analyze_spatial_distributions",
    "compute_spectral_eda_metrics", "compute_radial_psd",
    "analyze_wavelet_subbands",
    "analyze_noise_residuals",
    "compute_generator_forensic_matrix",
    "ForensicVisualizer"
]
