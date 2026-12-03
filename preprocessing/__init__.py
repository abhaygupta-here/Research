"""
Forensic Preprocessing Package
Contains data leakage defense, spatial and frequency transforms, SRM filters,
augmentations, robustness perturbations, sample generation, and PyTorch data loaders.
"""

from .integrity_filter import filter_dataset_leakage, compute_md5, compute_phash, hamming_distance
from .spatial_transforms import get_training_transforms, get_validation_transforms, get_unnormalized_transforms
from .frequency_transforms import DWT2DHaar, DWT2DDaubechies, compute_spectral_features, extract_fft_magnitude_spectrum
from .srm_filters import SRMFilterBank, apply_laplacian_residual
from .augmentations import get_forensic_augmentations
from .robustness_degradations import (
    apply_jpeg_compression,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_center_crop_resize,
    apply_downsampling_resize,
    apply_image_sharpening,
    apply_contrast_perturbation,
    apply_social_media_transcode
)
from .data_loader import (ForensicDataset, build_dataloaders, load_dataset_records,
                         clean_dataset_records, select_balanced_records)
from .sample_generator import generate_synthetic_benchmark_dataset

__all__ = [
    "filter_dataset_leakage", "compute_md5", "compute_phash", "hamming_distance",
    "get_training_transforms", "get_validation_transforms", "get_unnormalized_transforms",
    "DWT2DHaar", "DWT2DDaubechies", "compute_spectral_features", "extract_fft_magnitude_spectrum",
    "SRMFilterBank", "apply_laplacian_residual",
    "get_forensic_augmentations",
    "apply_jpeg_compression", "apply_gaussian_blur", "apply_gaussian_noise",
    "apply_center_crop_resize", "apply_downsampling_resize", "apply_image_sharpening",
    "apply_contrast_perturbation", "apply_social_media_transcode",
    "ForensicDataset", "build_dataloaders", "load_dataset_records",
    "clean_dataset_records", "select_balanced_records",
    "generate_synthetic_benchmark_dataset"
]
