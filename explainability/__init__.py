"""Image explanations for the detector's convolutional feature maps."""

from .gradcam import GradCAM, select_target_layer
from .spectral_analysis import (
    compute_2d_fft_spectrum,
    compute_azimuthal_average,
    render_fft_spectrum,
)

__all__ = [
    "GradCAM",
    "select_target_layer",
    "compute_2d_fft_spectrum",
    "compute_azimuthal_average",
    "render_fft_spectrum",
]
