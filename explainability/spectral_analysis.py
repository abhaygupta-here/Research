"""FFT views using the same transform as the preprocessing pipeline."""

import numpy as np
from PIL import Image

from preprocessing.frequency_transforms import extract_fft_magnitude_spectrum


def compute_2d_fft_spectrum(pil_image: Image.Image) -> np.ndarray:
    """Return the centered log-magnitude FFT of grayscale pixels in [0, 1]."""
    gray = np.asarray(pil_image.convert("L"), dtype=np.float32)
    return extract_fft_magnitude_spectrum(gray).astype(np.float32)


def compute_azimuthal_average(spectrum_2d: np.ndarray) -> np.ndarray:
    """Average a centered 2D spectrum in one-pixel radial bins.

    This summarizes the supplied values (including normalized log magnitudes);
    it does not convert them to a power spectrum or a detector prediction.
    """
    spectrum = np.asarray(spectrum_2d, dtype=np.float64)
    if spectrum.ndim != 2 or spectrum.size == 0 or not np.isfinite(spectrum).all():
        raise ValueError("spectrum_2d must be a nonempty, finite 2D array.")
    height, width = spectrum.shape
    center_y, center_x = height // 2, width // 2
    ys, xs = np.indices(spectrum.shape)
    radii = np.sqrt((xs - center_x) ** 2 + (ys - center_y) ** 2).astype(np.int64)
    bin_count = max(min(height, width) // 2, 1)
    keep = radii < bin_count
    counts = np.bincount(radii[keep], minlength=bin_count)
    sums = np.bincount(radii[keep], weights=spectrum[keep], minlength=bin_count)
    return np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)


def render_fft_spectrum(pil_image: Image.Image) -> Image.Image:
    """Return a grayscale FFT preview suitable for saving alongside a heatmap."""
    spectrum = compute_2d_fft_spectrum(pil_image)
    return Image.fromarray(np.uint8(np.clip(spectrum, 0, 1) * 255))
