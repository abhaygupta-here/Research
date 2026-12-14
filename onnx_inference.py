"""Lightweight ONNX Runtime detector (no PyTorch dependency for low-RAM hosting)."""
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def compute_spectral_features_np(
    rgb_nchw: np.ndarray, hf_cutoff: float = 0.35, num_bins: int = 10
) -> np.ndarray:
    """Compute high-frequency ratio and radial spectral entropy matching PyTorch."""
    batch, _channels, height, width = rgb_nchw.shape
    fft_val = np.fft.fft2(rgb_nchw.astype(np.float64), axes=(-2, -1))
    fft_shift = np.fft.fftshift(fft_val, axes=(-2, -1))
    power = (np.abs(fft_shift) + 1e-8) ** 2

    cy, cx = height // 2, width // 2
    y_coords, x_coords = np.meshgrid(np.arange(height) - cy, np.arange(width) - cx, indexing="ij")
    radius = np.sqrt(y_coords.astype(np.float64) ** 2 + x_coords.astype(np.float64) ** 2)
    max_radius = np.sqrt(float(cy ** 2 + cx ** 2))
    norm_radius = radius / max_radius

    hf_mask = (norm_radius > hf_cutoff)[None, None, :, :].astype(np.float64)
    total_power = np.sum(power, axis=(-2, -1), keepdims=True) + 1e-8
    hf_power = np.sum(power * hf_mask, axis=(-2, -1), keepdims=True)
    e_hf = np.mean(hf_power / total_power, axis=1).reshape(batch, 1)

    bin_powers = []
    for idx in range(num_bins):
        r_min = idx / num_bins
        r_max = (idx + 1) / num_bins
        mask = ((norm_radius >= r_min) & (norm_radius < r_max))[None, None, :, :].astype(np.float64)
        bin_powers.append(np.sum(power * mask, axis=(-2, -1), keepdims=True))
    stacked = np.concatenate(bin_powers, axis=-1)
    norm_bin = stacked / (np.sum(stacked, axis=-1, keepdims=True) + 1e-8)
    entropy = -np.sum(norm_bin * np.log2(norm_bin + 1e-8), axis=-1)
    h_spectral = np.mean(entropy, axis=1).reshape(batch, 1)
    h_spectral_norm = h_spectral / np.log2(num_bins)
    return np.concatenate([e_hf, h_spectral_norm], axis=1).astype(np.float32)


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_x = math.exp(logit)
    return exp_x / (1.0 + exp_x)


class OnnxDetector:
    """Self-contained ONNX Runtime image authenticity predictor."""

    def __init__(self, onnx_path: str | Path):
        model_path = Path(onnx_path).expanduser()
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")

        meta_path = model_path.with_suffix(".json")
        if not meta_path.is_file():
            fallback = model_path.with_name("ddcar_net.json")
            meta_path = fallback if fallback.is_file() else meta_path
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        self.model_name = meta.get("model_name", "DDCAR_Net")
        self.image_size = int(meta.get("image_size", 224))
        self.mean = np.asarray(meta.get("normalize_mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.asarray(meta.get("normalize_std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 3, 1, 1)
        self.input_normalized = bool(meta.get("input_normalized", True))
        self.threshold = float(meta.get("decision_threshold", 0.5))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def predict_image(self, image_path: str | Path, threshold: float | None = None) -> dict:
        thresh = self.threshold if threshold is None else float(threshold)
        if not 0.0 <= thresh <= 1.0:
            raise ValueError("threshold must be between zero and one.")
        with Image.open(image_path) as source:
            image = source.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BICUBIC
            )
        rgb = np.asarray(image, dtype=np.float32) / 255.0
        rgb_nchw = np.transpose(rgb, (2, 0, 1))[None, :, :, :]
        spectral_metrics = compute_spectral_features_np(rgb_nchw)
        model_input = (rgb_nchw - self.mean) / self.std if self.input_normalized else rgb_nchw
        logit = float(self.session.run(["logit"], {"image": model_input, "spectral_metrics": spectral_metrics})[0][0])
        probability = _sigmoid(logit)
        return {
            "image": str(Path(image_path).resolve()),
            "prediction": "fake" if probability >= thresh else "real",
            "probability_fake": probability,
            "probability_real": 1.0 - probability,
            "threshold": thresh,
        }
