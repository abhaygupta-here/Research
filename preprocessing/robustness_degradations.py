import io
import cv2
import numpy as np
from PIL import Image
import torch


def apply_jpeg_compression(pil_img: Image.Image, quality: int = 75) -> Image.Image:
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def apply_gaussian_blur(pil_img: Image.Image, sigma: float = 1.0) -> Image.Image:
    img_np = np.array(pil_img)
    ksize = int(2 * round(3 * sigma) + 1)
    ksize = max(3, ksize if ksize % 2 != 0 else ksize + 1)
    blurred = cv2.GaussianBlur(img_np, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    return Image.fromarray(blurred)


def apply_gaussian_noise(pil_img: Image.Image, sigma: float = 0.05) -> Image.Image:
    img_np = np.array(pil_img).astype(np.float32) / 255.0
    noise = np.random.normal(0, sigma, img_np.shape)
    noisy_img = np.clip(img_np + noise, 0.0, 1.0) * 255.0
    return Image.fromarray(noisy_img.astype(np.uint8))


def apply_center_crop_resize(pil_img: Image.Image, crop_ratio: float = 0.8, output_size: int = 224) -> Image.Image:
    w, h = pil_img.size
    crop_w, crop_h = int(w * crop_ratio), int(h * crop_ratio)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    cropped = pil_img.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((output_size, output_size), Image.Resampling.BICUBIC)


def apply_downsampling_resize(pil_img: Image.Image, scale: float = 0.5, output_size: int = 224) -> Image.Image:
    w, h = pil_img.size
    down_w, down_h = max(16, int(w * scale)), max(16, int(h * scale))
    downsampled = pil_img.resize((down_w, down_h), Image.Resampling.BILINEAR)
    return downsampled.resize((output_size, output_size), Image.Resampling.BICUBIC)


def apply_image_sharpening(pil_img: Image.Image, strength: float = 1.0) -> Image.Image:
    img_np = np.array(pil_img)
    gaussian = cv2.GaussianBlur(img_np, (0, 0), 2.0)
    unsharp = cv2.addWeighted(img_np, 1.0 + strength, gaussian, -strength, 0)
    return Image.fromarray(np.clip(unsharp, 0, 255).astype(np.uint8))


def apply_contrast_perturbation(pil_img: Image.Image, factor: float = 1.2) -> Image.Image:
    img_np = np.array(pil_img).astype(np.float32)
    adjusted = (img_np - 128.0) * factor + 128.0
    return Image.fromarray(np.clip(adjusted, 0, 255).astype(np.uint8))


def apply_social_media_transcode(pil_img: Image.Image) -> Image.Image:
    img = apply_downsampling_resize(pil_img, scale=0.75, output_size=pil_img.size[0])
    img = apply_gaussian_blur(img, sigma=0.5)
    img = apply_jpeg_compression(img, quality=60)
    return img
