import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import cv2


def generate_synthetic_benchmark_dataset(base_dir: str = "sample_data", num_samples_per_split: int = 200, seed: int = 42) -> list:
    random.seed(seed)
    np.random.seed(seed)
    
    generators = ["StyleGAN2", "StableDiffusion_v15", "DALLE_3", "Midjourney_v6", "SDXL", "BigGAN"]
    splits = {
        "train": int(num_samples_per_split * 0.70),
        "val": int(num_samples_per_split * 0.15),
        "test": int(num_samples_per_split * 0.15)
    }

    manifest = []
    
    for split_name, count in splits.items():
        split_dir = os.path.join(base_dir, split_name)
        real_dir = os.path.join(split_dir, "real")
        fake_dir = os.path.join(split_dir, "fake")
        os.makedirs(real_dir, exist_ok=True)
        os.makedirs(fake_dir, exist_ok=True)
        
        for i in range(count):
            img_path = os.path.join(real_dir, f"real_{split_name}_{i:05d}.png")
            if not os.path.exists(img_path):
                img = _create_natural_image(size=(256, 256), seed=seed + i + (1000 if split_name == "val" else 2000 if split_name == "test" else 0))
                img.save(img_path)
            manifest.append({
                "path": img_path,
                "label": 0,
                "label_name": "real",
                "generator": "real_camera",
                "split": split_name
            })
            
        for i in range(count):
            gen = generators[i % len(generators)]
            gen_sub_dir = os.path.join(fake_dir, gen)
            os.makedirs(gen_sub_dir, exist_ok=True)
            img_path = os.path.join(gen_sub_dir, f"fake_{gen}_{split_name}_{i:05d}.png")
            if not os.path.exists(img_path):
                img = _create_synthetic_image(size=(256, 256), generator_type=gen, seed=seed + i + 5000 + (1000 if split_name == "val" else 2000 if split_name == "test" else 0))
                img.save(img_path)
            manifest.append({
                "path": img_path,
                "label": 1,
                "label_name": "fake",
                "generator": gen,
                "split": split_name
            })

    print(f"[Sample Generator] Built dataset at '{base_dir}': {len(manifest)} total samples.")
    return manifest


def _create_natural_image(size=(256, 256), seed=0) -> Image.Image:
    np.random.seed(seed)
    h, w = size
    
    alpha = 1.8
    fx = np.fft.fftfreq(w)
    fy = np.fft.fftfreq(h)
    fx, fy = np.meshgrid(fx, fy)
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    spectral_filter = 1.0 / (f ** (alpha / 2.0))
    spectral_filter[0, 0] = 0.0
    
    channels = []
    for c in range(3):
        white_noise = np.random.normal(0, 1, (h, w))
        fft_noise = np.fft.fft2(white_noise) * spectral_filter
        spatial_noise = np.real(np.fft.ifft2(fft_noise))
        spatial_noise = (spatial_noise - spatial_noise.min()) / (spatial_noise.max() - spatial_noise.min() + 1e-8)
        channels.append(spatial_noise)
        
    img_np = np.stack(channels, axis=-1)
    img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
    draw = ImageDraw.Draw(img_pil)
    
    for _ in range(3):
        x0 = np.random.randint(20, w - 80)
        y0 = np.random.randint(20, h - 80)
        r = np.random.randint(20, 60)
        color = (np.random.randint(50, 220), np.random.randint(50, 220), np.random.randint(50, 220))
        draw.ellipse([x0, y0, x0 + r, y0 + r], fill=color)
        
    img_pil = img_pil.filter(ImageFilter.GaussianBlur(radius=0.8))
    final_np = np.array(img_pil).astype(np.float32)
    sensor_noise = np.random.normal(0, 2.0, final_np.shape)
    final_np = np.clip(final_np + sensor_noise, 0, 255).astype(np.uint8)
    return Image.fromarray(final_np)


def _create_synthetic_image(size=(256, 256), generator_type="StyleGAN2", seed=0) -> Image.Image:
    base_img = _create_natural_image(size=size, seed=seed)
    img_np = np.array(base_img).astype(np.float32)
    h, w, c = img_np.shape
    np.random.seed(seed)

    if generator_type in ["StyleGAN2", "BigGAN"]:
        grid_freq = 4 if generator_type == "StyleGAN2" else 8
        y_idx, x_idx = np.indices((h, w))
        grid = np.sin(2 * np.pi * x_idx / grid_freq) * np.cos(2 * np.pi * y_idx / grid_freq)
        grid = np.expand_dims(grid, axis=-1)
        img_np = img_np + 4.5 * grid
        
    elif generator_type in ["StableDiffusion_v15", "SDXL"]:
        y_idx, x_idx = np.indices((h, w))
        block_boundary_x = (x_idx % 8 == 0).astype(np.float32)
        block_boundary_y = (y_idx % 8 == 0).astype(np.float32)
        vae_lattice = np.expand_dims(block_boundary_x + block_boundary_y, axis=-1)
        img_np = img_np + 3.5 * vae_lattice
        img_np = cv2.GaussianBlur(img_np, (3, 3), 0.4) + 0.15 * img_np

    elif generator_type == "Midjourney_v6":
        gray = cv2.cvtColor(img_np.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        laplacian = np.expand_dims(laplacian, axis=-1)
        img_np = img_np + 2.8 * laplacian
        
    elif generator_type == "DALLE_3":
        blurred = cv2.GaussianBlur(img_np, (5, 5), 1.2)
        halo = (img_np - blurred) * 0.25
        img_np = img_np + halo

    img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    return Image.fromarray(img_np)
