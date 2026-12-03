import os
import time
import yaml
import argparse
import csv
import json
from pathlib import Path
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

from preprocessing.integrity_filter import filter_dataset_leakage
from preprocessing.spatial_transforms import get_training_transforms, get_validation_transforms
from preprocessing.frequency_transforms import DWT2DHaar, DWT2DDaubechies, compute_spectral_features
from preprocessing.srm_filters import SRMFilterBank
from preprocessing.robustness_degradations import (
    apply_jpeg_compression,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_center_crop_resize,
    apply_downsampling_resize,
    apply_image_sharpening,
    apply_contrast_perturbation,
    apply_social_media_transcode
)
from preprocessing.data_loader import build_dataloaders
from preprocessing.spatial_transforms import Denormalize
from pipeline import DEFAULT_CONFIG, ROOT, load_config


def run_pipeline_demo():
    print("=" * 70)
    print("      FORENSIC PREPROCESSING PIPELINE EXECUTION & VERIFICATION      ")
    print("=" * 70)

    config_path = DEFAULT_CONFIG
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    else:
        config = {"dataset": {"batch_size": 16, "image_size": 224, "seed": 42}}

    print("\n[STEP 1] Generating and Verifying Dataset Integrity...")
    train_loader, val_loader, test_loader, records = build_dataloaders(config, num_samples=150)
    print(f" -> Train Batches: {len(train_loader)} | Val Batches: {len(val_loader)} | Test Batches: {len(test_loader)}")

    print("\n[STEP 2] Testing Batch Extraction & Tensor Pipeline...")
    batch = next(iter(train_loader))
    images = batch["image"]
    labels = batch["label"]
    generators = batch["generator"]
    print(f" -> Batch Tensor Shape : {images.shape}")
    print(f" -> Batch Labels Shape : {labels.shape}")
    print(f" -> Sample Generators  : {generators[:4]}")

    print("\n[STEP 3] Testing 2D Discrete Wavelet Transform (DWT)...")
    dwt_haar = DWT2DHaar()
    dwt_db4 = DWT2DDaubechies()
    
    ll_haar, high_haar = dwt_haar(images)
    ll_db4, high_db4 = dwt_db4(images)
    print(f" -> Haar DWT Approximation (LL) Shape : {ll_haar.shape}")
    print(f" -> Haar DWT High Subbands (LH,HL,HH) Shape: {high_haar.shape}")
    print(f" -> db2  DWT Approximation (LL) Shape : {ll_db4.shape}")
    print(f" -> db2  DWT High Subbands (LH,HL,HH) Shape: {high_db4.shape}")

    print("\n[STEP 4] Testing 2D FFT Spectral Feature Extraction...")
    spectral_feats = compute_spectral_features(images)
    print(f" -> Spectral Features Shape [B, 2] (E_HF, H_spectral): {spectral_feats.shape}")
    print(f" -> Sample Feature Vector: {spectral_feats[0].numpy()}")

    print("\n[STEP 5] Testing Spatial Rich Model (SRM) Steganalysis Filters...")
    srm_bank = SRMFilterBank(truncate_threshold=3.0)
    srm_residuals = srm_bank(images)
    print(f" -> SRM Residuals Shape [B, 3, H, W]: {srm_residuals.shape}")

    print("\n[STEP 6] Testing Robustness Degradation Pipeline...")
    sample_rec = records[0]
    sample_img = Image.open(sample_rec["path"]).convert("RGB")
    
    perturbations = {
        "Clean": sample_img,
        "JPEG (Q=25)": apply_jpeg_compression(sample_img, quality=25),
        "Gaussian Blur (sigma=1.5)": apply_gaussian_blur(sample_img, sigma=1.5),
        "Gaussian Noise (sigma=0.1)": apply_gaussian_noise(sample_img, sigma=0.1),
        "Center Crop (0.7x)": apply_center_crop_resize(sample_img, crop_ratio=0.7),
        "Downsample (0.5x)": apply_downsampling_resize(sample_img, scale=0.5),
        "Sharpen (1.5x)": apply_image_sharpening(sample_img, strength=1.5),
        "Social Media Transcode": apply_social_media_transcode(sample_img)
    }

    output_dir = "reports/preprocessing_demo"
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for idx, (name, p_img) in enumerate(perturbations.items()):
        axes[idx].imshow(p_img)
        axes[idx].set_title(name, fontsize=11, fontweight="bold")
        axes[idx].axis("off")
    plt.suptitle("Forensic Preprocessing & Perturbation Demonstrations", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    demo_plot_path = os.path.join(output_dir, "robustness_perturbations_demo.png")
    plt.savefig(demo_plot_path, dpi=200)
    plt.close()
    print(f" -> Saved Robustness Demonstration Plot to '{demo_plot_path}'")

    print("\n" + "=" * 70)
    print("      ALL PREPROCESSING PIPELINES PASSED & VERIFIED SUCCESSFULLY     ")
    print("=" * 70)


def run_dataset_preprocessing(data_dir, config_path=None, output_dir=None):
    """Run the full integrity/split pipeline and validate online transforms on real data.

    The project intentionally applies resize and augmentation while loading images
    for training, so this writes a manifest and checks batches rather than making
    transformed copies of the source images.
    """
    config = load_config(config_path or DEFAULT_CONFIG)
    config["dataset"]["source"] = "folder"
    train_loader, val_loader, test_loader, records = build_dataloaders(
        config, base_data_dir=data_dir)

    settings = config["dataset"]
    output = Path(output_dir or ROOT / "reports" / "preprocessing")
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)

    split_records = {name: [record for record in records if record.get("split") == name]
                     for name in ("train", "val", "test")}
    split_loaders = {"train": train_loader, "val": val_loader, "test": test_loader}
    batch_checks = {}
    val_images = None
    for split, loader in split_loaders.items():
        batch = next(iter(loader))
        images = batch["image"]
        expected = (3, settings.get("image_size", 224), settings.get("image_size", 224))
        if images.ndim != 4 or tuple(images.shape[1:]) != expected:
            raise ValueError(f"{split} preprocessing produced unexpected tensor shape {tuple(images.shape)}")
        if not torch.isfinite(images).all():
            raise ValueError(f"{split} preprocessing produced non-finite tensor values.")
        if split == "val":
            val_images = images
        batch_checks[split] = {
            "tensor_shape": list(images.shape),
            "finite": True,
            "sample_count": len(split_records[split]),
        }
        print(f"[Preprocess] {split}: first batch {tuple(images.shape)}, finite values verified.")

    # Exercise the model's fixed frequency/residual transforms using recovered RGB.
    mean = settings.get("normalize_mean", [0.485, 0.456, 0.406])
    std = settings.get("normalize_std", [0.229, 0.224, 0.225])
    rgb = Denormalize(mean, std)(val_images[:1]) if config["model"].get("input_normalized", True) else val_images[:1]
    ll, details = DWT2DHaar()(rgb)
    spectral = compute_spectral_features(rgb)
    residuals = SRMFilterBank(truncate_threshold=config.get("srm", {}).get("truncate_threshold", 3.0))(rgb)
    batch_checks["feature_checks"] = {
        "haar_ll_shape": list(ll.shape),
        "haar_detail_shape": list(details.shape),
        "fft_descriptor_shape": list(spectral.shape),
        "srm_residual_shape": list(residuals.shape),
    }

    manifest_path = output / "preprocessing_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "label", "label_name", "generator", "split", "pair_id"))
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key, "") for key in writer.fieldnames})

    summary = {
        "dataset_root": str(Path(data_dir).expanduser().resolve()),
        "image_size": settings.get("image_size", 224),
        "seed": settings.get("seed", 42),
        "records_after_integrity_filter": len(records),
        "split_counts": {split: len(values) for split, values in split_records.items()},
        "class_counts": {name: sum(record["label_name"] == name for record in records)
                         for name in ("real", "fake")},
        "batch_checks": batch_checks,
        "manifest": str(manifest_path),
        "note": "Source images were not rewritten. Resize/augmentation runs online in each loader; integrity filtering ran over the full dataset.",
    }
    summary_path = output / "preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Preprocess] Wrote manifest: {manifest_path}")
    print(f"[Preprocess] Wrote summary: {summary_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run real-dataset preprocessing checks or the demo workflow.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-dir", help="Dataset root containing real/ and fake/ or train/val/test folders.")
    parser.add_argument("--output-dir", help="Folder for the manifest and preprocessing summary.")
    parser.add_argument("--demo", action="store_true", help="Run the procedural demo instead of a real dataset.")
    args = parser.parse_args()
    data_dir = args.data_dir or load_config(args.config)["dataset"].get("data_dir")
    if args.demo:
        run_pipeline_demo()
    elif data_dir and Path(data_dir).is_dir():
        run_dataset_preprocessing(data_dir, args.config, args.output_dir)
    else:
        parser.error("Provide a valid --data-dir, configure dataset.data_dir, or pass --demo explicitly.")
