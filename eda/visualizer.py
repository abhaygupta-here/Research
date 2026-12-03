import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
import cv2

from preprocessing.frequency_transforms import extract_fft_magnitude_spectrum, DWT2DHaar
from preprocessing.srm_filters import apply_laplacian_residual, SRMFilterBank
from .spectral_analysis import compute_radial_psd


def _fft_power(image):
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    gray = gray - gray.mean()
    return np.abs(np.fft.fftshift(np.fft.fft2(gray))) ** 2 / gray.size


class ForensicVisualizer:
    def __init__(self, output_dir: str = "reports/figures", dpi: int = 300):
        self.output_dir = output_dir
        self.dpi = dpi
        os.makedirs(output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid", palette="muted")
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 14
        })

    def plot_dataset_distributions(self, profile: dict, filename: str = "dataset_distribution.png"):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        splits = profile.get("splits", {})
        axes[0].bar(splits.keys(), splits.values(), color=["#2b5c8f", "#d95f02", "#7570b3"])
        axes[0].set_title("Dataset Split Partitions", fontweight="bold")
        axes[0].set_ylabel("Image Count")
        for i, (k, v) in enumerate(splits.items()):
            axes[0].text(i, v + max(splits.values())*0.02, f"{v:,}", ha="center", fontweight="bold")

        classes = profile.get("classes", {})
        axes[1].pie(classes.values(), labels=[k.capitalize() for k in classes.keys()],
                   autopct="%1.1f%%", colors=["#2ca02c", "#d62728"], startangle=90,
                   explode=[0.05]*len(classes), shadow=True)
        axes[1].set_title("Class Balance (Real vs Fake)", fontweight="bold")

        generators = profile.get("generators", {})
        bars = axes[2].barh(list(generators.keys()), list(generators.values()), color="#1f77b4")
        axes[2].set_title("Generator Family Proportions", fontweight="bold")
        axes[2].set_xlabel("Sample Count")

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        return save_path

    def plot_spectral_comparison(self, real_path: str, fake_paths: dict, filename: str = "spectral_2d_fft_analysis.png"):
        num_items = 1 + len(fake_paths)
        fig, axes = plt.subplots(2, num_items, figsize=(3.8 * num_items, 7.5), squeeze=False)
        radial_profiles = {}

        real_img = Image.open(real_path).convert("RGB").resize((256, 256))
        real_fft = extract_fft_magnitude_spectrum(real_img)
        r_radii, r_psd = compute_radial_psd(_fft_power(real_img))
        radial_profiles["Real Camera"] = (r_radii, r_psd)

        axes[0, 0].imshow(real_img)
        axes[0, 0].set_title("Real Photographic", fontweight="bold")
        axes[0, 0].axis("off")
        
        im0 = axes[1, 0].imshow(real_fft, cmap="magma")
        axes[1, 0].set_title("2D FFT Spectrum", fontweight="bold")
        axes[1, 0].axis("off")

        for col_idx, (gen_name, path) in enumerate(fake_paths.items(), start=1):
            if os.path.exists(path):
                img = Image.open(path).convert("RGB").resize((256, 256))
                fft_mag = extract_fft_magnitude_spectrum(img)
                radii, psd = compute_radial_psd(_fft_power(img))
                radial_profiles[gen_name] = (radii, psd)

                axes[0, col_idx].imshow(img)
                axes[0, col_idx].set_title(f"Fake: {gen_name}", fontweight="bold")
                axes[0, col_idx].axis("off")

                axes[1, col_idx].imshow(fft_mag, cmap="magma")
                axes[1, col_idx].set_title(f"2D FFT ({gen_name})", fontweight="bold")
                axes[1, col_idx].axis("off")

        plt.suptitle("Frequency Domain Forensic Analysis: 2D FFT Magnitude Spectra", fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        fig_rad, ax_rad = plt.subplots(figsize=(9, 5))
        for label, (radii, psd) in radial_profiles.items():
            style = "-" if label == "Real Camera" else "--"
            lw = 2.5 if label == "Real Camera" else 1.8
            ax_rad.plot(radii, psd, label=label, linestyle=style, linewidth=lw)
        
        ax_rad.set_title("1D Radial Azimuthal Power Spectral Density (PSD)", fontweight="bold")
        ax_rad.set_xlabel("Normalized Radial Spatial Frequency ($f / f_{max}$)")
        ax_rad.set_ylabel("Mean FFT Power Density")
        ax_rad.set_yscale("log")
        ax_rad.legend(loc="upper right")
        plt.tight_layout()
        rad_save_path = os.path.join(self.output_dir, "radial_power_spectral_density.png")
        plt.savefig(rad_save_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        return save_path

    def plot_wavelet_subband_grid(self, sample_img_path: str, filename: str = "wavelet_subbands_dwt.png"):
        img = Image.open(sample_img_path).convert("RGB").resize((224, 224))
        img_np = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0)

        dwt = DWT2DHaar()
        ll, high = dwt(img_tensor)
        
        lh = high[:, 0:3, :, :].squeeze(0).permute(1, 2, 0).numpy()
        hl = high[:, 3:6, :, :].squeeze(0).permute(1, 2, 0).numpy()
        hh = high[:, 6:9, :, :].squeeze(0).permute(1, 2, 0).numpy()
        ll = ll.squeeze(0).permute(1, 2, 0).numpy()

        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        
        axes[0, 0].imshow(np.clip(ll, 0, 1))
        axes[0, 0].set_title("Approximation (LL Subband)", fontweight="bold")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(np.abs(lh), cmap="viridis")
        axes[0, 1].set_title("Horizontal High-Pass (LH Subband)", fontweight="bold")
        axes[0, 1].axis("off")

        axes[1, 0].imshow(np.abs(hl), cmap="viridis")
        axes[1, 0].set_title("Vertical High-Pass (HL Subband)", fontweight="bold")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(np.abs(hh), cmap="viridis")
        axes[1, 1].set_title("Diagonal High-Pass (HH Subband)", fontweight="bold")
        axes[1, 1].axis("off")

        plt.suptitle("2D Discrete Wavelet Transform (Haar Wavelet) Subband Decomposition", fontsize=13, fontweight="bold", y=0.96)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        return save_path

    def plot_noise_residual_maps(self, real_path: str, fake_path: str, filename: str = "noise_residual_analysis.png"):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        
        r_img = Image.open(real_path).convert("RGB").resize((224, 224))
        f_img = Image.open(fake_path).convert("RGB").resize((224, 224))
        
        r_np = np.array(r_img, dtype=np.float32)
        f_np = np.array(f_img, dtype=np.float32)
        
        axes[0, 0].imshow(r_img)
        axes[0, 0].set_title("Real Image (Spatial)", fontweight="bold")
        axes[0, 0].axis("off")

        axes[1, 0].imshow(f_img)
        axes[1, 0].set_title("Fake Image (Spatial)", fontweight="bold")
        axes[1, 0].axis("off")

        r_lap = apply_laplacian_residual(r_np)
        f_lap = apply_laplacian_residual(f_np)

        axes[0, 1].imshow(np.abs(r_lap), cmap="inferno")
        axes[0, 1].set_title("Real: Laplacian Residual", fontweight="bold")
        axes[0, 1].axis("off")

        axes[1, 1].imshow(np.abs(f_lap), cmap="inferno")
        axes[1, 1].set_title("Fake: Laplacian Residual", fontweight="bold")
        axes[1, 1].axis("off")

        srm_bank = SRMFilterBank()
        r_tensor = torch.from_numpy(r_np.transpose(2, 0, 1) / 255.0).unsqueeze(0)
        f_tensor = torch.from_numpy(f_np.transpose(2, 0, 1) / 255.0).unsqueeze(0)

        r_srm = srm_bank(r_tensor).squeeze(0)[1].numpy()
        f_srm = srm_bank(f_tensor).squeeze(0)[1].numpy()

        axes[0, 2].imshow(np.abs(r_srm), cmap="cividis")
        axes[0, 2].set_title("Real: SRM 2nd-Order Residual", fontweight="bold")
        axes[0, 2].axis("off")

        axes[1, 2].imshow(np.abs(f_srm), cmap="cividis")
        axes[1, 2].set_title("Fake: SRM 2nd-Order Residual", fontweight="bold")
        axes[1, 2].axis("off")

        plt.suptitle("Forensic Steganalysis & Noise Residual Fingerprint Analysis", fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        return save_path

    def plot_generator_comparison_matrix(self, matrix_df, filename: str = "generator_forensic_comparison.png"):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        sns.barplot(data=matrix_df, x="Generator", y="HF Energy Ratio (E_HF)", hue="Generator", ax=axes[0], palette="viridis", legend=False)
        axes[0].set_title("High-Frequency Spectral Energy Ratio ($E_{HF}$)", fontweight="bold")
        axes[0].tick_params(axis="x", rotation=30)

        sns.barplot(data=matrix_df, x="Generator", y="Spectral Entropy (H_spec)", hue="Generator", ax=axes[1], palette="mako", legend=False)
        axes[1].set_title("Spectral Shannon Entropy ($H_{spectral}$)", fontweight="bold")
        axes[1].tick_params(axis="x", rotation=30)

        plt.suptitle("Cross-Generator Forensic Discrepancy Matrix", fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        return save_path
