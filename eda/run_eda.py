import os
import time
import json
import argparse
import csv
from pathlib import Path
from pipeline import load_config, ROOT
from preprocessing.data_loader import load_dataset_records, clean_dataset_records

from eda.dataset_profiler import profile_dataset_distributions, generate_dataset_summary_table
from eda.spatial_analysis import analyze_spatial_distributions
from eda.spectral_analysis import compute_spectral_eda_metrics
from eda.wavelet_analysis import analyze_wavelet_subbands
from eda.noise_residual_analysis import analyze_noise_residuals
from eda.generator_comparison import compute_generator_forensic_matrix
from eda.visualizer import ForensicVisualizer


def run_full_eda(config_path=None, data_dir=None, demo=False, skip_integrity_scan=False,
                 output_dir=None, manifest_path=None, sample_size=None):
    print("=" * 75)
    print("        EXPLORATORY DATA ANALYSIS (EDA) FOR DEEPFAKE FORENSICS        ")
    print("=" * 75)

    config = load_config(config_path or ROOT / "configs" / "detection.yaml")
    if demo:
        config["dataset"]["source"] = "demo"
    if output_dir:
        config.setdefault("eda", {})["output_dir"] = output_dir
    if sample_size is not None:
        if sample_size < 1:
            raise ValueError("sample_size must be a positive integer.")
        config.setdefault("eda", {})["sample_size_for_eda"] = sample_size
    output_path = Path(config.get("eda", {}).get("output_dir", "reports"))
    output_dir = str(output_path if output_path.is_absolute() else ROOT / output_path)
    sample_size = config.get("eda", {}).get("sample_size_for_eda", 150)
    fig_dir = os.path.join(output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    visualizer = ForensicVisualizer(output_dir=fig_dir, dpi=config.get("eda", {}).get("figure_dpi", 300))

    print("\n[PHASE 1] Loading & Deduplicating Dataset Records...")
    if manifest_path:
        with Path(manifest_path).expanduser().open(newline="", encoding="utf-8") as handle:
            raw_records = list(csv.DictReader(handle))
        required = {"path", "label", "label_name", "generator", "split"}
        if not raw_records or not required.issubset(raw_records[0]):
            raise ValueError(f"Manifest must contain columns: {', '.join(sorted(required))}")
        for record in raw_records:
            record["label"] = int(record["label"])
        clean_records = raw_records
        integrity_note = ("Using the cleaned manifest from the full preprocessing scan; "
                          "the dataset integrity scan was not repeated.")
        print(f" -> Loaded {len(clean_records)} records from preprocessing manifest.")
    else:
        raw_records = load_dataset_records(config, base_data_dir=data_dir)
    if not manifest_path and skip_integrity_scan:
        clean_records = raw_records
        integrity_note = ("Full-dataset integrity and duplicate filtering was skipped for this EDA run. "
                          "Sampled images are still opened by the analysis steps.")
        print(f" -> Using all {len(clean_records)} indexed records; full integrity scan skipped.")
    elif not manifest_path:
        clean_records, purge_summary = clean_dataset_records(raw_records, config)
        integrity_note = (f"Full-dataset integrity filtering ran; {purge_summary['total_purged']} "
                          "duplicate, leakage, or unreadable records were excluded.")
        print(f" -> Active clean records: {len(clean_records)} (Purged {purge_summary['total_purged']} duplicates/leaks)")

    print("\n[PHASE 2] Profiling Dataset Distributions & Metadata...")
    profile = profile_dataset_distributions(clean_records)
    summary_table_md = generate_dataset_summary_table(profile)
    print(summary_table_md)
    dist_plot = visualizer.plot_dataset_distributions(profile)
    print(f" -> Saved Dataset Distribution Plot: '{dist_plot}'")

    print("\n[PHASE 3] Computing Spatial Pixel & Color Distribution Metrics...")
    spatial_res = analyze_spatial_distributions(clean_records, max_samples=sample_size)
    print(f" -> Real RGB RG-Correlation: {spatial_res['real']['rg_correlation']:.4f}")
    print(f" -> Fake RGB RG-Correlation: {spatial_res['fake']['rg_correlation']:.4f}")

    print("\n[PHASE 4] Performing 2D FFT & Spectral Energy Analysis...")
    spectral_summary = compute_spectral_eda_metrics(clean_records, max_samples=sample_size)
    
    real_sample = next(r["path"] for r in clean_records if r["label"] == 0)
    fake_samples = {}
    for gen in sorted({r.get("generator", "unknown") for r in clean_records if r["label"] == 1})[:4]:
        matching = [r["path"] for r in clean_records if r.get("generator") == gen]
        if matching:
            fake_samples[gen] = matching[0]

    spec_plot = visualizer.plot_spectral_comparison(real_sample, fake_samples)
    print(f" -> Saved Spectral 2D FFT & Radial PSD Plots: '{spec_plot}'")

    print("\n[PHASE 5] Performing 2D Wavelet Subband Decomposition...")
    wavelet_summary = analyze_wavelet_subbands(clean_records, max_samples=sample_size)
    wavelet_plot = visualizer.plot_wavelet_subband_grid(real_sample)
    print(f" -> Saved Wavelet Subband Decomposition Grid: '{wavelet_plot}'")

    print("\n[PHASE 6] Performing Noise Residual & SRM Filter Analysis...")
    noise_summary = analyze_noise_residuals(clean_records, max_samples=sample_size)
    first_fake = next(r["path"] for r in clean_records if r["label"] == 1)
    noise_plot = visualizer.plot_noise_residual_maps(real_sample, first_fake)
    print(f" -> Saved Noise Residual Comparison Plot: '{noise_plot}'")

    print("\n[PHASE 7] Synthesizing Cross-Generator Comparative Matrix...")
    matrix_df = compute_generator_forensic_matrix(spectral_summary, wavelet_summary, noise_summary)
    print(matrix_df.to_string(index=False))
    gen_matrix_plot = visualizer.plot_generator_comparison_matrix(matrix_df)
    print(f" -> Saved Generator Comparison Plot: '{gen_matrix_plot}'")

    print("\n[PHASE 8] Compiling Master EDA Report...")
    # Markdown table formatting
    try:
        matrix_table_md = matrix_df.to_markdown(index=False)
    except Exception:
        matrix_table_md = matrix_df.to_string(index=False)

    report_content = f"""# Comprehensive Forensic Exploratory Data Analysis (EDA) Report
**Generated on:** {time.strftime('%Y-%m-%d %H:%M:%S')}  
**Target:** AI-Generated & Synthetic Image Forensics Benchmark
**Integrity screening:** {integrity_note}
**Images used for per-image forensic statistics:** {min(sample_size, len(clean_records))}

---

## 1. Executive Summary & Dataset Distribution

{summary_table_md}

![Dataset Distributions](figures/dataset_distribution.png)

---

## 2. Spatial Domain Pixel & Color Statistics

| Channel / Metric | Real Photographic (Mean ± Std) | Fake Generative (Mean ± Std) | Real Skewness | Fake Skewness |
| :--- | :--- | :--- | :--- | :--- |
| **Red (R)** | {spatial_res['real']['r']['mean']:.3f} ± {spatial_res['real']['r']['std']:.3f} | {spatial_res['fake']['r']['mean']:.3f} ± {spatial_res['fake']['r']['std']:.3f} | {spatial_res['real']['r']['skewness']:.3f} | {spatial_res['fake']['r']['skewness']:.3f} |
| **Green (G)** | {spatial_res['real']['g']['mean']:.3f} ± {spatial_res['real']['g']['std']:.3f} | {spatial_res['fake']['g']['mean']:.3f} ± {spatial_res['fake']['g']['std']:.3f} | {spatial_res['real']['g']['skewness']:.3f} | {spatial_res['fake']['g']['skewness']:.3f} |
| **Blue (B)** | {spatial_res['real']['b']['mean']:.3f} ± {spatial_res['real']['b']['std']:.3f} | {spatial_res['fake']['b']['mean']:.3f} ± {spatial_res['fake']['b']['std']:.3f} | {spatial_res['real']['b']['skewness']:.3f} | {spatial_res['fake']['b']['skewness']:.3f} |
| **R-G Correlation** | {spatial_res['real']['rg_correlation']:.4f} | {spatial_res['fake']['rg_correlation']:.4f} | — | — |

---

## 3. Spectral & Frequency Domain Analysis (2D FFT)

The figures below visualize the supplied images. Procedural demo patterns are software checks and do not establish detection performance on actual generator outputs.

![2D FFT Magnitude Spectra](figures/spectral_2d_fft_analysis.png)
![1D Radial PSD](figures/radial_power_spectral_density.png)

---

## 4. Multi-Scale Wavelet Subband Decomposition (2D DWT)

The 2D Discrete Wavelet Transform (Haar Wavelet) separates approximation low frequencies from high-frequency horizontal, vertical, and diagonal subbands ($LH, HL, HH$).

![Wavelet Subband Grid](figures/wavelet_subbands_dwt.png)

---

## 5. Steganalysis SRM Residuals & Noise Fingerprints

Spatial Rich Model (SRM) high-pass filtering exposes generator noise residuals that are imperceptible in standard RGB representations.

![Noise Residual Analysis](figures/noise_residual_analysis.png)

---

## 6. Cross-Generator Forensic Discrepancy Matrix

{matrix_table_md}

![Generator Comparison Matrix](figures/generator_forensic_comparison.png)

---
*Report automatically generated by Forensic EDA Suite.*
"""
    report_path = os.path.join(output_dir, "EDA_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f" -> Master EDA Report generated at '{report_path}'")

    json_path = os.path.join(output_dir, "EDA_SUMMARY_METRICS.json")
    summary_data = {
        "dataset_profile": profile,
        "spatial_statistics": spatial_res,
        "spectral_statistics": spectral_summary,
        "wavelet_statistics": wavelet_summary,
        "noise_statistics": noise_summary
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f" -> Metrics JSON saved at '{json_path}'")

    print("\n" + "=" * 75)
    print("             EDA PIPELINE COMPLETED SUCCESSFULLY!             ")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile labeled images and extract forensic features")
    parser.add_argument("--config", default=str(ROOT / "configs" / "detection.yaml"))
    parser.add_argument("--data-dir")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--skip-integrity-scan", action="store_true",
                        help="Skip the slow full-dataset image validation and duplicate scan for EDA.")
    parser.add_argument("--output-dir",
                        help="Report folder; defaults to the path in the config (or reports).")
    parser.add_argument("--manifest",
                        help="Use a cleaned preprocessing_manifest.csv and avoid repeating its full scan.")
    parser.add_argument("--sample-size", type=int,
                        help="Images used for per-image statistics; use the full clean-record count for all images.")
    args = parser.parse_args()
    run_full_eda(args.config, args.data_dir, args.demo,
                 args.skip_integrity_scan, args.output_dir, args.manifest,
                 args.sample_size)


