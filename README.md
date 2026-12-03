# Deepfake Image Detection

Code for dataset inspection, preprocessing, DDCAR-Net and baseline training,
evaluation, and image prediction. Labels are **real=0** and **fake=1**.

The existing `sample_data/` contains procedural demo images. Use `--demo`
only to verify the software. A labeled dataset is required for actual training.

## Install

```bash
python -m pip install -r requirements.txt
```

Use the CUDA-enabled PyTorch build required by your college's training machine.
The workflow selects CUDA when available; `--device cuda` requires a working GPU.
Pretrained backbone downloads are disabled by default; `--pretrained` enables them.

## Dataset

Supply either pre-split images in this layout (generator subfolders are optional):

```text
dataset/
  train/
    real/
    fake/GeneratorName/
  val/
    real/
    fake/GeneratorName/
  test/
    real/
    fake/GeneratorName/
```

Or supply two class folders without copying/rearranging the images:

```text
FFHQ-FaceFusion-10k/
  real/00005.png
  fake/fake_00005.png
```

For this class-folder layout, the loader normalizes the `fake_` filename prefix,
groups matching IDs, and makes deterministic train/validation/test splits using
`dataset.split_ratios` and `dataset.seed`. Matching real/fake IDs stay together.
The current default is 70/15/15, so 5,000 paired IDs produce 3,500/750/750 pairs.
Set `dataset.fake_generator` to the dataset's documented fake source. The loader
preserves supplied splits when the pre-split layout is used. Both layouts exclude
unreadable files and exact duplicates; perceptual near-duplicates are filtered
across split boundaries. Near-duplicate matching is a heuristic. Split IDs and
generator names must reflect the dataset's actual provenance.

## Train, evaluate, and predict

Run these commands from this project folder:

```bash
python train.py --data-dir /path/to/FFHQ-FaceFusion-10k --epochs 15 --device cuda --num-workers 4
python evaluate.py --data-dir /path/to/dataset --checkpoint checkpoints/ddcar_net_best.pt
python inference.py --image /path/to/image.jpg --checkpoint checkpoints/ddcar_net_best.pt --explain
```

Detection settings live in `configs/detection.yaml`. Available models:
`DDCAR_Net`, `ResNet50`, `EfficientNet_B4`, `ViT_B16`, and
`Frequency_ResNet`. The implemented DDCAR spatial backbone is ResNet34 and its
frequency transform is a single-level Haar DWT. Predictions are model scores.

Checkpoints store architecture, image size, normalization, class mapping,
generator provenance, and training state. Evaluation and inference use saved
preprocessing settings. They require a checkpoint produced by this workflow;
legacy checkpoints from the previous project need an explicit migration.

A short CPU workflow check:

```bash
python train.py --demo --model ddcar_wavelet_only --epochs 1 --image-size 64 --embed-dim 32 --batch-size 4 --limit-per-split 8 --threads 1
python evaluate.py --demo --checkpoint checkpoints/ddcar_wavelet_only_best.pt --limit-per-split 8 --threads 1
```

Use the default 224px inputs for training. Small-image development runs need
batches of at least two images without a singleton trailing batch (at 65px or below).

## Other code workflows

To run full preprocessing and EDA on the real class-folder dataset from PowerShell, run preprocessing first. Its full integrity scan writes a cleaned split manifest; EDA then reuses that manifest instead of scanning every image again:

```powershell
python -m preprocessing.run_preprocessing --config configs/detection.yaml --data-dir "C:\Users\thisa\Music\FFHQ-FaceFusion-10k" --output-dir reports/FFHQ_FaceFusion_10k/full_preprocessing
python -m eda.run_eda --config configs/detection.yaml --manifest reports/FFHQ_FaceFusion_10k/full_preprocessing/preprocessing_manifest.csv --output-dir reports/FFHQ_FaceFusion_10k/full_eda --sample-size 10000
```

The preprocessing command runs the full readability, exact-duplicate, and
perceptual near-duplicate scan, checks transformed batches from all three
splits, and writes a CSV manifest plus JSON summary. The EDA command reads that
cleaned manifest and calculates per-image statistics on all 10,000 images.
Use a smaller `--sample-size` for a quicker exploratory run. EDA can
also scan directly with `--data-dir` when no manifest is available. The workflow
does not create transformed copies: resizing and training augmentation are
applied online during training. The full scan can take substantial time on a
laptop. `--skip-integrity-scan` is available for quick EDA previews but should
be omitted for the full scan.

The procedural demo is opt-in only:

```powershell
python -m preprocessing.run_preprocessing --demo
```

```bash
python -m eda.run_eda --data-dir /path/to/dataset
python -m preprocessing.run_preprocessing
python cross_generator.py --data-dir /path/to/dataset --checkpoint checkpoints/ddcar_net_best.pt
python robustness.py --data-dir /path/to/dataset --checkpoint checkpoints/ddcar_net_best.pt
python ablation.py --data-dir /path/to/dataset --epochs 15
python explain.py --image-dir /path/to/images --checkpoint checkpoints/ddcar_net_best.pt
python -B -m unittest discover -v
```

Detection, model, EDA, and preprocessing settings are unified in `configs/detection.yaml` (with root `config.yaml` synced for backward compatibility). EDA samples
across labels/generators and records feature sample counts.
All unit tests are consolidated in `tests/` (`tests/test_workflow.py`, `tests/test_training.py`, `tests/test_metrics.py`).

Generator evaluation compares each fake group with real controls. The saved
training provenance determines whether a generator was seen or unseen;
unknown provenance stays unknown. Robustness uses the configured severities.
All metrics are computed from supplied images and weights; no performance
claims or research artifacts are included.

## Code layout

- `eda/`: dataset, RGB, FFT, wavelet and residual analysis.
- `preprocessing/`: folder loaders, integrity checks and image transforms.
- `models/`: DDCAR-Net and four baselines.
- `training/`: loss, training loop and checkpoint I/O.
- `evaluation/`: binary metrics and labeled-image evaluation.
- `explainability/`: Grad-CAM and FFT previews.
- Root scripts: training, evaluation, inference, generator tests, robustness,
  ablations and batch explanations.

Runtime checkpoints, logs, results, and datasets are ignored by Git.
