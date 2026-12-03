"""Shared runtime helpers for the image detection workflow."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "detection.yaml"


def load_config(path=DEFAULT_CONFIG):
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    for key in ("dataset", "model", "training", "experiment", "evaluation"):
        config.setdefault(key, {})
    for section, key in (("dataset", "data_dir"), ("experiment", "checkpoint_dir"),
                         ("experiment", "output_dir"), ("experiment", "log_dir")):
        if key in config[section]:
            value = Path(config[section][key]).expanduser()
            config[section][key] = str(value if value.is_absolute() else ROOT / value)
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested="auto"):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch installation has no available CUDA device.")
    return device


def add_data_arguments(parser):
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-dir", help="Labeled split/class dataset directory")
    parser.add_argument("--demo", action="store_true", help="Use procedural images for a software check")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--limit-per-split", type=int, help="Balanced subset size for a development run")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default=None, help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--threads", type=int, help="Override PyTorch CPU thread count")


def config_from_args(args):
    config = load_config(args.config)
    dataset = config["dataset"]
    if args.data_dir:
        dataset["data_dir"] = str(Path(args.data_dir).expanduser().resolve())
    if args.demo:
        dataset["source"] = "demo"
        if not args.data_dir:
            dataset["data_dir"] = str(ROOT / "sample_data")
        print("[Demo] Procedural images: results only verify the software workflow.")
    for name in ("batch_size", "num_workers", "limit_per_split", "seed"):
        value = getattr(args, name, None)
        if value is not None:
            dataset[name] = value
    if dataset.get("batch_size", 16) < 1 or dataset.get("num_workers", 0) < 0:
        raise ValueError("batch-size must be positive and num-workers must be nonnegative.")
    if args.device:
        config["experiment"]["device"] = args.device
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("threads must be positive.")
        torch.set_num_threads(args.threads)
    seed_everything(dataset.get("seed", 42))
    return config


def write_json(path, value):
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
    return str(target.resolve())


def load_trained_model(checkpoint_path, device="cpu"):
    from models import build_model
    from training import load_checkpoint
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {path}")
    checkpoint = load_checkpoint(path, map_location="cpu")
    name = checkpoint.get("model_name")
    if not name:
        raise ValueError("Checkpoint has no model_name metadata; use a checkpoint produced by train.py.")
    config = deepcopy(checkpoint.get("config", {}))
    config["model"] = deepcopy(checkpoint.get("model_config", config.get("model", {})))
    config["model"]["pretrained"] = False
    config.setdefault("dataset", {})
    for key in ("image_size", "normalize_mean", "normalize_std"):
        if key in checkpoint.get("preprocessing", {}):
            config["dataset"][key] = checkpoint["preprocessing"][key]
    model = build_model(name, config)
    weights = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
    if weights is None:
        raise ValueError("Checkpoint contains no model weights.")
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    return model, config, checkpoint


def evaluation_context(args):
    from preprocessing.data_loader import load_dataset_records, clean_dataset_records, select_balanced_records
    config = config_from_args(args)
    device = resolve_device(config["experiment"].get("device", "auto"))
    model, saved, checkpoint = load_trained_model(args.checkpoint, device)
    config["model"] = deepcopy(saved["model"])
    for key in ("image_size", "normalize_mean", "normalize_std", "seed",
                "split_ratios", "fake_generator"):
        if key in saved.get("dataset", {}):
            config["dataset"][key] = saved["dataset"][key]
    records = load_dataset_records(config)
    records, summary = clean_dataset_records(records, config)
    records = [rec for rec in records if rec["split"] == args.split]
    records = select_balanced_records(records, config["dataset"].get("limit_per_split"),
                                      config["dataset"].get("seed", 42))
    if not records:
        raise ValueError(f"{args.split} split contains no usable images.")
    threshold = args.threshold if args.threshold is not None else checkpoint.get("decision_threshold", 0.5)
    return model, config, device, records, threshold, summary


def evaluation_parser(description):
    parser = argparse.ArgumentParser(description=description)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--output")
    return parser
