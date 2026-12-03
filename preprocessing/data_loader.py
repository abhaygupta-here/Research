"""Folder datasets; sample generation is an explicit demo option."""
from collections import defaultdict
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from .spatial_transforms import get_training_transforms, get_validation_transforms
from .integrity_filter import filter_dataset_leakage
from .sample_generator import generate_synthetic_benchmark_dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


class ForensicDataset(Dataset):
    def __init__(self, records, transform=None, perturbation_fn=None):
        self.records = list(records)
        self.transform = transform or get_validation_transforms()
        self.perturbation_fn = perturbation_fn

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        with Image.open(rec["path"]) as source:
            image = source.convert("RGB")
        if self.perturbation_fn is not None:
            # Robustness transforms run on decoded source RGB before the
            # deterministic validation transform resizes and normalizes it.
            image = self.perturbation_fn(image)
        return {"image": self.transform(image),
                "label": torch.tensor(float(rec["label"]), dtype=torch.float32),
                "generator": rec.get("generator", "unknown"), "path": str(rec["path"])}


def load_dataset_records(config, base_data_dir=None, num_samples=None):
    """Read pre-split folders or deterministically split root/{real,fake}.

    source='demo' enables procedural generation. Explicit num_samples retains
    the original notebooks' opt-in generation interface.
    """
    settings = config.get("dataset", {})
    root = Path(base_data_dir or settings.get("data_dir", "data/images")).expanduser().resolve()
    source = settings.get("source", "demo" if num_samples is not None else "folder")
    if source == "demo":
        return generate_synthetic_benchmark_dataset(
            str(root), num_samples_per_split=num_samples or settings.get("demo_samples_per_class", 200),
            seed=settings.get("seed", 42))
    if source != "folder":
        raise ValueError("dataset.source must be 'folder' or 'demo'.")
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}. Provide --data-dir with "
            "train/real, train/fake, val/real, val/fake, test/real, test/fake, "
            "or a class-folder dataset with real/ and fake/; "
            "use --demo only to verify the workflow with procedural images.")
    # A class-folder dataset has no supplied partitions. Split its normalized
    # image IDs so corresponding real/fake examples remain in one partition.
    if (root / "real").is_dir() and (root / "fake").is_dir() and not any(
        (root / split).is_dir() for split in ("train", "val", "test")
    ):
        return _load_paired_class_folders(root, settings)
    records = []
    for split in ("train", "val", "test"):
        for label, name in enumerate(("real", "fake")):
            class_dir = root / split / name
            if not class_dir.is_dir():
                continue
            for path in sorted(class_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    parts = path.relative_to(class_dir).parts
                    generator = "real_camera" if label == 0 else (parts[0] if len(parts) > 1 else "unknown")
                    records.append({"path": str(path), "label": label, "label_name": name,
                                    "generator": generator, "split": split})
    if not records:
        raise ValueError(f"No labeled images found in {root}; expected split/class folders.")
    return records


def _normalized_pair_id(path: Path, label: int) -> str:
    """Normalize conventional real/fake filename prefixes to a shared ID."""
    stem = path.stem
    prefixes = ("fake_", "fake-") if label == 1 else ("real_", "real-")
    for prefix in prefixes:
        if stem.casefold().startswith(prefix):
            stem = stem[len(prefix):]
            break
    return stem.casefold()


def _load_paired_class_folders(root: Path, settings: dict) -> list:
    """Create deterministic grouped splits from a root containing real/ and fake/."""
    ratios = settings.get("split_ratios", [0.70, 0.15, 0.15])
    if (not isinstance(ratios, (list, tuple)) or len(ratios) != 3
            or any(not isinstance(value, (int, float)) or value < 0 for value in ratios)
            or sum(ratios) <= 0):
        raise ValueError("dataset.split_ratios must contain three nonnegative values with a positive sum.")
    total_ratio = float(sum(ratios))
    ratios = [float(value) / total_ratio for value in ratios]
    groups = defaultdict(list)
    fake_generator = str(settings.get("fake_generator", "unknown"))
    for label, class_name in enumerate(("real", "fake")):
        class_dir = root / class_name
        files = sorted(path for path in class_dir.rglob("*")
                       if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
        for path in files:
            pair_id = _normalized_pair_id(path, label)
            groups[pair_id].append({
                "path": str(path), "label": label,
                "label_name": class_name,
                "generator": "real_camera" if label == 0 else fake_generator,
                "pair_id": pair_id,
            })
    if not groups or not any(rec["label"] == 0 for rows in groups.values() for rec in rows) \
            or not any(rec["label"] == 1 for rows in groups.values() for rec in rows):
        raise ValueError(f"Expected supported images in both {root / 'real'} and {root / 'fake'}.")

    ids = sorted(groups)
    random.Random(int(settings.get("seed", 42))).shuffle(ids)
    count = len(ids)
    train_end = int(count * ratios[0])
    val_end = train_end + int(count * ratios[1])
    assignments = {}
    for split, split_ids in (("train", ids[:train_end]),
                             ("val", ids[train_end:val_end]),
                             ("test", ids[val_end:])):
        assignments.update({pair_id: split for pair_id in split_ids})
    records = []
    for pair_id in sorted(groups):
        for record in groups[pair_id]:
            record["split"] = assignments[pair_id]
            records.append(record)
    id_counts = {split: len(ids_) for split, ids_ in (
        ("train", ids[:train_end]), ("val", ids[train_end:val_end]), ("test", ids[val_end:]))}
    print("[Data] Grouped class-folder split by normalized filename ID: "
          f"{count} IDs; " + ", ".join(f"{name}={value} IDs" for name, value in id_counts.items()) +
          f"; seed={settings.get('seed', 42)}.")
    return records


def clean_dataset_records(records, config):
    options = config.get("integrity", {})
    clean, summary = filter_dataset_leakage(
        records, hamming_threshold=options.get("hamming_distance_threshold", 4),
        enable_md5=options.get("enable_md5_dedup", True),
        enable_phash=options.get("enable_phash_filter", True),
        hash_size=options.get("phash_hash_size", 8),
        highfreq_factor=options.get("phash_highfreq_factor", 4))
    print(f"[Data] {len(clean)} clean images; {summary['total_purged']} excluded.")
    return clean, summary


def select_balanced_records(records, max_samples, seed=42):
    """Sample both labels and spread each label's budget over generator groups."""
    if max_samples is None or max_samples >= len(records):
        return list(records)
    if max_samples < 1:
        raise ValueError("max_samples must be positive.")
    rng = random.Random(seed)
    groups = defaultdict(list)
    used = defaultdict(int)
    for rec in records:
        groups[(rec["label"], rec.get("generator", "unknown"))].append(rec)
    for values in groups.values():
        rng.shuffle(values)
    labels = sorted({key[0] for key in groups})
    selected = []
    while groups and len(selected) < max_samples:
        for label in labels:
            candidates = [key for key in sorted(groups) if key[0] == label]
            if not candidates:
                continue
            key = min(candidates, key=lambda item: (used[item], item))
            selected.append(groups[key].pop())
            used[key] += 1
            if not groups[key]:
                del groups[key]
            if len(selected) >= max_samples:
                break
    return selected


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def validation_transform(config):
    settings = config.get("dataset", {})
    return get_validation_transforms(
        settings.get("image_size", 224),
        mean=settings.get("normalize_mean", [0.485, 0.456, 0.406]),
        std=settings.get("normalize_std", [0.229, 0.224, 0.225]),
        normalize=config.get("model", {}).get("input_normalized", True))


def make_evaluation_loader(records, config, perturbation_fn=None):
    if not records:
        raise ValueError("Evaluation split contains no usable images.")
    settings = config.get("dataset", {})
    return DataLoader(ForensicDataset(records, validation_transform(config), perturbation_fn),
        batch_size=settings.get("batch_size", 16), shuffle=False,
        num_workers=settings.get("num_workers", 0), worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(settings.get("seed", 42)))


def build_dataloaders(config, base_data_dir=None, num_samples=None):
    settings = config.get("dataset", {})
    records = load_dataset_records(config, base_data_dir, num_samples)
    clean, _ = clean_dataset_records(records, config)
    splits = {split: [r for r in clean if r["split"] == split] for split in ("train", "val", "test")}
    limit = settings.get("limit_per_split")
    if limit is not None:
        splits = {split: select_balanced_records(values, limit, settings.get("seed", 42))
                  for split, values in splits.items()}
    for split, values in splits.items():
        if not values:
            raise ValueError(f"{split} split is empty after integrity checks.")
        if {r["label"] for r in values} != {0, 1}:
            raise ValueError(f"{split} split must contain real and fake images.")
    transforms = get_training_transforms(
        settings.get("image_size", 224),
        mean=settings.get("normalize_mean", [0.485, 0.456, 0.406]),
        std=settings.get("normalize_std", [0.229, 0.224, 0.225]),
        augmentation_config=config.get("preprocessing", {}),
        normalize=config.get("model", {}).get("input_normalized", True))
    batch_size = settings.get("batch_size", 16)
    if settings.get("image_size", 224) <= 65 and (batch_size == 1 or len(splits["train"]) % batch_size == 1):
        raise ValueError("Small-image training would create a singleton BatchNorm batch. "
                         "Adjust batch-size/limit-per-split or use an image-size above 65.")
    train_loader = DataLoader(ForensicDataset(splits["train"], transforms),
        batch_size=settings.get("batch_size", 16), shuffle=True,
        num_workers=settings.get("num_workers", 0), drop_last=False,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(settings.get("seed", 42)))
    return (train_loader, make_evaluation_loader(splits["val"], config),
            make_evaluation_loader(splits["test"], config),
            [rec for split in ("train", "val", "test") for rec in splits[split]])
