"""Regression checks for real-data loading, integrity, sampling and transforms."""

from collections import Counter
from copy import deepcopy
from argparse import Namespace
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from eda.spatial_analysis import analyze_spatial_distributions
from eda.spectral_analysis import compute_spectral_eda_metrics
from preprocessing.data_loader import (
    build_dataloaders,
    clean_dataset_records,
    load_dataset_records,
    make_evaluation_loader,
    select_balanced_records,
)
from preprocessing.integrity_filter import _PerceptualHashIndex, hamming_distance


WORKSPACE = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.temporary_directory = TemporaryDirectory(prefix="workflow_test_", dir=WORKSPACE)
        self.root = Path(self.temporary_directory.name).resolve()
        # The automatically removed fixture must stay inside this workspace.
        self.root.relative_to(WORKSPACE.resolve())
        self.addCleanup(self.temporary_directory.cleanup)

    def image(self, relative_path, color=(20, 100, 200), pixels=None):
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        source = Image.fromarray(pixels) if pixels is not None else Image.new("RGB", (24, 24), color)
        source.save(path)
        return str(path)

    def record(self, path, label=0, split="train", generator="real_camera"):
        return {"path": path, "label": label, "split": split, "generator": generator}

    def test_missing_folder_fails_without_generating_images(self):
        missing = self.root / "missing_dataset"
        config = {"dataset": {"data_dir": str(missing)}}
        with patch("preprocessing.data_loader.generate_synthetic_benchmark_dataset") as generate:
            with self.assertRaisesRegex(FileNotFoundError, "--data-dir") as raised:
                load_dataset_records(config)
        self.assertIn("--demo", str(raised.exception))
        generate.assert_not_called()
        self.assertFalse(missing.exists())

    def test_folder_loader_preserves_labels_splits_and_generators(self):
        expected = {
            self.image("train/real/camera.png"): ("train", 0, "real_camera"),
            self.image("train/fake/Generator_A/generated.png"): ("train", 1, "Generator_A"),
            self.image("val/fake/plain.jpg"): ("val", 1, "unknown"),
            self.image("test/real/photo.tiff"): ("test", 0, "real_camera"),
        }
        (self.root / "train" / "fake" / "notes.txt").write_text("ignored", encoding="utf-8")
        with patch("preprocessing.data_loader.generate_synthetic_benchmark_dataset") as generate:
            records = load_dataset_records({"dataset": {"source": "folder", "data_dir": str(self.root)}})
        generate.assert_not_called()
        observed = {rec["path"]: (rec["split"], rec["label"], rec["generator"]) for rec in records}
        self.assertEqual(observed, expected)

    def test_class_folders_make_deterministic_pair_safe_splits(self):
        for number in range(20):
            self.image(f"real/{number:05d}.png", color=(number, 10, 20))
            self.image(f"fake/fake_{number:05d}.png", color=(number, 30, 40))
        config = {"dataset": {"source": "folder", "data_dir": str(self.root),
                              "split_ratios": [0.70, 0.15, 0.15], "seed": 17,
                              "fake_generator": "FaceFusion"}}
        records = load_dataset_records(config)
        assignments = {}
        labels_by_id = {}
        for record in records:
            assignments.setdefault(record["pair_id"], set()).add(record["split"])
            labels_by_id.setdefault(record["pair_id"], set()).add(record["label"])
        self.assertEqual(len(records), 40)
        self.assertTrue(all(len(splits) == 1 for splits in assignments.values()))
        self.assertTrue(all(labels == {0, 1} for labels in labels_by_id.values()))
        self.assertEqual({name: sum(next(iter(splits)) == name for splits in assignments.values())
                          for name in ("train", "val", "test")},
                         {"train": 14, "val": 3, "test": 3})
        self.assertTrue(all(record["generator"] == "FaceFusion" for record in records
                            if record["label"] == 1))
        second = load_dataset_records(config)
        self.assertEqual({r["pair_id"]: r["split"] for r in records if r["label"] == 0},
                         {r["pair_id"]: r["split"] for r in second if r["label"] == 0})

    def test_exact_duplicates_and_corrupted_files_are_counted_separately(self):
        original = self.image("original.png")
        duplicate = self.root / "duplicate.png"
        duplicate.write_bytes(Path(original).read_bytes())
        corrupt = self.root / "broken.png"
        corrupt.write_bytes(b"this is not a PNG")
        records = [
            self.record(original),
            self.record(str(duplicate), label=1, split="val"),
            self.record(str(corrupt)),
            self.record(str(self.root / "missing.jpg")),
        ]
        clean, summary = clean_dataset_records(records, {
            "integrity": {"enable_md5_dedup": True, "enable_phash_filter": False},
        })
        self.assertEqual(clean, records[:1])
        self.assertEqual(summary["purged_exact_md5"], 1)
        self.assertEqual(summary["purged_near_phash"], 0)
        self.assertEqual(summary["purged_corrupted"], 2)
        self.assertEqual(summary["total_purged"], 3)

    def test_integrity_flags_and_perceptual_threshold_are_honored(self):
        original = self.image("original.png")
        duplicate = self.root / "duplicate.png"
        duplicate.write_bytes(Path(original).read_bytes())
        records = [self.record(original), self.record(str(duplicate), label=1, split="test")]
        cases = [
            ({"enable_md5_dedup": False, "enable_phash_filter": False}, 2, 0, 0),
            ({"enable_md5_dedup": True, "enable_phash_filter": False}, 1, 1, 0),
            ({"enable_md5_dedup": False, "enable_phash_filter": True,
              "hamming_distance_threshold": 1}, 1, 0, 1),
            ({"enable_md5_dedup": False, "enable_phash_filter": True,
              "hamming_distance_threshold": 0}, 2, 0, 0),
        ]
        for options, count, exact, near in cases:
            with self.subTest(options=options):
                clean, summary = clean_dataset_records(records, {"integrity": options})
                self.assertEqual(len(clean), count)
                self.assertEqual(summary["purged_exact_md5"], exact)
                self.assertEqual(summary["purged_near_phash"], near)

    def test_same_split_cross_label_pairs_are_not_phash_purged(self):
        real_path = self.image("paired_real.png")
        fake_path = self.root / "paired_fake.png"
        fake_path.write_bytes(Path(real_path).read_bytes())
        clean, summary = clean_dataset_records([
            self.record(real_path, label=0, split="train"),
            self.record(str(fake_path), label=1, split="train", generator="FaceFusion"),
        ], {"integrity": {"enable_md5_dedup": False, "enable_phash_filter": True,
                          "hamming_distance_threshold": 4}})
        self.assertEqual(len(clean), 2)
        self.assertEqual(summary["purged_near_phash"], 0)

    def test_truncated_jpeg_is_rejected_even_without_perceptual_hashing(self):
        path = Path(self.image("truncated.jpg"))
        path.write_bytes(path.read_bytes()[:-10])
        clean, summary = clean_dataset_records([self.record(str(path))], {
            "integrity": {"enable_md5_dedup": False, "enable_phash_filter": False},
        })
        self.assertEqual(clean, [])
        self.assertEqual(summary["purged_corrupted"], 1)

    def test_balanced_sampling_covers_generators_deterministically(self):
        records = [self.record(f"real_{i}.png") for i in range(30)]
        records.extend(self.record(f"{generator}_{i}.png", label=1, generator=generator)
                       for generator in ("Generator_A", "Generator_B", "Generator_C") for i in range(30))
        selected = select_balanced_records(records, 12, seed=101)
        self.assertEqual(selected, select_balanced_records(records, 12, seed=101))
        self.assertEqual(Counter(rec["label"] for rec in selected), {0: 6, 1: 6})
        self.assertEqual(Counter(rec["generator"] for rec in selected if rec["label"] == 1),
                         {"Generator_A": 2, "Generator_B": 2, "Generator_C": 2})
        self.assertEqual(len({rec["path"] for rec in selected}), 12)
        self.assertEqual(len(records), 120)

    def test_perceptual_hash_index_matches_brute_force_conflicts(self):
        rng = random.Random(31)
        groups = [("train", 0), ("train", 1), ("val", 0), ("test", 1), (None, None)]

        def brute_conflict(accepted, value, group, threshold):
            candidate_hash = f"{value:016b}"
            return any(previous_group[0] != group[0]
                       and hamming_distance(f"{previous_value:016b}", candidate_hash) < threshold
                       for previous_value, previous_group in accepted)

        for threshold in (0, 1, 2, 4, 7, 17):
            with self.subTest(threshold=threshold):
                index = _PerceptualHashIndex()
                accepted = []
                for _ in range(250):
                    if accepted and rng.random() < 0.65:
                        value, _ = rng.choice(accepted)
                        # Mix exact duplicate hashes with several nearby hashes.
                        for bit in rng.sample(range(16), rng.randrange(4)):
                            value ^= 1 << bit
                    else:
                        value = rng.getrandbits(16)
                    group = rng.choice(groups)
                    rec = {"split": group[0], "label": group[1]}
                    expected = brute_conflict(accepted, value, group, threshold)
                    self.assertEqual(index.conflicts(value, rec, threshold - 1), expected)
                    if not expected:
                        accepted.append((value, group))
                        index.add(value, rec)
                # Queries after insertion also cover duplicate nodes carrying
                # several accepted groups when threshold=0 disables filtering.
                for _ in range(50):
                    value = rng.getrandbits(16)
                    group = rng.choice(groups)
                    query_threshold = rng.randrange(8)
                    rec = {"split": group[0], "label": group[1]}
                    self.assertEqual(index.conflicts(value, rec, query_threshold - 1),
                                     brute_conflict(accepted, value, group, query_threshold))

    def test_eda_uses_balanced_samples_instead_of_the_first_records(self):
        rng = np.random.default_rng(7)
        records = []
        for label, generator in ((0, "real_camera"), (1, "Generator_A"),
                                 (1, "Generator_B"), (1, "Generator_C")):
            pixels = rng.integers(20, 230, size=(24, 24, 3), dtype=np.uint8)
            path = self.image(f"{generator}.png", pixels=pixels)
            records.extend(self.record(path, label=label, generator=generator) for _ in range(8))
        spatial = analyze_spatial_distributions(records, max_samples=8)
        spectral = compute_spectral_eda_metrics(records, max_samples=8)
        self.assertEqual(spatial["real"]["sample_count"], 4)
        self.assertEqual(spatial["fake"]["sample_count"], 4)
        self.assertEqual(set(spectral), {"real_camera", "Generator_A", "Generator_B", "Generator_C"})
        self.assertEqual(spectral["real_camera"]["sample_count"], 4)
        self.assertEqual(sum(values["sample_count"] for values in spectral.values()), 8)

    def test_training_and_validation_honor_raw_or_normalized_inputs(self):
        colors = {0: (20, 100, 200), 1: (200, 100, 20)}
        for split in ("train", "val", "test"):
            for label, class_name in enumerate(("real", "fake")):
                for number in range(2):
                    self.image(f"{split}/{class_name}/{number}.png", color=colors[label])
        base_config = {
            "dataset": {"source": "folder", "data_dir": str(self.root), "image_size": 16,
                        "batch_size": 2, "num_workers": 0, "seed": 42,
                        "normalize_mean": [0.2, 0.3, 0.4], "normalize_std": [0.3, 0.4, 0.5]},
            "integrity": {"enable_md5_dedup": False, "enable_phash_filter": False},
            "preprocessing": {"horizontal_flip_prob": 0, "color_jitter": {}},
        }
        mean = torch.tensor(base_config["dataset"]["normalize_mean"])
        std = torch.tensor(base_config["dataset"]["normalize_std"])
        for normalized in (False, True):
            with self.subTest(input_normalized=normalized):
                config = deepcopy(base_config)
                config["model"] = {"input_normalized": normalized}
                train, validation, test, _ = build_dataloaders(config)
                for name, loader in (("train", train), ("val", validation), ("test", test)):
                    with self.subTest(loader=name):
                        for batch in loader:
                            for image, label in zip(batch["image"], batch["label"]):
                                expected = torch.tensor(colors[int(label)], dtype=torch.float32) / 255
                                if normalized:
                                    expected = (expected - mean) / std
                                self.assertTrue(torch.allclose(image, expected[:, None, None].expand_as(image), atol=1e-6))

    def test_evaluation_restores_saved_input_contract(self):
        from pipeline import evaluation_context

        path = self.image("test_image.png")
        record = self.record(path, split="test")
        runtime = {
            "model": {"input_normalized": True},
            "dataset": {"image_size": 224, "batch_size": 2, "num_workers": 0},
            "experiment": {"device": "cpu"},
        }
        saved = {
            "model": {"input_normalized": False, "name": "DDCAR_Net"},
            "dataset": {"image_size": 16, "normalize_mean": [0.2, 0.3, 0.4],
                        "normalize_std": [0.3, 0.4, 0.5]},
        }
        args = Namespace(checkpoint="unused.pt", split="test", threshold=None)
        with patch("pipeline.config_from_args", return_value=runtime), \
                patch("pipeline.load_trained_model", return_value=(torch.nn.Identity(), saved, {})), \
                patch("preprocessing.data_loader.load_dataset_records", return_value=[record]), \
                patch("preprocessing.data_loader.clean_dataset_records", return_value=([record], {})):
            _, config, _, records, _, _ = evaluation_context(args)
        self.assertFalse(config["model"]["input_normalized"])
        self.assertEqual(config["dataset"]["image_size"], 16)
        self.assertEqual(config["dataset"]["normalize_mean"], saved["dataset"]["normalize_mean"])
        batch = next(iter(make_evaluation_loader(records, config)))
        expected = torch.tensor([20, 100, 200], dtype=torch.float32) / 255
        self.assertEqual(tuple(batch["image"].shape), (1, 3, 16, 16))
        self.assertTrue(torch.allclose(batch["image"][0], expected[:, None, None].expand(3, 16, 16)))


if __name__ == "__main__":
    unittest.main()
