"""Focused checks for smoothing, best checkpoint selection and metadata."""

from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from training import SmoothBCELoss, Trainer, load_checkpoint
from training.trainer import _trained_fake_generators


class TrainingTests(unittest.TestCase):
    def test_smoothing_matches_expected_targets(self):
        logits = torch.tensor([[-1.0], [1.0]])
        labels = torch.tensor([0.0, 1.0])
        actual = SmoothBCELoss(0.2)(logits, labels)
        expected = F.binary_cross_entropy_with_logits(logits.reshape(-1), torch.tensor([0.1, 0.9]))
        self.assertTrue(torch.allclose(actual, expected))
        with self.assertRaises(ValueError):
            SmoothBCELoss(1.0)
        with self.assertRaises(ValueError):
            SmoothBCELoss()(logits, torch.tensor([0.0, 2.0]))

    def test_first_checkpoint_saved_when_auc_is_zero(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            model = nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model.weight.fill_(1)
            data = [{"image": torch.tensor([-2.0]), "label": torch.tensor(1)}, {"image": torch.tensor([2.0]), "label": torch.tensor(0)}]
            loader = DataLoader(data, batch_size=2)
            config = self._config(directory)
            trainer = Trainer(model, loader, loader, config, device="cpu", model_name="test_model")
            checkpoint_path, history = trainer.fit("tiny.pt")
            checkpoint = load_checkpoint(checkpoint_path)
            self.assertTrue(Path(checkpoint_path).is_file())
            self.assertEqual(checkpoint["model_name"], "test_model")
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertEqual(checkpoint["metrics"]["roc_auc"], 0.0)
            self.assertEqual(checkpoint["preprocessing"]["image_size"], 16)
            self.assertEqual(checkpoint["class_mapping"], {"real": 0, "fake": 1})
            self.assertIsNone(checkpoint["trained_fake_generators"])
            self.assertEqual(len(history["train_loss"]), 1)
            restored = nn.Linear(1, 1, bias=False)
            restored.load_state_dict(checkpoint["model_state_dict"])
            self.assertTrue(torch.equal(restored.weight, model.weight))
            self.assertTrue((Path(directory) / "tiny_history.json").is_file())

    def test_single_class_validation_falls_back_to_loss(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            model = nn.Linear(1, 1)
            data = [{"image": torch.tensor([0.0]), "label": torch.tensor(0)}]
            loader = DataLoader(data)
            trainer = Trainer(model, loader, loader, self._config(directory), device="cpu")
            checkpoint_path, history = trainer.fit()
            checkpoint = load_checkpoint(checkpoint_path)
            self.assertIsNone(history["val_auc"][0])
            self.assertEqual(checkpoint["selection_metric"], "val_loss")

    def test_generator_provenance_is_sorted_and_unknown_is_unavailable(self):
        class RecordList(list):
            pass
        dataset = RecordList([])
        dataset.records = [{"label": 1, "generator": "B"}, {"label": 1, "generator": "A"}, {"label": 0, "generator": "camera"}, {"label": 1, "generator": "B"}]
        loader = DataLoader(dataset)
        self.assertEqual(_trained_fake_generators(loader), ["A", "B"])
        dataset.records.append({"label": 1, "generator": "unknown"})
        self.assertIsNone(_trained_fake_generators(loader))

    @staticmethod
    def _config(directory):
        return {
            "dataset": {"image_size": 16, "normalize_mean": [0.5] * 3, "normalize_std": [0.5] * 3},
            "model": {"name": "test_model", "pretrained": False},
            "training": {"epochs": 1, "learning_rate": 0.001},
            "experiment": {"checkpoint_dir": directory, "log_dir": directory},
            "preprocessing": {"interpolation": "bicubic"},
        }


if __name__ == "__main__":
    unittest.main()
