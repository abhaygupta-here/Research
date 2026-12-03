"""Focused correctness checks for scores and evaluator batch handling."""

import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader

from evaluation import compute_all_metrics, evaluate_model


class MetricTests(unittest.TestCase):
    def test_binary_metrics_and_confusion_matrix(self):
        metrics = compute_all_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["f1"], 0.5)
        self.assertEqual(metrics["roc_auc"], 0.75)
        self.assertAlmostEqual(metrics["average_precision"], 5 / 6)

    def test_single_class_ranking_metrics_are_unavailable(self):
        for labels in ([0, 0], [1, 1]):
            with self.subTest(labels=labels):
                metrics = compute_all_metrics(labels, [0.1, 0.9])
                self.assertIsNone(metrics["roc_auc"])
                self.assertIsNone(metrics["average_precision"])
                self.assertIsNone(metrics["roc_curve"])
                self.assertFalse(metrics["ranking_metrics_available"])
                self.assertEqual(metrics["confusion_matrix"][0][0] + metrics["confusion_matrix"][0][1] + metrics["confusion_matrix"][1][0] + metrics["confusion_matrix"][1][1], 2)

    def test_invalid_input_is_rejected(self):
        for labels, probabilities in (([], []), ([0, 1], [0.5]), ([0.5], [0.5]), ([2], [0.5]), ([0], [float("nan")]), ([1], [1.5])):
            with self.subTest(labels=labels, probabilities=probabilities):
                with self.assertRaises(ValueError):
                    compute_all_metrics(labels, probabilities)

    def test_evaluator_accepts_column_logits_and_optional_metadata(self):
        model = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1)
        data = [{"image": torch.tensor([-2.0]), "label": torch.tensor(0)}, {"image": torch.tensor([2.0]), "label": torch.tensor(1)}]
        metrics, groups, predictions = evaluate_model(model, DataLoader(data, batch_size=2), device="cpu")
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(groups["unknown"]["count"], 2)
        self.assertEqual(predictions[1]["predicted_label"], 1)
        self.assertIsNone(predictions[1]["path"])
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
