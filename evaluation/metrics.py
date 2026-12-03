"""Binary detection metrics, with explicit handling of absent classes."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_all_metrics(y_true, y_probs, threshold=0.5):
    """Measure predictions where scores are P(fake) and labels are 0 or 1.

    AUROC and average precision require both classes for this workflow; they
    are returned as None when a split/group contains only one class. The ROC
    and PR curves are likewise absent in that case, rather than invented.
    """
    labels = np.asarray(y_true, dtype=float).reshape(-1)
    probabilities = np.asarray(y_probs, dtype=float).reshape(-1)
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("The decision threshold must be in [0, 1].")
    if labels.size == 0:
        raise ValueError("Cannot compute metrics for an empty dataset.")
    if labels.shape != probabilities.shape:
        raise ValueError("Labels and predicted probabilities must have equal lengths.")
    if not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary: real=0, fake=1.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predicted P(fake) values must be finite and in [0, 1].")
    labels = labels.astype(int)
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    both_classes = np.unique(labels).size == 2
    roc_auc = float(roc_auc_score(labels, probabilities)) if both_classes else None
    average_precision = float(average_precision_score(labels, probabilities)) if both_classes else None
    roc_values = None
    pr_values = None
    if both_classes:
        fpr, tpr, _ = roc_curve(labels, probabilities)
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        roc_values = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        pr_values = {"precision": precision.tolist(), "recall": recall.tolist()}
    return {
        "count": int(labels.size),
        "threshold": threshold,
        "class_counts": {"real": int((labels == 0).sum()), "fake": int((labels == 1).sum())},
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "pr_auc": average_precision,
        "ranking_metrics_available": both_classes,
        "confusion_matrix": matrix.tolist(),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "roc_curve": roc_values,
        "pr_curve": pr_values,
    }
