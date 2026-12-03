"""Inference over labeled loaders, with per-sample and generator results."""

from collections import defaultdict

import torch

from .metrics import compute_all_metrics


def _metadata_values(batch, key, count, default):
    values = batch.get(key)
    if values is None:
        return [default] * count
    if isinstance(values, str):
        if count != 1:
            raise ValueError(f"Batch metadata '{key}' must have one value per image.")
        return [values]
    values = list(values)
    if len(values) != count:
        raise ValueError(f"Batch metadata '{key}' must have one value per image.")
    return values


def evaluate_model(model, data_loader, device=None, threshold=0.5):
    """Return (overall metrics, generator metrics, sample predictions).

    Batches need 'image' and 'label'; 'generator' and 'path' are optional.
    Classification uses one logit per image and a threshold on P(fake).
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    was_training = model.training
    model.eval()
    labels_all = []
    probabilities_all = []
    generators_all = []
    paths_all = []
    try:
        with torch.inference_mode():
            for batch in data_loader:
                images = batch["image"].to(device)
                labels = torch.as_tensor(batch["label"]).reshape(-1)
                logits = model(images).reshape(-1)
                count = images.shape[0]
                if logits.numel() != count or labels.numel() != count:
                    raise ValueError("The model must return one logit per image with one corresponding label.")
                if not torch.isfinite(logits).all():
                    raise ValueError("The model produced non-finite logits.")
                probabilities = torch.sigmoid(logits).cpu().tolist()
                labels_all.extend(labels.cpu().tolist())
                probabilities_all.extend(probabilities)
                generators_all.extend(_metadata_values(batch, "generator", count, "unknown"))
                paths_all.extend(_metadata_values(batch, "path", count, None))
    finally:
        model.train(was_training)
    metrics = compute_all_metrics(labels_all, probabilities_all, threshold)
    grouped = defaultdict(lambda: {"labels": [], "probabilities": []})
    predictions = []
    for label, probability, generator, path in zip(labels_all, probabilities_all, generators_all, paths_all):
        generator = str(generator)
        predicted_label = int(probability >= threshold)
        grouped[generator]["labels"].append(label)
        grouped[generator]["probabilities"].append(probability)
        predictions.append({
            "path": str(path) if path is not None else None,
            "true_label": int(label),
            "predicted_label": predicted_label,
            "predicted_class": "fake" if predicted_label else "real",
            "pred_prob": float(probability),
            "fake_probability": float(probability),
            "generator": generator,
        })
    generator_breakdown = {
        generator: compute_all_metrics(values["labels"], values["probabilities"], threshold)
        for generator, values in grouped.items()
    }
    return metrics, generator_breakdown, predictions
