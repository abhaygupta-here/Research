"""Reusable training loop for binary deepfake image detectors."""

import json
import math
from pathlib import Path

import torch
from torch import nn

from evaluation.metrics import compute_all_metrics

from .checkpoints import save_checkpoint
from .losses import SmoothBCELoss


def _plain_config(value):
    """Keep checkpoint metadata compatible with weights_only loading."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _plain_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_config(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Config values must be plain data, received {type(value).__name__}.")


def _trained_fake_generators(loader):
    records = getattr(getattr(loader, "dataset", None), "records", None)
    if records is None:
        return None
    generators = set()
    for record in records:
        if record.get("label") == 1:
            generator = record.get("generator")
            if not generator or str(generator).lower() == "unknown":
                return None
            generators.add(str(generator))
    return sorted(generators)


class Trainer:
    """Train a one-logit detector using dictionary batches and AdamW.

    Batches contain 'image' tensors and binary 'label' tensors, with real=0
    and fake=1. The best checkpoint includes architecture and preprocessing
    metadata so evaluation and inference can reproduce training settings.
    """

    def __init__(self, model, train_loader, val_loader, config, device=None, model_name=None):
        self.config = _plain_config(config)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.trained_fake_generators = _trained_fake_generators(train_loader)
        device = device or self.config.get("experiment", {}).get("device", "auto")
        if str(device) == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable; select device='cpu' or 'auto'.")
        self.model = model.to(self.device)
        self.model_name = str(model_name or self.config.get("model", {}).get("name") or type(model).__name__)
        train_cfg = self.config.get("training", {})
        self.epochs = int(train_cfg.get("epochs", 10))
        self.lr = float(train_cfg.get("learning_rate", 1e-4))
        self.weight_decay = float(train_cfg.get("weight_decay", 1e-5))
        self.patience = int(train_cfg.get("early_stopping_patience", 5))
        self.grad_clip = float(train_cfg.get("gradient_clip_norm", 1.0))
        self.min_delta = float(train_cfg.get("min_delta", 0.0))
        self.monitor = str(train_cfg.get("monitor", "roc_auc")).lower()
        self.threshold = float(self.config.get("inference", {}).get("threshold", self.config.get("evaluation", {}).get("threshold", 0.5)))
        if self.epochs <= 0:
            raise ValueError("training.epochs must be positive.")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("training.learning_rate must be positive and finite.")
        if any(not math.isfinite(value) or value < 0 for value in (self.weight_decay, self.grad_clip, self.min_delta)):
            raise ValueError("Weight decay, gradient clipping and min_delta must be finite and nonnegative.")
        if self.patience < 0:
            raise ValueError("Early stopping patience must be nonnegative (0 disables it).")
        if self.monitor not in {"roc_auc", "accuracy", "f1", "loss", "val_loss"}:
            raise ValueError("training.monitor must be roc_auc, accuracy, f1, or val_loss.")
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("The decision threshold must be in [0, 1].")
        if str(train_cfg.get("optimizer", "AdamW")).lower() != "adamw":
            raise ValueError("This trainer supports optimizer='AdamW'.")
        self.criterion = SmoothBCELoss(train_cfg.get("label_smoothing", 0.05))
        self.validation_criterion = SmoothBCELoss(0.0)
        parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("The model has no trainable parameters.")
        self.optimizer = torch.optim.AdamW(parameters, lr=self.lr, weight_decay=self.weight_decay)
        self.scheduler = self._build_scheduler(train_cfg)
        experiment_cfg = self.config.get("experiment", {})
        self.checkpoint_dir = Path(experiment_cfg.get("checkpoint_dir", "checkpoints"))
        self.log_dir = Path(experiment_cfg.get("log_dir", "logs"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.history = {"train_loss": [], "val_loss": [], "val_auc": [], "val_f1": [], "val_acc": [], "learning_rate": [], "epochs": []}

    def _build_scheduler(self, config):
        scheduler = str(config.get("scheduler", "CosineAnnealingLR")).lower()
        if scheduler in {"none", "null"}:
            return None
        if scheduler in {"cosine", "cosineannealinglr"}:
            min_lr = float(config.get("min_lr", 1e-6))
            if not math.isfinite(min_lr) or not 0 <= min_lr <= self.lr:
                raise ValueError("training.min_lr must be finite, nonnegative and no greater than learning_rate.")
            return torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs, eta_min=min_lr)
        if scheduler == "steplr":
            step_size = int(config.get("scheduler_step_size", 5))
            gamma = float(config.get("scheduler_gamma", 0.1))
            if step_size <= 0 or not math.isfinite(gamma) or not 0 < gamma <= 1:
                raise ValueError("StepLR requires a positive step size and gamma in (0, 1].")
            return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        if scheduler == "reducelronplateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="min")
        raise ValueError("Scheduler must be CosineAnnealingLR, StepLR, ReduceLROnPlateau, or none.")

    def _forward_batch(self, batch):
        images = batch["image"].to(self.device)
        labels = torch.as_tensor(batch["label"], device=self.device, dtype=torch.float32).reshape(-1)
        logits = self.model(images).reshape(-1)
        if logits.numel() != images.shape[0] or labels.numel() != images.shape[0]:
            raise ValueError("The model must return one logit per image with one corresponding label.")
        if not torch.isfinite(logits).all():
            raise ValueError("The model produced non-finite logits.")
        return logits, labels

    def train_epoch(self, epoch=None):
        """Train once and return the loss averaged over samples actually seen."""
        self.model.train()
        loss_sum = 0.0
        count = 0
        for batch in self.train_loader:
            self.optimizer.zero_grad(set_to_none=True)
            logits, labels = self._forward_batch(batch)
            loss = self.criterion(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError("Training produced a non-finite loss.")
            loss.backward()
            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip, error_if_nonfinite=True)
            self.optimizer.step()
            count += labels.numel()
            loss_sum += float(loss.detach()) * labels.numel()
        if not count:
            raise ValueError("Training loader is empty; add training samples or disable drop_last.")
        return loss_sum / count

    def validate(self):
        """Measure unsmoothed validation BCE and binary detection metrics."""
        self.model.eval()
        loss_sum = 0.0
        count = 0
        labels_all = []
        probabilities_all = []
        with torch.inference_mode():
            for batch in self.val_loader:
                logits, labels = self._forward_batch(batch)
                loss = self.validation_criterion(logits, labels)
                count += labels.numel()
                loss_sum += float(loss) * labels.numel()
                labels_all.extend(labels.cpu().tolist())
                probabilities_all.extend(torch.sigmoid(logits).cpu().tolist())
        if not count:
            raise ValueError("Validation loader is empty; provide a validation split.")
        metrics = compute_all_metrics(labels_all, probabilities_all, self.threshold)
        metrics["loss"] = loss_sum / count
        return metrics

    def _selection_score(self, metrics):
        if self.monitor in {"loss", "val_loss"} or metrics.get(self.monitor) is None:
            return -metrics["loss"], "val_loss"
        return metrics[self.monitor], self.monitor

    def _checkpoint(self, epoch, metrics, monitor):
        dataset_cfg = self.config.get("dataset", self.config.get("data", {}))
        preprocessing = dict(self.config.get("preprocessing", {}))
        for key in ("image_size", "normalize_mean", "normalize_std"):
            if key in dataset_cfg:
                preprocessing[key] = dataset_cfg[key]
        state = self.model.state_dict()
        return {
            "format_version": 1,
            "model_name": self.model_name,
            "model_config": self.config.get("model", {}),
            "preprocessing": preprocessing,
            "preprocessing_config": preprocessing,
            "class_mapping": {"real": 0, "fake": 1},
            "trained_fake_generators": self.trained_fake_generators,
            "decision_threshold": self.threshold,
            "model_state_dict": state,
            "state_dict": state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "epoch": epoch,
            "metrics": metrics,
            "val_metrics": metrics,
            "selection_metric": monitor,
            "config": self.config,
        }

    def fit(self, model_save_name="best_model.pt"):
        """Save the best model and JSON history; return their path and values."""
        filename = Path(model_save_name)
        if filename.name != str(model_save_name) or filename.suffix.lower() not in {".pt", ".pth"}:
            raise ValueError("model_save_name must be a filename ending in .pt or .pth.")
        best_path = self.checkpoint_dir / filename
        best_score = None
        stale_epochs = 0
        print(f"Training {self.model_name} on {self.device} for up to {self.epochs} epochs.", flush=True)
        for epoch in range(1, self.epochs + 1):
            learning_rate = self.optimizer.param_groups[0]["lr"]
            train_loss = self.train_epoch(epoch)
            metrics = self.validate()
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(metrics["loss"])
            elif self.scheduler is not None:
                self.scheduler.step()
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(metrics["loss"])
            self.history["val_auc"].append(metrics["roc_auc"])
            self.history["val_f1"].append(metrics["f1"])
            self.history["val_acc"].append(metrics["accuracy"])
            self.history["learning_rate"].append(learning_rate)
            self.history["epochs"].append({"epoch": epoch, "train_loss": train_loss, "validation": metrics, "learning_rate": learning_rate})
            score, monitor = self._selection_score(metrics)
            auc_text = "unavailable" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.4f}"
            print(f"Epoch {epoch:02d}: train_loss={train_loss:.4f}, val_loss={metrics['loss']:.4f}, accuracy={metrics['accuracy']:.4f}, f1={metrics['f1']:.4f}, AUROC={auc_text}", flush=True)
            if best_score is None or score > best_score + self.min_delta:
                best_score = score
                stale_epochs = 0
                save_checkpoint(self._checkpoint(epoch, metrics, monitor), best_path)
                print(f"Saved best checkpoint: {best_path}", flush=True)
            else:
                stale_epochs += 1
            history_path = self.log_dir / f"{filename.stem}_history.json"
            with history_path.open("w", encoding="utf-8") as handle:
                json.dump(self.history, handle, indent=2, allow_nan=False)
            if self.patience and stale_epochs >= self.patience:
                print(f"Early stopping after epoch {epoch}.", flush=True)
                break
        return str(best_path), self.history
