"""Grad-CAM for the binary detector; class 0 is real and class 1 is fake."""

from numbers import Integral

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F


def select_target_layer(model: nn.Module) -> nn.Module:
    """Select the final spatial feature map of a supported detector.

    ViT token sequences need a separate explanation method. Pass an explicit
    layer to GradCAM for other architectures that expose a BCHW feature map.
    """
    candidates = (
        "spatial_branch.proj",
        "frequency_branch.proj",
        "backbone.layer4",
        "backbone.features",
        "features",
    )
    for name in candidates:
        try:
            return model.get_submodule(name)
        except AttributeError:
            continue
    raise ValueError(
        "This model has no supported convolutional feature layer for Grad-CAM. "
        "Use DDCAR-Net, ResNet, EfficientNet, or the frequency baseline, or "
        "supply a target layer with a BCHW output."
    )


class GradCAM:
    """Generate a heatmap without changing parameter gradients or train modes.

    Use as a context manager to release its forward hook reliably::

        with GradCAM(model) as cam:
            heatmap = cam.generate_heatmap(image_tensor, target_class=1)
            overlay = cam.overlay_heatmap(original_image, heatmap)
    """

    def __init__(self, model: nn.Module, target_layer=None):
        self.model = model
        if target_layer is None:
            target_layer = select_target_layer(model)
        elif isinstance(target_layer, str):
            try:
                target_layer = model.get_submodule(target_layer)
            except AttributeError as exc:
                raise ValueError(f"Unknown target layer: {target_layer}") from exc
        if not isinstance(target_layer, nn.Module):
            raise TypeError("target_layer must be a module or a module name.")
        if not any(target_layer is module for module in model.modules()):
            raise ValueError("target_layer must belong to model.")
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.hook_handles = [target_layer.register_forward_hook(self._capture)]

    def _capture(self, module, inputs, output):
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise ValueError("Grad-CAM target layer must return a BCHW tensor.")
        self.activations = output

    def generate_heatmap(self, input_tensor: torch.Tensor, target_class=1) -> np.ndarray:
        """Return a normalized HxW float32 map for one transformed input image.

        Binary logits use +logit for fake and -logit for real. Multiclass
        classifiers use the requested class logit. A zero map means there is
        no positive activation for that target; it is not a confidence score.
        """
        if not self.hook_handles:
            raise RuntimeError("GradCAM is closed; create a new instance.")
        if not isinstance(input_tensor, torch.Tensor):
            raise TypeError("input_tensor must be a torch.Tensor.")
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError("Grad-CAM expects one image with shape [1, C, H, W].")
        if not input_tensor.is_floating_point():
            raise ValueError("Grad-CAM expects a floating-point input tensor.")
        if not isinstance(target_class, Integral) or target_class < 0:
            raise ValueError("target_class must be a nonnegative integer.")

        train_modes = [(module, module.training) for module in self.model.modules()]
        self.activations = None
        self.gradients = None
        try:
            self.model.eval()
            # Cloning inside this context also supports a tensor produced by
            # an outer inference_mode block and completely frozen models.
            with torch.inference_mode(False), torch.enable_grad():
                inputs = input_tensor.detach().clone().requires_grad_(True)
                logits = self.model(inputs)
                if isinstance(logits, tuple):
                    logits = logits[0]
                if not isinstance(logits, torch.Tensor):
                    raise ValueError("The model must return classification logits.")
                if logits.numel() == 1:
                    if target_class not in (0, 1):
                        raise ValueError("A binary detector supports target_class 0 or 1.")
                    score = logits.reshape(()) * (1 if target_class == 1 else -1)
                elif logits.ndim == 2 and logits.shape[0] == 1:
                    if target_class >= logits.shape[1]:
                        raise ValueError("target_class is outside the model's class range.")
                    score = logits[0, target_class]
                else:
                    raise ValueError("Expected a single binary logit or shape [1, classes].")

                activations = self.activations
                if activations is None:
                    raise ValueError("The target layer was not used in the model's forward pass.")
                if not activations.requires_grad:
                    raise ValueError("The target feature map is detached from the model's graph.")
                # autograd.grad never writes to model parameter .grad values.
                gradients = torch.autograd.grad(score, activations)[0]
                weights = gradients.mean(dim=(-2, -1), keepdim=True)
                heatmap = F.relu((weights * activations).sum(dim=1, keepdim=True))
                heatmap = F.interpolate(
                    heatmap, size=inputs.shape[-2:], mode="bilinear", align_corners=False
                )[0, 0]
                minimum = heatmap.min()
                span = heatmap.max() - minimum
                heatmap = (heatmap - minimum) / span.clamp_min(1e-8)
                return heatmap.detach().cpu().float().numpy()
        finally:
            # Preserve mixed module modes as well as the root model's state.
            for module, training in train_modes:
                module.training = training
            self.activations = None
            self.gradients = None

    @staticmethod
    def overlay_heatmap(pil_image: Image.Image, heatmap: np.ndarray, alpha=0.5) -> Image.Image:
        """Blend a JET map over the original RGB image at its original size."""
        import cv2

        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1.")
        heatmap = np.asarray(heatmap, dtype=np.float32)
        if heatmap.ndim != 2 or heatmap.size == 0 or not np.isfinite(heatmap).all():
            raise ValueError("heatmap must be a nonempty, finite 2D array.")
        image = np.asarray(pil_image.convert("RGB"), dtype=np.float32)
        heatmap = cv2.resize(np.clip(heatmap, 0, 1), (image.shape[1], image.shape[0]))
        colors = cv2.applyColorMap(np.uint8(heatmap * 255), cv2.COLORMAP_JET)
        colors = cv2.cvtColor(colors, cv2.COLOR_BGR2RGB).astype(np.float32)
        blended = np.clip(alpha * colors + (1 - alpha) * image, 0, 255).astype(np.uint8)
        return Image.fromarray(blended)

    def remove_hooks(self):
        """Release hooks and captured activations; safe to call repeatedly."""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()
        self.activations = None
        self.gradients = None

    close = remove_hooks

    def __enter__(self):
        if not self.hook_handles:
            raise RuntimeError("GradCAM is closed; create a new instance.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.remove_hooks()
