"""Binary image classifiers. Every model returns one raw logit per image."""

from .baselines import EfficientNetBaseline, FrequencyBaseline, ResNet50Baseline, ViTBaseline
from .proposed import (
    BidirectionalCrossAttention, DDCARNet, FrequencyBranch,
    FrequencyQualityGate, SpatialBranch,
)


def build_model(model_name, config=None):
    """Build from a full project config or its ``model`` section.

    Inputs use dataset RGB normalization by default. Outputs are logits for
    label 1 (fake). ImageNet weights download only if ``pretrained`` is true.
    """
    config = config or {}
    model_config = config.get("model", config)
    dataset_config = config.get("dataset", {})
    name = str(model_name).lower().replace("-", "_")
    dropout = float(model_config.get("dropout", model_config.get("dropout_rate", 0.2)))
    pretrained = bool(model_config.get("pretrained", False))
    rgb_kwargs = {
        "input_normalized": bool(model_config.get("input_normalized", True)),
        "normalize_mean": dataset_config.get("normalize_mean", [0.485, 0.456, 0.406]),
        "normalize_std": dataset_config.get("normalize_std", [0.229, 0.224, 0.225]),
    }
    variants = {
        "ddcar_spatial_only": {"use_spatial": True, "use_wavelet": False},
        "ddcar_wavelet_only": {"use_spatial": False, "use_wavelet": True},
        "ddcar_no_cross_attention": {"use_cross_attention": False},
        "ddcar_no_quality_gate": {"use_quality_gate": False},
    }
    if name in {"ddcar_net", "proposed", "ddcarnet"} or name in variants:
        if model_config.get("spatial_backbone", "resnet34").lower() != "resnet34":
            raise ValueError("DDCAR-Net implements spatial_backbone='resnet34'.")
        if model_config.get("wavelet_type", "haar").lower() != "haar":
            raise ValueError("DDCAR-Net implements wavelet_type='haar'.")
        if int(model_config.get("wavelet_levels", 1)) != 1:
            raise ValueError("DDCAR-Net implements one wavelet level.")
        if int(model_config.get("wavelet_channels", 9)) != 9:
            raise ValueError("RGB Haar high-frequency subbands require 9 channels.")
        options = {
            key: bool(model_config.get(key, True))
            for key in ("use_spatial", "use_wavelet", "use_cross_attention", "use_quality_gate")
        }
        options.update(variants.get(name, {}))
        return DDCARNet(
            embed_dim=int(model_config.get("embed_dim", 512)),
            num_heads=int(model_config.get("num_heads", model_config.get("num_attention_heads", 8))),
            dropout=dropout, pretrained=pretrained, **rgb_kwargs, **options,
        )
    if name in {"resnet50", "resnet_50", "cnndetect"}:
        return ResNet50Baseline(pretrained=pretrained, dropout_rate=dropout)
    if name in {"efficientnet_b4", "efficientnet"}:
        return EfficientNetBaseline(pretrained=pretrained, dropout_rate=dropout)
    if name in {"vit_b16", "vit_b_16", "vit"}:
        return ViTBaseline(
            pretrained=pretrained, dropout_rate=dropout,
            image_size=int(dataset_config.get("image_size", model_config.get("image_size", 224))),
        )
    if name in {"frequency_resnet", "frequency_baseline", "freq"}:
        return FrequencyBaseline(dropout_rate=dropout, **rgb_kwargs)
    raise ValueError(f"Unknown model name: {model_name}")


__all__ = [
    "build_model", "ResNet50Baseline", "EfficientNetBaseline", "ViTBaseline",
    "FrequencyBaseline", "DDCARNet", "SpatialBranch", "FrequencyBranch",
    "BidirectionalCrossAttention", "FrequencyQualityGate",
]
