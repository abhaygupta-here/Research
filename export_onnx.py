"""Export trained DDCAR-Net checkpoint to ONNX (+ optional INT8 quantization) for low-RAM serving."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

from onnx_inference import compute_spectral_features_np
from pipeline import load_trained_model


class DDCAROnnxWrapper(nn.Module):
    """Wraps DDCARNet so FFT spectral descriptors are passed as a plain float32 input."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, spectral_metrics: torch.Tensor) -> torch.Tensor:
        m = self.model
        rgb = m.rgb_adapter(x)
        gamma = x.new_ones(x.shape[0], 1, 1, 1)

        feat_s = m.spatial_branch(x) if m.use_spatial else None
        feat_w = m.frequency_branch(rgb) if m.use_wavelet else None
        if feat_s is not None and feat_w is not None and feat_s.shape[-2:] != feat_w.shape[-2:]:
            feat_w = F.interpolate(feat_w, size=feat_s.shape[-2:], mode="bilinear", align_corners=False)

        if m.quality_gate is not None:
            gamma = m.quality_gate.mlp(spectral_metrics).unsqueeze(-1).unsqueeze(-1)

        if m.use_spatial and m.use_wavelet:
            if m.use_cross_attention:
                inter_feat, _ = m.cross_attention(feat_s, feat_w)
                fused_feat = feat_s + gamma * inter_feat
            else:
                concat_feat = torch.cat([feat_s, gamma * feat_w], dim=1)
                fused_feat = m.static_proj(concat_feat)
        elif m.use_spatial:
            fused_feat = feat_s
        else:
            fused_feat = gamma * feat_w

        pooled = m.pool(fused_feat).flatten(1)
        return m.classifier(pooled).squeeze(-1)


def export_model(checkpoint_path: str, output_onnx: str, quantize_int8: bool = True):
    model, config, checkpoint = load_trained_model(checkpoint_path, "cpu")
    model.eval()
    image_size = int(config.get("dataset", {}).get("image_size", 224))
    mean = config.get("dataset", {}).get("normalize_mean", [0.485, 0.456, 0.406])
    std = config.get("dataset", {}).get("normalize_std", [0.229, 0.224, 0.225])
    threshold = float(checkpoint.get("decision_threshold", 0.5))

    wrapper = DDCAROnnxWrapper(model).eval()
    dummy_x = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    dummy_rgb = model.rgb_adapter(dummy_x).detach().numpy()
    dummy_spec = torch.from_numpy(compute_spectral_features_np(dummy_rgb))

    out_path = Path(output_onnx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_x, dummy_spec),
        str(out_path),
        input_names=["image", "spectral_metrics"],
        output_names=["logit"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    # Inline any external data files into a single self-contained ONNX file if created
    onnx_model = onnx.load(str(out_path))
    onnx.save(onnx_model, str(out_path))
    for ext_file in out_path.parent.glob(f"{out_path.name}.data*"):
        ext_file.unlink(missing_ok=True)

    meta = {
        "model_name": checkpoint.get("model_name", "DDCAR_Net"),
        "image_size": image_size,
        "normalize_mean": mean,
        "normalize_std": std,
        "input_normalized": bool(config.get("model", {}).get("input_normalized", True)),
        "decision_threshold": threshold,
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    result = {"fp32_path": str(out_path), "fp32_mb": round(out_path.stat().st_size / 1048576, 2)}
    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q_path = out_path.with_name(f"{out_path.stem}_int8.onnx")
        quantize_dynamic(str(out_path), str(q_path), weight_type=QuantType.QInt8)
        q_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        result["int8_path"] = str(q_path)
        result["int8_mb"] = round(q_path.stat().st_size / 1048576, 2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/ddcar_net_best.pt")
    parser.add_argument("--output", default="checkpoints/ddcar_net.onnx")
    parser.add_argument("--no-int8", action="store_true")
    args = parser.parse_args()
    info = export_model(args.checkpoint, args.output, quantize_int8=not args.no_int8)
    print(json.dumps(info, indent=2))
