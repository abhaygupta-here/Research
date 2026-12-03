"""Train and test DDCAR-Net variants to compare enabled model components."""

import argparse
from copy import deepcopy
from pathlib import Path

from pipeline import add_data_arguments, config_from_args, resolve_device, seed_everything, write_json


VARIANTS = {
    "spatial_only": {
        "description": "RGB spatial stream",
        "use_spatial": True, "use_wavelet": False,
        "use_cross_attention": False, "use_quality_gate": False,
    },
    "wavelet_only": {
        "description": "Haar wavelet frequency stream",
        "use_spatial": False, "use_wavelet": True,
        "use_cross_attention": False, "use_quality_gate": False,
    },
    "concat": {
        "description": "Spatial and wavelet streams with concatenation",
        "use_spatial": True, "use_wavelet": True,
        "use_cross_attention": False, "use_quality_gate": False,
    },
    "cross_attention": {
        "description": "Spatial and wavelet streams with cross attention",
        "use_spatial": True, "use_wavelet": True,
        "use_cross_attention": True, "use_quality_gate": False,
    },
    "full": {
        "description": "Spatial and wavelet streams with cross attention and quality gate",
        "use_spatial": True, "use_wavelet": True,
        "use_cross_attention": True, "use_quality_gate": True,
    },
}


def run_ablation_study(args):
    from evaluation import evaluate_model
    from models import build_model
    from preprocessing.data_loader import build_dataloaders
    from training import Trainer, load_checkpoint

    config = config_from_args(args)
    for section, key, value in (
        ("training", "epochs", args.epochs),
        ("dataset", "image_size", args.image_size),
        ("model", "embed_dim", args.embed_dim),
    ):
        if value is not None:
            if value < 1:
                raise ValueError(f"{key.replace('_', '-')} must be positive.")
            config[section][key] = value
    if args.checkpoint_dir:
        config["experiment"]["checkpoint_dir"] = str(Path(args.checkpoint_dir).expanduser().resolve())
    seed = config["dataset"].get("seed", 42)
    device = resolve_device(config["experiment"].get("device", "auto"))
    selected = list(dict.fromkeys(args.variants or VARIANTS))
    unknown = set(selected) - set(VARIANTS)
    if unknown:
        raise ValueError(f"Unknown ablation variants: {', '.join(sorted(unknown))}")
    output = args.output or str(Path(config["experiment"].get("output_dir", "results")) / "ablation.json")
    result = {
        "data_source": config["dataset"].get("source", "folder"),
        "seed": seed,
        "selected_variants": selected,
        "test_split": "test",
        "complete": False,
        "variants": {},
    }
    for name in selected:
        variant = deepcopy(config)
        options = VARIANTS[name]
        variant["model"]["name"] = "DDCAR_Net"
        variant["model"]["ablation_variant"] = name
        variant["model"].update({key: value for key, value in options.items() if key != "description"})
        seed_everything(seed)
        train_loader, val_loader, test_loader, _ = build_dataloaders(variant)
        seed_everything(seed)
        model = build_model("DDCAR_Net", variant)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        print(f"[Ablation {name}] {options['description']}; {trainable_count:,} trainable parameters.")
        trainer = Trainer(model, train_loader, val_loader, variant, device=device, model_name="DDCAR_Net")
        checkpoint_path, history = trainer.fit(model_save_name=f"ablation_{name}_best.pt")
        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        threshold = checkpoint.get("decision_threshold", 0.5)
        metrics, generator_breakdown, _ = evaluate_model(model, test_loader, device=device, threshold=threshold)
        result["variants"][name] = {
            "description": options["description"],
            "config": deepcopy(variant),
            "parameters": parameter_count,
            "trainable_parameters": trainable_count,
            "checkpoint": str(Path(checkpoint_path).resolve()),
            "best_epoch": checkpoint["epoch"],
            "epochs_completed": len(history["train_loss"]),
            "validation_metrics": checkpoint["val_metrics"],
            "test_metrics": metrics,
            "generator_breakdown": generator_breakdown,
        }
        auc = "unavailable" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.4f}"
        print(f"[Ablation {name}] test accuracy={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}, AUROC={auc}")
        write_json(output, result)
        del trainer, model, checkpoint, train_loader, val_loader, test_loader
    result["complete"] = True
    print(f"Saved ablation results: {write_json(output, result)}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), help="Variants to train; defaults to all five")
    parser.add_argument("--epochs", type=int, help="Override epochs for every variant")
    parser.add_argument("--embed-dim", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--output", help="JSON result path; defaults to experiment.output_dir/ablation.json")
    run_ablation_study(parser.parse_args())


if __name__ == "__main__":
    main()
