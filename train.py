"""Train DDCAR-Net or a baseline on a labeled image dataset."""
import argparse
from pathlib import Path
from pipeline import add_data_arguments, config_from_args, resolve_device, seed_everything, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--model", help="DDCAR_Net, ResNet50, EfficientNet_B4, ViT_B16, Frequency_ResNet")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--embed-dim", type=int)
    parser.add_argument("--pretrained", action="store_true", help="Allow pretrained backbone download")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--output-name")
    args = parser.parse_args()
    from models import build_model
    from preprocessing.data_loader import build_dataloaders
    from training import Trainer
    config = config_from_args(args)
    for key, value in (("epochs", args.epochs), ("learning_rate", args.lr)):
        if value is not None:
            config["training"][key] = value
    if args.image_size is not None:
        config["dataset"]["image_size"] = args.image_size
    if args.embed_dim is not None:
        config["model"]["embed_dim"] = args.embed_dim
    if args.pretrained:
        config["model"]["pretrained"] = True
    if args.checkpoint_dir:
        config["experiment"]["checkpoint_dir"] = str(Path(args.checkpoint_dir).resolve())
    name = args.model or config["model"].get("name", "DDCAR_Net")
    config["model"]["name"] = name
    device = resolve_device(config["experiment"].get("device", "auto"))
    train_loader, val_loader, _, _ = build_dataloaders(config)
    seed_everything(config["dataset"].get("seed", 42))
    model = build_model(name, config)
    print(f"[Train] {name} on {device}; {sum(p.numel() for p in model.parameters()):,} parameters.")
    trainer = Trainer(model, train_loader, val_loader, config, device=device, model_name=name)
    checkpoint, history = trainer.fit(model_save_name=args.output_name or f"{name.lower()}_best.pt")
    write_json(Path(checkpoint).with_suffix(".history.json"), history)
    print(f"Saved best checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
