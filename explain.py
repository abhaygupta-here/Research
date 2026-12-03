"""Create explanations for a folder using one saved detector."""
import argparse
import hashlib
from pathlib import Path
import torch
from pipeline import load_trained_model, resolve_device, write_json
from inference import predict_image, save_explanation
from preprocessing.data_loader import IMAGE_EXTENSIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="results/explanations")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("limit must be positive")
    if args.threads is not None:
        if args.threads < 1:
            parser.error("threads must be positive")
        torch.set_num_threads(args.threads)
    root = Path(args.image_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image folder not found: {root}")
    paths = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)[:args.limit]
    if not paths:
        raise ValueError(f"No images found in {root}.")
    device = resolve_device(args.device)
    model, config, checkpoint = load_trained_model(args.checkpoint, device)
    results = []
    for path in paths:
        result, image, tensor = predict_image(model, config, path, device, checkpoint.get("decision_threshold", 0.5))
        identifier = hashlib.sha256(str(path).encode()).hexdigest()[:8]
        result["explanation"] = save_explanation(model, image, tensor, result["prediction"],
                                                Path(args.output_dir) / f"{path.stem}_{identifier}.png")
        results.append(result)
        print(result["explanation"])
    print(f"Saved index: {write_json(Path(args.output_dir) / 'predictions.json', results)}")


if __name__ == "__main__":
    main()
