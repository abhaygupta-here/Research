"""Single-image prediction requires a trained, self-describing checkpoint."""
import argparse
from pathlib import Path
import torch
from PIL import Image
from pipeline import load_trained_model, resolve_device, write_json
from preprocessing.data_loader import validation_transform


def predict_image(model, config, image_path, device, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one.")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    tensor = validation_transform(config)(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        output = model(tensor)
        if isinstance(output, tuple):
            output = output[0]
        probability = torch.sigmoid(output).reshape(-1).item()
    result = {"image": str(Path(image_path).resolve()), "prediction": "fake" if probability >= threshold else "real",
              "probability_fake": probability, "probability_real": 1 - probability, "threshold": threshold}
    return result, image, tensor


def save_explanation(model, image, tensor, prediction, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from explainability import GradCAM, compute_2d_fft_spectrum
    with GradCAM(model) as cam:
        heatmap = cam.generate_heatmap(tensor, target_class=int(prediction == "fake"))
        overlay = cam.overlay_heatmap(image, heatmap)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, content, title in zip(axes, [image, overlay, compute_2d_fft_spectrum(image)],
                                 ["Input", "Grad-CAM", "FFT log magnitude"]):
        ax.imshow(content, cmap="inferno")
        ax.set_title(title)
        ax.axis("off")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return str(target.resolve())


def run_inference(image_path, model_path, explain=False, output_dir="results/explanations", device="auto", threshold=None):
    device = resolve_device(device)
    model, config, checkpoint = load_trained_model(model_path, device)
    threshold = checkpoint.get("decision_threshold", 0.5) if threshold is None else threshold
    result, image, tensor = predict_image(model, config, image_path, device, threshold)
    result["checkpoint"] = str(Path(model_path).resolve())
    result["training_data_source"] = config.get("dataset", {}).get("source", "unknown")
    if explain:
        result["explanation"] = save_explanation(
            model, image, tensor, result["prediction"], Path(output_dir) / f"{Path(image_path).stem}_explanation.png")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", "--model-path", dest="checkpoint", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--output-dir", default="results/explanations")
    parser.add_argument("--output", help="Optional prediction JSON")
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    if args.threads is not None:
        if args.threads < 1:
            parser.error("threads must be positive")
        torch.set_num_threads(args.threads)
    result = run_inference(args.image, args.checkpoint, args.explain, args.output_dir, args.device, args.threshold)
    print(result)
    if args.output:
        print(f"Saved prediction: {write_json(args.output, result)}")


if __name__ == "__main__":
    main()
