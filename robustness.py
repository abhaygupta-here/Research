"""Compare saved detector weights on clean images and configured perturbations."""

from functools import partial
import math
from pathlib import Path

from pipeline import evaluation_context, evaluation_parser, seed_everything, write_json

PERTURBATIONS = ("clean", "jpeg", "blur", "noise", "crop", "downsample", "sharpen", "contrast", "social")


def build_perturbation_suite(config, perturbations=None):
    """Build picklable transforms so the suite also works with Windows workers.

    Clean is always included to give every condition the same comparison.
    Configured severity lists are used verbatim after parameter validation.
    """
    from preprocessing.robustness_degradations import (
        apply_center_crop_resize,
        apply_contrast_perturbation,
        apply_downsampling_resize,
        apply_gaussian_blur,
        apply_gaussian_noise,
        apply_image_sharpening,
        apply_jpeg_compression,
        apply_social_media_transcode,
    )

    selected = set(PERTURBATIONS if perturbations is None else perturbations)
    unknown = selected - set(PERTURBATIONS)
    if unknown:
        raise ValueError(f"Unknown perturbations: {', '.join(sorted(unknown))}")
    settings = config.get("robustness", {})
    if not isinstance(settings, dict):
        raise ValueError("robustness configuration must be a mapping.")
    image_size = config.get("dataset", {}).get("image_size", 224)
    definitions = (
        ("jpeg", "jpeg_qualities", [95, 75, 50, 25], "quality", apply_jpeg_compression),
        ("blur", "blur_sigmas", [0.5, 1.0, 1.5, 2.0], "sigma", apply_gaussian_blur),
        ("noise", "noise_sigmas", [0.02, 0.05, 0.1, 0.15], "sigma", apply_gaussian_noise),
        ("crop", "crop_ratios", [0.9, 0.8, 0.7, 0.5], "crop_ratio", apply_center_crop_resize),
        ("downsample", "downsample_scales", [0.75, 0.5, 0.25], "scale", apply_downsampling_resize),
        ("sharpen", "sharpen_strengths", [0.5, 1.0, 1.5, 2.0], "strength", apply_image_sharpening),
        ("contrast", "contrast_factors", [0.7, 0.85, 1.15, 1.3], "factor", apply_contrast_perturbation),
    )
    suite = [("clean", "none", {}, None)]
    for category, config_key, defaults, parameter_name, function in definitions:
        if category not in selected:
            continue
        values = settings.get(config_key, defaults)
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"robustness.{config_key} must be a list of severity values.")
        used = set()
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"robustness.{config_key} must contain finite numeric values.")
            if category == "jpeg" and (value != int(value) or not 1 <= value <= 100):
                raise ValueError("JPEG qualities must be integers from 1 to 100.")
            if category in ("crop", "downsample") and not 0 < value <= 1:
                raise ValueError(f"{category} severity must be greater than 0 and at most 1.")
            if category == "blur" and value <= 0:
                raise ValueError("Blur sigma must be greater than 0.")
            if category in ("noise", "sharpen", "contrast") and value < 0:
                raise ValueError(f"{category} severity must be nonnegative.")
            if value in used:
                continue
            used.add(value)
            value = int(value) if category == "jpeg" else float(value)
            parameters = {parameter_name: value}
            if category in ("crop", "downsample"):
                parameters["output_size"] = image_size
            suite.append((category, f"{parameter_name}={value:g}", parameters, partial(function, **parameters)))
    if "social" in selected:
        suite.append(("social", "composite", {}, apply_social_media_transcode))
    return suite


def run_robustness_evaluation(args):
    from evaluation import evaluate_model
    from preprocessing.data_loader import make_evaluation_loader

    model, config, device, records, threshold, integrity = evaluation_context(args)
    if {record["label"] for record in records} != {0, 1}:
        raise ValueError("Robustness evaluation requires both real and fake images.")
    suite = build_perturbation_suite(config, getattr(args, "perturbations", None))
    seed = config["dataset"].get("seed", 42)
    result = {
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "data_source": config["dataset"].get("source", "folder"),
        "split": args.split,
        "threshold": threshold,
        "seed": seed,
        "sample_count": len(records),
        "evaluations": [],
        "integrity": integrity,
    }
    clean_metrics = None
    for category, severity, parameters, perturbation in suite:
        # Reset RNGs for paired noise comparisons; evaluation loaders also
        # seed their workers identically for each severity.
        seed_everything(seed)
        loader = make_evaluation_loader(records, config, perturbation_fn=perturbation)
        metrics, generators, _ = evaluate_model(model, loader, device=device, threshold=threshold)
        if category == "clean":
            clean_metrics = metrics
        delta = {
            name: metrics[name] - clean_metrics[name]
            if metrics[name] is not None and clean_metrics[name] is not None else None
            for name in ("accuracy", "f1", "roc_auc", "average_precision")
        }
        result["evaluations"].append({
            "perturbation": category,
            "severity": severity,
            "parameters": parameters,
            "metrics": metrics,
            "change_from_clean": delta,
            "generator_breakdown": generators,
        })
        print(
            f"[{category}: {severity}] accuracy={metrics['accuracy']:.4f}, "
            f"AUROC={metrics['roc_auc']:.4f}, accuracy change={delta['accuracy']:+.4f}"
        )
    output = args.output or str(
        Path(config["experiment"].get("output_dir", "results")) / "robustness.json"
    )
    print(f"Saved robustness evaluation: {write_json(output, result)}")
    return result


def main():
    parser = evaluation_parser(__doc__)
    parser.add_argument(
        "--perturbations", nargs="+", choices=PERTURBATIONS,
        help="Evaluate selected perturbations; clean is always included (default: all)",
    )
    run_robustness_evaluation(parser.parse_args())


if __name__ == "__main__":
    main()
