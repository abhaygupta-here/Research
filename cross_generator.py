"""Evaluate each fake generator against shared real controls using saved weights."""

from collections import defaultdict
from pathlib import Path

from pipeline import evaluation_context, evaluation_parser, write_json


def _training_exposure(generator, trained_generators):
    """Do not call a generator unseen when training provenance is incomplete."""
    unknown_names = {"", "unknown", "unspecified"}
    if generator.casefold() in unknown_names or trained_generators is None:
        return "unknown", None
    if generator in trained_generators:
        return "seen", False
    if any(name.casefold() in unknown_names for name in trained_generators):
        return "unknown", None
    return "unseen", True


def run_cross_generator_evaluation(args):
    from evaluation import evaluate_model
    from preprocessing.data_loader import make_evaluation_loader
    from training import load_checkpoint

    model, config, device, records, threshold, integrity = evaluation_context(args)
    real_controls = [record for record in records if record["label"] == 0]
    fake_groups = defaultdict(list)
    for record in records:
        if record["label"] == 1:
            fake_groups[str(record.get("generator") or "unknown")].append(record)
    if not real_controls or not fake_groups:
        raise ValueError("Cross-generator evaluation requires both real and fake images.")

    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    trained_generators = checkpoint.get("trained_fake_generators")
    if trained_generators is not None:
        if not isinstance(trained_generators, (list, tuple)) or not all(
            isinstance(name, str) for name in trained_generators
        ):
            raise ValueError("Checkpoint trained_fake_generators must contain generator names.")
        trained_generators = sorted(set(trained_generators))
    model_name = checkpoint.get("model_name")
    del checkpoint

    requested = getattr(args, "generators", None)
    if requested:
        missing = sorted(set(requested) - set(fake_groups))
        if missing:
            raise ValueError(f"No fake images for requested generators: {', '.join(missing)}")
        fake_groups = {name: fake_groups[name] for name in sorted(set(requested))}

    result = {
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "model_name": model_name,
        "data_source": config["dataset"].get("source", "folder"),
        "split": args.split,
        "threshold": threshold,
        "trained_fake_generators": trained_generators,
        "real_controls_reused": True,
        "real_control_count": len(real_controls),
        "training_exposure_note": (
            "Exposure uses checkpoint generator names. Missing or unknown provenance "
            "leaves unseen status unknown; demo generator names describe procedural images."
        ),
        "groups": {},
        "integrity": integrity,
    }
    for generator in sorted(fake_groups):
        fakes = fake_groups[generator]
        combined = real_controls + fakes
        metrics, breakdown, predictions = evaluate_model(
            model, make_evaluation_loader(combined, config), device=device, threshold=threshold
        )
        exposure, unseen = _training_exposure(generator, trained_generators)
        result["groups"][generator] = {
            "generator": generator,
            "training_exposure": exposure,
            "unseen_in_training": unseen,
            "real_count": len(real_controls),
            "fake_count": len(fakes),
            "metrics": metrics,
            "generator_breakdown": breakdown,
            "predictions": predictions,
        }
        print(
            f"[{generator}] {len(fakes)} fake + {len(real_controls)} real; "
            f"training exposure: {exposure}; accuracy={metrics['accuracy']:.4f}, "
            f"AUROC={metrics['roc_auc']:.4f}"
        )
    output = args.output or str(
        Path(config["experiment"].get("output_dir", "results")) / "cross_generator.json"
    )
    print(f"Saved cross-generator evaluation: {write_json(output, result)}")
    return result


def main():
    parser = evaluation_parser(__doc__)
    parser.add_argument("--generators", nargs="+", help="Only evaluate these observed fake groups")
    run_cross_generator_evaluation(parser.parse_args())


if __name__ == "__main__":
    main()
