"""Evaluate saved weights and save metrics plus per-image predictions."""
from pathlib import Path
from pipeline import evaluation_parser, evaluation_context, write_json


def main():
    args = evaluation_parser(__doc__).parse_args()
    from evaluation import evaluate_model
    from preprocessing.data_loader import make_evaluation_loader
    model, config, device, records, threshold, integrity = evaluation_context(args)
    metrics, generators, predictions = evaluate_model(
        model, make_evaluation_loader(records, config), device=device, threshold=threshold)
    output = args.output or str(Path(config["experiment"].get("output_dir", "results")) / "evaluation.json")
    result = {"checkpoint": str(Path(args.checkpoint).resolve()),
              "data_source": config["dataset"].get("source", "folder"), "split": args.split,
              "threshold": threshold, "metrics": metrics, "generator_breakdown": generators,
              "predictions": predictions, "integrity": integrity}
    print(f"Images: {metrics['count']}; accuracy={metrics['accuracy']:.4f}; F1={metrics['f1']:.4f}; "
          f"AUROC={metrics['roc_auc']}; average precision={metrics['average_precision']}")
    print(f"Saved evaluation: {write_json(output, result)}")


if __name__ == "__main__":
    main()
