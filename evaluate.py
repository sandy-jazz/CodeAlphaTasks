import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, SUPPORTED_DATASETS
from src.dataset_loader import load_dataset
from src.visualization import plot_confusion_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--metadata-path", type=Path, default=MODELS_DIR / "metadata.json")
    parser.add_argument("--test-data", type=Path, default=PROCESSED_DATA_DIR / "test_data.npz")
    parser.add_argument("--dataset", type=str, default=None, choices=SUPPORTED_DATASETS)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    return parser.parse_args()


def main() -> None:
    from tensorflow.keras.models import load_model

    args = parse_args()
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.model_path)
    metadata = json.loads(args.metadata_path.read_text(encoding="utf-8"))
    class_names = metadata["class_names"]

    if args.dataset is not None:
        _, _, x_test, y_test, class_names = load_dataset(args.dataset, raw_dir=args.raw_dir)
    else:
        data = np.load(args.test_data)
        x_test = data["x_test"]
        y_test = data["y_test"]

    probabilities = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = float(accuracy_score(y_test, y_pred))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    report_text = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    stem = args.model_path.stem
    metrics = {
        "model": args.model_path.name,
        "num_samples": int(len(x_test)),
        "accuracy": accuracy,
        "weighted_f1": weighted_f1,
    }
    (args.reports_dir / f"eval_metrics_{stem}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.reports_dir / f"eval_report_{stem}.txt").write_text(report_text, encoding="utf-8")
    plot_confusion_matrix(y_test, y_pred, class_names, args.reports_dir / f"eval_confusion_{stem}.png")

    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(report_text)


if __name__ == "__main__":
    main()
