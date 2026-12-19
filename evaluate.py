import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from config import MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR, SUPPORTED_DATASETS
from src.dataset_loader import load_dataset_records
from src.feature_extraction import build_feature_dataset
from src.visualization import plot_confusion_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--encoder-path", type=Path, default=MODELS_DIR / "label_encoder.pkl")
    parser.add_argument("--scaler-path", type=Path, default=MODELS_DIR / "scaler_stats.npz")
    parser.add_argument("--metadata-path", type=Path, default=MODELS_DIR / "metadata.json")
    parser.add_argument("--test-data", type=Path, default=PROCESSED_DATA_DIR / "test_data.npz")
    parser.add_argument("--dataset", type=str, default=None, choices=SUPPORTED_DATASETS)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    return parser.parse_args()


def main() -> None:
    from tensorflow.keras.models import load_model

    args = parse_args()
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.model_path)
    encoder = joblib.load(args.encoder_path)
    metadata = json.loads(args.metadata_path.read_text(encoding="utf-8"))
    scaler = np.load(args.scaler_path)
    mean = scaler["mean"]
    std = scaler["std"]

    if args.dataset is not None:
        records_df = load_dataset_records(
            dataset_name=args.dataset,
            raw_dir=args.raw_dir,
            target_emotions=encoder.classes_.tolist(),
        )
        if records_df.empty:
            raise FileNotFoundError(
                f"No .wav files found for dataset '{args.dataset}' in '{args.raw_dir}'."
            )
        x_raw, y_raw = build_feature_dataset(
            records_df,
            feature_type="mfcc_sequence",
            augment=False,
            sample_rate=metadata["sample_rate"],
            duration=metadata["duration"],
            n_mfcc=metadata["n_mfcc"],
            max_len=metadata["max_len"],
            include_deltas=metadata["include_deltas"],
        )
        x_test = ((x_raw - mean) / std).astype(np.float32)
        y_test = encoder.transform(y_raw)
    else:
        data = np.load(args.test_data)
        x_test = data["x_test"]
        y_test = data["y_test"]

    probabilities = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    class_names = encoder.classes_.tolist()

    accuracy = float(accuracy_score(y_test, y_pred))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    report_text = classification_report(y_test, y_pred, target_names=class_names, digits=4)

    stem = args.model_path.stem
    metrics = {
        "model": args.model_path.name,
        "num_samples": int(x_test.shape[0]),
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
