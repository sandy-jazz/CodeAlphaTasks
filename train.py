import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import (
    BATCH_SIZE,
    DURATION,
    EPOCHS,
    LEARNING_RATE,
    MAX_PAD_LEN,
    MODELS_DIR,
    N_MFCC,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SAMPLE_RATE,
    SUPPORTED_ARCHITECTURES,
    SUPPORTED_DATASETS,
    TEST_SIZE,
    VAL_SIZE,
)
from src.dataset_loader import load_dataset_records
from src.feature_extraction import build_feature_dataset, standardize_features
from src.model_builder import build_model
from src.visualization import plot_class_distribution, plot_confusion_matrix, plot_training_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="all", choices=SUPPORTED_DATASETS)
    parser.add_argument("--model", type=str, default="lstm", choices=SUPPORTED_ARCHITECTURES)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE)
    parser.add_argument("--duration", type=float, default=DURATION)
    parser.add_argument("--n-mfcc", type=int, default=N_MFCC)
    parser.add_argument("--max-len", type=int, default=MAX_PAD_LEN)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--val-size", type=float, default=VAL_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--no-deltas", action="store_true")
    parser.add_argument("--emotions", nargs="+", default=None)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    return parser.parse_args()


def main() -> None:
    from tensorflow.keras import callbacks

    args = parse_args()
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    records_df = load_dataset_records(
        dataset_name=args.dataset,
        raw_dir=args.raw_dir,
        target_emotions=args.emotions,
    )
    if records_df.empty:
        raise FileNotFoundError(
            f"No .wav files found for dataset '{args.dataset}' in '{args.raw_dir}'."
        )

    class_counts = records_df["emotion"].value_counts()
    if len(class_counts) < 2:
        raise ValueError("At least two emotion classes are required for training.")

    plot_class_distribution(records_df["emotion"].tolist(), args.reports_dir / "class_distribution.png")

    encoder = LabelEncoder()
    encoder.fit(records_df["emotion"].values)

    train_val_df, test_df = train_test_split(
        records_df,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=records_df["emotion"],
    )
    adjusted_val_size = args.val_size / (1.0 - args.test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=adjusted_val_size,
        random_state=args.random_state,
        stratify=train_val_df["emotion"],
    )

    include_deltas = not args.no_deltas
    x_train, y_train_raw = build_feature_dataset(
        train_df,
        feature_type="mfcc_sequence",
        augment=args.augment,
        sample_rate=args.sample_rate,
        duration=args.duration,
        n_mfcc=args.n_mfcc,
        max_len=args.max_len,
        include_deltas=include_deltas,
        random_state=args.random_state,
    )
    x_val, y_val_raw = build_feature_dataset(
        val_df,
        feature_type="mfcc_sequence",
        augment=False,
        sample_rate=args.sample_rate,
        duration=args.duration,
        n_mfcc=args.n_mfcc,
        max_len=args.max_len,
        include_deltas=include_deltas,
        random_state=args.random_state,
    )
    x_test, y_test_raw = build_feature_dataset(
        test_df,
        feature_type="mfcc_sequence",
        augment=False,
        sample_rate=args.sample_rate,
        duration=args.duration,
        n_mfcc=args.n_mfcc,
        max_len=args.max_len,
        include_deltas=include_deltas,
        random_state=args.random_state,
    )

    x_train, x_val, x_test, mean, std = standardize_features(x_train, x_val, x_test)
    y_train = encoder.transform(y_train_raw)
    y_val = encoder.transform(y_val_raw)
    y_test = encoder.transform(y_test_raw)

    model_path = args.models_dir / f"{args.model}_ser_model.keras"
    encoder_path = args.models_dir / "label_encoder.pkl"
    scaler_path = args.models_dir / "scaler_stats.npz"
    metadata_path = args.models_dir / "metadata.json"

    joblib.dump(encoder, encoder_path)
    np.savez_compressed(scaler_path, mean=mean, std=std)
    np.savez_compressed(args.processed_dir / "test_data.npz", x_test=x_test, y_test=y_test)

    metadata = {
        "architecture": args.model,
        "dataset": args.dataset,
        "sample_rate": args.sample_rate,
        "duration": args.duration,
        "n_mfcc": args.n_mfcc,
        "max_len": args.max_len,
        "include_deltas": include_deltas,
        "classes": encoder.classes_.tolist(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    model = build_model(
        architecture=args.model,
        input_shape=(x_train.shape[1], x_train.shape[2]),
        num_classes=len(encoder.classes_),
        learning_rate=args.learning_rate,
    )

    training_callbacks = [
        callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
        callbacks.ModelCheckpoint(filepath=str(model_path), monitor="val_accuracy", save_best_only=True),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=training_callbacks,
        verbose=1,
    )

    probabilities = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    test_accuracy = float(accuracy_score(y_test, y_pred))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    report_text = classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_.tolist(),
        digits=4,
    )

    plot_training_history(history.history, args.reports_dir / f"training_history_{args.model}.png")
    plot_confusion_matrix(
        y_test,
        y_pred,
        encoder.classes_.tolist(),
        args.reports_dir / f"confusion_matrix_{args.model}.png",
    )

    metrics = {
        "architecture": args.model,
        "dataset": args.dataset,
        "num_train_samples": int(x_train.shape[0]),
        "num_val_samples": int(x_val.shape[0]),
        "num_test_samples": int(x_test.shape[0]),
        "test_accuracy": test_accuracy,
        "weighted_f1": weighted_f1,
    }
    (args.reports_dir / f"metrics_{args.model}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.reports_dir / f"classification_report_{args.model}.txt").write_text(report_text, encoding="utf-8")

    print(f"Model saved to: {model_path}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Weighted F1:   {weighted_f1:.4f}")
    print(report_text)


if __name__ == "__main__":
    main()
