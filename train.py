import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from config import (
    BATCH_SIZE,
    CRNN_CHARSET,
    EPOCHS,
    LEARNING_RATE,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    SUPPORTED_ARCHITECTURES,
    SUPPORTED_DATASETS,
    VAL_SIZE,
    WORD_IMAGE_HEIGHT,
    WORD_IMAGE_WIDTH,
)
from src.dataset_loader import load_dataset, load_word_manifest
from src.image_preprocessing import preprocess_word_image
from src.model_builder import build_cnn_model, build_crnn_model, build_crnn_training_model
from src.sequence_decoder import ctc_greedy_decode, encode_text
from src.visualization import plot_confusion_matrix, plot_sample_grid, plot_training_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="cnn", choices=SUPPORTED_ARCHITECTURES)
    parser.add_argument("--dataset", type=str, default="mnist", choices=SUPPORTED_DATASETS)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--charset", type=str, default=CRNN_CHARSET)
    parser.add_argument("--img-height", type=int, default=WORD_IMAGE_HEIGHT)
    parser.add_argument("--img-width", type=int, default=WORD_IMAGE_WIDTH)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--val-size", type=float, default=VAL_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    return parser.parse_args()


def train_cnn(args: argparse.Namespace) -> None:
    from tensorflow.keras import callbacks

    x_train_full, y_train_full, x_test, y_test, class_names = load_dataset(
        dataset_name=args.dataset,
        raw_dir=args.raw_dir,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=args.val_size,
        random_state=args.random_state,
        stratify=y_train_full,
    )

    plot_sample_grid(x_train, y_train, class_names, args.reports_dir / f"samples_{args.dataset}.png")

    model_path = args.models_dir / f"cnn_{args.dataset}.keras"
    metadata_path = args.models_dir / "metadata.json"
    np.savez_compressed(args.processed_dir / "test_data.npz", x_test=x_test, y_test=y_test)

    metadata = {
        "architecture": "cnn",
        "dataset": args.dataset,
        "input_shape": list(x_train.shape[1:]),
        "class_names": class_names,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    model = build_cnn_model(
        input_shape=tuple(x_train.shape[1:]),
        num_classes=len(class_names),
        learning_rate=args.learning_rate,
    )

    training_callbacks = [
        callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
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
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    plot_training_history(history.history, args.reports_dir / f"training_history_cnn_{args.dataset}.png")
    plot_confusion_matrix(
        y_test,
        y_pred,
        class_names,
        args.reports_dir / f"confusion_matrix_cnn_{args.dataset}.png",
    )

    metrics = {
        "architecture": "cnn",
        "dataset": args.dataset,
        "num_train_samples": int(len(x_train)),
        "num_val_samples": int(len(x_val)),
        "num_test_samples": int(len(x_test)),
        "test_accuracy": test_accuracy,
        "weighted_f1": weighted_f1,
    }
    (args.reports_dir / f"metrics_cnn_{args.dataset}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.reports_dir / f"classification_report_cnn_{args.dataset}.txt").write_text(report_text, encoding="utf-8")

    print(f"Model saved to: {model_path}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Weighted F1:   {weighted_f1:.4f}")


def train_crnn(args: argparse.Namespace) -> None:
    from tensorflow.keras import callbacks

    if args.manifest is None:
        raise ValueError("--manifest CSV path with columns 'filepath,text' is required for CRNN training.")

    manifest_df = load_word_manifest(args.manifest)
    if manifest_df.empty:
        raise ValueError("Word manifest contains no valid rows.")

    images = []
    encoded_labels = []
    texts = []
    for row in manifest_df.itertuples(index=False):
        images.append(preprocess_word_image(row.filepath, img_height=args.img_height, img_width=args.img_width))
        encoded_labels.append(encode_text(str(row.text), args.charset))
        texts.append(str(row.text))

    max_label_len = max(len(seq) for seq in encoded_labels)
    time_steps = args.img_width // 4
    if max_label_len > time_steps:
        raise ValueError(f"Label length {max_label_len} exceeds CRNN time steps {time_steps}.")

    x_all = np.asarray(images, dtype=np.float32)
    y_padded = np.full((len(encoded_labels), max_label_len), len(args.charset), dtype=np.int32)
    label_lengths = np.zeros((len(encoded_labels), 1), dtype=np.int32)
    for index, seq in enumerate(encoded_labels):
        y_padded[index, : len(seq)] = seq
        label_lengths[index, 0] = len(seq)
    input_lengths = np.full((len(encoded_labels), 1), time_steps, dtype=np.int32)

    indices = np.arange(len(x_all))
    train_idx, val_idx = train_test_split(indices, test_size=args.val_size, random_state=args.random_state)

    base_model = build_crnn_model(
        input_shape=(args.img_height, args.img_width, 1),
        num_classes=len(args.charset),
        learning_rate=args.learning_rate,
    )
    training_model = build_crnn_training_model(base_model, learning_rate=args.learning_rate)

    train_inputs = [x_all[train_idx], y_padded[train_idx], input_lengths[train_idx], label_lengths[train_idx]]
    train_targets = np.zeros((len(train_idx), 1), dtype=np.float32)
    val_inputs = [x_all[val_idx], y_padded[val_idx], input_lengths[val_idx], label_lengths[val_idx]]
    val_targets = np.zeros((len(val_idx), 1), dtype=np.float32)

    training_callbacks = [
        callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]

    history = training_model.fit(
        train_inputs,
        train_targets,
        validation_data=(val_inputs, val_targets),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=training_callbacks,
        verbose=1,
    )

    model_path = args.models_dir / "crnn_hcr_model.keras"
    metadata_path = args.models_dir / "crnn_metadata.json"
    base_model.save(model_path)

    metadata = {
        "architecture": "crnn",
        "img_height": args.img_height,
        "img_width": args.img_width,
        "charset": args.charset,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    predictions = base_model.predict(x_all[val_idx], verbose=0)
    decoded = ctc_greedy_decode(predictions, args.charset)
    exact_matches = sum(1 for pred, idx in zip(decoded, val_idx) if pred == texts[int(idx)])
    word_accuracy = exact_matches / float(max(1, len(val_idx)))

    plot_training_history(history.history, args.reports_dir / "training_history_crnn.png")
    metrics = {
        "architecture": "crnn",
        "num_train_samples": int(len(train_idx)),
        "num_val_samples": int(len(val_idx)),
        "val_word_accuracy": word_accuracy,
    }
    (args.reports_dir / "metrics_crnn.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"CRNN model saved to: {model_path}")
    print(f"Validation Word Accuracy: {word_accuracy:.4f}")


def main() -> None:
    args = parse_args()
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    if args.model == "cnn":
        train_cnn(args)
    else:
        train_crnn(args)


if __name__ == "__main__":
    main()
