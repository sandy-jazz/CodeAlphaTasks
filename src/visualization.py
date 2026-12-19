from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np


def _ensure_parent(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_sample_grid(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    output_path: str | Path,
    count: int = 25,
) -> Path:
    path = _ensure_parent(output_path)
    total = min(count, len(images))
    cols = int(np.ceil(np.sqrt(total)))
    rows = int(np.ceil(total / float(cols)))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 1.8))
    axes_flat = np.ravel(axes)
    for index in range(len(axes_flat)):
        ax = axes_flat[index]
        ax.axis("off")
        if index < total:
            image = np.squeeze(images[index])
            ax.imshow(image, cmap="gray")
            label_idx = int(labels[index])
            label_text = class_names[label_idx] if label_idx < len(class_names) else str(label_idx)
            ax.set_title(label_text, fontsize=10)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_training_history(
    history_dict: Dict[str, List[float]],
    output_path: str | Path,
) -> Path:
    path = _ensure_parent(output_path)
    has_accuracy = "accuracy" in history_dict or "val_accuracy" in history_dict

    if has_accuracy:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].plot(history_dict.get("accuracy", []), label="Train Accuracy")
        axes[0].plot(history_dict.get("val_accuracy", []), label="Validation Accuracy")
        axes[0].set_title("Model Accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(history_dict.get("loss", []), label="Train Loss")
        axes[1].plot(history_dict.get("val_loss", []), label="Validation Loss")
        axes[1].set_title("Model Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
    else:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(history_dict.get("loss", []), label="Train CTC Loss")
        ax.plot(history_dict.get("val_loss", []), label="Validation CTC Loss")
        ax.set_title("CRNN CTC Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    output_path: str | Path,
) -> Path:
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    path = _ensure_parent(output_path)
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    size = max(8, min(18, len(class_names) * 0.4))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    show_annot = len(class_names) <= 26
    sns.heatmap(
        matrix,
        annot=show_annot,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Character")
    ax.set_ylabel("True Character")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_prediction(
    image: np.ndarray,
    predicted_label: str,
    probabilities: np.ndarray,
    class_names: Sequence[str],
    output_path: str | Path,
    top_k: int = 5,
) -> Path:
    path = _ensure_parent(output_path)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(np.squeeze(image), cmap="gray")
    axes[0].set_title(f"Predicted: {predicted_label}")
    axes[0].axis("off")

    order = np.argsort(-probabilities)[:top_k]
    labels = [class_names[int(index)] for index in order][::-1]
    scores = [float(probabilities[int(index)]) * 100.0 for index in order][::-1]
    bars = axes[1].barh(labels, scores, color="#2a9d8f")
    axes[1].bar_label(bars, fmt="%.1f%%", padding=3)
    axes[1].set_xlim(0, 108)
    axes[1].set_xlabel("Confidence (%)")
    axes[1].set_title("Top Predictions")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
