from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np


def _ensure_parent(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_waveform(
    signal: np.ndarray,
    sample_rate: int,
    title: str,
    output_path: str | Path,
) -> Path:
    path = _ensure_parent(output_path)
    times = np.arange(signal.shape[0]) / float(sample_rate)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(times, signal, color="#1f77b4", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_mfcc(
    mfcc_sequence: np.ndarray,
    sample_rate: int,
    hop_length: int,
    title: str,
    output_path: str | Path,
) -> Path:
    path = _ensure_parent(output_path)
    matrix = mfcc_sequence.T
    duration = (matrix.shape[1] * hop_length) / float(sample_rate)
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(
        matrix,
        aspect="auto",
        origin="lower",
        extent=[0, duration, 0, matrix.shape[0]],
        cmap="magma",
    )
    fig.colorbar(image, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Feature Coefficient")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_class_distribution(
    labels: Sequence[str],
    output_path: str | Path,
) -> Path:
    path = _ensure_parent(output_path)
    unique, counts = np.unique(np.asarray(labels), return_counts=True)
    order = np.argsort(-counts)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(unique[order], counts[order], color="#2a9d8f")
    ax.bar_label(bars, padding=3)
    ax.set_title("Emotion Class Distribution")
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Sample Count")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_training_history(
    history_dict: Dict[str, List[float]],
    output_path: str | Path,
) -> Path:
    path = _ensure_parent(output_path)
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
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Emotion")
    ax.set_ylabel("True Emotion")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
