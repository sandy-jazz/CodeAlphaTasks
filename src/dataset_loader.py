from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from config import CHAR_IMAGE_SIZE, DATASET_CLASSES, SUPPORTED_DATASETS
from .image_preprocessing import normalize_images, preprocess_character_array


def fix_emnist_orientation(images: np.ndarray) -> np.ndarray:
    if images.ndim == 3:
        return np.transpose(images, (0, 2, 1))
    if images.ndim == 4:
        return np.transpose(images, (0, 2, 1, 3))
    return images


def load_mnist_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    from tensorflow.keras.datasets import mnist

    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    return (
        normalize_images(x_train),
        y_train.astype(np.int32),
        normalize_images(x_test),
        y_test.astype(np.int32),
        DATASET_CLASSES["mnist"],
    )


def load_emnist_dataset(variant: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    import tensorflow_datasets as tfds

    split_name = variant.replace("emnist_", "")
    train_ds = tfds.as_numpy(tfds.load(f"emnist/{split_name}", split="train", as_supervised=True))
    test_ds = tfds.as_numpy(tfds.load(f"emnist/{split_name}", split="test", as_supervised=True))

    x_train_list, y_train_list = [], []
    for image, label in train_ds:
        x_train_list.append(image)
        y_train_list.append(int(label))

    x_test_list, y_test_list = [], []
    for image, label in test_ds:
        x_test_list.append(image)
        y_test_list.append(int(label))

    x_train = fix_emnist_orientation(np.asarray(x_train_list))
    x_test = fix_emnist_orientation(np.asarray(x_test_list))
    y_train = np.asarray(y_train_list, dtype=np.int32)
    y_test = np.asarray(y_test_list, dtype=np.int32)

    if split_name == "letters":
        y_train = y_train - 1
        y_test = y_test - 1

    return (
        normalize_images(x_train),
        y_train,
        normalize_images(x_test),
        y_test,
        DATASET_CLASSES[variant],
    )


def load_custom_image_folder(
    root_dir: str | Path,
    image_size: int = CHAR_IMAGE_SIZE,
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Custom dataset folder not found: {root}")

    class_dirs = sorted([entry for entry in root.iterdir() if entry.is_dir()])
    if len(class_dirs) < 2:
        raise ValueError("Custom dataset folder must contain at least two class subdirectories.")

    class_names = [entry.name for entry in class_dirs]
    images: List[np.ndarray] = []
    labels: List[int] = []
    extensions = {".png", ".jpg", ".jpeg", ".bmp"}

    for class_index, class_dir in enumerate(class_dirs):
        for file_path in sorted(class_dir.rglob("*")):
            if file_path.suffix.lower() not in extensions:
                continue
            gray = np.asarray(Image.open(file_path).convert("L"), dtype=np.uint8)
            images.append(preprocess_character_array(gray, target_size=image_size))
            labels.append(class_index)

    if not images:
        raise FileNotFoundError(f"No image files found in {root}")

    x_all = np.asarray(images, dtype=np.float32)
    y_all = np.asarray(labels, dtype=np.int32)

    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(y_all))
    split_index = int(round(len(indices) * (1.0 - test_ratio)))
    train_idx = indices[:split_index]
    test_idx = indices[split_index:]
    return x_all[train_idx], y_all[train_idx], x_all[test_idx], y_all[test_idx], class_names


def load_word_manifest(manifest_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(manifest_path)
    required = {"filepath", "text"}
    if not required.issubset(df.columns):
        raise ValueError(f"Manifest CSV must include columns: {sorted(required)}")
    return df.dropna(subset=["filepath", "text"]).reset_index(drop=True)


def load_dataset(
    dataset_name: str,
    raw_dir: str | Path | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    name = dataset_name.lower()
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choose from {SUPPORTED_DATASETS}.")
    if name == "mnist":
        return load_mnist_dataset()
    if name in ("emnist_digits", "emnist_letters", "emnist_balanced", "emnist_byclass"):
        return load_emnist_dataset(name)
    if raw_dir is None:
        raise ValueError("raw_dir must be provided when dataset_name is 'custom_dir'.")
    return load_custom_image_folder(raw_dir)
