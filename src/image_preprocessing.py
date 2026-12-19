from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

from config import CHAR_IMAGE_SIZE, WORD_IMAGE_HEIGHT, WORD_IMAGE_WIDTH


def normalize_images(images: np.ndarray) -> np.ndarray:
    array = images.astype(np.float32)
    if array.size and float(np.max(array)) > 1.0:
        array = array / 255.0
    if array.ndim == 2:
        return np.expand_dims(array, axis=-1)
    if array.ndim == 3:
        return np.expand_dims(array, axis=-1)
    return array


def auto_invert_if_light_background(image: np.ndarray) -> np.ndarray:
    border_pixels = np.concatenate(
        [
            image[0, :],
            image[-1, :],
            image[:, 0],
            image[:, -1],
        ]
    )
    if float(np.mean(border_pixels)) > 127.0:
        return (255 - image).astype(np.uint8)
    return image.astype(np.uint8)


def compute_otsu_threshold(image: np.ndarray) -> int:
    histogram, _ = np.histogram(image.ravel(), bins=256, range=(0, 256))
    total = image.size
    if total == 0:
        return 127
    sum_total = float(np.dot(np.arange(256), histogram))
    sum_background = 0.0
    weight_background = 0
    best_variance = -1.0
    best_threshold = 127

    for threshold in range(256):
        weight_background += int(histogram[threshold])
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break
        sum_background += float(threshold * histogram[threshold])
        mean_background = sum_background / weight_background
        mean_foreground = (sum_total - sum_background) / weight_foreground
        between_variance = (
            float(weight_background)
            * float(weight_foreground)
            * (mean_background - mean_foreground) ** 2
        )
        if between_variance > best_variance:
            best_variance = between_variance
            best_threshold = threshold
    return best_threshold


def binarize_image(image: np.ndarray, threshold: int | None = None) -> np.ndarray:
    gray = image.astype(np.uint8)
    cutoff = compute_otsu_threshold(gray) if threshold is None else threshold
    return np.where(gray > cutoff, 255, 0).astype(np.uint8)


def crop_and_center_character(
    image: np.ndarray,
    target_size: int = CHAR_IMAGE_SIZE,
    padding: int = 4,
) -> np.ndarray:
    coords = np.argwhere(image > 0)
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    if coords.size == 0:
        return canvas

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    cropped = image[y_min : y_max + 1, x_min : x_max + 1]

    inner_size = max(1, target_size - 2 * padding)
    height, width = cropped.shape
    scale = inner_size / float(max(height, width))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resized = np.asarray(
        Image.fromarray(cropped).resize((new_width, new_height), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    offset_y = (target_size - new_height) // 2
    offset_x = (target_size - new_width) // 2
    canvas[offset_y : offset_y + new_height, offset_x : offset_x + new_width] = resized
    return canvas


def preprocess_character_array(
    image: np.ndarray,
    target_size: int = CHAR_IMAGE_SIZE,
    padding: int = 4,
) -> np.ndarray:
    inverted = auto_invert_if_light_background(image)
    binary = binarize_image(inverted)
    centered = crop_and_center_character(binary, target_size=target_size, padding=padding)
    return (centered.astype(np.float32) / 255.0)[..., np.newaxis]


def preprocess_character_image(
    image_path: str | Path,
    target_size: int = CHAR_IMAGE_SIZE,
    padding: int = 4,
) -> np.ndarray:
    gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
    return preprocess_character_array(gray, target_size=target_size, padding=padding)


def preprocess_word_image(
    image_path: str | Path,
    img_height: int = WORD_IMAGE_HEIGHT,
    img_width: int = WORD_IMAGE_WIDTH,
) -> np.ndarray:
    gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
    inverted = auto_invert_if_light_background(gray)
    height, width = inverted.shape
    if height == 0 or width == 0:
        return np.zeros((img_height, img_width, 1), dtype=np.float32)

    scale = img_height / float(height)
    new_width = min(img_width, max(1, int(round(width * scale))))
    resized = np.asarray(
        Image.fromarray(inverted).resize((new_width, img_height), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    canvas = np.zeros((img_height, img_width), dtype=np.uint8)
    canvas[:, :new_width] = resized
    return (canvas.astype(np.float32) / 255.0)[..., np.newaxis]


def segment_characters(
    image: np.ndarray,
    min_width: int = 2,
    ink_threshold: int = 20,
    target_size: int = CHAR_IMAGE_SIZE,
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
    inverted = auto_invert_if_light_background(image)
    binary = binarize_image(inverted)
    column_sums = np.sum(binary > 0, axis=0)
    active = column_sums > 0

    spans: List[Tuple[int, int]] = []
    start = None
    for index, has_ink in enumerate(active):
        if has_ink and start is None:
            start = index
        elif not has_ink and start is not None:
            if index - start >= min_width:
                spans.append((start, index))
            start = None
    if start is not None and binary.shape[1] - start >= min_width:
        spans.append((start, binary.shape[1]))

    crops: List[np.ndarray] = []
    boxes: List[Tuple[int, int, int, int]] = []
    for x1, x2 in spans:
        slice_img = binary[:, x1:x2]
        if int(np.sum(slice_img > 0)) < ink_threshold:
            continue
        rows = np.argwhere(np.sum(slice_img > 0, axis=1) > 0).ravel()
        if rows.size == 0:
            continue
        y1 = int(rows[0])
        y2 = int(rows[-1]) + 1
        cropped = slice_img[y1:y2, :]
        centered = crop_and_center_character(cropped, target_size=target_size, padding=4)
        crops.append((centered.astype(np.float32) / 255.0)[..., np.newaxis])
        boxes.append((x1, y1, x2, y2))

    return crops, boxes
