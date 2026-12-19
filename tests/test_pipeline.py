import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.dataset_loader import (
    fix_emnist_orientation,
    load_custom_image_folder,
    load_dataset,
    load_word_manifest,
)
from src.image_preprocessing import (
    auto_invert_if_light_background,
    binarize_image,
    compute_otsu_threshold,
    crop_and_center_character,
    normalize_images,
    preprocess_character_image,
    preprocess_word_image,
    segment_characters,
)
from src.sequence_decoder import ctc_greedy_decode, decode_indices, encode_text


class TestImagePreprocessing(unittest.TestCase):
    def test_normalize_images(self) -> None:
        batch = np.full((2, 28, 28), 255, dtype=np.uint8)
        norm = normalize_images(batch)
        self.assertEqual(norm.shape, (2, 28, 28, 1))
        self.assertEqual(norm.dtype, np.float32)
        self.assertAlmostEqual(float(norm.max()), 1.0, places=5)

    def test_auto_invert_if_light_background(self) -> None:
        white_bg = np.full((28, 28), 255, dtype=np.uint8)
        white_bg[10:18, 10:18] = 0
        inverted = auto_invert_if_light_background(white_bg)
        self.assertEqual(int(inverted[0, 0]), 0)
        self.assertEqual(int(inverted[14, 14]), 255)

        dark_bg = np.zeros((28, 28), dtype=np.uint8)
        dark_bg[10:18, 10:18] = 255
        unchanged = auto_invert_if_light_background(dark_bg)
        self.assertEqual(int(unchanged[0, 0]), 0)
        self.assertEqual(int(unchanged[14, 14]), 255)

    def test_otsu_and_binarize(self) -> None:
        image = np.zeros((20, 20), dtype=np.uint8)
        image[5:15, 5:15] = 220
        threshold = compute_otsu_threshold(image)
        self.assertTrue(0 <= threshold <= 220)
        binary = binarize_image(image, threshold=threshold)
        self.assertEqual(set(np.unique(binary)), {0, 255})

    def test_crop_and_center_character(self) -> None:
        image = np.zeros((40, 40), dtype=np.uint8)
        image[2:12, 30:36] = 255
        centered = crop_and_center_character(image, target_size=28, padding=4)
        self.assertEqual(centered.shape, (28, 28))
        self.assertGreater(int(centered[14, 14]), 0)

        empty = crop_and_center_character(np.zeros((28, 28), dtype=np.uint8), target_size=28)
        self.assertEqual(int(np.sum(empty)), 0)

    def test_preprocess_character_and_word_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            char_path = Path(tmp_dir) / "char.png"
            char_img = np.full((60, 60), 255, dtype=np.uint8)
            char_img[15:45, 25:35] = 10
            Image.fromarray(char_img).save(char_path)

            char_tensor = preprocess_character_image(char_path, target_size=28)
            self.assertEqual(char_tensor.shape, (28, 28, 1))
            self.assertEqual(char_tensor.dtype, np.float32)
            self.assertGreater(float(char_tensor.max()), 0.5)

            word_path = Path(tmp_dir) / "word.png"
            word_img = np.full((40, 120), 255, dtype=np.uint8)
            word_img[8:32, 10:25] = 0
            word_img[8:32, 40:55] = 0
            Image.fromarray(word_img).save(word_path)

            word_tensor = preprocess_word_image(word_path, img_height=32, img_width=128)
            self.assertEqual(word_tensor.shape, (32, 128, 1))
            self.assertGreater(float(word_tensor.max()), 0.5)

    def test_segment_characters_finds_three_glyphs(self) -> None:
        strip = np.zeros((40, 120), dtype=np.uint8)
        strip[8:32, 10:20] = 255
        strip[8:32, 45:55] = 255
        strip[8:32, 85:95] = 255

        crops, boxes = segment_characters(strip, min_width=2, ink_threshold=10, target_size=28)
        self.assertEqual(len(crops), 3)
        self.assertEqual(len(boxes), 3)
        self.assertTrue(boxes[0][0] < boxes[1][0] < boxes[2][0])
        self.assertEqual(crops[0].shape, (28, 28, 1))


class TestDatasetLoaderAndDecoder(unittest.TestCase):
    def test_fix_emnist_orientation(self) -> None:
        sample_3d = np.arange(12).reshape(2, 2, 3)
        transposed_3d = fix_emnist_orientation(sample_3d)
        self.assertEqual(transposed_3d.shape, (2, 3, 2))

        sample_4d = np.arange(12).reshape(2, 2, 3, 1)
        transposed_4d = fix_emnist_orientation(sample_4d)
        self.assertEqual(transposed_4d.shape, (2, 3, 2, 1))

    def test_load_custom_image_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for label in ("A", "B"):
                folder = root / label
                folder.mkdir(parents=True, exist_ok=True)
                for idx in range(5):
                    img = np.zeros((28, 28), dtype=np.uint8)
                    img[8:20, 10:18] = 255
                    Image.fromarray(img).save(folder / f"{label}_{idx}.png")

            x_train, y_train, x_test, y_test, class_names = load_custom_image_folder(
                root,
                image_size=28,
                test_ratio=0.2,
                random_state=42,
            )
            self.assertEqual(class_names, ["A", "B"])
            self.assertEqual(len(x_train) + len(x_test), 10)
            self.assertEqual(len(y_train) + len(y_test), 10)
            self.assertEqual(x_train.shape[1:], (28, 28, 1))

    def test_load_word_manifest_and_invalid_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "manifest.csv"
            csv_path.write_text("filepath,text\na.png,hello\nb.png,world\n", encoding="utf-8")
            df = load_word_manifest(csv_path)
            self.assertEqual(len(df), 2)
            self.assertEqual(list(df["text"]), ["hello", "world"])

        with self.assertRaises(ValueError):
            load_dataset("invalid_dataset")

    def test_encode_decode_and_ctc_greedy(self) -> None:
        charset = "ABC"
        encoded = encode_text("CAB", charset)
        self.assertEqual(encoded, [2, 0, 1])
        self.assertEqual(decode_indices(encoded, charset), "CAB")

        with self.assertRaises(ValueError):
            encode_text("Z", charset)

        blank = len(charset)
        sequence = [0, 0, blank, 0, 1, 1, blank, 2]
        probs = np.zeros((1, len(sequence), len(charset) + 1), dtype=np.float32)
        for step, token in enumerate(sequence):
            probs[0, step, token] = 0.99

        decoded = ctc_greedy_decode(probs, charset)
        self.assertEqual(decoded, ["AABC"])


if __name__ == "__main__":
    unittest.main()
