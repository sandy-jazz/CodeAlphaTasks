import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data_augmentation import add_white_noise, time_shift
from src.dataset_loader import (
    load_dataset_records,
    parse_emodb_emotion,
    parse_ravdess_emotion,
    parse_tess_emotion,
)
from src.feature_extraction import (
    normalize_signal_length,
    pad_or_truncate_sequence,
    standardize_features,
)


class TestDatasetLoader(unittest.TestCase):
    def test_parse_ravdess_emotion(self) -> None:
        self.assertEqual(parse_ravdess_emotion("03-01-03-01-02-01-12.wav"), "happy")
        self.assertEqual(parse_ravdess_emotion("03-01-05-02-01-02-01.wav"), "angry")
        self.assertEqual(parse_ravdess_emotion("03-01-04-01-01-01-05.wav"), "sad")
        self.assertIsNone(parse_ravdess_emotion("invalid_name.wav"))
        self.assertIsNone(parse_ravdess_emotion("03-01-99-01-01-01-01.wav"))

    def test_parse_tess_emotion(self) -> None:
        self.assertEqual(parse_tess_emotion(Path("OAF_happy/OAF_back_happy.wav")), "happy")
        self.assertEqual(parse_tess_emotion(Path("YAF_pleasant_surprised/YAF_back_ps.wav")), "surprised")
        self.assertEqual(parse_tess_emotion(Path("OAF_Fear/OAF_bar_fear.wav")), "fearful")
        self.assertEqual(parse_tess_emotion(Path("YAF_angry/YAF_bite_angry.wav")), "angry")
        self.assertIsNone(parse_tess_emotion(Path("unknown/sample.wav")))

    def test_parse_emodb_emotion(self) -> None:
        self.assertEqual(parse_emodb_emotion("03a01Wa.wav"), "angry")
        self.assertEqual(parse_emodb_emotion("03a01Fa.wav"), "happy")
        self.assertEqual(parse_emodb_emotion("03a01Ta.wav"), "sad")
        self.assertEqual(parse_emodb_emotion("03a01Na.wav"), "neutral")
        self.assertEqual(parse_emodb_emotion("03a01La.wav"), "boredom")
        self.assertEqual(parse_emodb_emotion("03a01Ea.wav"), "disgust")
        self.assertEqual(parse_emodb_emotion("03a01Aa.wav"), "fearful")
        self.assertIsNone(parse_emodb_emotion("03a.wav"))

    def test_load_dataset_records_all_and_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_dir = Path(tmp_dir)
            ravdess_file = raw_dir / "ravdess" / "Actor_01" / "03-01-03-01-01-01-01.wav"
            tess_file = raw_dir / "tess" / "OAF_angry" / "OAF_back_angry.wav"
            emodb_file = raw_dir / "emodb" / "03a01Ta.wav"
            for path in (ravdess_file, tess_file, emodb_file):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"")

            all_df = load_dataset_records(dataset_name="all", raw_dir=raw_dir)
            self.assertEqual(len(all_df), 3)
            self.assertEqual(set(all_df["emotion"]), {"happy", "angry", "sad"})
            self.assertEqual(set(all_df["dataset"]), {"ravdess", "tess", "emodb"})

            filtered_df = load_dataset_records(
                dataset_name="all",
                raw_dir=raw_dir,
                target_emotions=["happy", "sad"],
            )
            self.assertEqual(len(filtered_df), 2)
            self.assertEqual(set(filtered_df["emotion"]), {"happy", "sad"})

            ravdess_only = load_dataset_records(dataset_name="ravdess", raw_dir=raw_dir)
            self.assertEqual(len(ravdess_only), 1)
            self.assertEqual(ravdess_only.iloc[0]["emotion"], "happy")

    def test_load_dataset_records_invalid_name(self) -> None:
        with self.assertRaises(ValueError):
            load_dataset_records(dataset_name="unknown_dataset")


class TestSignalAndFeatures(unittest.TestCase):
    def test_normalize_signal_length(self) -> None:
        short = np.ones(100, dtype=np.float32)
        padded = normalize_signal_length(short, sample_rate=200, duration=1.0)
        self.assertEqual(padded.shape, (200,))
        self.assertEqual(float(padded[150]), 0.0)

        long = np.ones(500, dtype=np.float32)
        truncated = normalize_signal_length(long, sample_rate=200, duration=1.0)
        self.assertEqual(truncated.shape, (200,))

        exact = np.ones(200, dtype=np.float32)
        unchanged = normalize_signal_length(exact, sample_rate=200, duration=1.0)
        self.assertEqual(unchanged.shape, (200,))

    def test_pad_or_truncate_sequence(self) -> None:
        seq_short = np.ones((40, 10), dtype=np.float32)
        padded = pad_or_truncate_sequence(seq_short, max_len=20)
        self.assertEqual(padded.shape, (40, 20))
        self.assertEqual(float(padded[0, 15]), 0.0)

        seq_long = np.ones((40, 30), dtype=np.float32)
        truncated = pad_or_truncate_sequence(seq_long, max_len=20)
        self.assertEqual(truncated.shape, (40, 20))

    def test_augmentations_preserve_shape(self) -> None:
        signal = np.sin(np.linspace(0, 10, 1000)).astype(np.float32)
        noisy = add_white_noise(signal, noise_factor=0.01, rng=np.random.default_rng(7))
        shifted = time_shift(signal, shift_max=0.2, rng=np.random.default_rng(7))
        self.assertEqual(noisy.shape, signal.shape)
        self.assertEqual(shifted.shape, signal.shape)
        self.assertFalse(np.allclose(noisy, signal))
        self.assertFalse(np.allclose(shifted, signal))

    def test_standardize_features_uses_train_stats(self) -> None:
        x_train = np.array([[[1.0, 10.0], [3.0, 10.0]]], dtype=np.float32)
        x_val = np.array([[[5.0, 12.0], [1.0, 10.0]]], dtype=np.float32)
        x_test = np.array([[[2.0, 10.0], [2.0, 10.0]]], dtype=np.float32)

        train_s, val_s, test_s, mean, std = standardize_features(x_train, x_val, x_test)
        self.assertEqual(train_s.shape, x_train.shape)
        self.assertEqual(val_s.shape, x_val.shape)
        self.assertEqual(test_s.shape, x_test.shape)
        self.assertAlmostEqual(float(mean[0, 0, 0]), 2.0, places=5)
        self.assertAlmostEqual(float(std[0, 0, 1]), 1.0, places=5)
        self.assertAlmostEqual(float(np.mean(train_s[:, :, 0])), 0.0, places=5)
        self.assertAlmostEqual(float(test_s[0, 0, 0]), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
