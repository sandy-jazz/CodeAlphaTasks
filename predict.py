import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from config import HOP_LENGTH, MODELS_DIR, REPORTS_DIR
from src.feature_extraction import extract_mfcc_sequence, load_audio
from src.visualization import plot_mfcc, plot_waveform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--encoder-path", type=Path, default=MODELS_DIR / "label_encoder.pkl")
    parser.add_argument("--scaler-path", type=Path, default=MODELS_DIR / "scaler_stats.npz")
    parser.add_argument("--metadata-path", type=Path, default=MODELS_DIR / "metadata.json")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    return parser.parse_args()


def main() -> None:
    from tensorflow.keras.models import load_model

    args = parse_args()
    if not args.audio.exists():
        raise FileNotFoundError(f"Audio file not found: {args.audio}")

    model = load_model(args.model_path)
    encoder = joblib.load(args.encoder_path)
    metadata = json.loads(args.metadata_path.read_text(encoding="utf-8"))
    scaler = np.load(args.scaler_path)
    mean = scaler["mean"]
    std = scaler["std"]

    sample_rate = metadata["sample_rate"]
    duration = metadata["duration"]
    n_mfcc = metadata["n_mfcc"]
    max_len = metadata["max_len"]
    include_deltas = metadata["include_deltas"]

    signal = load_audio(args.audio, sample_rate=sample_rate, duration=duration)
    mfcc_features = extract_mfcc_sequence(
        signal,
        sample_rate=sample_rate,
        n_mfcc=n_mfcc,
        max_len=max_len,
        include_deltas=include_deltas,
    )
    model_input = np.expand_dims(mfcc_features, axis=0)
    scaled_input = ((model_input - mean) / std).astype(np.float32)

    probabilities = model.predict(scaled_input, verbose=0)[0]
    ranked_indices = np.argsort(-probabilities)
    top_index = int(ranked_indices[0])
    predicted_emotion = str(encoder.classes_[top_index])
    confidence = float(probabilities[top_index])

    print(f"Audio File:        {args.audio}")
    print(f"Predicted Emotion: {predicted_emotion} ({confidence * 100:.2f}%)")
    print("Probabilities:")
    for index in ranked_indices:
        label = encoder.classes_[int(index)]
        score = float(probabilities[int(index)]) * 100.0
        print(f"  {label:<12}: {score:6.2f}%")

    if args.plot:
        stem = args.audio.stem
        plot_waveform(
            signal,
            sample_rate=sample_rate,
            title=f"Waveform - {stem}",
            output_path=args.reports_dir / f"waveform_{stem}.png",
        )
        plot_mfcc(
            mfcc_features,
            sample_rate=sample_rate,
            hop_length=HOP_LENGTH,
            title=f"MFCC Features - {stem} ({predicted_emotion})",
            output_path=args.reports_dir / f"mfcc_{stem}.png",
        )


if __name__ == "__main__":
    main()
