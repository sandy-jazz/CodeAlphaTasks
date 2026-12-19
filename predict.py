import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from config import MODELS_DIR, REPORTS_DIR
from src.image_preprocessing import preprocess_character_image, preprocess_word_image, segment_characters
from src.sequence_decoder import ctc_greedy_decode
from src.visualization import plot_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--mode", type=str, default="single", choices=("single", "segment", "crnn"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    return parser.parse_args()


def main() -> None:
    from tensorflow.keras.models import load_model

    args = parse_args()
    if not args.image.exists():
        raise FileNotFoundError(f"Image file not found: {args.image}")

    default_meta = "crnn_metadata.json" if args.mode == "crnn" else "metadata.json"
    metadata_path = args.metadata_path if args.metadata_path is not None else MODELS_DIR / default_meta
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = load_model(args.model_path)

    if args.mode == "single":
        class_names = metadata["class_names"]
        target_size = int(metadata["input_shape"][0])
        processed = preprocess_character_image(args.image, target_size=target_size)
        probabilities = model.predict(np.expand_dims(processed, axis=0), verbose=0)[0]
        ranked = np.argsort(-probabilities)
        best_index = int(ranked[0])
        predicted_label = class_names[best_index]
        confidence = float(probabilities[best_index]) * 100.0
        print(f"Predicted Character: {predicted_label} ({confidence:.2f}%)")
        for index in ranked[:5]:
            print(f"  {class_names[int(index)]:<4}: {float(probabilities[int(index)]) * 100.0:6.2f}%")
        if args.plot:
            plot_prediction(
                processed,
                predicted_label,
                probabilities,
                class_names,
                args.reports_dir / f"prediction_{args.image.stem}.png",
            )
    elif args.mode == "segment":
        class_names = metadata["class_names"]
        target_size = int(metadata["input_shape"][0])
        gray = np.asarray(Image.open(args.image).convert("L"), dtype=np.uint8)
        crops, boxes = segment_characters(gray, target_size=target_size)
        if not crops:
            print("No characters detected in image.")
            return
        batch = np.asarray(crops, dtype=np.float32)
        probabilities = model.predict(batch, verbose=0)
        indices = np.argmax(probabilities, axis=1)
        text = "".join(class_names[int(index)] for index in indices)
        print(f"Detected Characters: {len(boxes)}")
        print(f"Predicted Text:      {text}")
    else:
        charset = metadata["charset"]
        img_height = int(metadata["img_height"])
        img_width = int(metadata["img_width"])
        processed = preprocess_word_image(args.image, img_height=img_height, img_width=img_width)
        probabilities = model.predict(np.expand_dims(processed, axis=0), verbose=0)
        decoded = ctc_greedy_decode(probabilities, charset)[0]
        print(f"Predicted Text (CRNN): {decoded}")


if __name__ == "__main__":
    main()
