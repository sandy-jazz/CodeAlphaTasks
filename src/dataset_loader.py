from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import pandas as pd

from config import EMODB_EMOTIONS, RAVDESS_EMOTIONS, RAW_DATA_DIR, SUPPORTED_DATASETS, TESS_EMOTIONS


def parse_ravdess_emotion(filename: str) -> Optional[str]:
    stem = Path(filename).stem
    parts = stem.split("-")
    if len(parts) < 3:
        return None
    return RAVDESS_EMOTIONS.get(parts[2])


def parse_tess_emotion(filepath: Path) -> Optional[str]:
    path = Path(filepath)
    candidates = [path.stem.lower(), path.parent.name.lower()]
    for text in candidates:
        tokens = [token for token in text.replace("-", "_").split("_") if token]
        if len(tokens) >= 2:
            tail_pair = f"{tokens[-2]}_{tokens[-1]}"
            if tail_pair in TESS_EMOTIONS:
                return TESS_EMOTIONS[tail_pair]
        if tokens and tokens[-1] in TESS_EMOTIONS:
            return TESS_EMOTIONS[tokens[-1]]
        for key, value in TESS_EMOTIONS.items():
            if f"_{key}" in text or text.endswith(key):
                return value
    return None


def parse_emodb_emotion(filename: str) -> Optional[str]:
    stem = Path(filename).stem
    if len(stem) < 6:
        return None
    code = stem[5].upper()
    return EMODB_EMOTIONS.get(code)


def scan_ravdess(root_dir: Path) -> List[Tuple[str, str, str]]:
    records: List[Tuple[str, str, str]] = []
    for audio_path in sorted(Path(root_dir).rglob("*.wav")):
        emotion = parse_ravdess_emotion(audio_path.name)
        if emotion is not None:
            records.append((str(audio_path), emotion, "ravdess"))
    return records


def scan_tess(root_dir: Path) -> List[Tuple[str, str, str]]:
    records: List[Tuple[str, str, str]] = []
    for audio_path in sorted(Path(root_dir).rglob("*.wav")):
        emotion = parse_tess_emotion(audio_path)
        if emotion is not None:
            records.append((str(audio_path), emotion, "tess"))
    return records


def scan_emodb(root_dir: Path) -> List[Tuple[str, str, str]]:
    records: List[Tuple[str, str, str]] = []
    for audio_path in sorted(Path(root_dir).rglob("*.wav")):
        emotion = parse_emodb_emotion(audio_path.name)
        if emotion is not None:
            records.append((str(audio_path), emotion, "emodb"))
    return records


def _resolve_dataset_dir(raw_dir: Path, dataset_name: str) -> Path:
    candidate = raw_dir / dataset_name
    if candidate.exists():
        return candidate
    return raw_dir


def load_dataset_records(
    dataset_name: str = "all",
    raw_dir: Path = RAW_DATA_DIR,
    target_emotions: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    name = dataset_name.lower()
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choose from {SUPPORTED_DATASETS}.")

    raw_path = Path(raw_dir)
    records: List[Tuple[str, str, str]] = []

    if name in ("ravdess", "all"):
        ravdess_dir = raw_path / "ravdess" if name == "all" else _resolve_dataset_dir(raw_path, "ravdess")
        if ravdess_dir.exists():
            records.extend(scan_ravdess(ravdess_dir))

    if name in ("tess", "all"):
        tess_dir = raw_path / "tess" if name == "all" else _resolve_dataset_dir(raw_path, "tess")
        if tess_dir.exists():
            records.extend(scan_tess(tess_dir))

    if name in ("emodb", "all"):
        emodb_dir = raw_path / "emodb" if name == "all" else _resolve_dataset_dir(raw_path, "emodb")
        if emodb_dir.exists():
            records.extend(scan_emodb(emodb_dir))

    df = pd.DataFrame(records, columns=["filepath", "emotion", "dataset"])
    if target_emotions is not None and not df.empty:
        allowed = {emotion.lower() for emotion in target_emotions}
        df = df[df["emotion"].str.lower().isin(allowed)].reset_index(drop=True)
    return df
