from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from config import DURATION, HOP_LENGTH, MAX_PAD_LEN, N_FFT, N_MELS, N_MFCC, OFFSET, SAMPLE_RATE
from .data_augmentation import augment_signal


def normalize_signal_length(
    signal: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    duration: float = DURATION,
) -> np.ndarray:
    target_length = int(sample_rate * duration)
    if signal.shape[0] > target_length:
        return signal[:target_length]
    if signal.shape[0] < target_length:
        pad_width = target_length - signal.shape[0]
        return np.pad(signal, (0, pad_width), mode="constant")
    return signal


def pad_or_truncate_sequence(
    features: np.ndarray,
    max_len: int = MAX_PAD_LEN,
) -> np.ndarray:
    current_len = features.shape[1]
    if current_len > max_len:
        return features[:, :max_len]
    if current_len < max_len:
        pad_width = max_len - current_len
        return np.pad(features, ((0, 0), (0, pad_width)), mode="constant")
    return features


def load_audio(
    filepath: str | Path,
    sample_rate: int = SAMPLE_RATE,
    duration: float = DURATION,
    offset: float = OFFSET,
) -> np.ndarray:
    import librosa

    signal, _ = librosa.load(
        path=str(filepath),
        sr=sample_rate,
        mono=True,
        offset=offset,
        duration=duration,
    )
    return normalize_signal_length(signal.astype(np.float32), sample_rate=sample_rate, duration=duration)


def _safe_delta_width(time_steps: int) -> int:
    width = min(9, time_steps)
    if width % 2 == 0:
        width -= 1
    return max(3, width)


def extract_mfcc_sequence(
    signal: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    max_len: int = MAX_PAD_LEN,
    include_deltas: bool = True,
) -> np.ndarray:
    import librosa

    mfcc = librosa.feature.mfcc(
        y=signal.astype(np.float32),
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    if include_deltas and mfcc.shape[1] >= 3:
        width = _safe_delta_width(mfcc.shape[1])
        delta_1 = librosa.feature.delta(mfcc, order=1, width=width)
        delta_2 = librosa.feature.delta(mfcc, order=2, width=width)
        stacked = np.vstack([mfcc, delta_1, delta_2])
    else:
        stacked = mfcc
    aligned = pad_or_truncate_sequence(stacked, max_len=max_len)
    return aligned.T.astype(np.float32)


def extract_spectral_summary(
    signal: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    n_mels: int = N_MELS,
) -> np.ndarray:
    import librosa

    waveform = signal.astype(np.float32)
    mfcc = librosa.feature.mfcc(y=waveform, sr=sample_rate, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    stft_mag = np.abs(librosa.stft(waveform, n_fft=n_fft, hop_length=hop_length))
    chroma = librosa.feature.chroma_stft(S=stft_mag, sr=sample_rate)
    mel = librosa.feature.melspectrogram(y=waveform, sr=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    contrast = librosa.feature.spectral_contrast(S=stft_mag, sr=sample_rate)
    zcr = librosa.feature.zero_crossing_rate(y=waveform, hop_length=hop_length)

    summary_parts = [
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(chroma, axis=1),
        np.std(chroma, axis=1),
        np.mean(mel, axis=1),
        np.std(mel, axis=1),
        np.mean(contrast, axis=1),
        np.std(contrast, axis=1),
        np.mean(zcr, axis=1),
        np.std(zcr, axis=1),
    ]
    return np.concatenate(summary_parts).astype(np.float32)


def standardize_features(
    x_train: np.ndarray,
    x_val: Optional[np.ndarray] = None,
    x_test: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
    axes = tuple(range(x_train.ndim - 1))
    mean = np.mean(x_train, axis=axes, keepdims=True).astype(np.float32)
    std = np.std(x_train, axis=axes, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    train_scaled = ((x_train - mean) / std).astype(np.float32)
    val_scaled = ((x_val - mean) / std).astype(np.float32) if x_val is not None else None
    test_scaled = ((x_test - mean) / std).astype(np.float32) if x_test is not None else None
    return train_scaled, val_scaled, test_scaled, mean, std


def build_feature_dataset(
    records_df: pd.DataFrame,
    feature_type: str = "mfcc_sequence",
    augment: bool = False,
    sample_rate: int = SAMPLE_RATE,
    duration: float = DURATION,
    n_mfcc: int = N_MFCC,
    max_len: int = MAX_PAD_LEN,
    include_deltas: bool = True,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    features: List[np.ndarray] = []
    labels: List[str] = []
    rng = np.random.default_rng(random_state)

    for row in records_df.itertuples(index=False):
        signal = load_audio(row.filepath, sample_rate=sample_rate, duration=duration)
        variants = [signal]
        if augment:
            variants.extend(augment_signal(signal, sample_rate=sample_rate, rng=rng))

        for variant in variants:
            normalized = normalize_signal_length(variant, sample_rate=sample_rate, duration=duration)
            if feature_type == "mfcc_sequence":
                vector = extract_mfcc_sequence(
                    normalized,
                    sample_rate=sample_rate,
                    n_mfcc=n_mfcc,
                    max_len=max_len,
                    include_deltas=include_deltas,
                )
            elif feature_type == "spectral_summary":
                vector = extract_spectral_summary(
                    normalized,
                    sample_rate=sample_rate,
                    n_mfcc=n_mfcc,
                )
            else:
                raise ValueError(f"Unsupported feature_type: {feature_type}")
            features.append(vector)
            labels.append(str(row.emotion))

    if not features:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=object)
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=object)
