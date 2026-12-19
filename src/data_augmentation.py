from typing import List, Optional

import numpy as np


def add_white_noise(
    signal: np.ndarray,
    noise_factor: float = 0.005,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    generator = rng if rng is not None else np.random.default_rng()
    noise = generator.normal(loc=0.0, scale=1.0, size=signal.shape)
    amplitude = float(np.max(np.abs(signal))) if signal.size else 1.0
    scale = noise_factor * max(amplitude, 1e-6)
    return (signal + scale * noise).astype(signal.dtype, copy=False)


def time_shift(
    signal: np.ndarray,
    shift_max: float = 0.2,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if signal.size == 0:
        return signal.copy()
    generator = rng if rng is not None else np.random.default_rng()
    max_steps = int(signal.shape[0] * shift_max)
    if max_steps == 0:
        return signal.copy()
    shift = int(generator.integers(-max_steps, max_steps + 1))
    return np.roll(signal, shift)


def time_stretch(signal: np.ndarray, rate: float = 0.9) -> np.ndarray:
    import librosa

    return librosa.effects.time_stretch(y=signal.astype(np.float32), rate=rate)


def pitch_shift(signal: np.ndarray, sample_rate: int, n_steps: float = 2.0) -> np.ndarray:
    import librosa

    return librosa.effects.pitch_shift(
        y=signal.astype(np.float32),
        sr=sample_rate,
        n_steps=n_steps,
    )


def augment_signal(
    signal: np.ndarray,
    sample_rate: int,
    rng: Optional[np.random.Generator] = None,
) -> List[np.ndarray]:
    generator = rng if rng is not None else np.random.default_rng()
    noisy = add_white_noise(signal, noise_factor=0.005, rng=generator)
    shifted_time = time_shift(signal, shift_max=0.15, rng=generator)
    stretched = time_stretch(signal, rate=0.92)
    pitched = pitch_shift(signal, sample_rate=sample_rate, n_steps=1.5)
    return [noisy, shifted_time, stretched, pitched]
