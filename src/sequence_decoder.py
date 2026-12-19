from typing import List, Sequence

import numpy as np


def encode_text(text: str, charset: str) -> List[int]:
    char_to_index = {char: index for index, char in enumerate(charset)}
    encoded: List[int] = []
    for char in text:
        if char not in char_to_index:
            raise ValueError(f"Character '{char}' is not in the configured charset.")
        encoded.append(char_to_index[char])
    return encoded


def decode_indices(indices: Sequence[int], charset: str) -> str:
    return "".join(charset[index] for index in indices if 0 <= index < len(charset))


def ctc_greedy_decode(
    probabilities: np.ndarray,
    charset: str,
    blank_index: int | None = None,
) -> List[str]:
    blank = len(charset) if blank_index is None else blank_index
    probs = np.expand_dims(probabilities, axis=0) if probabilities.ndim == 2 else probabilities
    best_paths = np.argmax(probs, axis=-1)

    results: List[str] = []
    for sequence in best_paths:
        decoded_indices: List[int] = []
        previous = -1
        for token in sequence:
            index = int(token)
            if index != previous and index != blank:
                decoded_indices.append(index)
            previous = index
        results.append(decode_indices(decoded_indices, charset))
    return results
