"""Input schema (Lab 10 Task 1): 28x28 grayscale image, float32, raw pixel
intensity in [0, 1] (the un-normalized form a client naturally has after
reading a grayscale image). Output schema: 10 class probabilities (softmax
over the Fashion-MNIST classes).

Normalization (mean/std) is applied here, server-side, with the exact same
constants used at training time, so a client never has to know the model's
internal preprocessing.
"""

import numpy as np
import torch

IMG_SIZE = 28
PIXEL_MIN = 0.0
PIXEL_MAX = 1.0
MEAN = 0.2860
STD = 0.3530

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


class PreprocessingError(ValueError):
    pass


def validate_shape(pixels):
    if not isinstance(pixels, list) or len(pixels) != IMG_SIZE:
        raise PreprocessingError(f"Expected {IMG_SIZE} rows, got {len(pixels) if isinstance(pixels, list) else type(pixels).__name__}")
    for i, row in enumerate(pixels):
        if not isinstance(row, list) or len(row) != IMG_SIZE:
            raise PreprocessingError(f"Row {i}: expected {IMG_SIZE} columns, got {len(row) if isinstance(row, list) else type(row).__name__}")


def validate_range(arr: np.ndarray, tol=1e-6):
    if arr.min() < PIXEL_MIN - tol or arr.max() > PIXEL_MAX + tol:
        raise PreprocessingError(
            f"Pixel values must be in [{PIXEL_MIN}, {PIXEL_MAX}], got min={arr.min():.4f} max={arr.max():.4f}"
        )


def preprocess(pixels) -> torch.Tensor:
    """pixels: 28x28 nested list of floats in [0,1] -> normalized (1,1,28,28) tensor."""
    validate_shape(pixels)
    arr = np.asarray(pixels, dtype=np.float32)
    validate_range(arr)
    normalized = (arr - MEAN) / STD
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
    return tensor


def postprocess(logits: torch.Tensor):
    probs = torch.softmax(logits, dim=1).squeeze(0)
    predicted_idx = int(probs.argmax().item())
    return {
        "probabilities": probs.tolist(),
        "predicted_class": CLASS_NAMES[predicted_idx],
        "predicted_index": predicted_idx,
        "confidence": float(probs[predicted_idx].item()),
    }
