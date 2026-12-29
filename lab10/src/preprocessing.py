import numpy as np

IMAGE_SHAPE = (28, 28)
TOLERANCE = 0.001


def normalize(pixels, mean, std):
    return ((np.asarray(pixels, dtype=np.float32) / 255) - mean) / std


def value_range(mean, std):
    return (0 - mean) / std, (1 - mean) / std


def validate_image(image, mean, std):
    if len(image) != 28 or any(len(row) != 28 for row in image):
        raise ValueError("image must have 28 rows with 28 values each")
    array = np.asarray(image, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("image must not contain NaN or infinite values")
    low, high = value_range(mean, std)
    if array.min() < low - TOLERANCE or array.max() > high + TOLERANCE:
        raise ValueError(f"normalized values must be between {low:.4f} and {high:.4f}")
    return array


def softmax(logits):
    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()