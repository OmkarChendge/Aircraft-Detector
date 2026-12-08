"""Image standardisation: resize to a fixed square size with padding (no distortion)."""
import numpy as np


def pad_resize(image: np.ndarray, size: int = 512, pad_value: int = 0):
    """Resize `image` so its longer side equals `size`, then pad to `size` x `size`.

    Returns (padded_image, scale, (pad_left, pad_top)) so boxes can be mapped back.
    """
    import cv2

    h, w = image.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    pad_left = (size - new_w) // 2
    pad_top = (size - new_h) // 2
    shape = (size, size) + image.shape[2:]
    out = np.full(shape, pad_value, dtype=image.dtype)
    out[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
    return out, scale, (pad_left, pad_top)
