import cv2
import numpy as np
from .config import IMG_SIZE

def preprocess_image(img: np.ndarray, size: int = IMG_SIZE, pad_ratio: float = 0.15) -> np.ndarray:
    if img.ndim == 3:
        img = img.squeeze()
    arr = img.astype(np.float32)
    max_val = float(arr.max())
    if max_val <= 0.0:
        return np.zeros((size, size), dtype=np.float32)
    arr = arr / max_val
    ys, xs = np.where(arr > 0.05)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((size, size), dtype=np.float32)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    cropped = arr[y_min : y_max + 1, x_min : x_max + 1]
    h, w = cropped.shape
    side = max(h, w)
    pad = max(1, int(round(side * pad_ratio)))
    canvas_size = side + 2 * pad
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    y_offset = (canvas_size - h) // 2
    x_offset = (canvas_size - w) // 2
    canvas[y_offset : y_offset + h, x_offset : x_offset + w] = cropped
    interp = cv2.INTER_AREA if canvas_size > size else cv2.INTER_LINEAR
    resized = cv2.resize(canvas, (size, size), interpolation=interp)
    r_max = float(resized.max())
    if r_max > 0.0:
        resized = resized / r_max
    return resized.astype(np.float32)

def preprocess_batch(X: np.ndarray, size: int = IMG_SIZE, pad_ratio: float = 0.15) -> np.ndarray:
    if X.ndim == 2:
        X = X[None, ...]
    out = np.empty((len(X), size, size), dtype=np.float32)
    for i in range(len(X)):
        out[i] = preprocess_image(X[i], size=size, pad_ratio=pad_ratio)
    return out
