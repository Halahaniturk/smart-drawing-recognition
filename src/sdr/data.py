"""Data loader (owner: Hala)."""
import numpy as np

from .config import CLASSES, DATA_FILE


def load_split(split: str, path=DATA_FILE) -> tuple[np.ndarray, np.ndarray]:
    """Return images uint8 [N, 28, 28] (white strokes on black) and labels int64 [N].

    split must be "train", "val" or "test". The test split is only used once,
    after all models and parameters are frozen.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"unknown split: {split}")
    d = np.load(path)
    stored = [str(c) for c in d["classes"]]
    if stored != CLASSES:
        raise ValueError(f"class order in {path} differs from config.CLASSES")
    X, y = d[f"X_{split}"], d[f"y_{split}"]
    assert X.dtype == np.uint8 and X.shape[1:] == (28, 28)
    return X, y.astype(np.int64)
