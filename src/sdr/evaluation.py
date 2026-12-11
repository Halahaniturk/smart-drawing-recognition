"""Shared evaluation (owner: Hala). Every model is scored by this file."""
import json
import subprocess
import time
from datetime import date

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .config import CLASSES


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Macro F1 (primary metric), accuracy, per-class F1 and confusion matrix."""
    labels = list(range(len(CLASSES)))
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": {c: float(v) for c, v in
                         zip(CLASSES, f1_score(y_true, y_pred, average=None, labels=labels))},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def median_ms(predict_one, X: np.ndarray, n: int = 500, warmup: int = 10) -> float:
    """Median wall-clock time (ms) of predicting one image at a time, preprocessing included."""
    for x in X[:warmup]:
        predict_one(x[None])
    times = []
    for x in X[:n]:
        t0 = time.perf_counter()
        predict_one(x[None])
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def save_result(result: dict, path) -> None:
    result = {**result, "date": str(date.today()), "git_commit": git_commit()}
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
