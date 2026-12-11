"""Near-duplicate check between partitions (owner: Hala).

Exact duplicates were removed before splitting. Near-duplicates (almost the
same drawing) cannot be grouped away because there is no drawer identifier,
so we measure them instead.

Method: every image is binarised (pixel > 50 -> 1). For each validation and
test image we find the training image with the smallest Hamming distance
(number of differing pixels out of 784). A pair is flagged when fewer than
2% of the pixels differ (distance < 16).

Usage (from the repository root):
    python scripts/near_duplicates.py
Outputs:
    results/near_duplicates.json   counts per split and per class
    results/near_duplicates.csv    flagged items (split, index, class, nearest train index, distance)
    results/near_duplicates.png    examples of flagged pairs
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdr.config import CLASSES, RESULTS_DIR
from sdr.data import load_split

THRESHOLD = int(0.02 * 28 * 28)      # 15 pixels: flagged if distance <= 15 (< 2%)
CHUNK = 500
RESULTS_DIR.mkdir(exist_ok=True)


def binarise(X: np.ndarray) -> np.ndarray:
    return (X.reshape(len(X), -1) > 50).astype(np.float32)


def nearest_train(B_query: np.ndarray, B_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hamming distance to the closest training image, using
    |a XOR b| = |a| + |b| - 2 a.b  (computed with one matrix product per chunk)."""
    n_train = B_train.sum(1)
    best_d = np.empty(len(B_query), np.int32)
    best_i = np.empty(len(B_query), np.int64)
    for s in range(0, len(B_query), CHUNK):
        q = B_query[s:s + CHUNK]
        dist = q.sum(1)[:, None] + n_train[None, :] - 2 * (q @ B_train.T)
        best_i[s:s + CHUNK] = dist.argmin(1)
        best_d[s:s + CHUNK] = np.rint(dist.min(1)).astype(np.int32)
    return best_d, best_i


X_tr, y_tr = load_split("train")
B_tr = binarise(X_tr)
summary, flagged = {"threshold_pixels": THRESHOLD, "rule": "flag if < 2% of 784 pixels differ"}, []

for split in ["val", "test"]:
    X, y = load_split(split)
    d, i = nearest_train(binarise(X), B_tr)
    mask = d <= THRESHOLD
    summary[split] = {
        "n": int(len(X)),
        "flagged": int(mask.sum()),
        "flagged_percent": round(100 * float(mask.mean()), 2),
        "flagged_same_class": int((mask & (y_tr[i] == y)).sum()),
        "flagged_per_class": {c: int((mask & (y == k)).sum()) for k, c in enumerate(CLASSES)},
        "median_nearest_distance": float(np.median(d)),
    }
    for idx in np.flatnonzero(mask):
        flagged.append([split, int(idx), CLASSES[y[idx]], int(i[idx]), CLASSES[y_tr[i[idx]]], int(d[idx])])
    print(split, summary[split])

with open(RESULTS_DIR / "near_duplicates.json", "w") as f:
    json.dump(summary, f, indent=2)
with open(RESULTS_DIR / "near_duplicates.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["split", "index", "class", "nearest_train_index", "train_class", "hamming_distance"])
    w.writerows(flagged)

# Example figure: up to 8 flagged pairs (top: val/test image, bottom: nearest training image)
if flagged:
    X_va, _ = load_split("val"); X_te, _ = load_split("test")
    src = {"val": X_va, "test": X_te}
    ex = flagged[:8]
    fig, axes = plt.subplots(2, len(ex), figsize=(1.5 * len(ex), 3.4), squeeze=False)
    for j, (s, idx, c, ti, tc, dist) in enumerate(ex):
        axes[0, j].imshow(src[s][idx], cmap="gray"); axes[0, j].set_title(f"{s} {c}\nd={dist}", fontsize=7)
        axes[1, j].imshow(X_tr[ti], cmap="gray"); axes[1, j].set_title(f"train {tc}", fontsize=7)
        axes[0, j].axis("off"); axes[1, j].axis("off")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "near_duplicates.png", dpi=200); plt.close(fig)
print(f"saved results/near_duplicates.* ({len(flagged)} flagged items)")
