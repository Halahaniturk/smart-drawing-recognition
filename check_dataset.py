"""
Step 1: download the selected Quick, Draw! categories and check that they are usable.

Run:  python check_dataset.py
Needs: pip install numpy matplotlib

Outputs:
  data/raw/<class>.npy       raw files (one per category)
  data/check_report.txt      quality-check report (useful for the Stage 3 report)
  data/samples_grid.png      10 random drawings from each category
"""
import os
import hashlib
import urllib.request

import numpy as np
import matplotlib.pyplot as plt

# ---- Settings ---------------------------------------------------------------
CLASSES = ["circle", "square", "triangle", "hexagon", "star",
           "line", "house", "sun", "tree", "apple"]
BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
RAW_DIR = "data/raw"
SEED = 42
# -----------------------------------------------------------------------------

os.makedirs(RAW_DIR, exist_ok=True)


def download(cls):
    """Download one category file if it is not already on disk."""
    path = os.path.join(RAW_DIR, f"{cls}.npy")
    if not os.path.exists(path):
        print(f"Downloading {cls} ...")
        urllib.request.urlretrieve(BASE_URL + f"{cls}.npy", path)
    return path


def check(cls, arr):
    """Run the quality checks the brief asks for and return a report line."""
    n = len(arr)
    # 1) Dimensions: each row should be 784 values = a 28x28 image
    shape_ok = arr.ndim == 2 and arr.shape[1] == 784
    # 2) Pixel type and range: uint8, 0..255
    dtype_ok = arr.dtype == np.uint8
    # 3) Empty drawings (no ink at all)
    empty = int((arr.sum(axis=1) == 0).sum())
    # 4) Exact duplicates inside the class (hash every image)
    hashes = {hashlib.md5(row.tobytes()).hexdigest() for row in arr}
    dups = n - len(hashes)
    # 5) Average amount of ink (percentage of non-zero pixels)
    ink = float((arr > 0).mean() * 100)
    return (f"{cls:10s} n={n:7d}  shape_ok={shape_ok}  dtype={arr.dtype}  "
            f"min={arr.min()} max={arr.max()}  empty={empty}  "
            f"duplicates={dups}  ink={ink:.1f}%"), hashes


lines, all_hashes, rng = [], {}, np.random.default_rng(SEED)
fig, axes = plt.subplots(len(CLASSES), 10, figsize=(10, len(CLASSES)))

for r, cls in enumerate(CLASSES):
    arr = np.load(download(cls))
    line, hashes = check(cls, arr)
    print(line)
    lines.append(line)
    all_hashes[cls] = hashes

    # Show 10 random drawings of this class
    for c, idx in enumerate(rng.choice(len(arr), 10, replace=False)):
        ax = axes[r, c]
        ax.imshow(arr[idx].reshape(28, 28), cmap="gray")
        ax.axis("off")
    axes[r, 0].set_title(cls, fontsize=8, loc="left")

# 6) Identical images that appear in two different classes (label conflict)
cross = 0
for i, a in enumerate(CLASSES):
    for b in CLASSES[i + 1:]:
        cross += len(all_hashes[a] & all_hashes[b])
lines.append(f"Identical images shared between classes: {cross}")
print(lines[-1])

with open("data/check_report.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
plt.tight_layout()
plt.savefig("data/samples_grid.png", dpi=150)
print("Saved data/check_report.txt and data/samples_grid.png")
