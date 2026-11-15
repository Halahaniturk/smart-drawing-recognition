"""
Step 2: clean the data, take a fixed sample, split it and write the manifest.

Run in the same Colab session after check_dataset.py (it re-downloads if needed).

What it does, in order:
  1. Remove exact duplicates inside each class (keep the first copy).
  2. Remove images that appear in more than one class (label conflicts).
  3. Randomly sample N_PER_CLASS images per class (fixed seed = reproducible).
  4. Split each class into train / val / test (stratified, no overlap).
  5. Save:
       data/prepared.npz   images (N, 28, 28) + labels for each split
       data/manifest.csv   one row per image: id, class, source index, split, hash
       data/prep_report.txt  what was removed and the final counts
"""
import os
import csv
import hashlib
import urllib.request

import numpy as np

CLASSES = ["circle", "square", "triangle", "hexagon", "star",
           "line", "house", "sun", "tree", "apple"]
BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
RAW_DIR = "data/raw"
SEED = 42
N_TRAIN, N_VAL, N_TEST = 2000, 500, 500          # per class
N_PER_CLASS = N_TRAIN + N_VAL + N_TEST

os.makedirs(RAW_DIR, exist_ok=True)
rng = np.random.default_rng(SEED)


def load(cls):
    path = os.path.join(RAW_DIR, f"{cls}.npy")
    if not os.path.exists(path):
        print(f"Downloading {cls} ...")
        urllib.request.urlretrieve(BASE_URL + f"{cls}.npy", path)
    return np.load(path)


def md5(row):
    return hashlib.md5(row.tobytes()).hexdigest()


# ---- 1) Load and remove duplicates inside each class -----------------------
data, report = {}, []
for cls in CLASSES:
    arr = load(cls)
    seen, keep_idx, keep_hash = set(), [], []
    for i, row in enumerate(arr):
        h = md5(row)
        if h not in seen:
            seen.add(h)
            keep_idx.append(i)
            keep_hash.append(h)
    data[cls] = {"arr": arr, "idx": np.array(keep_idx), "hash": keep_hash}
    report.append(f"{cls:10s} original={len(arr):7d}  "
                  f"within-class duplicates removed={len(arr) - len(keep_idx)}")

# ---- 2) Remove images that appear in more than one class -------------------
count = {}
for cls in CLASSES:
    for h in data[cls]["hash"]:
        count[h] = count.get(h, 0) + 1
conflicts = {h for h, c in count.items() if c > 1}
report.append(f"Images found in more than one class (removed from all): {len(conflicts)}")

# ---- 3) + 4) Sample and split ----------------------------------------------
splits = {"train": ([], []), "val": ([], []), "test": ([], [])}
rows = []
for label, cls in enumerate(CLASSES):
    d = data[cls]
    ok = [k for k, h in enumerate(d["hash"]) if h not in conflicts]
    report.append(f"{cls:10s} usable after cleaning={len(ok)}")
    chosen = rng.choice(ok, N_PER_CLASS, replace=False)
    parts = {"train": chosen[:N_TRAIN],
             "val": chosen[N_TRAIN:N_TRAIN + N_VAL],
             "test": chosen[N_TRAIN + N_VAL:]}
    for split, ks in parts.items():
        for k in ks:
            src = int(d["idx"][k])                     # row in the original .npy
            splits[split][0].append(d["arr"][src].reshape(28, 28))
            splits[split][1].append(label)
            rows.append([f"{cls}_{src}", cls, label, f"{cls}.npy", src,
                         split, d["hash"][k]])

# ---- 5) Save ----------------------------------------------------------------
np.savez_compressed(
    "data/prepared.npz",
    classes=np.array(CLASSES),
    **{f"X_{s}": np.array(x, dtype=np.uint8) for s, (x, _) in splits.items()},
    **{f"y_{s}": np.array(y, dtype=np.int64) for s, (_, y) in splits.items()},
)
with open("data/manifest.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["item_id", "class", "label", "source_file", "source_index",
                "split", "md5"])
    w.writerows(rows)

# Sanity check: no image hash appears in two different splits
by_split = {s: {r[6] for r in rows if r[5] == s} for s in splits}
leak = (len(by_split["train"] & by_split["val"]) + len(by_split["train"] & by_split["test"])
        + len(by_split["val"] & by_split["test"]))
for s, (x, _) in splits.items():
    report.append(f"{s:5s} images={len(x)}")
report.append(f"Identical images shared between splits (must be 0): {leak}")

with open("data/prep_report.txt", "w") as f:
    f.write("\n".join(report) + "\n")
print("\n".join(report))
print("Saved data/prepared.npz, data/manifest.csv, data/prep_report.txt")
