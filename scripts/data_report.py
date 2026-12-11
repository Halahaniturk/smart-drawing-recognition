"""Documented data check of the prepared split (owner: Hala).

Usage (from the repository root):
    python scripts/data_report.py

Reads data/prepared.npz and data/manifest.csv and checks:
  1. readability and image dimensions / type / value range
  2. labels: valid range, class order, label matches class name in the manifest
  3. class balance per split
  4. duplicates: no image hash appears twice inside the prepared data
  5. traceability: every image's MD5 hash matches its manifest row
     (so each image can be traced back to its row in the original .npy file)
Outputs:
    results/data_report.json
    results/class_balance.png
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdr.config import CLASSES, DATA_FILE, RESULTS_DIR, ROOT

MANIFEST = ROOT / "data" / "manifest.csv"
SPLITS = ["train", "val", "test"]
RESULTS_DIR.mkdir(exist_ok=True)

report, problems = {}, []

# 1) Readability and dimensions
d = np.load(DATA_FILE)
stored_classes = [str(c) for c in d["classes"]]
report["class_order_matches_config"] = stored_classes == CLASSES
if not report["class_order_matches_config"]:
    problems.append("class order in prepared.npz differs from config.CLASSES")

images, labels = {}, {}
for s in SPLITS:
    X, y = d[f"X_{s}"], d[f"y_{s}"]
    images[s], labels[s] = X, y
    report[f"{s}_shape"] = list(X.shape)
    if X.dtype != np.uint8 or X.shape[1:] != (28, 28):
        problems.append(f"{s}: wrong dtype or shape {X.dtype} {X.shape}")
    if len(X) != len(y):
        problems.append(f"{s}: {len(X)} images but {len(y)} labels")
    empty = int((X.reshape(len(X), -1).max(1) == 0).sum())
    report[f"{s}_empty_images"] = empty
    if empty:
        problems.append(f"{s}: {empty} empty images")
    report[f"{s}_pixel_range"] = [int(X.min()), int(X.max())]

# 2) + 3) Labels and class balance
balance = {}
for s in SPLITS:
    y = labels[s]
    if y.min() < 0 or y.max() >= len(CLASSES):
        problems.append(f"{s}: label outside 0..9")
    counts = Counter(int(v) for v in y)
    balance[s] = {CLASSES[k]: counts.get(k, 0) for k in range(len(CLASSES))}
report["class_balance"] = balance

# 4) Duplicates inside the prepared data (within and across splits)
hashes = {s: [hashlib.md5(x.tobytes()).hexdigest() for x in images[s]] for s in SPLITS}
all_hashes = [h for s in SPLITS for h in hashes[s]]
dup = len(all_hashes) - len(set(all_hashes))
report["duplicate_images_in_prepared_data"] = dup
if dup:
    problems.append(f"{dup} duplicate images in prepared data")
cross = {f"{a}-{b}": len(set(hashes[a]) & set(hashes[b]))
         for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
report["identical_images_shared_between_splits"] = cross

# 5) Manifest traceability
with open(MANIFEST) as f:
    rows = list(csv.DictReader(f))
report["manifest_rows"] = len(rows)
ids = [r["item_id"] for r in rows]
report["manifest_unique_item_ids"] = len(set(ids)) == len(ids)
for s in SPLITS:
    m_rows = [r for r in rows if r["split"] == s]
    if len(m_rows) != len(images[s]):
        problems.append(f"{s}: manifest has {len(m_rows)} rows, data has {len(images[s])}")
        continue
    # The manifest rows of a split are in the same order as the stored images.
    mismatch_hash = sum(r["md5"] != h for r, h in zip(m_rows, hashes[s]))
    mismatch_label = sum(int(r["label"]) != int(l) or r["class"] != CLASSES[int(l)]
                         for r, l in zip(m_rows, labels[s]))
    report[f"{s}_manifest_hash_mismatches"] = mismatch_hash
    report[f"{s}_manifest_label_mismatches"] = mismatch_label
    if mismatch_hash or mismatch_label:
        problems.append(f"{s}: {mismatch_hash} hash and {mismatch_label} label mismatches with manifest")

report["source_group"] = ("not available: Quick, Draw! bitmaps carry no drawer identifier, "
                          "so items cannot be grouped by drawer")
report["problems"] = problems
report["all_checks_passed"] = not problems

with open(RESULTS_DIR / "data_report.json", "w") as f:
    json.dump(report, f, indent=2)

# Class balance figure
fig, ax = plt.subplots(figsize=(8, 3.2))
x = np.arange(len(CLASSES)); w = 0.27
for i, s in enumerate(SPLITS):
    ax.bar(x + (i - 1) * w, [balance[s][c] for c in CLASSES], w, label=s)
ax.set_xticks(x, CLASSES, rotation=30, ha="right"); ax.set_ylabel("Images")
ax.legend(); fig.tight_layout()
fig.savefig(RESULTS_DIR / "class_balance.png", dpi=200); plt.close(fig)

print(json.dumps({k: v for k, v in report.items() if k != "class_balance"}, indent=2))
print("ALL CHECKS PASSED" if not problems else f"PROBLEMS: {problems}")
