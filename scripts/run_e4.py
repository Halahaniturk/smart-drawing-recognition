"""E4: robustness, near-duplicate sensitivity and failure analysis (owner: Hala).

Usage (from the repository root, after the models have been frozen):
    python scripts/run_e4.py

Uses ONLY the validation split (Stage 4 rule: no test data before Stage 5).
Each condition changes one thing about the validation images and keeps the
models, data and seed fixed, so any drop in macro F1 is caused by that change.

Models evaluated: every model file that exists in models/:
    models/svm_baseline.joblib   (Aya)  -- HOG + Hu + linear SVM
    models/cnn.pt                (Tasneem) -- added automatically when present
Outputs:
    results/e4_robustness.json / .csv   macro F1 and accuracy for every model x condition
    results/e4_robustness.png           bar chart of the drop in macro F1
    results/e4_examples.png             one validation image under each condition
    results/e4_near_duplicates.json     macro F1 with and without flagged near-duplicates
    results/e4_failures.png / .csv      highest-confidence errors (for the failure analysis)
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdr.config import CLASSES, MODELS_DIR, RESULTS_DIR, SEED
from sdr.data import load_split
from sdr.evaluation import scores

RESULTS_DIR.mkdir(exist_ok=True)
KERNEL = np.ones((3, 3), np.uint8)       # one-pixel growth / shrink in every direction


# ---------------------------------------------------------------- transforms
def rotate(X: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate every 28x28 image about its centre (positive = anticlockwise)."""
    M = cv2.getRotationMatrix2D((13.5, 13.5), degrees, 1.0)
    return np.stack([cv2.warpAffine(x, M, (28, 28), flags=cv2.INTER_LINEAR,
                                    borderValue=0) for x in X])


def dilate(X: np.ndarray) -> np.ndarray:
    """Thicker strokes: one-pixel dilation (3x3 kernel, one iteration)."""
    return np.stack([cv2.dilate(x, KERNEL, iterations=1) for x in X])


def erode(X: np.ndarray) -> np.ndarray:
    """Thinner strokes: one-pixel erosion (3x3 kernel, one iteration)."""
    return np.stack([cv2.erode(x, KERNEL, iterations=1) for x in X])


# core conditions from the proposal first, optional ones after
CONDITIONS = {
    "clean": lambda X: X,
    "rotate +15": lambda X: rotate(X, 15),
    "rotate -15": lambda X: rotate(X, -15),
    "dilate 1px": dilate,
    "rotate +30 (optional)": lambda X: rotate(X, 30),
    "rotate -30 (optional)": lambda X: rotate(X, -30),
    "erode 1px (optional)": erode,
}


# ---------------------------------------------------------------- models
def load_models() -> dict:
    models = {}
    svm_path = MODELS_DIR / "svm_baseline.joblib"
    if svm_path.exists():
        from sdr.models.svm_baseline import SVMBaselineClassifier
        models["SVM (HOG + Hu)"] = SVMBaselineClassifier.load(svm_path)
    cnn_path = MODELS_DIR / "cnn.pt"
    if cnn_path.exists():
        import torch
        from sdr.models.cnn import CNNClassifier          # Tasneem's interface
        if hasattr(CNNClassifier, "load"):
            models["CNN"] = CNNClassifier.load(cnn_path)
        else:                                             # file saved with torch.save(model.state_dict())
            cnn = CNNClassifier()
            cnn.model.load_state_dict(torch.load(cnn_path, map_location="cpu"))
            cnn.model.eval()
            models["CNN"] = cnn
    if not models:
        raise SystemExit("No model files found in models/.")
    return models


def main() -> None:
    X, y = load_split("val")
    models = load_models()
    print("models:", list(models))

    # ---- 1) robustness
    rows, probas_clean = [], {}
    for name, model in models.items():
        for cond, fn in CONDITIONS.items():
            proba = model.predict_proba(fn(X))
            s = scores(y, proba.argmax(1))
            if cond == "clean":
                probas_clean[name] = proba
            rows.append({"model": name, "condition": cond, "n": s["n"],
                         "macro_f1": round(s["macro_f1"], 4), "accuracy": round(s["accuracy"], 4),
                         "per_class_f1": {k: round(v, 4) for k, v in s["per_class_f1"].items()}})
            print(f"{name:16s} {cond:24s} macro F1 = {s['macro_f1']:.4f}")
    for r in rows:
        clean = next(q for q in rows if q["model"] == r["model"] and q["condition"] == "clean")
        r["drop_vs_clean"] = round(clean["macro_f1"] - r["macro_f1"], 4)

    with open(RESULTS_DIR / "e4_robustness.json", "w") as f:
        json.dump({"split": "val", "seed": SEED, "kernel": "3x3, 1 iteration",
                   "rotation_centre": [13.5, 13.5], "results": rows}, f, indent=2)
    with open(RESULTS_DIR / "e4_robustness.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "n", "macro_f1", "accuracy", "drop_vs_clean"])
        for r in rows:
            w.writerow([r["model"], r["condition"], r["n"], r["macro_f1"], r["accuracy"], r["drop_vs_clean"]])

    conds = [c for c in CONDITIONS if c != "clean"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    width = 0.8 / len(models)
    for i, name in enumerate(models):
        drops = [next(r["drop_vs_clean"] for r in rows if r["model"] == name and r["condition"] == c)
                 for c in conds]
        ax.bar(np.arange(len(conds)) + i * width, drops, width, label=name)
    ax.set_xticks(np.arange(len(conds)) + width * (len(models) - 1) / 2, conds, rotation=20, ha="right")
    ax.set_ylabel("Drop in macro F1 vs clean"); ax.legend(); ax.axhline(0, color="black", lw=0.6)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "e4_robustness.png", dpi=200); plt.close(fig)

    idx = int(np.flatnonzero(y == CLASSES.index("house"))[0])
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(1.6 * len(CONDITIONS), 2))
    for ax, (cond, fn) in zip(axes, CONDITIONS.items()):
        ax.imshow(fn(X[idx:idx + 1])[0], cmap="gray"); ax.set_title(cond.replace(" (optional)", "*"), fontsize=7)
        ax.axis("off")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "e4_examples.png", dpi=200); plt.close(fig)

    # ---- 2) near-duplicate sensitivity (validation items flagged by near_duplicates.py)
    flagged = set()
    with open(RESULTS_DIR / "near_duplicates.csv") as f:
        for r in csv.DictReader(f):
            if r["split"] == "val":
                flagged.add(int(r["index"]))
    keep = np.array([i not in flagged for i in range(len(y))])
    nd = {"flagged_val_items": len(flagged), "models": {}}
    for name, proba in probas_clean.items():
        pred = proba.argmax(1)
        all_s, kept_s = scores(y, pred), scores(y[keep], pred[keep])
        line = CLASSES.index("line")
        nd["models"][name] = {
            "all": {"n": all_s["n"], "macro_f1": round(all_s["macro_f1"], 4),
                    "line_f1": round(all_s["per_class_f1"]["line"], 4)},
            "without_flagged": {"n": kept_s["n"], "macro_f1": round(kept_s["macro_f1"], 4),
                                "line_f1": round(kept_s["per_class_f1"]["line"], 4),
                                "line_items_left": int((y[keep] == line).sum())}}
        print(f"{name}: macro F1 all={all_s['macro_f1']:.4f}  without flagged={kept_s['macro_f1']:.4f}")
    with open(RESULTS_DIR / "e4_near_duplicates.json", "w") as f:
        json.dump(nd, f, indent=2)

    # ---- 3) failure cases: the most confident wrong predictions (clean images)
    for name, proba in probas_clean.items():
        pred, conf = proba.argmax(1), proba.max(1)
        wrong = np.flatnonzero(pred != y)
        top = wrong[np.argsort(-conf[wrong])][:10]
        tag = name.split()[0].lower()
        with open(RESULTS_DIR / f"e4_failures_{tag}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["val_index", "true", "predicted", "confidence", "top3", "near_duplicate_flagged"])
            for i in top:
                t3 = proba[i].argsort()[::-1][:3]
                w.writerow([int(i), CLASSES[y[i]], CLASSES[pred[i]], round(float(conf[i]), 3),
                            "; ".join(f"{CLASSES[k]} {proba[i, k]:.2f}" for k in t3), int(i) in flagged])
        fig, axes = plt.subplots(2, 5, figsize=(11, 6.8))
        for ax, i in zip(axes.ravel(), top):
            t3 = proba[i].argsort()[::-1][:3]
            ax.imshow(X[i], cmap="gray"); ax.axis("off")
            ax.set_title(f"#{i} true: {CLASSES[y[i]]}\n" +
                         "\n".join(f"{CLASSES[k]} {proba[i, k]:.2f}" for k in t3), fontsize=7)
        fig.suptitle(f"{name}: 10 most confident validation errors", fontsize=9)
        fig.tight_layout(); fig.savefig(RESULTS_DIR / f"e4_failures_{tag}.png", dpi=200); plt.close(fig)
    print("saved results/e4_*")


if __name__ == "__main__":
    main()
