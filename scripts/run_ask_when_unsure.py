"""Extension: "ask when unsure" (owner: Hala).

When the classifier is unsure, the system shows its two most likely shapes and
lets the user choose, instead of silently applying a possibly wrong correction.

Rule: let p1 >= p2 be the two highest class probabilities. If the margin
p1 - p2 < t, the system ASKS (offers both options); otherwise it decides alone.
Effective prediction for scoring:
    not asked  -> top-1 class
    asked      -> the true class if it is in the top 2 (the user picks it), else top-1

Validation split only. The operating threshold is the one with the highest
effective macro F1 among thresholds that ask about at most 10% of drawings.

Usage (from the repository root):
    python scripts/run_ask_when_unsure.py              # SVM
    python scripts/run_ask_when_unsure.py --model cnn  # CNN (needs models/cnn.pt)
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdr.config import CLASSES, MODELS_DIR, RESULTS_DIR
from sdr.data import load_split
from sdr.evaluation import save_result, scores

THRESHOLDS = np.round(np.arange(0.0, 0.61, 0.05), 2)
MAX_ASK_RATE = 0.10
RESULTS_DIR.mkdir(exist_ok=True)


def load_model(name: str):
    if name == "svm":
        from sdr.models.svm_baseline import SVMBaselineClassifier
        return SVMBaselineClassifier.load(MODELS_DIR / "svm_baseline.joblib")
    import torch
    from sdr.models.cnn import CNNClassifier
    cnn = CNNClassifier()
    cnn.model.load_state_dict(torch.load(MODELS_DIR / "cnn.pt", map_location="cpu"))
    cnn.model.eval()
    return cnn


def evaluate(P: np.ndarray, y: np.ndarray, t: float) -> dict:
    order = np.argsort(-P, axis=1)
    top1, top2 = order[:, 0], order[:, 1]
    rows = np.arange(len(P))
    margin = P[rows, top1] - P[rows, top2]
    ask = margin < t
    in_top2 = (top1 == y) | (top2 == y)
    effective = np.where(ask & in_top2, y, top1)
    s = scores(y, effective)
    return {
        "threshold": float(t),
        "ask_rate": float(ask.mean()),
        "n_asked": int(ask.sum()),
        "useful_questions": int((ask & (top1 != y) & (top2 == y)).sum()),
        "unneeded_questions": int((ask & (top1 == y)).sum()),
        "useless_questions": int((ask & ~in_top2).sum()),
        "effective_accuracy": s["accuracy"],
        "effective_macro_f1": s["macro_f1"],
        "_ask": ask, "_top1": top1, "_top2": top2,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["svm", "cnn"], default="svm")
    name = ap.parse_args().model

    X, y = load_split("val")
    P = load_model(name).predict_proba(X)

    sweep = [evaluate(P, y, t) for t in THRESHOLDS]
    base = sweep[0]
    allowed = [r for r in sweep if r["ask_rate"] <= MAX_ASK_RATE]
    best = max(allowed, key=lambda r: r["effective_macro_f1"])

    ask, top1, top2 = best["_ask"], best["_top1"], best["_top2"]
    pairs = Counter(tuple(sorted((CLASSES[a], CLASSES[b]))) for a, b in zip(top1[ask], top2[ask]))
    public = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}

    save_result({
        "extension": "ask when unsure",
        "model": name, "split": "val", "n": int(len(y)),
        "rule": "ask if p1 - p2 < t; choose t with max effective macro F1 and ask rate <= 10%",
        "baseline_no_asking": public(base),
        "operating_point": public(best),
        "most_asked_pairs": [{"pair": f"{a} / {b}", "count": c} for (a, b), c in pairs.most_common(8)],
        "sweep": [public(r) for r in sweep],
    }, RESULTS_DIR / f"ask_{name}.json")

    with open(RESULTS_DIR / f"ask_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(public(base).keys()))
        w.writeheader()
        w.writerows(public(r) for r in sweep)

    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot([100 * r["ask_rate"] for r in sweep], [r["effective_macro_f1"] for r in sweep], "o-", color="#2a6f97")
    ax.axvline(100 * MAX_ASK_RATE, ls="--", color="grey", lw=1)
    ax.plot(100 * best["ask_rate"], best["effective_macro_f1"], "o", color="#c1121f", ms=9,
            label=f"chosen t = {best['threshold']:.2f}")
    ax.set_xlabel("Drawings where the system asks (%)")
    ax.set_ylabel("Effective macro F1 (val)")
    ax.set_title(f"Ask when unsure ({name.upper()})")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / f"ask_{name}.png", dpi=150); plt.close(fig)

    asked = np.flatnonzero(ask)
    idx = np.sort(np.random.default_rng(42).choice(asked, size=min(12, len(asked)), replace=False))
    fig, axes = plt.subplots(2, 6, figsize=(11, 5.6))
    for a, i in zip(axes.ravel(), idx):
        a.imshow(X[i], cmap="gray"); a.axis("off")
        a.set_title(f"{CLASSES[top1[i]]} {P[i, top1[i]]:.2f}\nor {CLASSES[top2[i]]} {P[i, top2[i]]:.2f}\n(true: {CLASSES[y[i]]})", fontsize=8)
    for a in axes.ravel()[len(idx):]:
        a.axis("off")
    fig.suptitle("The system asks: which shape did you mean?", fontsize=10)
    fig.tight_layout(h_pad=1.5); fig.savefig(RESULTS_DIR / f"ask_{name}_examples.png", dpi=150); plt.close(fig)

    print(f"baseline (no asking): macro F1 {base['effective_macro_f1']:.4f}")
    print(f"chosen t={best['threshold']:.2f}: asks {100*best['ask_rate']:.1f}% -> macro F1 {best['effective_macro_f1']:.4f} "
          f"(useful {best['useful_questions']}, unneeded {best['unneeded_questions']}, useless {best['useless_questions']})")
    print("most asked:", pairs.most_common(4))


if __name__ == "__main__":
    main()