"""Train the CNN on train, evaluate on val, save the model (owner: Tasneem).

Usage (from the repository root):
    python scripts/train_cnn.py              # with augmentation  -> models/cnn.pt,        results/cnn_val.json
    python scripts/train_cnn.py --no-aug     # E2 ablation        -> models/cnn_noaug.pt,  results/cnn_noaug_val.json
"""
import argparse
import platform
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from sdr.config import MODELS_DIR, RESULTS_DIR, SEED
from sdr.data import load_split
from sdr.evaluation import median_ms, save_result, scores
from sdr.models.cnn import CNNClassifier

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-aug", action="store_true", help="train without augmentation (E2 ablation)")
    args = parser.parse_args()

    augmentation = not args.no_aug
    tag = "cnn" if augmentation else "cnn_noaug"

    torch.manual_seed(SEED)
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    model = CNNClassifier(augmentation=augmentation, seed=SEED)
    start = time.perf_counter()
    model.fit(X_train, y_train, X_val, y_val)
    train_seconds = time.perf_counter() - start

    torch.save(model.model.state_dict(), MODELS_DIR / f"{tag}.pt")
    print(f"Saved to {MODELS_DIR / f'{tag}.pt'}")

    final_scores = scores(y_val, model.predict(X_val))
    latency_ms = median_ms(model.predict, X_val, n=500, warmup=10)
    save_result(
        {"model": tag, "split": "val", "augmentation": augmentation, "seed": SEED,
         "config": model.config(), "history": getattr(model, "history", None),
         "train_seconds": round(train_seconds, 1), "latency_median_ms": latency_ms,
         "device": f"CPU ({platform.processor() or platform.machine()})",
         **final_scores},
        RESULTS_DIR / f"{tag}_val.json",
    )
    print(f"{tag}: val macro_f1={final_scores['macro_f1']:.4f}, train {train_seconds:.0f}s")


if __name__ == "__main__":
    main()