
"""Train and compare CNN with and without augmentation (E2)."""

import json
from pathlib import Path

import torch

from .data import load_split
from .evaluation import scores
from .models.cnn import CNNClassifier


ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def run_experiment(augmentation):
    name = "augmentation_on" if augmentation else "augmentation_off"

    print("\n" + "=" * 50)
    print(f"Starting experiment: {name}")
    print("=" * 50)

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    cnn = CNNClassifier(
        augmentation=augmentation,
        epochs=15,
        batch_size=64,
        lr=0.001,
        seed=42,
        patience=3
    )

    cnn.fit(X_train, y_train, X_val, y_val)

    predictions = cnn.predict(X_val)
    metrics = scores(y_val, predictions)

    model_path = MODELS_DIR / f"cnn_{name}.pt"
    torch.save(cnn.model.state_dict(), model_path)

    print(f"\n{name} results:")
    print(f"Validation Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Validation Accuracy: {metrics['accuracy']:.4f}")

    return {
        "experiment": name,
        "augmentation": augmentation,
        "config": cnn.config(),
        "metrics": metrics
    }, cnn


def main():
    results = []

    on_result, on_model = run_experiment(True)
    results.append(on_result)

    off_result, off_model = run_experiment(False)
    results.append(off_result)

    # Select the model with the higher validation Macro F1.
    if on_result["metrics"]["macro_f1"] >= off_result["metrics"]["macro_f1"]:
        cnn = on_model
        best_experiment = "augmentation_on"
        best_score = on_result["metrics"]["macro_f1"]
    else:
        cnn = off_model
        best_experiment = "augmentation_off"
        best_score = off_result["metrics"]["macro_f1"]

    # Save the selected model using the required filename.
    torch.save(cnn.model.state_dict(), MODELS_DIR / "cnn.pt")

    report = {
        "experiment": "E2",
        "best_experiment": best_experiment,
        "best_validation_macro_f1": best_score,
        "results": results
    }

    with open(RESULTS_DIR / "cnn_e2.json", "w") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 50)
    print("E2 COMPARISON")
    print("=" * 50)

    for result in results:
        print(
            f"{result['experiment']}: "
            f"Macro F1 = {result['metrics']['macro_f1']:.4f}, "
            f"Accuracy = {result['metrics']['accuracy']:.4f}"
        )

    print(f"\nBest model: {best_experiment}")
    print(f"Saved final model to: {MODELS_DIR / 'cnn.pt'}")


if __name__ == "__main__":
    main()
