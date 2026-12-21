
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

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_experiment(augmentation):
    name = "augmentation_on" if augmentation else "augmentation_off"

    print("\n" + "=" * 50)
    print(f"Starting experiment: {name}")
    print("=" * 50)

    # Load the same training and validation data for both experiments.
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    # Initialize the CNN.
    cnn = CNNClassifier(
        augmentation=augmentation,
        epochs=15,
        batch_size=64,
        lr=0.001,
        seed=42,
        patience=3
    )

    # Train using training data and validation-based early stopping.
    cnn.fit(X_train, y_train, X_val, y_val)

    # Evaluate on the validation set.
    predictions = cnn.predict(X_val)
    metrics = scores(y_val, predictions)

    # Save this experiment's model weights.
    model_path = MODELS_DIR / f"cnn_{name}.pt"
    torch.save(cnn.model.state_dict(), model_path)

    print(f"\n{name} results:")
    print(f"Validation Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Validation Accuracy: {metrics['accuracy']:.4f}")
    print(f"Model saved to: {model_path}")

    result = {
        "experiment": name,
        "augmentation": augmentation,
        "config": cnn.config(),
        "metrics": metrics
    }

    return result, cnn


def main():
    results = []

    # Experiment 1: augmentation enabled.
    on_result, on_model = run_experiment(True)
    results.append(on_result)

    # Experiment 2: augmentation disabled.
    off_result, off_model = run_experiment(False)
    results.append(off_result)

    # Select the model with the highest validation Macro F1.
    if (
        on_result["metrics"]["macro_f1"]
        >= off_result["metrics"]["macro_f1"]
    ):
        best_model = on_model
        best_experiment = "augmentation_on"
        best_score = on_result["metrics"]["macro_f1"]
    else:
        best_model = off_model
        best_experiment = "augmentation_off"
        best_score = off_result["metrics"]["macro_f1"]

    # Save the selected model under the shared project filename.
    final_model_path = MODELS_DIR / "cnn.pt"
    torch.save(best_model.model.state_dict(), final_model_path)

    # Save the E2 experiment report.
    report = {
        "experiment": "E2",
        "best_experiment": best_experiment,
        "best_validation_macro_f1": best_score,
        "results": results
    }

    report_path = RESULTS_DIR / "cnn_e2.json"

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    # Print comparison.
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
    print(f"Best validation Macro F1: {best_score:.4f}")
    print(f"Final model saved to: {final_model_path}")
    print(f"Experiment report saved to: {report_path}")


if __name__ == "__main__":
    main()
