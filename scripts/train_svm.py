import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sdr.config import CLASSES, MODELS_DIR, RESULTS_DIR, SEED
from sdr.data import load_split
from sdr.evaluation import median_ms, save_result, scores
from sdr.models.svm_baseline import SVMBaselineClassifier
from sdr.preprocessing import preprocess_image

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

def save_preprocessing_preview(X: np.ndarray, y: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(2, len(CLASSES), figsize=(14, 3.2))
    for cls_idx, cls_name in enumerate(CLASSES):
        sample_idx = int(np.where(y == cls_idx)[0][0])
        axes[0, cls_idx].imshow(X[sample_idx], cmap="gray", vmin=0, vmax=255)
        axes[0, cls_idx].set_title(cls_name, fontsize=9)
        axes[0, cls_idx].axis("off")
        axes[1, cls_idx].imshow(preprocess_image(X[sample_idx]), cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, cls_idx].axis("off")
    axes[0, 0].set_ylabel("Raw", fontsize=9)
    axes[1, 0].set_ylabel("Preprocessed", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def main() -> None:
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    save_preprocessing_preview(X_train, y_train, RESULTS_DIR / "preprocessing_preview.png")
    c_candidates = [0.001, 0.01, 0.1, 1.0, 5.0]
    tuning_results, best_model, best_f1 = [], None, -1.0
    for c_val in c_candidates:
        model = SVMBaselineClassifier(C=c_val, seed=SEED).fit(X_train, y_train)
        metrics = scores(y_val, model.predict(X_val))
        tuning_results.append({"C": c_val, "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"]})
        print(f"C={c_val:<6} | val macro_f1={metrics['macro_f1']:.4f} | accuracy={metrics['accuracy']:.4f}")
        if metrics["macro_f1"] > best_f1:
            best_f1, best_model = metrics["macro_f1"], model
    assert best_model is not None
    saved_path = best_model.save(MODELS_DIR / "svm_baseline.joblib")
    print(f"Best C={best_model.C} saved to {saved_path}")
    final_scores = scores(y_val, best_model.predict(X_val))
    latency_ms = median_ms(best_model.predict, X_val, n=500, warmup=10)
    save_result({"model": best_model.name, "split": "val", "config": best_model.config(), "tuning": tuning_results, "latency_median_ms": latency_ms, **final_scores}, RESULTS_DIR / "svm_baseline_val.json")

if __name__ == "__main__":
    main()
