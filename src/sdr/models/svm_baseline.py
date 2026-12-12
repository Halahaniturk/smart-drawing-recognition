from pathlib import Path
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from ..config import CLASSES, MODELS_DIR, SEED
from ..features import extract_features
from ..preprocessing import preprocess_batch

class SVMBaselineClassifier:
    name = "svm_baseline"

    def __init__(self, C: float = 0.1, pad_ratio: float = 0.15, orientations: int = 9, pixels_per_cell: tuple[int, int] = (7, 7), cells_per_block: tuple[int, int] = (2, 2), seed: int = SEED):
        self.C = C
        self.pad_ratio = pad_ratio
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.seed = seed
        base_svc = LinearSVC(C=self.C, random_state=self.seed, max_iter=5000, dual="auto")
        self.pipeline = Pipeline([("scaler", StandardScaler()), ("clf", CalibratedClassifierCV(base_svc, cv=3, method="sigmoid"))])

    def _featurize(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 2:
            X = X[None, ...]
        return extract_features(preprocess_batch(X, pad_ratio=self.pad_ratio), self.orientations, self.pixels_per_cell, self.cells_per_block)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVMBaselineClassifier":
        self.pipeline.fit(self._featurize(X), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(self._featurize(X)).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1).astype(np.int64)

    def config(self) -> dict:
        return {"model": self.name, "C": self.C, "pad_ratio": self.pad_ratio, "orientations": self.orientations, "pixels_per_cell": list(self.pixels_per_cell), "cells_per_block": list(self.cells_per_block), "seed": self.seed, "num_classes": len(CLASSES)}

    def save(self, path: Path | str | None = None) -> Path:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = Path(path) if path is not None else MODELS_DIR / f"{self.name}.joblib"
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: Path | str | None = None) -> "SVMBaselineClassifier":
        in_path = Path(path) if path is not None else MODELS_DIR / f"{cls.name}.joblib"
        return joblib.load(in_path)
