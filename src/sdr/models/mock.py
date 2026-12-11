"""Mock classifier (owner: Hala).

Returns valid random probabilities with the same interface as the real models,
so evaluation code and the application can be built and tested before any
real model exists. Its scores are near chance (about 0.10 macro F1).
"""
import numpy as np

from ..config import CLASSES, SEED


class MockClassifier:
    name = "mock"

    def __init__(self, seed: int = SEED):
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MockClassifier":
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return rng.dirichlet(np.ones(len(CLASSES)), size=len(X)).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1).astype(np.int64)

    def config(self) -> dict:
        return {"seed": self.seed}
