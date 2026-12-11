"""Tests for the evaluation module and the mock classifier (owner: Hala). Run: pytest"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from sdr.config import CLASSES
from sdr.evaluation import median_ms, scores
from sdr.models.mock import MockClassifier


def test_perfect_predictions_score_one():
    y = np.repeat(np.arange(10), 5)
    s = scores(y, y)
    assert s["macro_f1"] == 1.0 and s["accuracy"] == 1.0
    assert np.trace(np.array(s["confusion"])) == len(y)


def test_scores_keys_and_class_order():
    y = np.repeat(np.arange(10), 3)
    s = scores(y, np.roll(y, 1))
    assert set(s) == {"n", "macro_f1", "accuracy", "per_class_f1", "confusion"}
    assert list(s["per_class_f1"]) == CLASSES
    assert np.array(s["confusion"]).shape == (10, 10)


def test_mock_contract():
    X = np.zeros((7, 28, 28), np.uint8)
    p = MockClassifier().predict_proba(X)
    assert p.shape == (7, 10) and p.dtype == np.float32
    assert np.allclose(p.sum(1), 1, atol=1e-5)
    assert MockClassifier().predict(X).dtype == np.int64


def test_mock_is_near_chance():
    y = np.repeat(np.arange(10), 200)
    pred = MockClassifier().predict(np.zeros((len(y), 28, 28), np.uint8))
    assert scores(y, pred)["macro_f1"] < 0.2


def test_median_ms_positive():
    X = np.zeros((20, 28, 28), np.uint8)
    assert median_ms(MockClassifier().predict_proba, X, n=10, warmup=2) > 0
