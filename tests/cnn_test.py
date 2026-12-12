
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

import numpy as np
import torch

from sdr.config import CLASSES
from sdr.models.cnn import CNNClassifier


def test_cnn_output_shape():
    X = np.zeros((7, 28, 28), dtype=np.uint8)

    cnn = CNNClassifier(epochs=1)
    probabilities = cnn.predict_proba(X)

    assert probabilities.shape == (7, 10)


def test_probabilities_sum_to_one():
    X = np.zeros((5, 28, 28), dtype=np.uint8)

    cnn = CNNClassifier(epochs=1)
    probabilities = cnn.predict_proba(X)

    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_prediction_type():
    X = np.zeros((5, 28, 28), dtype=np.uint8)

    cnn = CNNClassifier(epochs=1)
    predictions = cnn.predict(X)

    assert predictions.dtype == np.int64


def test_cnn_training():
    X = np.random.default_rng(42).integers(
        0, 256, (20, 28, 28), dtype=np.uint8
    )
    y = np.arange(20) % len(CLASSES)

    cnn = CNNClassifier(epochs=1, augmentation=False)
    cnn.fit(X, y)

    assert cnn.model is not None


def test_both_augmentation_modes():
    X = np.zeros((4, 28, 28), dtype=np.uint8)
    y = np.array([0, 1, 2, 3])

    for augmentation in (True, False):
        cnn = CNNClassifier(
            epochs=1,
            augmentation=augmentation
        )
        cnn.fit(X, y)

        assert cnn.predict_proba(X).shape == (4, 10)


def test_single_image_prediction():
    X = np.zeros((1, 28, 28), dtype=np.uint8)

    cnn = CNNClassifier()
    probabilities = cnn.predict_proba(X)

    assert probabilities.shape == (1, 10)
