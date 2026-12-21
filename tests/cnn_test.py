
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

import numpy as np
import torch

from sdr.config import CLASSES
from sdr.models.cnn import CNNClassifier


def make_drawing():
    """Create a simple non-empty 28x28 drawing."""
    X = np.zeros((1, 28, 28), dtype=np.uint8)
    X[0, 8:20, 13:15] = 255
    X[0, 13:15, 8:20] = 255
    return X


def test_cnn_output_shape():
    X = np.zeros((7, 28, 28), dtype=np.uint8)

    cnn = CNNClassifier(epochs=1)
    probabilities = cnn.predict_proba(X)

    assert probabilities.shape == (7, len(CLASSES))


def test_probabilities_sum_to_one():
    X = np.zeros((5, 28, 28), dtype=np.uint8)

    cnn = CNNClassifier(epochs=1)
    probabilities = cnn.predict_proba(X)

    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_prediction_type():
    X = make_drawing()

    cnn = CNNClassifier(epochs=1)
    predictions = cnn.predict(X)

    assert predictions.dtype == np.int64
    assert predictions.shape == (1,)


def test_cnn_training():
    X = np.random.default_rng(42).integers(
        0, 256, (20, 28, 28), dtype=np.uint8
    )
    y = np.arange(20) % len(CLASSES)

    cnn = CNNClassifier(epochs=1, augmentation=False)
    cnn.fit(X, y)

    assert cnn.model is not None


def test_both_augmentation_modes():
    X = np.random.default_rng(42).integers(
        0, 256, (4, 28, 28), dtype=np.uint8
    )
    y = np.array([0, 1, 2, 3])

    for augmentation in (True, False):
        cnn = CNNClassifier(
            epochs=1,
            augmentation=augmentation
        )
        cnn.fit(X, y)

        assert cnn.predict_proba(X).shape == (4, len(CLASSES))


def test_single_image_prediction():
    X = make_drawing()

    cnn = CNNClassifier()
    probabilities = cnn.predict_proba(X)

    assert probabilities.shape == (1, len(CLASSES))


def test_ambiguity_detection_returns_valid_status():
    X = make_drawing()

    cnn = CNNClassifier()

    result = cnn.predict_with_alternatives(X)

    assert isinstance(result, dict)
    assert result["status"] in (
        "recognized",
        "ambiguous",
        "unclear"
    )


def test_blank_drawing_is_unclear():
    X = np.zeros((1, 28, 28), dtype=np.uint8)

    cnn = CNNClassifier()

    result = cnn.predict_with_alternatives(X)

    assert result["status"] == "unclear"


def test_ambiguity_result_contains_expected_fields():
    X = make_drawing()

    cnn = CNNClassifier()

    result = cnn.predict_with_alternatives(X)

    assert "status" in result
    assert "prediction" in result
    assert "confidence" in result

    if result["status"] == "ambiguous":
        assert "alternatives" in result
        assert len(result["alternatives"]) == 2

