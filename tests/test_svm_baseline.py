import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sdr.features import extract_features
from sdr.models.svm_baseline import SVMBaselineClassifier
from sdr.preprocessing import preprocess_batch, preprocess_image

def _make_synthetic_dataset(n_per_class: int = 4):
    rng = np.random.default_rng(42)
    X_list, y_list = [], []
    for cls in range(10):
        for _ in range(n_per_class):
            img = np.zeros((28, 28), dtype=np.uint8)
            r0, c0 = 4 + (cls % 5) * 3, 4 + (cls // 5) * 8
            img[r0 : r0 + 6, c0 : c0 + 6] = rng.integers(150, 256, size=(6, 6), dtype=np.uint8)
            X_list.append(img)
            y_list.append(cls)
    return np.stack(X_list, axis=0), np.array(y_list, dtype=np.int64)

def test_preprocess_empty_and_valid_image():
    out_empty = preprocess_image(np.zeros((28, 28), dtype=np.uint8))
    assert out_empty.shape == (28, 28) and out_empty.dtype == np.float32 and float(out_empty.max()) == 0.0
    img = np.zeros((28, 28), dtype=np.uint8)
    img[2:8, 2:8] = 200
    out_img = preprocess_image(img)
    assert out_img.shape == (28, 28) and out_img.dtype == np.float32 and 0.0 <= float(out_img.min()) and float(out_img.max()) <= 1.0

def test_feature_extraction_shape():
    X, _ = _make_synthetic_dataset(n_per_class=2)
    feats = extract_features(preprocess_batch(X))
    assert feats.ndim == 2 and feats.shape[0] == len(X) and feats.dtype == np.float32 and not np.isnan(feats).any()

def test_svm_baseline_contract_and_persistence(tmp_path):
    X, y = _make_synthetic_dataset(n_per_class=4)
    model = SVMBaselineClassifier(C=0.1, seed=42).fit(X, y)
    proba = model.predict_proba(X[:7])
    assert proba.shape == (7, 10) and proba.dtype == np.float32 and np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    preds = model.predict(X[:7])
    assert preds.shape == (7,) and preds.dtype == np.int64 and isinstance(model.config(), dict)
    loaded = SVMBaselineClassifier.load(model.save(tmp_path / "svm_test.joblib"))
    assert np.array_equal(loaded.predict(X[:7]), preds)
