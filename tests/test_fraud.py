from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from fraud_detection.config import ALL_COLUMNS
from fraud_detection.data import make_synthetic_dataset, split_xy
from fraud_detection.evaluate import choose_threshold, evaluate
from fraud_detection.predict import FraudModel
from fraud_detection.train import save_artifacts, train_model


def test_synthetic_schema_and_imbalance():
    """Synthetic data has the right schema and roughly the requested fraud rate."""
    df = make_synthetic_dataset(n_samples=5_000, fraud_rate=0.01, seed=1)
    assert list(df.columns) == ALL_COLUMNS
    assert len(df) == 5_000
    fraud_rate = df["Class"].mean()
    assert 0.005 < fraud_rate < 0.02
    assert set(df["Class"].unique()) == {0, 1}


def test_choose_threshold_precision_floor():
    """A precision floor of 1.0 yields a threshold that flags no false positives."""
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    thr = choose_threshold(y, scores, target_precision=1.0)
    preds = (scores >= thr).astype(int)
    assert ((preds == 1) & (y == 0)).sum() == 0


def test_train_reaches_reasonable_quality():
    """Training on synthetic data learns a signal well above the base rate."""
    artifacts, result, is_real = train_model(
        model="logistic", n_samples=8_000, fraud_rate=0.02, seed=7
    )
    assert is_real is False
    assert result.metrics["pr_auc"] > 0.3
    assert result.metrics["roc_auc"] > 0.8


def test_save_load_predict_roundtrip(tmp_path):
    """A trained model can be saved, reloaded, and used to score transactions."""
    artifacts, _, _ = train_model(model="logistic", n_samples=6_000, fraud_rate=0.02, seed=3)
    model_path = tmp_path / "model.joblib"
    save_artifacts(artifacts, model_path)

    loaded = FraudModel.load(model_path)
    df = make_synthetic_dataset(n_samples=200, fraud_rate=0.05, seed=99)
    X, _ = split_xy(df)
    scored = loaded.predict(X)

    assert "fraud_probability" in scored.columns
    assert "is_fraud" in scored.columns
    assert scored["fraud_probability"].between(0, 1).all()
    assert set(scored["is_fraud"].unique()).issubset({0, 1})


if __name__ == "__main__":
    test_synthetic_schema_and_imbalance()
    test_choose_threshold_precision_floor()
    test_train_reaches_reasonable_quality()
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        test_save_load_predict_roundtrip(Path(d))
    print("All tests passed.")
