from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from . import __version__
from .config import FEATURE_COLUMNS
from .data import load_or_synthesize, split_xy
from .evaluate import EvaluationResult, choose_threshold, evaluate
from .pipeline import build_pipeline


@dataclass
class TrainingArtifacts:
    pipeline: object
    threshold: float
    model_type: str
    feature_columns: list
    metrics: dict
    trained_at: str
    is_real_data: bool
    version: str

    def to_payload(self) -> dict:
        """Convert the artifacts into a plain dict for joblib serialisation."""
        return {
            "pipeline": self.pipeline,
            "threshold": self.threshold,
            "model_type": self.model_type,
            "feature_columns": self.feature_columns,
            "metrics": self.metrics,
            "trained_at": self.trained_at,
            "is_real_data": self.is_real_data,
            "version": self.version,
        }


def train_model(
    data_path: Optional[Path] = None,
    *,
    model: str = "random_forest",
    test_size: float = 0.25,
    target_precision: Optional[float] = None,
    seed: int = 42,
    n_samples: int = 60_000,
    fraud_rate: float = 0.004,
) -> tuple[TrainingArtifacts, EvaluationResult, bool]:
    """Train a model, tune its threshold, and evaluate it on a held-out test set."""
    df, is_real = load_or_synthesize(
        data_path, n_samples=n_samples, fraud_rate=fraud_rate, seed=seed
    )
    X, y = split_xy(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    pipe = build_pipeline(model=model, seed=seed)

    # Tune the threshold on out-of-fold probabilities so the test set stays untouched.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_scores = cross_val_predict(
        pipe, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    threshold = choose_threshold(
        y_train.to_numpy(), oof_scores, target_precision=target_precision
    )

    pipe.fit(X_train, y_train)
    test_scores = pipe.predict_proba(X_test)[:, 1]
    result = evaluate(y_test.to_numpy(), test_scores, threshold=threshold)

    artifacts = TrainingArtifacts(
        pipeline=pipe,
        threshold=threshold,
        model_type=model,
        feature_columns=FEATURE_COLUMNS,
        metrics=result.metrics,
        trained_at=_dt.datetime.now(_dt.timezone.utc).isoformat(),
        is_real_data=is_real,
        version=__version__,
    )
    return artifacts, result, is_real


def save_artifacts(artifacts: TrainingArtifacts, model_path: Path) -> Path:
    """Serialise the training artifacts to disk via joblib and return the path."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts.to_payload(), model_path)
    return model_path
