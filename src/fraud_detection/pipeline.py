from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

MODELS = ("logistic", "random_forest")


def _preprocessor() -> ColumnTransformer:
    """Log-transform the heavy-tailed Amount column and pass everything else through."""
    return ColumnTransformer(
        transformers=[
            ("amount_log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), ["Amount"]),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def build_pipeline(model: str = "random_forest", seed: int = 42) -> Pipeline:
    """Build an unfitted preprocess -> scale -> classify pipeline for the chosen model."""
    if model == "logistic":
        classifier = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
    elif model == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model {model!r}; choose from {MODELS}.")

    return Pipeline(
        steps=[
            ("preprocess", _preprocessor()),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )
