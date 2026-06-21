from __future__ import annotations

from pathlib import Path
from typing import Union

import joblib
import pandas as pd


class FraudModel:
    def __init__(self, payload: dict):
        """Unpack a saved model payload (pipeline, threshold, metadata)."""
        self.pipeline = payload["pipeline"]
        self.threshold = float(payload["threshold"])
        self.feature_columns = list(payload["feature_columns"])
        self.model_type = payload.get("model_type", "unknown")
        self.metrics = payload.get("metrics", {})
        self.trained_at = payload.get("trained_at")
        self.is_real_data = payload.get("is_real_data", False)

    @classmethod
    def load(cls, model_path: Union[str, Path]) -> "FraudModel":
        """Load a saved model from disk."""
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"No model found at {model_path}. Train one first "
                f"(e.g. `python main.py train`)."
            )
        return cls(joblib.load(model_path))

    def _prepare(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Select the required feature columns in order, erroring if any are missing."""
        missing = [c for c in self.feature_columns if c not in transactions.columns]
        if missing:
            raise ValueError(
                f"Input is missing required feature columns: {missing}."
            )
        return transactions[self.feature_columns]

    def predict_proba(self, transactions: pd.DataFrame):
        """Return the fraud probability for each transaction."""
        X = self._prepare(transactions)
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Score transactions, adding fraud_probability and is_fraud columns."""
        proba = self.predict_proba(transactions)
        out = transactions.copy()
        out["fraud_probability"] = proba
        out["is_fraud"] = (proba >= self.threshold).astype(int)
        return out


def score_file(
    model_path: Union[str, Path],
    input_csv: Union[str, Path],
    output_csv: Union[str, Path, None] = None,
) -> pd.DataFrame:
    """Score a CSV of transactions and optionally write the results to disk."""
    model = FraudModel.load(model_path)
    transactions = pd.read_csv(input_csv)
    scored = model.predict(transactions)
    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(output_csv, index=False)
    return scored
