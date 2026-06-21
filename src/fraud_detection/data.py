from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .config import ALL_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN, V_COLUMNS


def load_dataset(path: Path) -> pd.DataFrame:
    """Load a credit-card-schema CSV and validate that all required columns exist."""
    df = pd.read_csv(path)
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {missing}. "
            f"Expected the Kaggle schema: {ALL_COLUMNS}."
        )
    return df[ALL_COLUMNS]


def make_synthetic_dataset(
    n_samples: int = 60_000,
    fraud_rate: float = 0.004,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate an imbalanced synthetic dataset matching the credit-card schema."""
    rng = np.random.default_rng(seed)

    n_fraud = max(1, int(round(n_samples * fraud_rate)))
    n_legit = n_samples - n_fraud
    n_v = len(V_COLUMNS)

    # Fraud signal is fixed across seeds so a model trained on one seed generalises to others.
    signal_rng = np.random.default_rng(20240501)
    shifts = signal_rng.normal(loc=0.0, scale=1.6, size=n_v)
    shifts[signal_rng.random(n_v) < 0.4] = 0.0

    legit_v = rng.normal(loc=0.0, scale=1.0, size=(n_legit, n_v))
    fraud_v = rng.normal(loc=shifts, scale=1.4, size=(n_fraud, n_v))

    legit_v = np.column_stack([legit_v, np.zeros(n_legit)])
    fraud_v = np.column_stack([fraud_v, np.ones(n_fraud)])
    data = np.vstack([legit_v, fraud_v])
    labels = data[:, -1].astype(int)
    v_values = data[:, :n_v]

    amount = np.empty(n_samples)
    amount[labels == 0] = rng.lognormal(mean=3.0, sigma=1.1, size=n_legit)
    amount[labels == 1] = rng.lognormal(mean=4.2, sigma=1.2, size=n_fraud)
    amount = np.round(amount, 2)

    time = rng.uniform(0, 172_792, size=n_samples)

    frame = pd.DataFrame(v_values, columns=V_COLUMNS)
    frame.insert(0, "Time", time)
    frame["Amount"] = amount
    frame[TARGET_COLUMN] = labels

    frame = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return frame[ALL_COLUMNS]


def load_or_synthesize(
    path: Optional[Path] = None,
    *,
    n_samples: int = 60_000,
    fraud_rate: float = 0.004,
    seed: int = 42,
) -> Tuple[pd.DataFrame, bool]:
    """Load the CSV at `path` if present, else synthesize; returns (dataframe, is_real)."""
    if path is not None and Path(path).exists():
        return load_dataset(Path(path)), True
    return (
        make_synthetic_dataset(n_samples=n_samples, fraud_rate=fraud_rate, seed=seed),
        False,
    )


def split_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into the feature matrix X and the target vector y."""
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].astype(int).copy()
