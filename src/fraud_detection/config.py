from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_DATA_PATH = DATA_DIR / "creditcard.csv"
DEFAULT_MODEL_PATH = MODEL_DIR / "fraud_model.joblib"

# Kaggle credit-card schema: 28 PCA components plus Time and Amount.
V_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = ["Time", *V_COLUMNS, "Amount"]
TARGET_COLUMN = "Class"  # 1 = fraud, 0 = legitimate
ALL_COLUMNS = [*FEATURE_COLUMNS, TARGET_COLUMN]
