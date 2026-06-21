import warnings as _warnings

# Silence spurious "encountered in matmul" warnings from numpy on Apple Accelerate BLAS.
_warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

from .config import FEATURE_COLUMNS, TARGET_COLUMN

__all__ = ["FEATURE_COLUMNS", "TARGET_COLUMN", "__version__"]

__version__ = "0.1.0"
