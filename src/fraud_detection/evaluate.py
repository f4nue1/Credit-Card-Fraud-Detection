from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class EvaluationResult:
    threshold: float
    metrics: Dict[str, float]
    confusion: Dict[str, int]
    n_samples: int
    n_fraud: int
    extra: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        """Flatten the result (metrics, confusion, counts) into a single dict."""
        return {
            "threshold": self.threshold,
            "metrics": self.metrics,
            "confusion": self.confusion,
            "n_samples": self.n_samples,
            "n_fraud": self.n_fraud,
            **self.extra,
        }


def choose_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    target_precision: Optional[float] = None,
) -> float:
    """Pick a probability threshold: max recall at a precision floor, else max F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    precision, recall = precision[:-1], recall[:-1]

    if target_precision is not None:
        eligible = precision >= target_precision
        if eligible.any():
            idx_candidates = np.where(eligible)[0]
            best = idx_candidates[np.argmax(recall[idx_candidates])]
            return float(thresholds[best])

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    return float(thresholds[int(np.argmax(f1))])


def evaluate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float = 0.5,
) -> EvaluationResult:
    """Compute precision, recall, F1, ROC-AUC, PR-AUC and the confusion matrix."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan"),
    }

    return EvaluationResult(
        threshold=float(threshold),
        metrics=metrics,
        confusion={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        n_samples=int(len(y_true)),
        n_fraud=int(y_true.sum()),
    )


def format_report(result: EvaluationResult, title: str = "Evaluation") -> str:
    """Render an evaluation result as a readable multi-line text block."""
    m = result.metrics
    c = result.confusion
    lines = [
        f"=== {title} ===",
        f"Samples: {result.n_samples:,}   Fraud: {result.n_fraud:,} "
        f"({result.n_fraud / max(result.n_samples, 1):.3%})",
        f"Decision threshold: {result.threshold:.4f}",
        "",
        "Threshold-independent (ranking quality):",
        f"  ROC-AUC : {m['roc_auc']:.4f}",
        f"  PR-AUC  : {m['pr_auc']:.4f}   <- primary metric for imbalance",
        "",
        "At the chosen threshold:",
        f"  Precision: {m['precision']:.4f}   (of flagged txns, share truly fraud)",
        f"  Recall   : {m['recall']:.4f}   (of fraud, share caught)",
        f"  F1       : {m['f1']:.4f}",
        "",
        "Confusion matrix:",
        f"  True negatives : {c['tn']:,}",
        f"  False positives: {c['fp']:,}   (legit flagged as fraud)",
        f"  False negatives: {c['fn']:,}   (fraud missed)",
        f"  True positives : {c['tp']:,}   (fraud caught)",
    ]
    return "\n".join(lines)
