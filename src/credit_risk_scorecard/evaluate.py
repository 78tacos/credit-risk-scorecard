"""Standard classification metrics for the default label."""

from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_prob, *, threshold: float = 0.5) -> dict[str, float]:
    """Return ROC AUC, average precision, and accuracy at a fixed threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "approval_rate": float(1.0 - y_pred.mean()),
    }
