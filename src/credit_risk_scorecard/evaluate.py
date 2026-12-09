"""Banking-standard scorecard validation metrics: ROC AUC, Gini, KS, Brier, calibration, and PSI."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)


def gini_coefficient(y_true, y_prob) -> float:
    """Compute Gini coefficient (2 * ROC AUC - 1)."""
    return float(2.0 * roc_auc_score(y_true, y_prob) - 1.0)


def ks_statistic(y_true, y_prob) -> float:
    """Compute Kolmogorov-Smirnov max separation between default and non-default CDFs."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(np.abs(tpr - fpr)))


def brier_score(y_true, y_prob) -> float:
    """Compute Brier score (mean squared error of predicted default probabilities)."""
    return float(brier_score_loss(y_true, y_prob))


def calibration_table(y_true, y_prob, *, n_bins: int = 8) -> pd.DataFrame:
    """Compare mean predicted probability against observed default rate by quantile bin."""
    df = pd.DataFrame(
        {
            "y_true": np.asarray(y_true, dtype=int),
            "y_prob": np.asarray(y_prob, dtype=float),
        }
    )
    if df.empty:
        return pd.DataFrame(columns=["bin", "count", "mean_predicted", "observed_rate", "abs_gap"])

    df["bin"] = pd.qcut(df["y_prob"], q=min(n_bins, len(df)), duplicates="drop").astype(str)
    grouped = df.groupby("bin", observed=False, sort=False).agg(
        count=("y_true", "size"),
        mean_predicted=("y_prob", "mean"),
        observed_rate=("y_true", "mean"),
    )
    grouped["abs_gap"] = (grouped["mean_predicted"] - grouped["observed_rate"]).abs()
    return grouped.sort_values("mean_predicted").reset_index()


def population_stability_index(expected, actual, *, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and target score distributions.

    Banking rules of thumb:
    - PSI < 0.10: no significant shift
    - 0.10 <= PSI < 0.25: moderate shift (investigate)
    - PSI >= 0.25: significant shift (recalibration/retraining recommended)
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    eps = 1e-6
    exp_pct = np.clip(exp_counts / len(exp), eps, None)
    act_pct = np.clip(act_counts / len(act), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classification_metrics(y_true, y_prob, *, threshold: float = 0.5) -> dict[str, float]:
    """Return ROC AUC, Gini, KS, average precision, Brier score, accuracy, and approval rate."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    auc = float(roc_auc_score(y_true, y_prob))
    return {
        "roc_auc": auc,
        "gini": float(2.0 * auc - 1.0),
        "ks_statistic": ks_statistic(y_true, y_prob),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "brier_score": brier_score(y_true, y_prob),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "approval_rate": float(1.0 - y_pred.mean()),
    }
