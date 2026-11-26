"""Fairness audit stubs on a synthetic protected-group column.

These metrics are for educational demonstrations on fictional data. They are
not a complete fair-lending analysis and must not be applied to real
applicant files in this public repository.
"""

from __future__ import annotations

import pandas as pd


def _selection_rate(scores: pd.Series, threshold: float) -> float:
    """Share of rows predicted as non-default (a stand-in for approval)."""
    approved = scores < threshold
    return float(approved.mean())


def demographic_parity(
    frame: pd.DataFrame,
    scores: pd.Series,
    *,
    group_col: str = "protected_group",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compare approval-style selection rates across synthetic groups."""
    rows = []
    for group, idx in frame.groupby(group_col).groups.items():
        rate = _selection_rate(scores.loc[idx], threshold)
        rows.append({"protected_group": group, "n": int(len(idx)), "selection_rate": rate})
    out = pd.DataFrame(rows)
    out["parity_gap_vs_max"] = out["selection_rate"].max() - out["selection_rate"]
    return out


def equal_opportunity(
    frame: pd.DataFrame,
    scores: pd.Series,
    *,
    group_col: str = "protected_group",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """True positive rate on actual defaulters, by synthetic group.

    Higher TPR means more defaults are caught (a recall-style view). Gaps
    here are a starting point for an equal-opportunity discussion, not a
    verdict.
    """
    rows = []
    predicted = (scores >= threshold).astype(int)
    for group, idx in frame.groupby(group_col).groups.items():
        actual = frame.loc[idx, "default"].astype(int)
        pred = predicted.loc[idx]
        positives = actual == 1
        tpr = float(pred[positives].mean()) if positives.any() else float("nan")
        rows.append({"protected_group": group, "n_defaults": int(positives.sum()), "tpr": tpr})
    return pd.DataFrame(rows)
