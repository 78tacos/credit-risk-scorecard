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


PARITY_COLUMNS = ["protected_group", "n", "selection_rate", "parity_gap_vs_max"]
OPPORTUNITY_COLUMNS = ["protected_group", "n_defaults", "tpr"]


def demographic_parity(
    frame: pd.DataFrame,
    scores: pd.Series,
    *,
    group_col: str = "protected_group",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compare approval-style selection rates across synthetic groups."""
    if len(scores) != len(frame):
        raise ValueError("scores must have the same length as frame")
    tmp = pd.DataFrame(
        {
            "group": frame[group_col].to_numpy(),
            "score": pd.Series(scores).to_numpy(),
        }
    )
    rows = []
    for group, grp in tmp.groupby("group"):
        rate = _selection_rate(grp["score"], threshold)
        rows.append({"protected_group": group, "n": int(len(grp)), "selection_rate": rate})
    if not rows:
        return pd.DataFrame(columns=PARITY_COLUMNS)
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
    if len(scores) != len(frame):
        raise ValueError("scores must have the same length as frame")
    tmp = pd.DataFrame(
        {
            "group": frame[group_col].to_numpy(),
            "default": frame["default"].astype(int).to_numpy(),
            "predicted": (pd.Series(scores) >= threshold).astype(int).to_numpy(),
        }
    )
    rows = []
    for group, grp in tmp.groupby("group"):
        positives = grp["default"] == 1
        tpr = float(grp.loc[positives, "predicted"].mean()) if positives.any() else float("nan")
        rows.append({"protected_group": group, "n_defaults": int(positives.sum()), "tpr": tpr})
    if not rows:
        return pd.DataFrame(columns=OPPORTUNITY_COLUMNS)
    return pd.DataFrame(rows)
