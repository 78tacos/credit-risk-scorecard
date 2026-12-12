"""Fairness audit metrics on a synthetic protected-group column.

These metrics are for educational demonstrations on fictional data. They are
not a complete fair-lending compliance review and must not be applied to real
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
CALIBRATION_GROUP_COLUMNS = [
    "protected_group",
    "n",
    "mean_predicted_default",
    "observed_default_rate",
    "calibration_gap",
    "ppv_default",
]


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


def disparate_impact_ratio(parity_df: pd.DataFrame) -> float:
    """Compute min/max selection-rate ratio (four-fifths rule benchmark >= 0.80)."""
    if parity_df.empty or float(parity_df["selection_rate"].max()) == 0.0:
        return float("nan")
    return float(parity_df["selection_rate"].min() / parity_df["selection_rate"].max())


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
            "default": frame["default"].to_numpy(),
            "predicted": (pd.Series(scores) >= threshold).astype(int).to_numpy(),
        }
    )
    rows = []
    for group, grp in tmp.groupby("group"):
        actual = grp["default"].astype(int)
        positives = actual == 1
        tpr = float(grp.loc[positives, "predicted"].mean()) if positives.any() else float("nan")
        rows.append({"protected_group": group, "n_defaults": int(positives.sum()), "tpr": tpr})
    if not rows:
        return pd.DataFrame(columns=OPPORTUNITY_COLUMNS)
    return pd.DataFrame(rows)


def calibration_by_group(
    frame: pd.DataFrame,
    scores: pd.Series,
    *,
    group_col: str = "protected_group",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compare predicted vs observed default rates and predictive parity (PPV) across groups."""
    if len(scores) != len(frame):
        raise ValueError("scores must have the same length as frame")
    tmp = pd.DataFrame(
        {
            "group": frame[group_col].to_numpy(),
            "default": frame["default"].to_numpy(),
            "score": pd.Series(scores).to_numpy(dtype=float),
        }
    )
    rows = []
    for group, grp in tmp.groupby("group"):
        actual = grp["default"].astype(int)
        mean_pred = float(grp["score"].mean())
        obs_rate = float(actual.mean())
        flagged = grp["score"] >= threshold
        ppv = float(actual[flagged].mean()) if flagged.any() else float("nan")
        rows.append(
            {
                "protected_group": group,
                "n": int(len(grp)),
                "mean_predicted_default": round(mean_pred, 4),
                "observed_default_rate": round(obs_rate, 4),
                "calibration_gap": round(mean_pred - obs_rate, 4),
                "ppv_default": round(ppv, 4) if pd.notna(ppv) else float("nan"),
            }
        )
    if not rows:
        return pd.DataFrame(columns=CALIBRATION_GROUP_COLUMNS)
    return pd.DataFrame(rows)
