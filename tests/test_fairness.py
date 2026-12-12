"""Unit tests for fairness metrics edge cases."""

from __future__ import annotations

import pandas as pd
import pytest

from credit_risk_scorecard.fairness import (
    CALIBRATION_GROUP_COLUMNS,
    OPPORTUNITY_COLUMNS,
    PARITY_COLUMNS,
    calibration_by_group,
    demographic_parity,
    equal_opportunity,
)


def test_fairness_empty_frame() -> None:
    frame = pd.DataFrame(columns=["protected_group", "default"])
    scores = pd.Series(dtype=float)

    parity = demographic_parity(frame, scores)
    assert parity.empty
    assert list(parity.columns) == PARITY_COLUMNS

    opportunity = equal_opportunity(frame, scores)
    assert opportunity.empty
    assert list(opportunity.columns) == OPPORTUNITY_COLUMNS

    calibration = calibration_by_group(frame, scores)
    assert calibration.empty
    assert list(calibration.columns) == CALIBRATION_GROUP_COLUMNS


def test_fairness_all_null_groups() -> None:
    frame = pd.DataFrame({"protected_group": [None, None], "default": [0, 1]})
    scores = pd.Series([0.2, 0.8])

    parity = demographic_parity(frame, scores)
    assert parity.empty
    assert list(parity.columns) == PARITY_COLUMNS

    opportunity = equal_opportunity(frame, scores)
    assert opportunity.empty
    assert list(opportunity.columns) == OPPORTUNITY_COLUMNS

    calibration = calibration_by_group(frame, scores)
    assert calibration.empty
    assert list(calibration.columns) == CALIBRATION_GROUP_COLUMNS


def test_fairness_ignores_non_finite_defaults_on_null_group_rows() -> None:
    all_null = pd.DataFrame(
        {"protected_group": [None, None], "default": [float("nan"), float("inf")]}
    )
    scores_null = pd.Series([0.2, 0.8])

    opp_null = equal_opportunity(all_null, scores_null)
    assert opp_null.empty
    assert list(opp_null.columns) == OPPORTUNITY_COLUMNS

    cal_null = calibration_by_group(all_null, scores_null)
    assert cal_null.empty
    assert list(cal_null.columns) == CALIBRATION_GROUP_COLUMNS

    mixed = pd.DataFrame(
        {
            "protected_group": ["A", "A", None, None],
            "default": [1.0, 0.0, float("nan"), float("inf")],
        }
    )
    scores_mixed = pd.Series([0.9, 0.1, 0.7, 0.3])

    opp_mixed = equal_opportunity(mixed, scores_mixed, threshold=0.5).set_index("protected_group")
    assert list(opp_mixed.index) == ["A"]
    assert opp_mixed.loc["A", "n_defaults"] == 1
    assert opp_mixed.loc["A", "tpr"] == pytest.approx(1.0)

    cal_mixed = calibration_by_group(mixed, scores_mixed, threshold=0.5).set_index(
        "protected_group"
    )
    assert list(cal_mixed.index) == ["A"]
    assert cal_mixed.loc["A", "n"] == 2
    assert cal_mixed.loc["A", "observed_default_rate"] == pytest.approx(0.5)
    assert cal_mixed.loc["A", "ppv_default"] == pytest.approx(1.0)


def test_fairness_duplicate_indices_do_not_distort_rates() -> None:
    frame = pd.DataFrame(
        {
            "protected_group": ["A", "A", "B", "B"],
            "default": [1, 0, 1, 0],
        },
        index=[0, 0, 0, 0],
    )
    # Group A: scores [0.9, 0.9] -> 0% approved, 100% TPR on default
    # Group B: scores [0.1, 0.1] -> 100% approved, 0% TPR on default
    scores = pd.Series([0.9, 0.9, 0.1, 0.1], index=[0, 0, 0, 0])

    parity = demographic_parity(frame, scores, threshold=0.5).set_index("protected_group")
    assert parity.loc["A", "n"] == 2
    assert parity.loc["A", "selection_rate"] == pytest.approx(0.0)
    assert parity.loc["A", "parity_gap_vs_max"] == pytest.approx(1.0)
    assert parity.loc["B", "n"] == 2
    assert parity.loc["B", "selection_rate"] == pytest.approx(1.0)
    assert parity.loc["B", "parity_gap_vs_max"] == pytest.approx(0.0)

    opportunity = equal_opportunity(frame, scores, threshold=0.5).set_index("protected_group")
    assert opportunity.loc["A", "n_defaults"] == 1
    assert opportunity.loc["A", "tpr"] == pytest.approx(1.0)
    assert opportunity.loc["B", "n_defaults"] == 1
    assert opportunity.loc["B", "tpr"] == pytest.approx(0.0)


def test_fairness_length_mismatch_raises() -> None:
    frame = pd.DataFrame({"protected_group": ["A", "B"], "default": [0, 1]})
    scores = pd.Series([0.2])

    with pytest.raises(ValueError, match="same length"):
        demographic_parity(frame, scores)
    with pytest.raises(ValueError, match="same length"):
        equal_opportunity(frame, scores)
    with pytest.raises(ValueError, match="same length"):
        calibration_by_group(frame, scores)
