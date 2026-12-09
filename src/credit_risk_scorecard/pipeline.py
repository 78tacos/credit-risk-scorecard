"""End-to-end credit risk scorecard pipeline: baseline + WOE/PDO points scorecard + audits."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from credit_risk_scorecard.evaluate import (
    calibration_table,
    classification_metrics,
    population_stability_index,
)
from credit_risk_scorecard.explain import global_coefficients
from credit_risk_scorecard.fairness import (
    calibration_by_group,
    demographic_parity,
    disparate_impact_ratio,
    equal_opportunity,
)
from credit_risk_scorecard.features import split_frame
from credit_risk_scorecard.model import fit_scorecard, predict_proba
from credit_risk_scorecard.scorecard import PointsScorecard


@dataclass
class ScorecardRun:
    """In-memory outputs of one credit risk scorecard run."""

    metrics: dict[str, float]
    parity: pd.DataFrame
    opportunity: pd.DataFrame
    coefficients: pd.DataFrame
    calibration_group: pd.DataFrame = field(default_factory=pd.DataFrame)
    disparate_impact: float = float("nan")
    woe_metrics: dict[str, float] = field(default_factory=dict)
    iv_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    points_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    calibration_bins: pd.DataFrame = field(default_factory=pd.DataFrame)
    psi: float = 0.0
    scorecard: PointsScorecard | None = None
    scored_test: pd.DataFrame = field(default_factory=pd.DataFrame)
    train_frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    test_frame: pd.DataFrame = field(default_factory=pd.DataFrame)


def run_scorecard(
    frame: pd.DataFrame,
    *,
    base_score: float = 600.0,
    base_odds: float = 50.0,
    pdo: float = 20.0,
    threshold: float = 0.5,
) -> ScorecardRun:
    """Train both logistic baseline and WOE/PDO points scorecard and run validation + audits."""
    train, test = split_frame(frame)
    model = fit_scorecard(train)
    scores = predict_proba(model, test)
    y_test = test["default"].astype(int)
    metrics = classification_metrics(y_test, scores, threshold=threshold)

    parity = demographic_parity(test, scores, threshold=threshold)
    opportunity = equal_opportunity(test, scores, threshold=threshold)
    cal_group = calibration_by_group(test, scores, threshold=threshold)
    di_ratio = disparate_impact_ratio(parity)

    pts_card = PointsScorecard(base_score=base_score, base_odds=base_odds, pdo=pdo)
    pts_card.fit(train)
    train_scored = pts_card.score_applications(train)
    test_scored = pts_card.score_applications(test)
    woe_probs = test_scored["p_default"]
    woe_metrics = classification_metrics(y_test, woe_probs, threshold=threshold)
    psi = population_stability_index(train_scored["score"], test_scored["score"])
    cal_bins = calibration_table(y_test, woe_probs)

    return ScorecardRun(
        metrics=metrics,
        parity=parity,
        opportunity=opportunity,
        coefficients=global_coefficients(model),
        calibration_group=cal_group,
        disparate_impact=di_ratio,
        woe_metrics=woe_metrics,
        iv_summary=pts_card.binner.iv_summary(),
        points_table=pts_card.points_table_,
        calibration_bins=cal_bins,
        psi=psi,
        scorecard=pts_card,
        scored_test=test_scored,
        train_frame=train,
        test_frame=test,
    )
