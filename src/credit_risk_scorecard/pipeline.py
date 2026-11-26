"""Fit the scorecard, then run evaluation, fairness, and explainability stubs."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from credit_risk_scorecard.evaluate import classification_metrics
from credit_risk_scorecard.explain import global_coefficients
from credit_risk_scorecard.fairness import demographic_parity, equal_opportunity
from credit_risk_scorecard.features import split_frame
from credit_risk_scorecard.model import fit_scorecard, predict_proba


@dataclass
class ScorecardRun:
    """In-memory outputs of one scaffold run."""

    metrics: dict[str, float]
    parity: pd.DataFrame
    opportunity: pd.DataFrame
    coefficients: pd.DataFrame


def run_scorecard(frame: pd.DataFrame) -> ScorecardRun:
    """Train on a holdout split and compute the educational audit tables."""
    train, test = split_frame(frame)
    model = fit_scorecard(train)
    scores = predict_proba(model, test)
    metrics = classification_metrics(test["default"].astype(int), scores)
    return ScorecardRun(
        metrics=metrics,
        parity=demographic_parity(test, scores),
        opportunity=equal_opportunity(test, scores),
        coefficients=global_coefficients(model),
    )
