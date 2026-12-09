"""Tests for WOE/PDO points scorecard, KS/Gini/PSI validation, Linear SHAP, and charts."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import pytest

from credit_risk_scorecard.charts import (
    calibration_chart,
    fairness_group_chart,
    iv_bar_chart,
    score_distribution_chart,
    shap_local_chart,
)
from credit_risk_scorecard.cli import main as cli_main
from credit_risk_scorecard.evaluate import (
    brier_score,
    calibration_table,
    gini_coefficient,
    ks_statistic,
    population_stability_index,
)
from credit_risk_scorecard.explain import linear_shap_row
from credit_risk_scorecard.fairness import calibration_by_group, disparate_impact_ratio
from credit_risk_scorecard.features import split_frame
from credit_risk_scorecard.model import fit_scorecard
from credit_risk_scorecard.pipeline import run_scorecard
from credit_risk_scorecard.scorecard import PointsScorecard, WOEBinner
from credit_risk_scorecard.synthetic import generate_applications


def test_woe_binner_and_points_scorecard() -> None:
    frame = generate_applications(n_rows=600, seed=19)
    train, test = split_frame(frame)

    binner = WOEBinner(n_bins=5).fit(train)
    iv = binner.iv_summary()
    assert not iv.empty
    assert (iv["iv"] >= 0).all()
    assert not binner.bin_table().empty

    card = PointsScorecard(base_score=600.0, base_odds=50.0, pdo=20.0).fit(train)
    scored = card.score_applications(test)
    assert {"score", "p_default"} <= set(scored.columns)
    assert ((scored["p_default"] >= 0.0) & (scored["p_default"] <= 1.0)).all()
    # Higher scorecard points must monotonically correspond to lower predicted default probability.
    corr = scored["score"].corr(scored["p_default"], method="spearman")
    assert corr < -0.999

    reasons = card.adverse_action_reasons(test, index=0, top_n=3)
    assert len(reasons) == 3
    assert {"feature", "point_shortfall", "reason"} <= set(reasons.columns)


def test_banking_validation_metrics_and_psi() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.6, 0.7, 0.8, 0.85, 0.95])

    assert gini_coefficient(y_true, y_prob) == pytest.approx(1.0)
    assert ks_statistic(y_true, y_prob) == pytest.approx(1.0)
    assert 0.0 <= brier_score(y_true, y_prob) <= 0.1

    cal = calibration_table(y_true, y_prob, n_bins=5)
    assert not cal.empty
    assert {"mean_predicted", "observed_rate", "abs_gap"} <= set(cal.columns)

    ref = np.linspace(500, 700, 200)
    assert population_stability_index(ref, ref) == pytest.approx(0.0, abs=1e-6)
    shifted = ref + 150.0
    assert population_stability_index(ref, shifted) > 0.25


def test_linear_shap_fairness_charts_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    frame = generate_applications(n_rows=500, seed=23)
    run = run_scorecard(frame)

    assert run.woe_metrics["roc_auc"] > 0.6
    assert run.woe_metrics["gini"] > 0.2
    assert 0.0 <= run.woe_metrics["ks_statistic"] <= 1.0
    assert run.psi >= 0.0
    assert 0.0 <= run.disparate_impact <= 1.0

    cal_g = calibration_by_group(run.test_frame, run.scored_test["p_default"])
    assert {"protected_group", "mean_predicted_default", "observed_default_rate"} <= set(
        cal_g.columns
    )
    assert disparate_impact_ratio(run.parity) == pytest.approx(run.disparate_impact)

    model = fit_scorecard(run.train_frame)
    shap_df = linear_shap_row(model, run.train_frame, run.test_frame, index=0)
    assert {"feature", "shap_value", "abs_shap"} <= set(shap_df.columns)

    figs = [
        score_distribution_chart(run.scored_test["score"], run.test_frame["default"]),
        iv_bar_chart(run.iv_summary),
        calibration_chart(run.calibration_bins),
        shap_local_chart(shap_df),
        fairness_group_chart(run.parity, run.calibration_group),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1

    cli_main([])
    out = capsys.readouterr().out
    assert "Information Value (IV) Summary" in out
    assert "Adverse Action Reasons" in out
    assert "Fairness Audit" in out
