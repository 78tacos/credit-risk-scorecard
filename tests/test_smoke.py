"""Smoke test: synthetic loans train, and fairness/explain tables are populated."""

from credit_risk_scorecard.explain import row_contributions
from credit_risk_scorecard.features import split_frame
from credit_risk_scorecard.model import fit_scorecard
from credit_risk_scorecard.pipeline import run_scorecard
from credit_risk_scorecard.synthetic import generate_applications


def test_synthetic_scorecard_run() -> None:
    frame = generate_applications(n_rows=500, seed=17)
    assert set(frame["default"].unique()) <= {0, 1}
    assert frame["protected_group"].nunique() == 2
    result = run_scorecard(frame)
    assert result.metrics["roc_auc"] > 0.6
    assert {"selection_rate", "protected_group"} <= set(result.parity.columns)
    assert {"tpr", "protected_group"} <= set(result.opportunity.columns)
    assert not result.coefficients.empty

    train, test = split_frame(frame)
    model = fit_scorecard(train)
    local = row_contributions(model, test, index=0)
    assert {"feature", "contribution"} <= set(local.columns)
