"""End-to-end Streamlit AppTest, invariants, and edge cases for Credit Risk Scorecard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from credit_risk_scorecard.data import REPO_ROOT, load_applications
from credit_risk_scorecard.evaluate import calibration_table, population_stability_index
from credit_risk_scorecard.explain import linear_shap_row
from credit_risk_scorecard.fairness import CALIBRATION_GROUP_COLUMNS, calibration_by_group
from credit_risk_scorecard.features import split_frame
from credit_risk_scorecard.model import fit_scorecard, predict_proba
from credit_risk_scorecard.scorecard import PointsScorecard, WOEBinner
from credit_risk_scorecard.synthetic import generate_applications


def test_streamlit_app_end_to_end_and_pdo_slider() -> None:
    app_path = REPO_ROOT / "src" / "credit_risk_scorecard" / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=20)
    assert not at.exception
    assert len(at.metric) >= 8

    pdo_sliders = [s for s in at.slider if "PDO" in s.label]
    assert len(pdo_sliders) == 1
    pdo_sliders[0].set_value(30.0).run(timeout=20)
    assert not at.exception


def test_linear_shap_exact_log_odds_additivity() -> None:
    frame = generate_applications(n_rows=400, seed=41)
    train, test = split_frame(frame)
    model = fit_scorecard(train)

    shap_df = linear_shap_row(model, train, test, index=0)
    prep = model.named_steps["prep"]
    lr = model.named_steps["model"]
    bg_x = prep.transform(train.drop(columns=["default", "protected_group"], errors="ignore"))
    if hasattr(bg_x, "toarray"):
        bg_x = bg_x.toarray()
    expected_log_odds = float(lr.intercept_[0] + np.asarray(bg_x).mean(axis=0) @ lr.coef_[0])
    reconstructed_log_odds = expected_log_odds + float(shap_df["shap_value"].sum())

    p = float(predict_proba(model, test.iloc[[0]]).iloc[0])
    actual_log_odds = float(np.log(p / (1.0 - p)))
    assert reconstructed_log_odds == pytest.approx(actual_log_odds, abs=1e-6)


def test_pdo_scaling_mathematical_invariant_and_edge_cases(tmp_path) -> None:
    card = PointsScorecard(base_score=600.0, base_odds=50.0, pdo=20.0)
    # Score difference between odds=100:1 and odds=50:1 must equal exactly PDO (20 points).
    score_50 = card.offset + card.factor * np.log(50.0)
    score_100 = card.offset + card.factor * np.log(100.0)
    assert score_50 == pytest.approx(600.0)
    assert score_100 - score_50 == pytest.approx(20.0)

    binner = WOEBinner()
    with pytest.raises(RuntimeError, match="fit before transform"):
        binner.transform(pd.DataFrame({"fico": [700]}))

    single_class = pd.DataFrame({"fico": [650, 700], "default": [0, 0]})
    with pytest.raises(ValueError, match="both default and non-default"):
        binner.fit(single_class)

    assert population_stability_index([], []) == 0.0
    assert calibration_table([], []).empty

    empty_cal = calibration_by_group(
        pd.DataFrame(columns=["protected_group", "default"]), pd.Series(dtype=float)
    )
    assert empty_cal.empty
    assert list(empty_cal.columns) == CALIBRATION_GROUP_COLUMNS

    with pytest.raises(FileNotFoundError):
        load_applications(tmp_path / "missing.csv")
