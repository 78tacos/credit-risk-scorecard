"""Interactive Streamlit dashboard for the Credit Risk Scorecard.

Run with:

    streamlit run src/credit_risk_scorecard/app.py
"""

from __future__ import annotations

import streamlit as st

from credit_risk_scorecard.charts import (
    calibration_chart,
    fairness_group_chart,
    iv_bar_chart,
    score_distribution_chart,
    shap_local_chart,
)
from credit_risk_scorecard.data import load_applications
from credit_risk_scorecard.explain import linear_shap_row
from credit_risk_scorecard.model import fit_scorecard
from credit_risk_scorecard.pipeline import run_scorecard


def main() -> None:
    """Render the interactive Credit Risk Scorecard explorer."""
    st.set_page_config(page_title="Credit Risk Scorecard", layout="wide")
    st.title("Credit Risk Scorecard (WOE / PDO)")
    st.caption(
        "Banking-style points scorecard with WOE/IV binning, KS/Gini/PSI validation, "
        "ECOA adverse action reason codes, Linear SHAP, and synthetic fairness audit."
    )

    frame = load_applications()

    with st.sidebar:
        st.header("Scorecard Scaling (PDO)")
        base_score = st.number_input("Base score", min_value=300.0, max_value=800.0, value=600.0)
        base_odds = st.number_input(
            "Base odds (Good:Bad)", min_value=5.0, max_value=200.0, value=50.0
        )
        pdo = st.slider("Points to Double Odds (PDO)", min_value=10.0, max_value=50.0, value=20.0)
        threshold = st.slider("Default probability cutoff", min_value=0.1, max_value=0.9, value=0.5)

    run = run_scorecard(
        frame,
        base_score=float(base_score),
        base_odds=float(base_odds),
        pdo=float(pdo),
        threshold=float(threshold),
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("WOE ROC AUC", f"{run.woe_metrics['roc_auc']:.3f}")
    c2.metric("Gini", f"{run.woe_metrics['gini']:.3f}")
    c3.metric("KS Statistic", f"{run.woe_metrics['ks_statistic']:.3f}")
    c4.metric("Brier Score", f"{run.woe_metrics['brier_score']:.4f}")
    c5.metric("Score PSI", f"{run.psi:.4f}")
    c6.metric("Disparate Impact", f"{run.disparate_impact:.3f}")

    tab_val, tab_woe, tab_explain, tab_fair = st.tabs(
        [
            "Scorecard & Validation",
            "WOE / IV & Points Table",
            "Applicant Explainer & Adverse Action",
            "Fairness Audit",
        ]
    )

    with tab_val:
        left, right = st.columns(2)
        with left:
            st.subheader("Score Distribution (Good vs. Bad)")
            st.plotly_chart(
                score_distribution_chart(run.scored_test["score"], run.test_frame["default"]),
                width="stretch",
            )
        with right:
            st.subheader("Calibration Reliability Diagram")
            st.plotly_chart(calibration_chart(run.calibration_bins), width="stretch")

        st.dataframe(run.calibration_bins, width="stretch", hide_index=True)

    with tab_woe:
        st.subheader("Feature Information Value (IV)")
        st.plotly_chart(iv_bar_chart(run.iv_summary), width="stretch")
        st.subheader("Auditable PDO Points Table")
        if run.scorecard is not None:
            st.caption(f"Base points (intercept): **{run.scorecard.base_points_:.2f}**")
        st.dataframe(run.points_table, width="stretch", hide_index=True)

    with tab_explain:
        idx = st.slider(
            "Select holdout applicant index",
            min_value=0,
            max_value=max(0, len(run.test_frame) - 1),
            value=0,
        )
        scored_row = run.scored_test.iloc[idx]
        m1, m2, m3 = st.columns(3)
        m1.metric("Credit Score (Points)", f"{scored_row['score']:.1f}")
        m2.metric("Predicted Default Prob", f"{scored_row['p_default'] * 100:.2f}%")
        actual_lbl = "Default" if int(run.test_frame.iloc[idx]["default"]) == 1 else "Non-Default"
        m3.metric("Observed Outcome", actual_lbl)

        if run.scorecard is not None:
            st.subheader("Top-3 Adverse Action Reason Codes (ECOA / Reg B Style)")
            reasons = run.scorecard.adverse_action_reasons(run.test_frame, index=idx, top_n=3)
            st.dataframe(reasons, width="stretch", hide_index=True)

        st.subheader("Exact Linear SHAP Local Explanation")
        baseline_model = fit_scorecard(run.train_frame)
        shap_df = linear_shap_row(baseline_model, run.train_frame, run.test_frame, index=idx)
        st.plotly_chart(shap_local_chart(shap_df), width="stretch")

    with tab_fair:
        st.warning(
            "Educational audit on a synthetic protected_group label only — not a fair-lending "
            "compliance review."
        )
        st.plotly_chart(
            fairness_group_chart(run.parity, run.calibration_group),
            width="stretch",
        )
        f1, f2 = st.columns(2)
        with f1:
            st.subheader("Demographic Parity")
            st.dataframe(run.parity, width="stretch", hide_index=True)
        with f2:
            st.subheader("Calibration & Predictive Parity by Group")
            st.dataframe(run.calibration_group, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
