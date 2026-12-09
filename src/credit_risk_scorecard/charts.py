"""Interactive Plotly visualizations for the Credit Risk Scorecard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def score_distribution_chart(scores: pd.Series, y_true: pd.Series) -> go.Figure:
    """Overlapping points-score histograms for Non-Default vs Default applicants."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            name="Non-Default (Good)",
            x=s_arr[y_arr == 0],
            opacity=0.65,
            marker_color="#10b981",
            histnorm="probability density",
            nbinsx=25,
        )
    )
    fig.add_trace(
        go.Histogram(
            name="Default (Bad)",
            x=s_arr[y_arr == 1],
            opacity=0.65,
            marker_color="#ef4444",
            histnorm="probability density",
            nbinsx=25,
        )
    )
    fig.update_layout(
        barmode="overlay",
        xaxis_title="Credit Scorecard Points (Higher = Lower Risk)",
        yaxis_title="Density",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=370,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig


def iv_bar_chart(iv_df: pd.DataFrame) -> go.Figure:
    """Ranked Information Value (IV) bar chart with banking predictive-power cutoffs."""
    ordered = iv_df.sort_values("iv", ascending=True)
    colors = [
        "#ef4444" if v < 0.02 else "#f59e0b" if v < 0.10 else "#0ea5e9" if v < 0.30 else "#10b981"
        for v in ordered["iv"]
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                y=ordered["feature"],
                x=ordered["iv"],
                orientation="h",
                marker_color=colors,
                customdata=ordered["predictive_power"],
                hovertemplate="<b>%{y}</b><br>IV: %{x:.4f} (%{customdata})<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.10, line_dash="dot", line_color="#94a3b8", annotation_text="Medium (0.10)")
    fig.add_vline(x=0.30, line_dash="dash", line_color="#0f172a", annotation_text="Strong (0.30)")
    fig.update_layout(
        xaxis_title="Information Value (IV)",
        yaxis_title="Feature",
        height=340,
        margin={"l": 40, "r": 20, "t": 35, "b": 40},
    )
    return fig


def calibration_chart(cal_df: pd.DataFrame) -> go.Figure:
    """Calibration reliability diagram comparing predicted vs observed default rates."""
    fig = go.Figure()
    if not cal_df.empty:
        max_val = float(
            max(cal_df["mean_predicted"].max(), cal_df["observed_rate"].max(), 0.25)
        )
        fig.add_trace(
            go.Scatter(
                name="Perfect Calibration",
                x=[0.0, max_val],
                y=[0.0, max_val],
                mode="lines",
                line={"color": "#94a3b8", "dash": "dash"},
            )
        )
        fig.add_trace(
            go.Scatter(
                name="WOE Scorecard",
                x=cal_df["mean_predicted"],
                y=cal_df["observed_rate"],
                mode="lines+markers",
                line={"color": "#2563eb", "width": 3},
                marker={"size": 9},
                customdata=cal_df["count"],
                hovertemplate=(
                    "Predicted: %{x:.3f}<br>Observed: %{y:.3f}<br>N=%{customdata}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        xaxis_title="Mean Predicted Default Probability",
        yaxis_title="Observed Default Rate",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=360,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig


def shap_local_chart(shap_df: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Horizontal bar chart of exact Linear SHAP log-odds contributions for one applicant."""
    top = shap_df.head(top_n).sort_values("shap_value", ascending=True)
    colors = ["#ef4444" if v > 0 else "#10b981" for v in top["shap_value"]]
    fig = go.Figure(
        data=[
            go.Bar(
                y=top["feature"],
                x=top["shap_value"],
                orientation="h",
                marker_color=colors,
                hovertemplate="<b>%{y}</b><br>SHAP (log-odds): %{x:+.4f}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0, line_color="#334155")
    fig.update_layout(
        xaxis_title="SHAP Contribution to Default Log-Odds (+ = Higher Risk)",
        yaxis_title="Feature",
        height=360,
        margin={"l": 40, "r": 20, "t": 30, "b": 40},
    )
    return fig


def fairness_group_chart(parity_df: pd.DataFrame, cal_group_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing approval rate and observed vs predicted default by group."""
    merged = parity_df.merge(cal_group_df, on="protected_group", how="outer")
    fig = go.Figure()
    if not merged.empty:
        fig.add_trace(
            go.Bar(
                name="Approval Rate",
                x=merged["protected_group"],
                y=merged["selection_rate"] * 100.0,
                marker_color="#2563eb",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Predicted Default Rate",
                x=merged["protected_group"],
                y=merged["mean_predicted_default"] * 100.0,
                marker_color="#f59e0b",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Observed Default Rate",
                x=merged["protected_group"],
                y=merged["observed_default_rate"] * 100.0,
                marker_color="#ef4444",
            )
        )
    fig.update_layout(
        barmode="group",
        xaxis_title="Synthetic Protected Group",
        yaxis_title="Rate (%)",
        yaxis_ticksuffix="%",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=360,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig
