"""Explainability helpers: global coefficients, local contributions, and exact Linear SHAP."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def feature_names(model: Pipeline) -> list[str]:
    """Recover transformed feature names from the sklearn pipeline."""
    prep = model.named_steps["prep"]
    return list(prep.get_feature_names_out())


def global_coefficients(model: Pipeline) -> pd.DataFrame:
    """Return logistic regression coefficients as a ranked table."""
    coef = model.named_steps["model"].coef_[0]
    table = pd.DataFrame({"feature": feature_names(model), "coefficient": coef})
    table["abs_coefficient"] = table["coefficient"].abs()
    return table.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def row_contributions(model: Pipeline, frame: pd.DataFrame, index: int = 0) -> pd.DataFrame:
    """Approximate a single-row explanation as coefficient * transformed value."""
    prep = model.named_steps["prep"]
    features = frame.drop(columns=["default", "protected_group"], errors="ignore")
    transformed = prep.transform(features.iloc[[index]])
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    values = np.asarray(transformed).ravel()
    coef = model.named_steps["model"].coef_[0]
    table = pd.DataFrame(
        {
            "feature": feature_names(model),
            "value": values,
            "contribution": values * coef,
        }
    )
    table["abs_contribution"] = table["contribution"].abs()
    return table.sort_values("abs_contribution", ascending=False).reset_index(drop=True)


def linear_shap_row(
    model: Pipeline,
    background: pd.DataFrame,
    frame: pd.DataFrame,
    index: int = 0,
) -> pd.DataFrame:
    """Compute exact Linear SHAP values in log-odds space for a single applicant.

    For linear models under feature independence, exact Shapley values equal
    ``phi_j = coef_j * (x_j - E[x_j])``, and ``base_log_odds + sum(phi_j)``
    equals the model's exact predicted log-odds for that row.
    """
    prep = model.named_steps["prep"]
    bg_feats = background.drop(columns=["default", "protected_group"], errors="ignore")
    row_feats = frame.drop(columns=["default", "protected_group"], errors="ignore").iloc[[index]]

    bg_x = prep.transform(bg_feats)
    row_x = prep.transform(row_feats)
    if hasattr(bg_x, "toarray"):
        bg_x = bg_x.toarray()
    if hasattr(row_x, "toarray"):
        row_x = row_x.toarray()

    bg_mean = np.asarray(bg_x, dtype=float).mean(axis=0)
    x_vec = np.asarray(row_x, dtype=float).ravel()
    coef = model.named_steps["model"].coef_[0]
    shap_vals = coef * (x_vec - bg_mean)

    table = pd.DataFrame(
        {
            "feature": feature_names(model),
            "transformed_value": x_vec,
            "background_mean": bg_mean,
            "shap_value": shap_vals,
            "abs_shap": np.abs(shap_vals),
        }
    )
    return table.sort_values("abs_shap", ascending=False).reset_index(drop=True)
