"""Lightweight explainability stubs: global coefficients and a local contribution."""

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
    """Approximate a single-row explanation as coefficient * transformed value.

    This is a teaching stand-in for SHAP or a points-based scorecard, not a
    production explainer.
    """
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
