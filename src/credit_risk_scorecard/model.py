"""Logistic-regression scorecard baseline."""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk_scorecard.features import TARGET, build_transformer


def fit_scorecard(train: pd.DataFrame) -> Pipeline:
    """Fit a balanced logistic regression pipeline on training applications."""
    features = train.drop(columns=[TARGET, "protected_group"], errors="ignore")
    labels = train[TARGET].astype(int)
    pipe = Pipeline(
        steps=[
            ("prep", build_transformer()),
            (
                "model",
                LogisticRegression(max_iter=500, class_weight="balanced", random_state=13),
            ),
        ]
    )
    pipe.fit(features, labels)
    return pipe


def predict_proba(model: Pipeline, frame: pd.DataFrame) -> pd.Series:
    """Return default probabilities aligned to ``frame``."""
    features = frame.drop(columns=[TARGET, "protected_group"], errors="ignore")
    return pd.Series(model.predict_proba(features)[:, 1], index=frame.index, name="p_default")
