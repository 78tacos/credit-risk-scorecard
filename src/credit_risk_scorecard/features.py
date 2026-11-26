"""Prepare model matrices for the scorecard baseline."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ("loan_amnt", "annual_inc", "dti", "fico", "int_rate")
CATEGORICAL = ("purpose",)
PROTECTED = "protected_group"
TARGET = "default"


def split_frame(frame: pd.DataFrame, *, test_size: float = 0.3, seed: int = 13):
    """Return train/test frames, stratified on the default label."""
    return train_test_split(frame, test_size=test_size, random_state=seed, stratify=frame[TARGET])


def build_transformer() -> ColumnTransformer:
    """Scale numeric features and one-hot encode purpose.

    The protected-group column is excluded from the model features on
    purpose; it is reserved for the fairness audit.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(NUMERIC)),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL)),
        ]
    )
