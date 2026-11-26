"""Generate clearly fake loan applications for local demos and tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PURPOSES = ("debt_consolidation", "credit_card", "home_improvement", "major_purchase", "other")
# A synthetic protected attribute used only to exercise fairness metrics.
# It is not real demographic data.
GROUPS = ("group_a", "group_b")


def generate_applications(n_rows: int = 600, seed: int = 13) -> pd.DataFrame:
    """Return a table of fictional loan applications with a default flag.

    Default risk is driven by debt-to-income, FICO-like score, and interest
    rate. The protected-group column is sampled independently enough to leave
    a measurable but not deterministic gap, so fairness stubs have something
    to report.
    """
    rng = np.random.default_rng(seed)
    annual_inc = rng.lognormal(mean=10.8, sigma=0.45, size=n_rows).clip(22_000, 250_000)
    loan_amnt = rng.uniform(1_000, 35_000, size=n_rows).round(0)
    dti = rng.normal(18, 7, size=n_rows).clip(1, 45)
    fico = rng.normal(690, 45, size=n_rows).clip(560, 820).round(0)
    int_rate = (0.25 - (fico - 560) / 260 * 0.15 + rng.normal(0, 0.01, n_rows)).clip(0.06, 0.28)
    purpose = rng.choice(PURPOSES, size=n_rows)
    group = rng.choice(GROUPS, size=n_rows, p=[0.6, 0.4])

    logits = (
        -3.2
        + 0.07 * (dti - 18)
        - 0.015 * (fico - 690)
        + 8.0 * (int_rate - 0.14)
        + 0.25 * (group == "group_b")
    )
    prob = 1 / (1 + np.exp(-logits))
    defaulted = rng.binomial(1, prob)

    return pd.DataFrame(
        {
            "loan_amnt": loan_amnt,
            "annual_inc": annual_inc.round(0),
            "dti": dti.round(2),
            "fico": fico,
            "int_rate": int_rate.round(4),
            "purpose": purpose,
            "protected_group": group,
            "default": defaulted,
        }
    )


def write_sample(path: str | Path, **kwargs) -> Path:
    """Write a synthetic applications CSV and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_applications(**kwargs).to_csv(path, index=False)
    return path
