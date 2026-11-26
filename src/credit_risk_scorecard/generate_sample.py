"""Rebuild the bundled synthetic loan sample."""

from __future__ import annotations

from credit_risk_scorecard.data import SAMPLE_PATH
from credit_risk_scorecard.synthetic import write_sample


def main() -> None:
    path = write_sample(SAMPLE_PATH, n_rows=600, seed=13)
    print(f"Wrote synthetic sample to {path}")


if __name__ == "__main__":
    main()
