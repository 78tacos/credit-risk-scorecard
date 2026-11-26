"""CLI: train the sample scorecard and print metrics plus fairness gaps."""

from __future__ import annotations

from credit_risk_scorecard.data import load_applications
from credit_risk_scorecard.pipeline import run_scorecard


def main() -> None:
    """Run the synthetic-data scorecard path."""
    frame = load_applications()
    print("Credit risk scorecard (scaffold) — synthetic applications only")
    print(f"rows={len(frame)}  default_rate={frame['default'].mean():.3f}")
    result = run_scorecard(frame)
    pretty = ", ".join(f"{key}={value:.3f}" for key, value in result.metrics.items())
    print(f"holdout: {pretty}")
    print()
    print("Demographic parity (synthetic groups)")
    print(result.parity.to_string(index=False))
    print()
    print("Equal opportunity (synthetic groups)")
    print(result.opportunity.to_string(index=False))
    print()
    print("Top coefficients")
    print(result.coefficients.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
