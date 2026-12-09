"""CLI: train the WOE/PDO scorecard and report banking metrics, fairness, and reason codes."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from credit_risk_scorecard.data import load_applications
from credit_risk_scorecard.pipeline import run_scorecard


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="credit-risk-scorecard",
        description="Train a WOE/PDO credit risk scorecard and print validation + fairness audits.",
    )
    parser.add_argument("--data", type=Path, default=None, help="Optional loan CSV path.")
    parser.add_argument(
        "--base-score", type=float, default=600.0, help="Base points (default 600)."
    )
    parser.add_argument("--base-odds", type=float, default=50.0, help="Good:Bad base odds (50).")
    parser.add_argument("--pdo", type=float, default=20.0, help="Points to double odds (20).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Default probability cutoff.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the scorecard pipeline and print banking validation, points, and fairness summaries."""
    args = build_parser().parse_args(argv)
    frame = load_applications(args.data)
    print("Credit Risk Scorecard — WOE / PDO Points Model (synthetic applications only)")
    print(f"rows={len(frame)}  default_rate={frame['default'].mean():.3f}")

    result = run_scorecard(
        frame,
        base_score=args.base_score,
        base_odds=args.base_odds,
        pdo=args.pdo,
        threshold=args.threshold,
    )

    pretty_woe = ", ".join(f"{k}={v:.3f}" for k, v in result.woe_metrics.items())
    print(f"\nWOE Scorecard holdout: {pretty_woe}, psi={result.psi:.4f}")

    print("\nInformation Value (IV) Summary")
    print(result.iv_summary.to_string(index=False))

    print("\nScorecard Points Table (first 12 bins)")
    if result.scorecard is not None:
        print(f"  base_points={result.scorecard.base_points_:.2f}")
    print(result.points_table.head(12).to_string(index=False))

    if result.scorecard is not None and not result.test_frame.empty:
        print("\nSample Applicant Top-3 Adverse Action Reasons (holdout row 0)")
        reasons = result.scorecard.adverse_action_reasons(result.test_frame, index=0, top_n=3)
        print(reasons.to_string(index=False))

    print(
        f"\nFairness Audit (synthetic groups) — Disparate Impact Ratio="
        f"{result.disparate_impact:.3f}"
    )
    print(result.parity.to_string(index=False))
    print("\nCalibration & Predictive Parity by Group")
    print(result.calibration_group.to_string(index=False))


if __name__ == "__main__":
    main()
