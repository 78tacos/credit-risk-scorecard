"""WOE/IV binning and PDO points-based credit risk scorecard."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from credit_risk_scorecard.features import CATEGORICAL, NUMERIC, TARGET

REASON_DESCRIPTIONS: dict[str, str] = {
    "fico": "Credit score is below the optimal tier",
    "dti": "Debt-to-income ratio is elevated",
    "int_rate": "Assigned interest rate reflects higher credit risk",
    "loan_amnt": "Requested loan amount is high relative to profile",
    "annual_inc": "Reported annual income is below benchmark tier",
    "purpose": "Loan purpose carries higher historical default rate",
}


def iv_strength_label(iv: float) -> str:
    """Classify Information Value using standard banking scorecard rules of thumb."""
    if iv < 0.02:
        return "Unpredictive"
    if iv < 0.10:
        return "Weak"
    if iv < 0.30:
        return "Medium"
    if iv <= 0.50:
        return "Strong"
    return "Very Strong / Check Leakage"


@dataclass
class FeatureBinSpec:
    """Learned bin edges (for numeric) or categories and WOE lookup for one feature."""

    feature: str
    is_numeric: bool
    edges: list[float] = field(default_factory=list)
    woe_map: dict[str, float] = field(default_factory=dict)
    stats_rows: list[dict[str, object]] = field(default_factory=list)
    iv: float = 0.0

    def assign_bins(self, series: pd.Series) -> pd.Series:
        """Map raw values to their human-readable bin labels."""
        if self.is_numeric:
            binned = pd.cut(
                pd.to_numeric(series, errors="coerce"),
                bins=self.edges,
                include_lowest=True,
            )
            return binned.astype(str).fillna("MISSING")
        return series.fillna("MISSING").astype(str)

    def transform(self, series: pd.Series) -> pd.Series:
        """Map raw values to their learned Weight of Evidence values."""
        bins = self.assign_bins(series)
        return bins.map(lambda b: self.woe_map.get(str(b), 0.0)).astype(float)


class WOEBinner:
    """Quantile/categorical Weight of Evidence (WOE) encoder with Information Value (IV)."""

    def __init__(
        self,
        *,
        numeric_cols: tuple[str, ...] = NUMERIC,
        categorical_cols: tuple[str, ...] = CATEGORICAL,
        n_bins: int = 5,
        smoothing: float = 0.5,
    ) -> None:
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.n_bins = n_bins
        self.smoothing = smoothing
        self.specs: dict[str, FeatureBinSpec] = {}

    def fit(self, frame: pd.DataFrame, target_col: str = TARGET) -> WOEBinner:
        """Fit bin edges and WOE/IV tables on training data."""
        y = frame[target_col].astype(int)
        total_bad = float((y == 1).sum())
        total_good = float((y == 0).sum())
        if total_bad == 0 or total_good == 0:
            raise ValueError("Training frame must contain both default and non-default rows.")

        self.specs = {}
        for col in list(self.numeric_cols) + list(self.categorical_cols):
            if col not in frame.columns:
                continue
            is_num = col in self.numeric_cols
            edges: list[float] = []
            if is_num:
                vals = pd.to_numeric(frame[col], errors="coerce").dropna()
                quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
                raw_edges = np.unique(np.quantile(vals, quantiles))
                if len(raw_edges) < 2:
                    edges = [-np.inf, np.inf]
                else:
                    edges = [-np.inf, *[float(e) for e in raw_edges[1:-1]], np.inf]
                binned = pd.cut(
                    pd.to_numeric(frame[col], errors="coerce"),
                    bins=edges,
                    include_lowest=True,
                ).astype(str)
            else:
                binned = frame[col].fillna("MISSING").astype(str)

            woe_map: dict[str, float] = {}
            stats_rows: list[dict[str, object]] = []
            iv_total = 0.0
            n_groups = max(binned.nunique(), 1)
            for bin_label, grp_y in y.groupby(binned, sort=True):
                bad = float((grp_y == 1).sum())
                good = float((grp_y == 0).sum())
                dist_good = (good + self.smoothing) / (total_good + self.smoothing * n_groups)
                dist_bad = (bad + self.smoothing) / (total_bad + self.smoothing * n_groups)
                woe = float(np.log(dist_good / dist_bad))
                iv_contrib = float((dist_good - dist_bad) * woe)
                iv_total += iv_contrib
                woe_map[str(bin_label)] = woe
                count = int(len(grp_y))
                stats_rows.append(
                    {
                        "feature": col,
                        "bin": str(bin_label),
                        "count": count,
                        "defaults": int(bad),
                        "event_rate": round(bad / count, 4) if count > 0 else 0.0,
                        "woe": round(woe, 4),
                        "iv_contrib": round(iv_contrib, 4),
                    }
                )

            self.specs[col] = FeatureBinSpec(
                feature=col,
                is_numeric=is_num,
                edges=edges,
                woe_map=woe_map,
                stats_rows=stats_rows,
                iv=round(iv_total, 4),
            )
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Transform raw features into a WOE-encoded DataFrame."""
        if not self.specs:
            raise RuntimeError("WOEBinner must be fit before transform.")
        out = pd.DataFrame(index=frame.index)
        for col, spec in self.specs.items():
            out[col] = spec.transform(frame[col])
        return out

    def iv_summary(self) -> pd.DataFrame:
        """Return features ranked by Information Value (IV)."""
        rows = [
            {
                "feature": spec.feature,
                "iv": spec.iv,
                "predictive_power": iv_strength_label(spec.iv),
                "n_bins": len(spec.woe_map),
            }
            for spec in self.specs.values()
        ]
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    def bin_table(self) -> pd.DataFrame:
        """Return detailed per-bin WOE and event-rate statistics across all features."""
        rows = [r for spec in self.specs.values() for r in spec.stats_rows]
        return pd.DataFrame(rows)


class PointsScorecard:
    """Points-based credit risk scorecard built on WOE logistic regression with PDO scaling.

    Scaling convention:
    - ``base_score`` (default 600) corresponds to ``base_odds`` (default 50:1 good:bad).
    - Every ``pdo`` points (default 20) doubles the odds of non-default.
    - Higher points = lower default risk.
    """

    def __init__(
        self,
        *,
        base_score: float = 600.0,
        base_odds: float = 50.0,
        pdo: float = 20.0,
        n_bins: int = 5,
    ) -> None:
        self.base_score = float(base_score)
        self.base_odds = float(base_odds)
        self.pdo = float(pdo)
        self.factor = self.pdo / float(np.log(2.0))
        self.offset = self.base_score - self.factor * float(np.log(self.base_odds))
        self.binner = WOEBinner(n_bins=n_bins)
        self.model = LogisticRegression(max_iter=500, random_state=13)
        self.feature_names_: list[str] = []
        self.base_points_: float = 0.0
        self.points_table_: pd.DataFrame = pd.DataFrame()

    def fit(self, train: pd.DataFrame, target_col: str = TARGET) -> PointsScorecard:
        """Fit WOE binner, logistic regression, and PDO scorecard point table."""
        self.binner.fit(train, target_col=target_col)
        x_woe = self.binner.transform(train)
        y = train[target_col].astype(int)
        self.model.fit(x_woe, y)
        self.feature_names_ = list(x_woe.columns)

        # Model predicts log(P(bad)/P(good)) = intercept + sum(beta_i * woe_i).
        # Good:bad log-odds = -(intercept + sum(beta_i * woe_i)).
        intercept = float(self.model.intercept_[0])
        coefs = self.model.coef_[0]
        self.base_points_ = round(self.offset - self.factor * intercept, 2)

        point_rows: list[dict[str, object]] = []
        for idx, col in enumerate(self.feature_names_):
            beta = float(coefs[idx])
            spec = self.binner.specs[col]
            for row in spec.stats_rows:
                woe = float(row["woe"])
                pts = round(-self.factor * beta * woe, 2)
                point_rows.append(
                    {
                        "feature": col,
                        "bin": row["bin"],
                        "count": row["count"],
                        "event_rate": row["event_rate"],
                        "woe": woe,
                        "points": pts,
                    }
                )
        self.points_table_ = pd.DataFrame(point_rows)
        return self

    def predict_proba(self, frame: pd.DataFrame) -> pd.Series:
        """Return predicted default probabilities for applications."""
        x_woe = self.binner.transform(frame)
        probs = self.model.predict_proba(x_woe)[:, 1]
        return pd.Series(probs, index=frame.index, name="p_default")

    def score_applications(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Score applications into points, default probability, and per-feature points."""
        x_woe = self.binner.transform(frame)
        probs = self.model.predict_proba(x_woe)[:, 1]
        coefs = self.model.coef_[0]

        out = pd.DataFrame(index=frame.index)
        total_pts = np.full(len(frame), self.base_points_, dtype=float)
        for idx, col in enumerate(self.feature_names_):
            feat_pts = -self.factor * float(coefs[idx]) * x_woe[col].to_numpy(dtype=float)
            out[f"pts_{col}"] = np.round(feat_pts, 2)
            total_pts += feat_pts

        out["score"] = np.round(total_pts, 1)
        out["p_default"] = np.round(probs, 4)
        return out

    def adverse_action_reasons(
        self, frame: pd.DataFrame, index: int = 0, top_n: int = 3
    ) -> pd.DataFrame:
        """Return top-N ECOA/Reg B-style adverse action reasons for a single applicant.

        Ranks features by point shortfall relative to the best (highest-point) bin
        for each feature, so negative drivers surface even when base points are high.
        """
        row_frame = frame.iloc[[index]]
        scored = self.score_applications(row_frame).iloc[0]
        max_pts_by_feat = self.points_table_.groupby("feature")["points"].max().to_dict()

        rows: list[dict[str, object]] = []
        for col in self.feature_names_:
            actual_pts = float(scored[f"pts_{col}"])
            best_pts = float(max_pts_by_feat.get(col, 0.0))
            shortfall = round(best_pts - actual_pts, 2)
            bin_label = str(self.binner.specs[col].assign_bins(row_frame[col]).iloc[0])
            rows.append(
                {
                    "feature": col,
                    "applicant_bin": bin_label,
                    "points_awarded": round(actual_pts, 2),
                    "max_possible_points": round(best_pts, 2),
                    "point_shortfall": shortfall,
                    "reason": REASON_DESCRIPTIONS.get(col, f"Risk factor: {col}"),
                }
            )
        return (
            pd.DataFrame(rows)
            .sort_values("point_shortfall", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
