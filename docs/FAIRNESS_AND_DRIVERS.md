# Credit Risk Scorecard: Score Drivers, Fairness Audit & Limitations

## 1. What Drives the Credit Score?

The WOE/PDO points scorecard converts raw applicant features into binned **Weight of Evidence (WOE)** values and fits a logistic regression model whose log-odds are scaled into human-auditable points (**Base Score = 600 at 50:1 good:bad odds, PDO = 20**):

- **Primary risk drivers (ranked by Information Value, IV):**
  - `fico` — Stronger credit bureau scores carry positive WOE and award the largest point bonuses.
  - `int_rate` — Higher assigned interest rates correlate strongly with default risk and deduct points.
  - `dti` (debt-to-income) — Elevated monthly debt obligations reduce repayment cushion and lower the score.
  - `annual_inc` and `loan_amnt` — Capture repayment capacity and exposure size.
  - `purpose` — Captures historical default variation across loan purposes (e.g., debt consolidation vs. small business).
- **Local explainability & ECOA / Reg B Adverse Action Reason Codes:**
  - `PointsScorecard.adverse_action_reasons` ranks each feature by its point shortfall relative to the highest-point bin for that feature, producing transparent top-3 decline reasons.
  - `explain.linear_shap_row` computes exact Linear SHAP values in log-odds space ($\phi_j = \beta_j (x_j - E[x_j])$) for the continuous logistic baseline.

## 2. Banking Validation Metrics

Beyond ROC AUC and Average Precision, credit-risk teams evaluate scorecards using:

- **Gini Coefficient (`2 * AUC - 1`)** — Standard discriminatory power metric in retail banking.
- **Kolmogorov-Smirnov (KS) Statistic** — Maximum separation between cumulative default and non-default score distributions.
- **Brier Score & Calibration Table** — Verifies that predicted default probabilities align with observed default frequencies (essential for expected-loss pricing and IFRS 9 / CECL reserves).
- **Population Stability Index (PSI)** — Monitors whether the holdout or production score distribution has drifted from the development sample (`< 0.10` stable, `0.10–0.25` watch, `>= 0.25` action required).

## 3. Fairness Audit & Documented Limitations

The `fairness` module evaluates three complementary lenses on the synthetic `protected_group` column (which is **excluded** from model training features):

1. **Demographic Parity & Disparate Impact Ratio** — Compares approval rates across groups and reports the four-fifths (`0.80`) rule ratio (`min_rate / max_rate`).
2. **Equal Opportunity (TPR)** — Compares recall on actual defaults across groups.
3. **Calibration & Predictive Parity by Group** — Checks whether a given predicted default probability corresponds to the same observed default rate across groups.

### Key Limitations (Why This Is Not a Production Compliance Review)

- **Synthetic data only:** All bundled rows and `protected_group` labels are fictional.
- **Impossibility theorems:** When base default rates differ across groups, demographic parity, equalized odds, and group calibration cannot all be satisfied simultaneously; choosing a fairness criterion is a policy and legal decision, not purely a statistical one.
- **Proxy variables:** Excluding a protected attribute does not eliminate indirect correlation through correlated features (e.g., `purpose`, `loan_amnt`, or geographic proxies not present here). Real fair-lending reviews require proxy-risk testing, less-discriminatory-alternative (LDA) searches, and legal review under ECOA / Regulation B and FCRA.
- **Reject inference:** Training only on approved loans introduces selection bias; production scorecards require reject-inference adjustments and through-the-cycle macroeconomic stress testing.
