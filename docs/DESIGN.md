# Design: math, claims and decisions

## What is claimed, at three levels

| Tier | Claim | Assumption | Evidence in this repo |
| --- | --- | --- | --- |
| A, theorem | Each group's coverage is between 1−α and 1−α+1/(n+1) | Calibration and test trades are exchangeable | `test_C6_C7_*`; held-out coverage table |
| B, conditional | The same holds for bonds that did not trade | Trading depends only on observed features | Never-traded counterfactual coverage (synthetic); hidden-distress stress row |
| C, online | Long-run miscoverage within (max(α₁,1−α₁)+γ)/(γT) of α | None | `test_aci_long_run_bound_*`; coverage-through-shock figure |

**Not claimed:**

- per-bond conditional coverage, which is impossible distribution-free (Foygel Barber et al., arXiv 1903.04684);
- coverage of unobservable fair value on real data;
- that the evidence level is a probability.

## Model

1. **Risk-free yield** of the bond's own cash flows from the CCIL NSS zero curve. The spread is therefore like-for-like.
2. **Spread** is the sum of five parts:
    - an isotonic rating ladder (weighted PAVA on per-notch medians), so spreads never compress;
    - a tenor-bucket adjustment (additive, so no compression at any tenor);
    - a ridge on sector, log size, its square and security;
    - an empirical-Bayes issuer effect n/(n+λ)·r̄, with λ = σ²/τ² estimated by moments;
    - a market move from the last 3 days of trades, per rating band, shrunk to the global move.
3. **Anchor:** the last trade spread, adjusted for the model's move since that trade. Its variance is σ_o² + qΔt, where σ_o² and q come from regressing squared consecutive-trade differences on Δt. It is precision-combined with the model estimate.
4. **σ̂² = combined variance + σ_o².** This only shapes the intervals; conformal calibration supplies the guarantee.

## Calibration

- **Score:** |y−ŷ|/σ̂ on the last 40 days of trades, each predicted causally on its own day.
- **Groups:** rating band × liquidity class (9 groups). Each uses its own quantile k=⌈(n_g+1)(1−α)⌉, which needs n_g ≥ 1/α−1; otherwise the bond gets ABSTAIN and the global reference interval.
- **Selection weights:** w = (1−π)/π, where π is the logistic probability of trading on rating, size, tenor, liquidity, age and recent rating action. The test point's mass goes at +∞. If ESS < 30, ABSTAIN. The final multiplier is max(unweighted, weighted).
- **Time-decay weights:** calibration score i gets weight 0.5^(age_i/10) (age in business days); the test point gets weight 1. The weights depend only on timestamps, so coverage stays ≥ 1−α under exchangeability (Barber, Candès, Ramdas & Tibshirani 2023, non-exchangeable conformal). A group uses decayed weights only when its decayed mass gives a finite quantile, otherwise plain split; the switch depends on timestamps and counts, never on scores.
- **ACI:** α_{t+1} = α_t + γ(α − err_t), with γ = 0.05, per level.

**Why time decay (measured):** tuned on development seeds 21–22 only, then confirmed once on evaluation seeds 1000–1004. At 90% the interval score went from 179.8 to 171.0 bp (the Gaussian baseline is 178.3), and 20-day post-shock miscoverage went from 0.178 to 0.083. A learned variance model for σ̂ was also tried and dropped: it changed nothing measurable.

## Kernel conventions

- **Day count:** SEBI Actual/Actual. The denominator is 366 when the year ending on the coupon date contains 29 Feb.
- **Dates:** accrual uses scheduled dates; payments are business-day adjusted.
- **Yield basis:** XIRR, Act/365, annual compounding.
- **Solver:** price is strictly decreasing and convex, so Newton kept inside a bisection bracket always converges.
- **Duration:** Macaulay duration is the elasticity of price with respect to (1+y).

## Why these choices

| Choice | Alternative | Reason |
| --- | --- | --- |
| Conformal | Gaussian, bootstrap, Bayesian GP | Finite-sample guarantee for any model. A GP is O(n³) with no guarantee. |
| Interpretable waterfall model | Gradient boosting | Auditable and explainable per bond, and it matches AMFI practice |
| Own-group quantile + ABSTAIN | Merging small groups | Merging gave 0.25 coverage in our simulation |
| Unclipped weights + ESS floor | Clipping | Clipping gave 0.85 coverage |
| NumPy batch | Rust/Java service | Readable and reproducible. The production path (Kafka → calibration job → snapshots → stateless pricers) is in SUBMISSION §7. |
