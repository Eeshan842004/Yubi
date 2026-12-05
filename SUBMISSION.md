Submission Header: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Eeshan Gupta
Institution & Roll Identifier: VIT | 23BCI0034
GitHub Repository Link: https://github.com/Eeshan842004/Yubi
Target Commit Hash: cef77dd1597d723c4f88e3e7307cfbdbfa5fd80f

## 1. Problem Definition
About 98% of Indian corporate bonds are privately placed and rarely trade, yet Yubi's marketplace, Aspero and PoleStar must mark them daily. Pramaan gives every bond a fair yield and price plus nested 50/80/90/95% intervals for its next marketable trade. Coverage is guaranteed when calibration and test trades are exchangeable, and the system abstains when no guarantee applies.

## 2. Solution Approach with Use Case
An analyst at end of day:
1. Runs `make run` on bonds, trades, ratings and the CCIL curve; bad rows go to `quarantine.csv` with a reason.
2. Gets `prices.csv`: yield, clean/dirty price, DV01, intervals, evidence level (same bond / issuer / matrix).
3. Reviews only ABSTAIN rows (thin group, weak weights, no rating).
4. Justifies any price with `pramaan explain <ISIN>`.
5. Checks the calibration page before signing off.

Trade-offs:
- Conformal over Gaussian or GP intervals: finite-sample guarantee.
- AMFI-style interpretable model over boosting: every price can be audited.
- Own-group quantiles with ABSTAIN instead of merging small groups: merging cut coverage to 0.25 in simulation.
- Unclipped selection weights: clipping cut coverage to 0.85.

## 3. User Interface Design
CLI plus an offline HTML report: calibration, per-group coverage, shock recovery, stress and seed tables.

## 4. System Architecture & Technical Approach
y = r(same cash flows, CCIL NSS curve) + s. The spread s is built from:
- an isotonic rating ladder (AMFI no-compression);
- a tenor bucket;
- ridge-regressed features;
- an issuer effect shrunk by n/(n+λ);
- a 3-day market-move term.

That estimate is precision-combined with the bond's last trade, whose variance is σ²+qΔt.

Intervals use the score |y−ŷ|/σ̂ and the quantile k=⌈(n+1)(1−α)⌉ per rating×liquidity group, giving 1−α ≤ coverage ≤ 1−α+1/(n+1). Fixed time-decay weights (half-life 10 days) and ACI handle drift; likelihood-ratio weights (odds of not trading) handle the traded→never-traded shift and can only widen.

The kernel implements SEBI Actual/Actual, scheduled-date accrual and a safeguarded Newton yield solver. Data is held as NumPy struct-of-arrays with padded cash-flow matrices, and conformal quantiles are O(n) order statistics.

## 5. Invariants, Concurrency & Edge Conditions
45 automated tests (Hypothesis, metamorphic, statistical) cover:
- price strictly decreasing in yield;
- yield round trip within 1e-10;
- dirty = clean + accrued;
- SEBI leap-year golden case (₹44,754.10);
- no spread compression;
- shrinkage bounds;
- nested intervals containing the point;
- price interval = monotone image of the yield interval;
- weighting only widens;
- no look-ahead (rewriting future trades leaves past predictions bit-identical);
- determinism and row-order invariance;
- +25bp translation equivariance;
- coverage within its Beta band.

Concurrency: pure stages, immutable calibration snapshots.

Adversarial inputs: malformed ISINs, negative coupons, unknown conventions, duplicates, sub-lot and fat-finger trades, unrated issuers, shocks, thin markets, hidden distress.

## 6. Empirical Benchmarks & Performance Metrics
Environment: GitHub ubuntu-24.04 runner, Python 3.13, numpy 2.5.3, one BLAS thread, no network.
Data: synthetic market (seed 7) with 350 issuers, 1,195 bonds, 160 days, t(3) noise, a +150bp shock on day 125, and dirty rows. Evaluated walk-forward over 100 days (3,188 trades).

| Level | Coverage (Wilson 95%) | Worst group | Width | Gaussian, same model |
|---|---|---|---|---|
| 80% | 0.813 (0.799–0.827) | 0.794 | 99bp | 0.725 |
| 90% | 0.913 (0.903–0.922) | 0.902 | 149bp | 0.816 |
| 95% | 0.958 (0.950–0.964) | 0.942 | 209bp | 0.872 |

- **MAE:** 26.9bp, against 43.0bp (last trade) and 61.1bp (matrix only).
- **Interval score:** 190.6 vs 194.7bp (Gaussian) at 90%; 257.9 vs 268.6bp at 95%.
- **Bonds stale for more than 30 days that then trade:** 0.905 coverage at 90% (n=1,015).
- **Never-traded bonds (synthetic counterfactuals):** 0.917 at 90%.
- **Out-of-sample seeds 1000–1004:** 90% coverage 0.913–0.914.
- **Stress:** +300bp shock 0.929, hidden distress 0.912, thin market 0.917 (29% abstain).
- **Runtime:** 106s (139s in Docker, with tests); kernel 2.5M prices/s, 152k yield solves/s.

## 7. Trade-Off Analysis & Scalability Limits
- **Gave up:** some sharpness, for guarantees and auditability.
- **Shock recovery:** 20-day post-shock miscoverage at 90% is 0.083 (0.102 without ACI; 0.164 before time-decay weights).
- **At 10×:** schedule generation dominates (10.7s for 200k bonds, one-off). Fixes: a schedule cache keyed by term-sheet hash, rolling order statistics, chunked pricing.
- **Production:** Kafka → hourly calibration job → versioned Postgres/Redis snapshots → stateless pricers.

## 8. AI Assistance Audit Log
Tools: Claude Code (Anthropic).

Flawed AI logic caught: the AI-proposed design merged small Mondrian groups into a parent group. Simulation showed its coverage at 0.25 (target 0.90): the guarantee covers the merged population, not the subgroup. Fix: each group uses its own quantile, and too-small groups ABSTAIN.

Seven more cases: `docs/AI_AUDIT_LOG.md`.
