# Pramaan: illiquid bond valuation with calibrated uncertainty

[![ci](https://github.com/Eeshan842004/Yubi/actions/workflows/ci.yml/badge.svg)](https://github.com/Eeshan842004/Yubi/actions/workflows/ci.yml)

**Yubi Engineering Campus Challenge, Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

Pramaan ("proof") prices every Indian corporate bond, whether or not it traded recently. Each bond gets:

- a fair yield, plus clean and dirty prices;
- modified duration and DV01;
- nested 50/80/90/95% intervals.

The intervals' coverage of the next marketable trade is a finite-sample guarantee when calibration and test trades are exchangeable, and the walk-forward run measures it. When no guarantee applies, the bond is flagged `ABSTAIN` instead of being given a guess.

## At a glance (for reviewers)

Every claim below can be checked in the linked file or in the CI run; nothing is hand-edited.

| Challenge requirement | Result | Where to verify |
| --- | --- | --- |
| One command, under 3 minutes, no network | `docker build` 25 s + `docker run --network none` 2 min 19 s on a clean GitHub runner | [CI `docker` job](https://github.com/Eeshan842004/Yubi/actions/workflows/ci.yml), `Makefile` |
| Strict dependency pinning | Every wheel pinned and sha256-hashed for all platforms; base image pinned by digest | `requirements.lock`, `Dockerfile` |
| Invariant test suites | 45 tests: property-based, metamorphic, statistical, adversarial, no-look-ahead | `tests/`, [CI `test-and-run` job](https://github.com/Eeshan842004/Yubi/actions/workflows/ci.yml) |
| Calibrated uncertainty | 90% intervals cover 0.913 of 3,188 held-out trades (Wilson 95%: 0.903–0.922); 0.913–0.914 on 5 unseen seeds | `out/metrics.json`, `docs/DESIGN.md` |
| Better than a Gaussian interval | Interval score at 90%: 190.6 bp vs 194.7 bp | `out/metrics.json` |
| Honest about what it does not know | 136 of 1,195 bonds are flagged `ABSTAIN` with a reason instead of a guess | `out/prices.csv` |
| No hardcoding, works on new data | `run --data <dir>` and `run --synthetic <seed>`; 5 pre-registered seeds and 4 stress scenarios, all reported | `configs/default.toml` |
| Every price explainable | `python -m pramaan explain <ISIN>` | `out/components.csv`, "Other commands" below |
| AI use disclosed | Flawed AI proposals, how each was caught, and the fix | `docs/AI_AUDIT_LOG.md` |

Reference run on Linux (CI, Docker and plain Python give the same value): run hash `0e69e7be0fdcf91c…`.
The submission itself is [SUBMISSION.md](SUBMISSION.md); the design rationale is [docs/DESIGN.md](docs/DESIGN.md).

## One command

```bash
make run        # = docker build -t pramaan:1.1.0 . && docker run --rm --network none -v "$PWD/out:/app/out" pramaan:1.1.0 all
```

Plain Docker equivalent: `docker build -t pramaan . && docker run --rm --network none pramaan`.

The run takes 2 min 19 s in Docker on a GitHub Actions ubuntu-24.04 runner (tests included), under the 3-minute limit, and needs no network and no API keys. It does two things:

1. **Tests:** runs the 45-test invariant suite (unit, property-based, metamorphic, statistical, adversarial).
2. **Valuation:** values the committed sample universe in `data/sample/` (1,195 bonds, 160 trading days), then:
    - evaluates 100 walk-forward days;
    - runs 4 stress scenarios and 5 out-of-sample seeds fixed in advance;
    - writes:

| Output | Contents |
| --- | --- |
| `out/prices.csv` | Valuation-day yield, clean/dirty/accrued price, duration, DV01, intervals in yield and price, evidence level, ABSTAIN flag and reason |
| `out/components.csv` | How each price was built: risk-free yield, matrix spread, feature adjustment, issuer effect and shrinkage, last trade and age, σ̂, q̂ |
| `out/metrics.json` | Every number quoted in SUBMISSION.md |
| `out/report/index.html` | Offline report: calibration plot, per-group coverage, coverage through the shock, stress and seed tables |
| `out/quarantine.csv` | Every rejected input row, with its reason |
| `out/eval_trades.csv` | Per-trade walk-forward results |

Without Docker (Python ≥ 3.12):

```bash
make install    # pip install --require-hashes --no-deps -r requirements.lock
make local      # tests + full run
```

Other commands:

- `python -m pramaan explain <ISIN>`: shows how one price was built.
- `make bench`: kernel throughput.
- `python -m pramaan run --data <dir>`: runs on your own data (same CSV schema).
- `python -m pramaan run --synthetic <seed>`: runs on a freshly generated market.

## Expected output (measured, clean environment, network disabled)

| Level | Coverage on 3,188 held-out trades (Wilson 95%) | Worst group | Mean width | Same model, Gaussian interval |
| --- | --- | --- | --- | --- |
| 80% | 0.813 (0.799–0.827) | 0.794 | 99 bp | 0.725 |
| 90% | 0.913 (0.903–0.922) | 0.902 | 149 bp | 0.816 |
| 95% | 0.958 (0.950–0.964) | 0.942 | 209 bp | 0.872 |

Point accuracy (MAE): Pramaan 26.9 bp, against 43.0 bp for last trade carried forward and 61.1 bp for matrix only. Interval score at 90%: 190.6 bp vs 194.7 bp for the Gaussian interval. On 5 unseen seeds, 90% coverage is 0.913–0.914. After a +150 bp shock, 20-day miscoverage at 90% is 0.083 (target 0.10).

The run is deterministic: the same inputs give the same run hash (`metrics.json` + `prices.csv`).

## How it works

```
data/*.csv ─► schema (validate, quarantine) ─► risk-free yield of identical cash flows (CCIL NSS curve)
          ─► spread = isotonic rating ladder + tenor bucket + feature ridge + shrunk issuer effect + market move
          ─► precision-combine with the bond's own last trade (variance grows with staleness) ─► σ̂ per bond
          ─► split-conformal per rating×liquidity group, time-decay weights ─► likelihood-ratio weighting (widen-only) ─► ACI
          ─► yield interval ─► price interval (exact, because price is monotone in yield) ─► CSV + HTML
```

| Module (`src/pramaan/`) | Responsibility |
| --- | --- |
| `daycount.py` | SEBI Actual/Actual, 30E/360, Act/365F; business-day adjustment (integer days) |
| `kernel.py` | Schedules, coupons, accrued, dirty/clean, vectorised safeguarded Newton yield, duration; `CashflowBook` gives O(N·K) slices |
| `curve.py` | Nelson–Siegel–Svensson zero curve; risk-free yield on the same cash flows |
| `synth.py` | Seeded market with hidden truth, shocks, hidden-distress selection, dirty rows |
| `schema.py` | Input validation and quarantine |
| `model.py` | Isotonic matrix, empirical-Bayes issuer shrinkage, noise/staleness fit, precision combination |
| `calib.py` | Split and Mondrian conformal, weighted conformal, ESS, ACI, interval score, logistic propensity |
| `pipeline.py` | Causal walk-forward engine and valuation table |
| `metrics.py`, `report.py`, `cli.py` | Summary statistics, HTML report, command line |

Design, math and claim tiers: [`docs/DESIGN.md`](docs/DESIGN.md). Requirement-to-evidence map: [`docs/TRACEABILITY.md`](docs/TRACEABILITY.md). AI usage: [`docs/AI_AUDIT_LOG.md`](docs/AI_AUDIT_LOG.md).

## Input data (schema)

| File | Columns |
| --- | --- |
| `bonds.csv` | isin, issuer, sector, issue_date, maturity, coupon (decimal), freq (1/2/4/12), daycount (`SEBI_ACT_ACT`, `30E_360`, `ACT_365F`), issue_size_cr, secured |
| `trades.csv` | date, isin, yield (decimal), clean_price, size_cr |
| `ratings.csv` | issuer, date, rating (AAA…BBB+); the first row per issuer is its initial rating |
| `curve.csv` | date, b0, b1, b2, b3, t1, t2 (CCIL NSS parameters, %) |
| `_truth/truth.csv.gz` | Synthetic only, never read by the model: true_yield, cf_trade_yield |

The sample data is synthetic (seed 7). Its curve starts from the CCIL NSS parameters published for 3 Dec 2026; re-check them on [ccilindia.com](https://www.ccilindia.com/en/zcyc-parameters).

## Conventions and assumptions (stated, configurable)

- **Day count:** SEBI Actual/Actual (CIR/IMD/DF-1/122/2016). The denominator is 366 when the one-year period ending on the coupon date contains 29 Feb.
- **Dates:** accrual uses scheduled dates (CIR/2025/72); payments move to the next business day, maturity to the previous one.
- **Yield basis:** annual-compounding XIRR on Act/365 to scheduled dates.
- **Trade screen:** trades below ₹5 cr and exact duplicates are quarantined. A trade is an outlier when |trade − model| > max(150 bp, 8σ̂), AMFI-style.
- **Parameters:** `configs/default.toml` holds every parameter (levels, windows, γ, ESS floor, seeds).

## Reproducibility

- **Dependencies:** every wheel is pinned with sha256 hashes in `requirements.lock` (`pip install --require-hashes`).
- **Determinism:** one thread for BLAS, `PYTHONHASHSEED=0`, and all randomness from `numpy.random.SeedSequence`.
- **Network:** the container runs with `--network none`.
- **Base image:** pin it by digest with `make pin-image`, which needs Docker Hub access.
- **CI:** `.github/workflows/ci.yml` runs the tests, the full pipeline and the Docker build.

## Limitations (honest)

- **Never-traded bonds:** coverage on them (Tier B) assumes trading depends only on observed features. Under strong hidden distress it degrades; see the stress table.
- **Shocks:** coverage dips for a few days right after a shock (20-day miscoverage 0.083 at 90%); ACI guarantees only the long-run average, not each day.
- **Conservatism:** time-decay weights make intervals slightly conservative in calm markets (0.913 at 90%).
- **Out of scope:** callable/putable yield-to-worst, floating-rate notes and PTC waterfalls. The kernel accepts any dated cash-flow list, which is the extension path.
