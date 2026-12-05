# Requirement → evidence map

Every requirement in the challenge PDF, with where to verify it.

| PDF requirement | Where it is satisfied | How to verify |
| --- | --- | --- |
| Repo schema: README.md, SUBMISSION.md, Dockerfile/lockfile, src/, tests/ | Repo root | `ls` |
| One-command run, end to end on sample data, < 3 min | `Makefile` `run` target, `Dockerfile`, `scripts/entrypoint.sh`, `data/sample/` | `make run` (139 s measured in the CI Docker run, tests included) |
| Strict dependency pinning | `requirements.lock` (sha256 hashes), `pyproject.toml` (exact versions); base image pinned via `make pin-image` | `pip install --require-hashes --no-deps -r requirements.lock` |
| Invariant test suites | `tests/` (45 tests): see the table below | `make test` |
| No hardcoding; out-of-sample data, stress workloads | Model fits only on input data; `configs/default.toml` seeds 1000–1004; 4 stress scenarios; `--synthetic SEED`, `--data DIR` | "Out-of-sample seeds" and "Stress scenarios" in `out/report/index.html` |
| Point estimates + rigorous confidence metrics | `pipeline.py`, `calib.py`; `out/prices.csv` intervals at 50/80/90/95 | `out/metrics.json`, calibration plot |
| SUBMISSION.md: 8 sections, ≤ 800 words | `SUBMISSION.md` | `wc -w SUBMISSION.md` |
| AI assistance audit with a real flaw | SUBMISSION §8, `docs/AI_AUDIT_LOG.md` | Read |
| Latency/throughput, calibration curves, risk metrics | `pramaan bench`, report figures, `metrics.json` | `make bench` |

## Invariant tests

| ID | Invariant | Test |
| --- | --- | --- |
| K1 | Price strictly decreasing in yield; duration > 0 | `test_kernel.py::test_K1_*` (Hypothesis) |
| K2 | Yield ↔ price round trip within 1e-10 | `test_K2_*` |
| K3 | Dirty = clean + accrued; accrued = 0 on a coupon date | `test_K3_*` |
| K4 | SEBI Act/Act golden case (₹44,754.10); a holiday moves payment, not accrual; 30E/360; schedules | `test_K4_*` |
| K5 | Solver: deep discount, zero coupon, 1 day to maturity, out-of-range input raises | `test_K5_*` |
| — | Vectorised `CashflowBook` matches the scalar kernel exactly | `test_cashflow_book_matches_scalar_path` |
| S1 | Spread never compresses as rating worsens, at every tenor | `test_model_calib.py::test_S1_*` |
| S2 | Shrinkage factor in [0,1]; issuer effect between 0 and the raw mean | `test_S2_*` |
| S3 | No look-ahead: rewriting future trades leaves past predictions bit-identical | `test_pipeline.py::test_S3_*` |
| C1 | Intervals nested (50 ⊆ 80 ⊆ 90 ⊆ 95) and contain the point | `test_C1_*` |
| C2 | No NaN; every output finite or ABSTAIN with a reason | `test_C2_*` |
| C3 | Width never shrinks with staleness | `test_C3_*` |
| C4 | Price interval = monotone image of the yield interval | `test_C4_*` |
| C5 | Selection weighting only widens | `test_C5_*` |
| C6/C7 | Split-conformal coverage inside the Beta band and not lazily wide; held-out coverage near nominal | `test_C6_C7_*`, `test_C6_held_out_*` |
| C8 | Time-decay weights keep coverage ≥ 1−α under exchangeability and react faster to a regime shift | `test_time_decay_*` |
| D1 | Byte-identical outputs for identical inputs | `test_D1_*` |
| D2 | Input row-order invariance | `test_D2_*` |
| D3 | +25 bp translation equivariance; widths unchanged | `test_D3_*` |
| A* | Malformed, duplicate, sub-lot, fat-finger, unknown and unrated inputs are quarantined or abstained, never crash | `test_schema_adversarial.py`, `test_fat_finger_*` |
| P | 100k bonds priced and solved within budget | `test_performance.py` |
