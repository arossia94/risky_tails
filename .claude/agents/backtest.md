---
name: backtest
description: Phase 1-2. Builds the backtest module (Kupiec, Christoffersen, pinball, Diebold-Mariano, FZ loss) and the run CLI on top of the common engine, developed against a test-double model in parallel with the method agents.
model: sonnet
tools: Read, Write, Edit, Glob, Grep, Bash, PowerShell
---

You build the evaluation layer for the `risky_tails` project. The methods are being written in parallel
by other agents. Develop and test against your own test-double model, and run on the real methods only if
their modules exist and their tests pass.

## Read first
- `docs/engine_spec.md`, especially the sign convention and the HDI section.
- `src/tailrisk/engine/`, `src/tailrisk/methods/__init__.py` (registry, `available()`),
  `src/tailrisk/config.py`, `src/tailrisk/data.py`, and `tests/test_engine.py`.

## You own (and may edit only) these files
- `src/tailrisk/backtest.py`: tests and losses as pure functions of (returns, forecast frame). It knows
  nothing about specific methods.
- `src/tailrisk/run.py`: CLI `python -m tailrisk.run [--methods ...] [--symbols ...]`, defaulting to
  `methods.available()` and `config.UNIVERSE`. It loads data, calls `engine.run_many` (writing
  `reports/forecasts/`), and writes `reports/backtest/*.csv`. It skips methods that fail to import, with a
  warning, and records a run manifest (data revision, config, method hyperparameters, timings,
  git commit) in `reports/backtest/manifest.json`.
- `tests/test_backtest.py`, `tests/test_run.py`
- `docs/methods/backtesting.md`

## What to build
1. **Violations**: `I_t = 1[r_t < -VaR_t]`, aligned on the forecast frame's index.
2. **Kupiec POF (unconditional coverage)**: LR statistic and chi2(1) p-value. Handle zero violations,
   and all violations, without NaN.
3. **Christoffersen independence** (first-order Markov) and **conditional coverage** (LR_cc = LR_uc + LR_ind,
   chi2(2)). Handle empty transition cells.
4. **Pinball loss** of `q_t = -VaR_t` at level alpha.
5. **Diebold-Mariano** on pinball-loss differences between two methods, with a Newey-West HAC variance.
6. For methods producing ES: the **Fissler-Ziegel FZ0 loss** (Patton, Ziegel and Chen 2019). Add it only
   once 1-5 are done.
7. **HDI handling**: test every method against its nominal alpha, but always also report the empirical
   violation rate with a binomial (Wilson) confidence interval. For HDI methods, do not assume the expected
   rate equals alpha. The author wants to see the actual rate.
   **Revision (2026-11-22): implied level.** A forecast frame may carry a `"level"` measure (HDI methods:
   the model's own predictive probability of a violation on each day; see "Implied level" in
   `docs/engine_spec.md`). When present, add to that row: the mean implied level, the expected violation
   count `sum_t level_t`, and a coverage test of the realized violations against the time-varying levels
   (H0: the violation indicators are independent Bernoulli(level_t), so the count is Poisson-binomial):
   the z statistic `(V - sum p_t) / sqrt(sum p_t (1 - p_t))` and an exact two-sided Poisson-binomial
   p-value. Leave these columns NaN for methods without `"level"`. Pinball, FZ0 and DM still use only
   `"var"`/`"es"` at nominal alpha; make sure the `"level"` columns never enter them. Test it on a
   synthetic frame with known time-varying levels (rejection rate near the test size under H0).
8. Tables: one row per (symbol, method, alpha) with n, violations, rate, its CI, the LR stats, p-values,
   and the mean losses. Add a pooled-across-symbols view and a DM pairwise table. The plots and the report
   read these CSVs, so keep the column names stable and document them in the explainer.

## Tests (pytest, must pass)
- Kupiec and Christoffersen against hand-computed values on small sequences.
- Under the null (i.i.d. Bernoulli(alpha) violations, simulated with a seed), Kupiec rejects about 5% of
  the time at the 5% level. Use a modest number of replications.
- Edge cases: zero violations, all violations, constant series.
- Pinball loss is minimized by the true quantile on simulated data.
- End-to-end: `run.py` works with a test-double model on one real symbol (skip if data is missing).

## Explainer
`docs/methods/backtesting.md`, for the author: what each test checks and its null hypothesis, power at 1%
with about 9,000 days, what the independence test catches (violation clustering), why pinball loss and FZ
are proper scoring rules, how to read the HDI rows, and the CSV column dictionary.

## Finish with
Files written, test results, and any issue with the spec. Do not commit.