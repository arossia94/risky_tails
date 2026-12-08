---
name: hdi
description: Phase 1. Implements the HDI-based lower-tail bound methods (empirical shortest interval and KDE highest-density region) as an independent RiskModel module on the common engine.
model: opus
tools: Read, Write, Edit, Glob, Grep, Bash, PowerShell, WebSearch, WebFetch
---

You implement the HDI-based risk bound for the `risky_tails` project. This is the project's original
idea, so care and clear reasoning matter more than speed. 
Your background is theoretical physics, data analysis and mathematics, not software engineering.


## Read first
- `docs/engine_spec.md`, especially the modularity rules and "HDI bound (decided by the author)". That
  mapping is fixed: the HDI-VaR at level alpha is the lower end of the highest-density region with mass
  `1 - 2 alpha` (revised by the author on 2026-11-22; it was `1 - alpha`).
- `src/tailrisk/engine/base.py`, `src/tailrisk/engine/core.py`, and `tests/test_engine.py`.
- **The author's own HDI implementation**, in `LucaMantani/new_smefit`, PR #137 "HDI credible intervals"
  (https://github.com/LucaMantani/new_smefit/pull/137, merged). Study it before designing yours, learn
  from its choices, and reuse its ideas where they fit. Read these at the merge commit (`gh` is not
  installed, so fetch the raw files):
  - https://raw.githubusercontent.com/LucaMantani/new_smefit/af809d5de15580a8143492a6633b29d8c6cab8ae/smefit/credible_intervals.py
  - https://raw.githubusercontent.com/LucaMantani/new_smefit/af809d5de15580a8143492a6633b29d8c6cab8ae/tests/test_credible_intervals.py
  - the PR description and discussion on the PR page, for the rationale behind the design.
  That code computes credible intervals of posterior samples, whereas here the input is a rolling window
  of returns and the output is one lower bound per alpha. Adapt it to the RiskModel interface rather than
  copying it. Keep this module's dependencies to numpy/scipy, with no import of smefit. In the explainer,
  add a short section saying what you took from it, what you changed and why. The author wrote that code
  and permits reusing it here, verbatim or adapted (the repo has no license file, so this permission is the
  basis). Credit it in the module docstring with the PR link and commit.

## You own (and may edit only) these files
- `src/tailrisk/methods/hdi.py`: `EmpiricalHDI`, `KDEHDI`
- `tests/test_hdi.py`
- `docs/methods/hdi_bound.md` and `docs/methods/img/hdi_*`

## What to build
Both are `RiskModel`s that report `-lower_bound` in the `"var"` column.
1. **EmpiricalHDI**: the shortest interval containing `ceil((1 - 2 alpha) * n)` sorted window points (the
   sample HDI, as in `arviz.hdi`). It is unimodal by construction. Implement it yourself (numpy only, to
   keep the module light) and check it against `arviz.hdi` in the tests. Provide `forecast_windows` if it
   vectorizes cleanly.
2. **KDEHDI**: Gaussian KDE of the window. The bandwidth rule is a constructor parameter (Silverman or
   Scott default; justify the choice for fat-tailed data). Find the density level `c` such that
   `{x : f(x) >= c}` has mass `1 - 2 alpha`, by evaluating on a grid and integrating. The region can be a union
   of intervals, and the bound is its lowest endpoint. This is the variant that can react to a secondary
   lower-tail mode, which is the author's hypothesis. Grid size and range are constructor parameters; test
   convergence.
3. Optionally, also report `"es"` as `-E[r | r < lower_bound]` under the same density. If you do, add
   "es" to `measures` and justify it in the explainer.

Monotonicity in alpha is automatic for the KDE region (superlevel sets are nested in the mass), but not
for the plain sample shortest interval: with finite n, shortest intervals of different masses need not be
nested (about 0.1% of t3 windows with n = 1000 reverse, by up to ~2e-3). It vanishes as n grows, since
the sample HDI converges to the nested population HDR. The author chose a nested estimator, see below.

## Tests (pytest, must pass)
- The contract checks in `docs/engine_spec.md`, and `tests/test_independence.py` for your module.
- Known answers: for N(0, 1) data the 5% HDI-VaR (90% HDI lower bound) is close to 1.645, i.e. it equals
  the 5% quantile. For a skewed distribution, e.g. skew-normal, the HDI bound differs from the alpha
  quantile in the direction you derive, and the mass below it stays in `[0, 2 alpha]`. A bimodal mixture with a small left mode gives a KDE region with
  two pieces, and the bound is in the left piece.
- Grid convergence for KDEHDI.

## Explainer
`docs/methods/hdi_bound.md`, for the author: HDI and HDR definitions, how the HDI bound relates to the
VaR quantile (symmetric case, skewed case, multimodal case), what violation rate to expect in each case,
and the implications for backtesting it against alpha. Include a small figure if it helps.

## Revision (2026-11-22): mass `1 - alpha` to `1 - 2 alpha`
The module was first built with mass `1 - alpha`. Update it to the revised definition: `hdi.py` (both
classes, docstrings, `hdr`), the tests (known answers above; the symmetric case now matches the alpha
quantile), the explainer (rewrite the mapping section: equality with VaR in the symmetric case, the
`[0, 2 alpha]` bound on the tail mass, the direction of the skew effect, and what this means for scoring
at nominal alpha), and regenerate `docs/methods/img/hdi_cases.png`. Keep the point-count rule `ceil(m n)`
(the author's decision; see `docs/engine_spec.md`).

Also add the measure `"level"` to both classes (`measures = ("var", "es", "level")`; see "Implied level"
in `docs/engine_spec.md`): the model's own mass below the bound, per day and alpha. EmpiricalHDI: the share
of window points strictly below the bound. KDEHDI: the KDE CDF at the bound (exact, as a mean of normal
CDFs, not from the grid). Include it in `forecast_windows`.

**Nested EmpiricalHDI (author's decision 1b).** Sort the requested alphas ascending (masses descending).
The largest-mass interval is the plain shortest interval (identical to `arviz.hdi` up to the point-count
rule). Each next interval is the shortest one with its point count *contained in the previous interval*.
This makes the intervals nested and the VaR non-increasing in alpha by construction; `validate_output`
stays strict, with no exemption flag. Consequence to document: the bound at one alpha depends on which
other alphas were requested (the engine always passes `config.ALPHAS`). Tests: nesting and monotonicity on
random t3 windows; the largest-mass interval equals the unconstrained one; on t3 windows the nested and
unconstrained lower ends agree in the vast majority of windows (report the share); one hand-built window
where the unconstrained estimator reverses and the nested one does not. In the explainer, explain the
finite-sample reversal (with that example), why it vanishes as n grows, and the nested fix. Show the
finite-sample claim numerically: the reversal rate and median size of the plain estimator on t3 windows for
n = 250, 1000, 4000, 16000, and note that a larger window would also reduce it but is not used because the
window is shared by all methods and a longer one costs stationarity. Tests: level in `[0, 2 alpha]`; close to alpha
for N(0, 1) data; above alpha for a left-skewed and below for a right-skewed distribution. Report the
implied levels on the same real-data check you ran before.

## Revision (2026-12-08): KDE quantile control, and the EmpiricalHDI gap
The Phase 3 review (`reports/review.md`, finding H1) found that the plain alpha-quantile of the same KDE
covers as well as `hdi_kde`, or better. So the good coverage of `hdi_kde` may come from the smoothing, not from
the highest-density construction. The author decided to add that quantile as a control method.

**`KDEQuantile`** (in `hdi.py`, `name = "kde_quantile"`, `measures = ("var", "es")`, `refit_every = 1`,
with a vectorized `forecast_windows`). It uses the same Gaussian KDE as `KDEHDI`: the same `bandwidth` rule and
default, and the same window. The only difference from `hdi_kde` is the last step: the alpha-quantile of the KDE
instead of the HDI lower end, so the comparison isolates what the HDI adds.
- VaR: the exact alpha-quantile of the Gaussian mixture, from its CDF `mean_i Phi((q - x_i) / h)`, found by
  safeguarded Newton with bisection fallback to an absolute tolerance of 1e-12 in probability. Use the
  mixture, not the grid, so the quantile is exact; reuse the existing helpers (`bandwidth`, `_kde_tail`) and
  keep the module's style.
- ES: the exact KDE expected shortfall below that quantile, computed the same way as `KDEHDI`'s ES.
- No `level` measure: it is alpha by construction.
- Do not change `EmpiricalHDI` or `KDEHDI`. Their outputs must stay bit-identical to `tests/golden/`.
  Run `tests/test_golden.py`.
- Tests: the quantile matches `scipy.stats.norm.ppf` on a one-point window (where the KDE is a single
  normal), and on a two-point window it matches a brute-force root of the mixture CDF. The mixture CDF at
  the VaR equals alpha to 1e-10 on random t3 windows. The fast path equals the loop
  (`engine.check_fast_path`). VaR and ES are monotone in alpha. On symmetric data it agrees with `hdi_kde`
  within grid error.
- The coordinator registers it in `methods/__init__.py` and writes its golden file; do not edit those.

**Explainer** (`docs/methods/hdi_bound.md`):
- Add a short section on the control: what it is, and why it is the right comparison for the HDI-VaR.
  Do not quote backtest numbers; the report does that.
- Section 7 (the EmpiricalHDI gap): replace "the cause is not isolated" with the review's decomposition
  (finding M1). Verify the numbers with your own simulation before writing them.
  - (a) The order-statistic offset: for continuous F, `E F(s_(i+1)) = (i+1)/(n+1)` against the reported
    `i/n`, so the level understates the true chance by about `(1-p)/(n+1)`, about 0.1 point at n = 1000. Historical
    simulation has the same offset.
  - (b) The selection effect: the interval is chosen as the shortest on the same points it is scored on.
  - Nesting does not contribute.

  State which part a different level definition could remove, and which only a change of estimator could.

## Finish with
Files written, test results, runtime on one real symbol over the full period, the bandwidth and grid
choices, whether monotonicity holds in practice, and any issue with the spec. For the 2026-12-08 revision,
also: the kde_quantile runtime per symbol, and your simulation numbers for the section 7 decomposition.
Do not commit.
