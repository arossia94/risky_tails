# Independent review

> **Follow-up (2026-12-08).** This is a snapshot. The findings were addressed in the commits after `387a934`
> (see the git log), and the backtest is being rerun with the corrected data, so the numbers quoted below
> refer to the tables of `c454c23`, not to the current ones.

Reviewer: independent statistical audit (did not write the code). Code audited at commit `387a934`
(`src/` identical to `d7cc63d`, where the full backtest ran, and to `c454c23`, which committed the tables
audited here). Outputs audited: `reports/forecasts/*/*.parquet`
(140 files) and `reports/backtest/*.csv`.

All check scripts are in `reports/review_checks/` and their saved output is in `reports/review_checks/out/`.
Run any of them with `.venv\Scripts\python reports/review_checks/<script>.py`. They load prices straight from
the raw parquet files (`_common.py`), not through `tailrisk.data`, and rescore the stored forecasts with their
own code.

# Pass 1: statistical audit

## Verdict in brief

- **Mechanics are correct.** The engine is aligned with no lookahead, including the growing CNN window. The
  scores compare `r_t` with the forecast for day t. Every closed form and test statistic that I recomputed
  agrees with the tables, and the sign convention is the same everywhere. All 420 `by_symbol.csv` rows rebuild
  exactly from the stored forecasts.
- **What needs care is interpretation.** Four headline results are real, but each has a cause the obvious
  reading gets wrong:
  - hdi_kde's coverage comes from KDE smoothing, not from the HDR.
  - hdi_empirical's excess violations come from a built-in finite-sample bias, now isolated.
  - qcnn's pinball lead is not significant after multiplicity, comes from one episode (2007-2012), and is
    confounded with history length.
  - Much of hdi_empirical's implied-level rejection (about half or more of `level_z`) would occur even on
    i.i.d. data.
- **Data:** the five DAX names have 82-116 forward-filled exchange-holiday rows each, 0.6-1.0% of their
  scored days. The effect is small.

## Ranked findings

Severity: **High** means a likely wrong conclusion in the report if not handled. **Medium** means a
measurable bias or a documentation over-claim. **Low** means hygiene or robustness with negligible effect on
the current numbers.

### H1. hdi_kde's "best coverage" comes from KDE smoothing, not from the highest-density region (High)

**Claim checked.** hdi_kde passes Kupiec on 11, 15 and 18 of 20 symbols at 1%, 2.5% and 5%, more than any other
method. Pooled rates are 1.19%, 2.73% and 5.13%. This is correct (`check_results.txt`, section 1).

**Evidence that the HDR is not the cause.** I took the *plain alpha-quantile* of the same Gaussian KDE (same
Silverman bandwidth, same window, no HDR) on all 190,368 symbol-days (`check_kde_real.py`,
`out/check_kde_real.txt`, `out/kde_quantile_vs_hdi.csv`). Its coverage is as good or better:

| alpha | KDE alpha-quantile: rate, Kupiec passes | hdi_kde | historical |
|---|---|---|---|
| 1% | 1.199%, 14/20 | 1.188%, 11/20 | 1.297%, 4/20 |
| 2.5% | 2.695%, 17/20 | 2.730%, 15/20 | 2.842%, 10/20 |
| 5% | 5.024%, 19/20 | 5.127%, 18/20 | 5.278%, 15/20 |

**Mechanism.** The Gaussian KDE has variance `s^2 + h^2` and fatter tails than the sample, so its lower
quantiles sit further out than the empirical ones. On i.i.d. data this makes it *conservative* by
construction for near-normal data (`check_hdi_bias.txt`). On N(0,1) windows of n = 1000, the true
violation chance of hdi_kde is 0.90 / 2.29 / 4.65%, and that of the plain KDE quantile is 0.89 / 2.27 /
4.64%. On t3 windows the two are close to neutral (hdi_kde 0.96 / 2.48 / 4.89%). On the real windows the
KDE bound sits further out than historical: the pooled mean 1% VaR is 0.0504 against 0.0479. This
conservatism happens to offset the under-coverage that every i.i.d. 1000-day window suffers from
volatility clustering. Historical simulation is about +0.2 points above alpha from clustering, beyond its
+0.09 i.i.d. offset. The good coverage is two biases cancelling. It is not evidence that the bound picks up
lower-tail modes. The HDR adds nothing to coverage: the HDI bound lies below the KDE quantile on 57% of days
at 1% and above it on 55% of days at 2.5% and 5%, with near-identical mean VaR.

**Failure scenario.** The report writes "the KDE HDI bound has the best coverage, which supports the hypothesis
that it captures lower-tail modes". The comparison above shows a KDE estimator with no HDR does at least as
well. The conclusion would be wrong, and it is the project's central hypothesis.

**Recommendation.** State the mechanism. If the hypothesis is to be tested, compare hdi_kde with the KDE
alpha-quantile, which is the right control: same smoothing, no HDR. Do not compare it with historical
simulation. Section 9 of `hdi_bound.md` already proposes a null for the detached tail pieces. This control
belongs with it.

### H2. qcnn's lowest pooled pinball is not established statistically, and comes from one episode (High)

**Claim checked.** qcnn has the lowest pooled pinball at every alpha. This is correct, and it also holds
scale-free: per-symbol pinball divided by historical's, averaged, is 0.969 / 0.967 / 0.975. qcnn has the lowest
pinball on 13, 14 and 14 of 20 symbols (`check_results.txt`, section 5).

**But:**
1. **Pooled DM is not significant after multiplicity.** Against each 1000-day method, the pooled DM p-values
   are 0.07-0.28 at 1%, 0.04-0.10 at 2.5% and 0.02-0.10 at 5%. There are 63 pooled DM tests. After a Holm
   correction no qcnn comparison survives except the one against qcnn_w1000 (Holm p 0.08 / 0.04 / 0.03).
   Per symbol, qcnn is significantly better on 4-7 of 20 symbols and significantly worse on 0-1
   (`check_results.txt`, sections 3-4).
2. **The edge comes from 2007-2012.** The mean pinball difference, qcnn minus other, in units of 1e-5, by
   sub-period (negative means qcnn is better):

   | vs historical | 1984-94 | 1995-2006 | 2007-12 | 2013-19 | 2020-26 |
   |---|---|---|---|---|---|
   | alpha 1% | +0.36 | +3.66 | **-19.83** | +0.62 | +0.62 |
   | alpha 5% | +1.00 | +3.65 | **-39.42** | -0.05 | -0.87 |

   Outside the global financial crisis, qcnn is worse than or level with historical simulation. In
   1995-2006 it is worse than every method I compared: historical, student_t, hdi_kde and qcnn_w1000
   (section 6). A plausible reason is history: in 2008 qcnn's
   2500-day window still contains 1998-2002, while the 1000-day windows hold only the calm 2004-2007.
   That is the history confound, not the network.
3. **History and single seed.** See M2 and M3. qcnn sees up to 2.5 times the history of every other
   method, and qcnn_w1000 is the worst method on pinball at every alpha (ranked 7 of 7).

**Failure scenario.** The report says "the quantile CNN is the most accurate VaR forecaster". The evidence
supports something narrower: "with 2.5 times the history, it scored better mainly during 2007-2012, and the
pooled difference is not significant once the 63 pooled comparisons are accounted for".

**Recommendation.** Report the pooled DM p-values with a stated multiplicity correction and the
sub-period table. Say that qcnn sees more history in the same sentence as any ranking claim.

### M1. The EmpiricalHDI gap between level and true violation chance: cause isolated (Medium; resolves an open point)

`hdi_bound.md` section 7 reports that on i.i.d. data EmpiricalHDI violates 0.2-0.4 points more often than its
level, with the cause "not isolated". I isolated it with 6,000 i.i.d. windows of n = 1000
(`check_hdi_bias.py`, `out/check_hdi_bias.txt`). The gap is the sum of two parts:

| | normal, 1% / 2.5% / 5% | t3, 1% / 2.5% / 5% |
|---|---|---|
| (a) order-statistic offset | +0.099 / +0.097 / +0.095 | the same |
| (b) selection effect of the argmin | +0.120 / +0.185 / +0.263 | +0.096 / +0.152 / +0.204 |
| total (true - level) | +0.22 / +0.28 / +0.36 | +0.20 / +0.25 / +0.30 |

- **(a) The order-statistic offset.** The level counts the `i` points strictly *below* the bound `s_(i+1)`
  and divides by n. For a new draw, `E F(s_(i+1)) = (i+1)/(n+1)`. So the level understates the true chance by
  `(1 - p)/(n+1)`, about 0.1 points at n = 1000, even when i is fixed in advance. The control row
  "fixed i = a n" shows a selection term of zero (within ±0.01) and this offset alone. Historical
  simulation has the same +0.09 points (type-7 interpolation sits near order statistic `alpha n + 1`).
- **(b) The selection effect.** The start i is the argmin of the width on the *same* points. Intervals
  that look short are ones whose lower end happens to sit high relative to F, a winner's curse. The start
  wanders by 3-10 positions (sd), and the effect grows with alpha.
- **What does not contribute.** Nesting: the nested and plain estimators agree to within 0.004 points on
  average.
  arviz's count `floor(mn)+1` lowers level and truth together and leaves the gap unchanged.

**Consequence for the tables** (`check_level_budget.py`). Pooled over the 190,368 days, a built-in gap of this
size produces level-test excess violations of 370-420 / 480-540 / 570-680 at 1% / 2.5% / 5%. That is
`level_z` of about 8-10 / 7-8 / 6-7 *with no model failure at all*, against the observed 18.5 / 14.3 / 10.4.
Roughly half to two thirds of hdi_empirical's level-test rejection is the estimator's own bias. The rest is
volatility clustering. hdi_empirical's excess over historical at nominal alpha (+0.16 / +0.22 / +0.32 points)
is about the size of the i.i.d. excess (+0.10 to +0.13 / +0.16 to +0.21 / +0.23 to +0.25). So the
over-violation of hdi_empirical (5.60% at 5%) is real and mostly a finite-sample property of the sample HDI.
It is not a sign of asymmetry or modes in the data.

For hdi_kde the i.i.d. gap is negative for normal data, and between -0.09 and +0.08 points for t3. Its
level-test rejection (z = 10.9 / 6.2 / 1.4) is therefore mostly clustering.

**Failure scenario.** The report reads `level_p = 5e-68` for hdi_empirical as "its predictive distribution is
badly wrong in the tail". About half of that z-score would appear on perfectly i.i.d. data.

**Recommendation.** Update section 7 with this decomposition. Either report `(i+1)/(n+1)` as the level, which
removes part (a), or state the offset. Say that part (b) cannot be removed without changing the estimator.

### M2. qcnn against qcnn_w1000 changes at least four things, not one (Medium; confirms an open point)

From `qcnn.py::_fit`, a 2500-day fit differs from a 1000-day fit in four ways:
1. history, 2500 days against 1000;
2. gradient steps per epoch, 15 against 6, with the same epoch cap and patience in epochs;
3. the early-stopping validation block, 500 days against 200, which gives a less noisy stopping rule;
4. the standardization statistics, from 2000 days against 800.

Their first 250 forecasts per symbol are identical (verified, `check_alignment.txt`, F). The large gap between
them (pooled DM p < 0.002 at every alpha) cannot be attributed to "more history" alone.

**Failure scenario.** The report says "history explains the difference". It could just as well be
optimization budget (2.5 times the steps) or the stopping rule.

**Recommendation.** Either describe the comparison as "longer training set and everything that comes with
it", or add an ablation: qcnn_w1000 with `max_epochs` and `patience` scaled by 2.5 so that the step count
matches.

### M3. The CNN results come from one seed (Medium; confirms an open point)

**Evidence.** `check_qcnn_seeds.py` and `out/check_qcnn_seeds.txt`, with `out/qcnn_seeds.csv`. I re-ran
qcnn over the full period on IBM, KO and QQQ with two other engine seeds. Pinball is in units of 1e-4 at
1% / 2.5% / 5%, and the rate is the 5% violation rate:

| symbol | stored seed | seed+1 | seed+2 | historical | 5% rate, three seeds |
|---|---|---|---|---|---|
| IBM | 7.05 / 12.82 / 19.89 | 7.07 / 12.92 / 20.17 | 7.12 / 12.98 / 19.94 | 7.32 / 13.23 / 20.36 | 6.70 / 6.64 / 6.24% |
| KO | 5.51 / 10.18 / 15.96 | 5.65 / **10.39 / 16.32** | 5.56 / 10.28 / **16.18** | 5.67 / 10.34 / 16.17 | 5.79 / 6.12 / 5.88% |
| QQQ | 5.37 / 10.49 / 17.23 | 5.12 / 9.81 / 16.08 | 5.36 / 10.39 / 16.81 | 5.74 / 11.10 / 17.74 | 5.58 / 5.57 / 5.52% |

- The seed-to-seed spread in pinball is 1-7% relative. That is the same size as qcnn's average edge over
  historical simulation, 2.5-3.3% scale-free (H2).
- On KO the sign of the comparison with historical flips with the seed at 2.5% and 5% (bold: worse than
  historical).
- The project seed happens to be the best of the three on IBM and KO and the worst on QQQ, so there is no
  sign of a systematically lucky seed.
- Violation rates move by up to 0.46 points at 5% (IBM), 0.44 at 2.5% (KO) and 0.22 at 1% (QQQ).
- The over-violation itself (5.5-6.7% at 5%) is stable across seeds.

**Failure scenario.** A per-symbol statement such as "qcnn beats historical simulation on KO" is
seed-dependent. A pooled ranking with p of about 0.1 (H2) cannot be separated from seed noise without more
seeds.

**Recommendation.** Report the seed spread from this check, or run 3-5 seeds for the CNN rows and report the
mean and range. At minimum, add the caveat next to every CNN number.

### M4. Multiple testing: what would be over-read (Medium)

There are 420 Kupiec tests in `by_symbol.csv`. 282 reject at 5%, and 156 still reject after Holm. There are
63 pooled DM tests and 1,260 per-symbol ones. What a reader can over-read:

- **"Passes Kupiec on k of 20" is not "k symbols are calibrated".** With n = 10,814 at 1%, a true rate of 1.2%
  passes half the time, and 1.3% passes 17% of the time (`check_results.txt`, section 1). hdi_kde's per-symbol
  1% rates are 0.98-1.38 times alpha (median 1.21). Its 11/20 passes fit *every* symbol being about 20% over.
  The pooled 1% interval [1.14%, 1.24%] excludes 1%.
- **Pooled p-values** (Kupiec, level, Christoffersen) assume independence across symbols. Crashes are shared,
  so these are descriptive only. The docs say so, and the report must too. One example: hdi_kde 5%
  `level_p = 0.15` is not evidence of calibration.
- **DM "wins" per symbol** (section 4). Out of 20 symbols, about 0.5 one-sided false "better" results are
  expected per pair. qcnn's 4-7 per pair is above that, but each is weak.
- **FZ0 has no significance test** in the tables. Only means are reported. My DM on pooled FZ0
  (`check_results.txt`, section 7) shows that the Gaussian is significantly worse than every other ES
  method at every alpha. historical is significantly better than hdi_empirical, and hdi_kde is better than
  hdi_empirical at 2.5% and 5%. Other FZ0 gaps are not significant. Do not rank ES methods on FZ0 means
  alone.

**Recommendation.** For headline claims use the pooled rates with their CIs, the DM tests with an explicit
correction (Holm over the 63 pooled tests is easy to report), and the sub-period stability table. Treat
pass counts as descriptive.

### M5. The "exact" Poisson-binomial level test under a data-driven p_t (Low-Medium: a documentation over-claim; the approximation is good)

**The theory point is right.** `p_t` is F_{t-1}-measurable and depends on past violations, so the joint law of
the `I_t` does not factorize. The Poisson-binomial law holds only conditionally on a *fixed* level path. What
holds in general is the martingale `sum (I_t - p_t)` with predictable variance `sum p_t (1 - p_t)`.

**How good is the approximation here.** I simulated the martingale null exactly with a self-referential
process (`check_level_test_null.py`, `out/check_level_test_null.txt`). Each day, tomorrow's return is drawn
from the model's *own* predictive distribution: a uniformly drawn window point for EmpiricalHDI, and a window
point plus `h N(0,1)` for KDEHDI. So `P(I_t = 1 | F_{t-1}) = level_t` exactly, and `level_t` feeds back on the
past violations through the window. The control is the same level path with independent `Bernoulli(level_t)`
draws, where the Poisson-binomial law is exact.

| null simulated (alpha 1% / 2.5% / 5%) | rejection rate of a 5% test | same, control | rejection rate of a 1% test | sd of `level_z` |
|---|---|---|---|---|
| EmpiricalHDI, 600 reps, T = 9000 | 5.0 / 5.3 / 5.2% | 3.5 / 5.2 / 4.3% | 1.0 / 0.8 / 1.0% | 1.05 / 1.02 / 1.02 |
| KDEHDI, 300 reps, T = 4000 | 6.7 / 7.3 / 5.7% | 4.0 / 5.0 / 6.0% | 1.7 / 1.7 / 0.3% | 1.05 / 1.08 / 1.02 |

The Monte Carlo standard error is 0.9 points (600 reps) or 1.3 points (300 reps) at 5%. The KS tests of
uniformity give p = 0.39-0.84 (EmpiricalHDI) and 0.10-0.61 (KDEHDI).

**Reading.**
- The p-value is close to nominal under the martingale null. It is slightly *less* conservative than under
  fixed levels: the feedback adds about 2-8% to the sd of `level_z`.
- For KDEHDI there may be a mild over-rejection, 1-2 points at the 5% level. That is borderline given the
  Monte Carlo error.
- For the real tables this does not matter. The observed `|level_z|` is 6-18 everywhere except hdi_kde at
  5% (1.4), and that row is not rejected either way.

**What over-claims.** Three places still state the stronger claim:
- the `level_coverage_test` docstring ("H0: I_t independent Bernoulli(level_t) ... the exact two-sided
  Poisson-binomial p-value");
- `backtesting.md` line 164 ("Null: I_t independent Bernoulli(p_t)") and line 168 ("`level_p` is the exact
  two-sided p-value");
- the column dictionary ("exact two-sided Poisson-binomial p-value").

These contradict the new subsection, which says it is an approximation. `test_level_test_size_under_h0` checks
the size only with *fixed* levels, which is the case where the law is exact.

**Failure scenario.** A reader takes `level_p` as an exact finite-sample p-value under a data-driven
predictive. It is a conditional, approximate one. Its size is close to nominal here, but this is not
guaranteed for other level dynamics.

**Recommendation.** Reword these three places to "Poisson-binomial p-value conditional on the realised levels
(exact for fixed levels; approximate under the martingale null)". Cite the simulated size, or add a
self-referential size test like the one above.

### M6. DAX names contain forward-filled exchange-holiday rows (Low-Medium: a data-integrity issue with a small effect)

Source: `check_data_holidays.py`, `out/check_data_holidays.txt`.

The raw data for SIE.DE, ALV.DE, DBK.DE, BAS.DE and SAP.DE have 82, 108, 116, 112 and 95 rows with zero
volume, almost all with a zero return. Of these, 23-31 per symbol fall on Dec 24, 25, 26 or 31, and 5-6 on
May 1. These are exchange holidays carrying the previous close. The US names have 0-1 such rows. Effects:

- In the scored period, 38-69 days per DE symbol (0.6-1.0%) are such rows. On them `r_t = 0`, so no
  violation is possible, but they count in n. Excluding them raises every DE violation rate by about
  0.6-1.0% relative, for example DBK.DE historical at 5% from 5.104% to 5.157%.
- The windows contain about 1% artificial zeros, and the day after each holiday is a two-day return.
- The spec says "never forward-fill". The source has done it.

**Failure scenario.** A "DE versus US" comparison of violation rates shows a small, systematic advantage
for the DE names that comes from fake days.

**Recommendation.** Drop zero-volume rows with an unchanged close in `data.load_ohlcv` (a coordinator
decision), or state the issue. It does not change any headline number materially.

**Related, Low.** SAP.DE 2000-01-03 shows -26.1%, after a zero-volume 1999-12-31. Volume jumps about 20x
on that day and stays high, which suggests a data-source or share-class change. It is not a scored day, but
it sits in SAP's windows until about 2003. IBM 2026-07-14 (-29%) has 67M volume and looks genuine. I could
not verify either against another source.

### L1. `manifest.json` `git_dirty: true` is caused by run.py's own outputs (Low; confirmed)

`run.py` computes `git status --porcelain` *after* it writes `reports/backtest/*.csv` and the forecasts. At
`d7cc63d` neither was tracked, and `reports/forecasts/` was not ignored until `1d241c7`. I reproduced this
on a fresh clone at `d7cc63d` (`check_git_dirty.py`, `out/check_git_dirty.txt`). The clone is clean
before the run. After a tiny run, `git_dirty` is True and the only untracked entries are `reports/backtest/`
and `reports/forecasts/`.

The code itself was not dirty in any way that matters. Every forecast I recomputed with the current code
reproduces the stored files: historical and Gaussian exactly from my own code, hdi_empirical bit for bit,
student_t to within MLE tolerance, and qcnn / qcnn_w1000 bit for bit on 500 rows.

**Failure scenario.** A later run from genuinely edited code is indistinguishable in the manifest from a
clean one.

**Recommendation.** Compute the flag before writing outputs, restricted to `src/` (`git status --porcelain
-- src`), and record the diff hash.

### L2. Student-t: `res.success` and the nu = 2.05 bound (Low; one open point dismissed, one confirmed with small impact)

Source: `check_student_t.py`, `check_student_t_impact.py`, and `out/`.

- **`res.success` is never False.** I checked all 38,080 refits (every 5-day refit, all symbols), and every
  refit reproduced the stored VaR. The open point is dismissed for these data. The code should still check
  it: a silent failure would go straight into the forecasts.
- **nu at the bound** in 397 fits (1.04%), covering 1,985 forecast days: AXP 145, GE 125, DBK.DE 57,
  BA 42, QQQ 19, IBM 9. All are in 2008-2010 or 2020-2021 windows.
  - With `nu_min = 1.05`, the MLE goes to nu of about 1.85 (median; minimum 1.46). That is an
    infinite-variance law: the location-scale t is misspecified for windows that mix a calm regime and a
    crash.
  - With the wider bound, VaR 1% would be 11% higher (median; up to +50%) and ES 1% 24% higher (median;
    up to 2.4 times).
- **Impact on the rows is negligible.** On those days, student_t has 45 violations at 1% (2.3%); the wider
  bound would give 33. That changes 12 of 2,415 pooled violations. The pooled FZ0 moves by +0.00003.

**Failure scenario.** An ES comparison restricted to crisis windows (for example a 2008 or 2020 figure)
depends on an arbitrary bound. State the bound wherever such a sub-period is shown.

### L3. `torch.use_deterministic_algorithms(True)` is set process-wide and never restored (Low; confirmed)

`check_misc.txt` section 2 shows the flag goes from False before a `QuantileCNN.fit` to True after it.

**Failure scenario.** In the notebook, any later torch code that uses an op without a deterministic
implementation raises a RuntimeError, far from its cause.

**Recommendation.** Save the old flag and restore it in `fit`, as `_torch_threads` already does for the
thread count.

### L4. `run.instantiate` turns any constructor or import error into a warning (Low; the actual run is complete)

The manifest lists all 7 methods, and all 140 forecast files exist (`check_alignment.txt`, B).

**Failure scenario.** A future run on a machine without torch silently drops both CNN rows. The tables,
and the report built from them, then lack them with only a warning in the console.

**Recommendation.** Record skipped methods in the manifest, or fail unless `--allow-missing` is given.

### L5. Gaussian fast-path test tolerance (Low)

`tests/test_parametric.py` uses `rtol=1e-12`, while the spec says the paths are identical. On KO, QQQ and
DBK.DE the two paths are bit-identical, 0 of 140,754 entries differ (`check_misc.txt`, section 1). The
test could use `rtol=0` like the others, and nothing in the results depends on this.

### L6. EmpiricalHDI nesting: its cost on the real data is negligible (Low; checks a decision)

Over 190,368 days, the nested bound differs from the bound computed alone on 0 / 247 / 507 days at 1% / 2.5% /
5%. The violation counts change by 0 / 0 / -2 (`check_misc.txt`, section 3). The 1% bound is always the plain
one, as the spec says. The stored hdi_empirical forecasts equal my nested recomputation bit for bit.

### L7. Negative CNN VaRs are real model output, not an artefact (Low)

qcnn has 18 days (19 day-alpha entries) with a negative VaR, and qcnn_w1000 has 32 days (42 entries). No
other method has any (`check_results.txt`, section 2). They cluster after large shocks, when the inputs are
far outside the training scale and the ReLU network extrapolates linearly:
- MRK: 9 days in 1985-86 and 2004 (after the Vioxx withdrawal, -31% on 2004-09-30);
- TXN and KO: December 1987;
- 2020 for GE, AXP and QQQ;
- qcnn_w1000 TXN, 1987-12-04: -2.3%.

Alignment and sign are verified (see below), so these are genuine forecasts of a positive 5% quantile. Keep
them visible, as decided.

### L8. Minor fairness notes (Low; already documented)

- student_t refits every 5 days while the other classical methods refit daily, so its forecasts are up to
  4 days staler.
- qcnn never takes gradient steps on the most recent 20% of its training array (the validation block), so
  its weights are 200-500 days older than the refit date, and up to 750 days by the end of a block.

Both are documented in the method explainers. They should be mentioned in any head-to-head claim.

## Verified correct (with evidence)

- **Alignment** (`check_alignment.py`, `out/check_alignment.txt`):
  - My own loader matches `run.load_returns` bit for bit on all 20 symbols.
  - Every stored index is `returns.index[1000:]`.
  - historical and gaussian VaR/ES recomputed from `r[t-1000:t]` match the stored values (maximum
    difference 3e-17 and 0). The same recomputation with `r_t` included differs by at least 9e-4 and 1.5e-3,
    so the check can tell the two apart.
  - student_t forecasts are constant in 5-day blocks from the first forecast day, and equal my Nelder-Mead
    MLE on `r[t0-1000:t0]` to within 1e-6.
- **Spy model** with `train_window=2500, refit_every=250, lookback=128` (the qcnn schedule) on IBM:
  - every `fit` array is exactly `r[max(0, t-2500):t]`, with lengths 1000, 1250, ..., 2500, then 2500;
  - every `predict` array is `r[t-128:t]`;
  - refits fall at `t = 1000 + 250j`.

  The early, shorter CNN fits are therefore aligned too.
- **CNN reruns.**
  - Re-running qcnn and qcnn_w1000 on the KO prefix (refits with 1000 and 1250 days) reproduces the stored
    500 rows bit for bit.
  - **Perturbation test:** changing `r[1100]` first changes the forecast for day index 1101, and nothing
    earlier.
- **Scoring alignment.**
  - Violations and pinball recomputed with my own code reproduce all 420 rows of `by_symbol.csv`.
  - Scoring `r_t` against `VaR_{t+1}` (lookahead) would give clearly fewer violations, for example 2,293
    against 2,810 for qcnn at 1%. The tables use lag 0.
- **CNN leakage.**
  - Standardization statistics come from the inner training block only.
  - The validation block is chronological and strictly before the refit date. Its inputs overlap the
    training data, which is legitimate past data.
  - Causal padding is correct (confirmed by the perturbation test).
  - The validation target `z[n_tr + j]` uses inputs `z[n_tr-128+j : n_tr+j]`, which is correctly aligned.
  - No future data enters any fit.
- **Formulas** (`check_formulas.py`, `out/check_formulas.txt`):
  - Gaussian VaR/ES match numerical integration to 1e-10.
  - Student-t VaR/ES match to 3e-11 or better for nu from 2.05 to 30. `s` is the scale: on t4 data the
    fitted scale is 0.00999 for a true 0.01, and the implied std `s sqrt(nu/(nu-2))` = 0.01410 matches the
    sample std of 0.01408.
  - Historical VaR is type-7 interpolation.
  - The sample HDI matches a brute-force shortest interval in 900 of 900 cases, with `k = 980 / 950 / 900`.
  - KDE HDR: the exact mass of the region is 1 - 2 alpha to within 3e-6. The density at the edges equals the
    level to within 2e-4. The bound equals the lowest end, and it matches a brute-force HDR on a 60,001-point
    exact-KDE grid to within 3e-6. The level equals the exact KDE CDF at the bound.
  - Kupiec, Christoffersen independence, conditional coverage, Wilson and FZ0 (Patton-Ziegel-Chen form)
    reproduce the IBM table row exactly. The FZ0 argmin on t4 draws recovers the true (VaR, ES).
  - DM with my own Bartlett Newey-West (22 lags) reproduces the table statistic exactly, with the sign
    convention as documented.
  - The Poisson-binomial DP matches a characteristic-function DFT to 3e-16. The two-sided p-value equals
    `scipy.stats.binomtest` at a constant p.
- **Sign conventions.** VaR is a positive loss everywhere. Violations are `r < -VaR` in `backtest.violations`,
  in pinball (`u = r - q`) and in FZ0 (`y <= v`). The two strict-versus-weak inequalities differ only on
  ties of measure zero. No stored VaR is negative except for the CNN cases in L7.
- **Decisions since Phase 1.**
  - HDI mass is `1 - 2 alpha` with `k = ceil(mn)`.
  - Stored levels lie in `[0, 2 alpha]`: hdi_empirical maximum 0.019 / 0.042 / 0.081, hdi_kde maximum
    0.0169 / 0.0374 / 0.0682, none above 2 alpha (`check_misc.txt`, section 4).
  - Nesting works as specified (L6).
  - The `level` measure never enters pinball, FZ0 or DM: the code reads only `("var", a)` and `("es", a)`,
    and `test_level_columns_in_table_and_ignored_by_losses` tests it.
  - The two-sided p-value follows the minimum-likelihood definition, as documented.
  - The pooled level row convolves the per-symbol pmfs and assumes independence across symbols, as
    documented. Its p-value is descriptive.
  - `train_window` is a maximum (spy model above).
- **Modularity.** Method modules import only `tailrisk.engine.base`, numpy, scipy and torch. There are no
  dynamic imports of `config` or `data`, and no method imports another. `test_independence.py` enforces
  this through the AST; it would not catch an `importlib` call, but none exists.

## Status of the known open points

| open point | status | evidence |
|---|---|---|
| `StudentT.fit` ignores `res.success` | dismissed for these data (0 of 38,080 failures); still worth an assert | L2 |
| EmpiricalHDI violation chance above its level | confirmed and isolated: +0.1 order-statistic offset, +0.1 to 0.26 selection | M1 |
| qcnn against qcnn_w1000 confounds history and steps | confirmed, and two more differences (validation size, standardization) | M2 |
| CNN results from one seed | confirmed; see M3 for the spread | M3 |
| level test "exact" with data-driven p_t | confirmed as a wording over-claim; the approximation is good (a 5% test rejects 5.0-5.3% of the time for EmpiricalHDI and 5.7-7.3% for KDEHDI under the simulated martingale null) | M5 |
| manifest `git_dirty` | confirmed: caused by the run's own outputs | L1 |
| nu at the 2.05 bound | confirmed (1.04% of fits); negligible effect on rows, large on crisis-window ES | L2 |
| deterministic flag process-wide | confirmed | L3 |
| `instantiate` silently skips | confirmed as a risk; the actual run has all 7 methods | L4 |
| Gaussian fast-path rtol=1e-12 | confirmed; the paths are bit-identical in practice | L5 |
| hdi_kde best coverage | real, but caused by smoothing (H1) | H1 |
| hdi_empirical over-violates | real; mostly a finite-sample property of the sample HDI | M1 |
| qcnn lowest pinball but over-violates | real, not an artefact; not significant after correction; driven by 2007-12 | H2 |
| qcnn negative VaRs (18 / 32 days) | real model output | L7 |

## Limits of this review

- The seed check covers 3 symbols and 2 extra seeds.
- The KDE self-referential null uses 300 replications of 4000 days. Its slight over-rejection, if real,
  needs more replications to confirm.
- I did not verify the extreme returns (SAP.DE 2000-01-03, IBM 2026-07-14) against an independent price
  source.
- I did not rerun the full backtest. Stored forecasts were checked:
  - by independent recomputation: historical, gaussian and hdi_empirical on all symbols, student_t on
    sampled blocks plus all refits through the method's own optimizer;
  - by bit-identical reruns on a prefix: qcnn and qcnn_w1000 on KO.

  hdi_kde stored forecasts were checked indirectly: formulas on synthetic data, levels in range, and the
  violation counts in the tables.

## Pass 1 ranked findings (summary)

1. **H1 (High).** hdi_kde's best coverage comes from KDE smoothing, not from the HDR. The plain KDE
   alpha-quantile does as well or better: passes 14/17/19 against 11/15/18, with rates 1.199/2.695/5.024%.
   This is not evidence for the lower-tail mode hypothesis.
2. **H2 (High).** qcnn's lowest pooled pinball is not significant after Holm over the 63 pooled DM tests,
   except against qcnn_w1000. It comes almost entirely from 2007-2012, and qcnn is worse in 1995-2006. It is
   confounded with 2.5 times the history and with seed noise.
3. **M1 (Medium).** The EmpiricalHDI gap between true violation chance and level is now isolated: a +0.1
   point order-statistic offset plus a 0.1-0.26 point argmin selection effect. That built-in bias explains
   about half or more of hdi_empirical's level-test z, and most of its excess over historical.
4. **M2 (Medium).** qcnn against qcnn_w1000 differs in history, steps per epoch (15 against 6),
   validation size (500 against 200) and standardization sample. "More history" alone is not identified.
5. **M3 (Medium).** Single CNN seed. The seed spread in pinball (1-7%) matches qcnn's edge (2.5-3.3%). On
   KO the sign against historical flips with the seed.
6. **M4 (Medium).** Multiple testing:
   - Kupiec pass counts are not calibration (a 1.2% true rate passes half the time at 1%);
   - pooled p-values are descriptive;
   - per-symbol DM wins are weak;
   - FZ0 has no significance test (my DM: the Gaussian is significantly worst at every alpha).
7. **M5 (Low-Medium).** The "exact" Poisson-binomial p-value is approximate under a data-driven p_t. The
   approximation is good in simulation. Three places in the docs and code over-claim.
8. **M6 (Low-Medium).** DAX data contain 82-116 forward-filled holiday rows each (0.6-1.0% of scored days),
   which bias DE violation rates down by about 1% relative. SAP.DE 2000-01-03 is a suspected artefact.
9. **L1.** `git_dirty` is always True because of run.py's own outputs (shown on a clean clone). The stored
   forecasts reproduce from the current code.
10. **L2.** Student-t: `res.success` is never False (0 of 38,080). nu sits at 2.05 in 1.04% of fits, where
    the MLE wants about 1.85; ES is sensitive there, but the effect on the tables is negligible.
11. **L3.** The torch deterministic flag is left on process-wide.
12. **L4.** `instantiate` can silently drop methods. The actual run is complete.
13. **L5.** The Gaussian fast-path test uses rtol=1e-12, but the paths are bit-identical.
14. **L6.** Nesting changes 0/247/507 bounds and 0/0/2 violations on the real data. Negligible.
15. **L7.** Negative CNN VaRs (18 / 32 days) are real extrapolation after shocks, not an artefact.
16. **L8.** student_t's 5-day refit and the CNN's stale validation block are fairness notes. Both are
    documented.

# Pass 2: claims check of the report and the notebook

Reviewer: same independent reviewer as Pass 1. Date 2026-12-11. Checked: `reports/report.md` (and `report.tex`,
`report.pdf`, built from the same source), `notebooks/overview.ipynb` with its saved outputs, the 16 figures in
`reports/figures/`, and the report sources (`src/tailrisk/report/`, `src/tailrisk/plots.py`). The numbers were
checked against the tables of `ef900ba` (forecasts of `3d2151a`), so this pass supersedes the stale numbers
quoted in Pass 1.

New check scripts, all with their own loader, scoring, Newey-West, EWC, Holm and bootstrap code (none
imports `tailrisk.report`):

| script | what it checks | output |
|---|---|---|
| `pass2_tables.py` | every number that comes from `reports/backtest/*.csv`: Tables 2, 3, 5, 6, 7, 8, 10, the abstract, the Kupiec power sentence | `out/pass2_tables.txt` |
| `pass2_forecasts.py` | numbers computed from the stored forecasts: rebuild of `pooled.csv`, regimes, sub-periods, years, gap shares, IBM paths, HDI gaps, negative VaRs, FZ0 DM with Holm, seeds, the two extreme returns | `out/pass2_forecasts.txt` |
| `pass2_extra.py` | the raw data around IBM 2026-07-14 and SAP.DE 2000-01-03 (returns and relative volume only, no prices), the 2022 IBM episode, crash-onset regimes, period x regime split of the CNN's edge | `out/pass2_extra.txt` |
| `pass2_detached.py` | the new "detached lower piece" test: the flag re-derived with an independent HDR, the size of the flagged pieces, the flag's rate on i.i.d. unimodal data, its persistence | `out/pass2_detached.txt` |
| `pass2_bootstrap.py` | robustness of the Table 2 stars to the bootstrap block length | `out/pass2_bootstrap.txt` |

## Verdict in brief

- **The numbers are right.** Every table cell and every number in the prose that I recomputed matches, with
  one exception of wording (P2-M1). The stored forecasts rebuild `pooled.csv` exactly (0 mismatches over
  189,862 rows x 8 methods x 3 levels). My own NW and EWC reproduce `dm_pairwise.csv`. My own Holm gives the
  same 45 / 20 / 1 / 0 counts. FZ0 DM (30 / 6 / 4 / 0), regimes, sub-periods, years, gap shares, seed tables,
  the Kupiec 53% and the negative-VaR counts all reproduce.
- **The HDI rows are read correctly.** They are scored at nominal alpha (Table 2, Figure 7, Kupiec), and their
  implied level is shown next to the rate, never in its place (Table 10, the diamonds of Figure 7). The level
  test is called a diagnostic, approximate and descriptive. I found no place where the two are confused.
- **The history caveat for `qcnn` is present** wherever `qcnn` is ranked: abstract, pinball paragraph, CNN
  section, conclusions, labels "(2500 d)" in every table and figure, and the notebook. Two general sentences
  contradict it (P2-M2).
- **Limitations are stated**: survivorship, data quality, power, multiplicity, dependence, seeds, the paper's
  setting, the HDI test's scope and post-hoc periods.
- **No High findings.** What needs fixing is a handful of sentences that the build-time checks do not test
  (P2-M1, P2-M2), the explanation of the 2022 HDI episode (P2-M3), and two additions to the new detached-piece
  test (P2-M4). None of them changes a conclusion of the report. The test's missing null in fact supports the
  report's reading of the HDI hypothesis.

## Ranked findings

Severity as in Pass 1: **High** = a reader is likely to take away a wrong conclusion; **Medium** = a false or
misleading statement with limited effect on the conclusions; **Low** = wording, precision or hygiene.

### P2-M1. "Negative only in 2007 to 2012" is false at 2.5% and 5% (Medium)

**Claim.** CNN section, "One episode": "The mean pinball difference of `qcnn` against historical simulation,
by sub-period (Table 12), is negative only in 2007 to 2012." The notebook (section 4.6) repeats it, directly
under the same table.

**Evidence** (`out/pass2_forecasts.txt`, section 2; Table 12 itself). qcnn minus historical, 1e-5:

| alpha | 1984-94 | 1995-2006 | 2007-12 | 2013-19 | 2020-26 |
|---|---|---|---|---|---|
| 1% | +0.33 | +3.81 | -19.58 | +0.39 | +0.85 |
| 2.5% (not in Table 12) | +0.02 | +3.99 | -33.69 | **-0.89** | +0.51 |
| 5% | +0.95 | +4.18 | -40.41 | **-1.02** | **-0.11** |

At 5% the table printed right under the sentence shows two other negative cells. The conclusion the sentence
supports is still right: the 2007-12 share of the total advantage is 172% / 123% / 121%, and 2008-09 alone
carries 116% / 87% / 91%.

**Failure scenario.** A reader checks the sentence against Table 12, finds -1.0 and -0.1 at 5%, and stops
trusting the "generated, never typed" numbers. `facts.py` checks only `share > 1`, not this sentence.

**Fix.** "is clearly negative only in 2007 to 2012; elsewhere it is small and mostly positive", and add the
sign pattern to `check_claims`.

### P2-M2. Two general sentences say every method sees only the last 1000 returns (Medium)

**Claims.**
- Report, Notation: "Every method gets the last 1000 returns before t and nothing else: it never sees the
  full series, which rules out look-ahead by construction."
- Report, Evaluation protocol: "For each symbol and day t >= 1001, each method forecasts from the previous
  1000 returns."
- Notebook, section 1: "Each forecast uses only the last 1000 returns of the same stock." (The same cell
  then introduces `qcnn` with up to 2500 days.)
- Notebook, section 3: "Every method sees the last 1000 returns before day t and nothing else. The engine
  enforces it."

**Evidence.** `qcnn` trains on up to 2500 days (the decision of 2026-12-03, the manifest, and the report's own
CNN section). Student-t uses a fit up to 4 days old, and the CNNs weights up to 250 days old, so even
"forecasts from the previous 1000 returns" is loose.

**Failure scenario.** The decision requires the report to say that `qcnn` sees more history. A reader who reads
the Methods first takes the head-to-head as equal-information, the confound this project took care to
disclose. Pass 1 (H2, M2) asked for the caveat "in the same sentence as any ranking claim". Here the general
statement denies it.

**Fix.** "Every method gets only returns before t (at most the last 1000; `qcnn` up to 2500), which rules
out look-ahead by construction."

### P2-M3. The 2022 IBM episode is a knife-edge sliver, not a crash in the window (Medium)

**Claims.**
- "One symbol in detail": "In early 2022 the HDI KDE jumps to 8.0% for 48 trading days (2022-01-26 to
  2022-04-06) ... On all of these days the lower end of its region sits on a piece detached from the main
  body, which is the mechanism of the hypothesis under test."
- HDI section: "the flag typically marks the days after a crash has entered the window and before it leaves
  it. The bound then behaves like a more conservative VaR for as long as the crash stays in the window, which
  Figure 14 shows for 2022."

**Evidence** (`out/pass2_extra.txt`, section 2, regions from the method's own `kde_hdr`):

| forecast day | HDI KDE 1% VaR | KDE quantile | lowest region pieces (%) |
|---|---|---|---|
| 2022-01-25 | 5.48% | 5.68% | (-5.48, -5.45), (-5.18, 5.00) |
| 2022-01-26 | 7.97% | 5.68% | **(-7.97, -7.96)**, (-5.54, -5.37), (-5.22, 5.03) |
| 2022-01-27 | 5.54% | 5.68% | (-5.54, -5.36), (-5.22, 5.03) |
| 2022-04-06 | 8.01% | 5.68% | **(-8.01, -7.91)**, (-5.55, -5.41), (-5.16, 5.03) |
| 2022-04-07 | 5.51% | 5.45% | (-5.51, -5.47), (-5.14, 5.02) |

- The piece that moves the VaR by 2.5 points is 0.01 to 0.1 points wide. It is the KDE bump of four returns
  between -8.6% and -7.8% (2020-03-16, 2020-03-09, 2018-10-17, 2018-04-18), and it pokes just above the HDR
  level. Its mass is negligible.
- It switches on when the window drops a -4.2% return (2018-02-05) and adds a +5.5% one (2022-01-25). So
  removing a loss from the window raises the VaR by 2.5 points. It switches off when 2018-04-18 (-7.8%) leaves the
  window. It also switches off for 2022-01-27 and 01-28, so the "48 trading days" are 48 of the 50 in the
  span, not a block.
- The 2020 crash (-13.8% on 2020-03-12) is in every one of these windows, from March 2020 to 2024. The
  episode lasts 48 days, so the crash staying in the window does not explain it.

**Failure scenario.** The author's hypothesis is that the bound picks up lower-tail modes. The report presents
this episode as "the mechanism of the hypothesis under test" and as an example of "a crash staying in the
window". A reader concludes that the HDI-VaR responds to tail events. In this example it responds instead to a
grid-scale threshold crossing, and it is not monotone in the data. That property of the HDI-VaR as a risk
measure is worth stating in its own right.

**Fix.** Describe the 2022 episode as what it is: a zero-mass sliver, a flag that switches with returns
unrelated to the tail, and a VaR that rises when a loss leaves the window. Drop the reference to Figure 14
from the "crash stays in the window" sentence, or use an episode that shows it. The 2022 sliver is atypical:
only 9% of flagged pieces are narrower than a quarter bandwidth (P2-M4).

### P2-M4. The new "detached lower piece" test is sound but lacks its own null (Medium-Low; new methodology)

The test is the reporter's own and is not in `docs/`, so I reviewed it as new methodology
(`analysis.detached_lower_flags`, `detached_split`, `detached_contribution_test`; `out/pass2_detached.txt`).

**What is right.**
- **The flag is predictable.** It is computed from the 1000 returns before t with the same KDE, grid and HDR
  level as `KDEHDI`. My independent exact-KDE HDR reproduces the cached flag on 1000/1000, 997/1000 and
  1000/1000 sampled symbol-days.
- **The comparison is legitimate.** Comparing losses conditional on a predictable flag is a valid design.
- **The contribution test is a valid DM.** It averages `d_t * flag_t` across symbols and runs DM on that
  series, and it reports EWC.
- **The conclusion holds.** "Following the detached pieces did not improve the forecasts" is supported.
- **Most flagged pieces are real clusters.** At 1% the lowest piece has a median width of 1.3 bandwidths,
  a median KDE mass of 0.22% (about a fifth of alpha) and about 5 returns. Only 9% are slivers narrower than
  a quarter bandwidth.

**What is missing or over-read.**
1. **The flag has no null.** The caution compares with the "more than one piece" shares of `hdi_bound.md`
   (34% for t4, 50% for IBM). That is a different statistic: it also counts upper pieces. The flag itself,
   on i.i.d. windows of 1000 (300 each, own HDR), at 1% / 2.5% / 5%:

   | data | 1% | 2.5% | 5% |
   |---|---|---|---|
   | i.i.d. normal | 0.3% | 0.0% | 0.0% |
   | i.i.d. t5 | 15.7% | 1.3% | 0.0% |
   | i.i.d. t4 | 22.0% | 2.0% | 0.3% |
   | i.i.d. t3 | 37.7% | 7.7% | 0.7% |
   | **real data, all symbols** | **24.0%** | **5.0%** | **0.8%** |

   The pooled frequency is what a unimodal law with 3 to 4 degrees of freedom produces (IBM's fitted nu is
   3.3). This supports the report's reading and should replace the mismatched comparison.
2. **The per-symbol lead is pooled away.** IBM at 5% (6.7%, against 0.3-0.7% for t3/t4) and QQQ at 2.5%
   (11.4%, against 7.7% for t3) exceed the null. That is the one signal `hdi_bound.md` section 9 calls "the
   kind of signal the hypothesis needs". The pooled split dilutes it, and the report does not mention it.
3. **The effective sample is small.**
   - The 45,621 flagged symbol-days at 1% form 468 runs, with a median length of 23 days; 27% of runs last
     5 days or less.
   - 62% of the flagged days fall in runs longer than 250 days.
   - So the rates and losses on flagged days rest on a few dozen long episodes. The EWC contribution test
     allows for that. The rate columns of Table 11, and the "better calibration" read from them, do not (see
     also P2-L1.9).
4. **The bound is unstable.** On the 928 days where the 1% flag switches, the HDI-VaR moves by a median 8.6%
   (90th percentile 27%) from one day to the next. The 99th percentile of the KDE quantile's daily move is
   2.8%. Pinball loss does not price this instability, but a risk number that jumps by a quarter from one day
   to the next is a practical cost. It deserves a sentence.

**Failure scenario.** A reader takes "a detached lower piece on 24% of symbol-days" as evidence of frequent
lower-tail modes, when the same flag fires on 22-38% of i.i.d. t4/t3 windows. Or the reader reads Table 11's
0.95% against 1.13% on 45,621 days as a precise difference.

**Fix.**
- Add the i.i.d. t3/t4 flag rates next to Table 11.
- Report the run structure.
- Mention the IBM 5% excess as the open lead.
- Replace "34% of Student-t(4) windows ... against 50% of the sampled IBM windows" with the flag's own null.

### P2-M5. "The quantile CNN is the only method that moves the loss" over-reads point estimates (Low-Medium)

**Claims.**
- Conclusions: "The quantile CNN is the only method that moves the loss".
- Notebook conclusion 3, the same.
- Significance paragraph: "the tests that treat weeks as independent find differences that vanish when
  long-lasting dependence is allowed for".

**Evidence** (`out/pass2_tables.txt`, section 4).
- Under EWC, no `qcnn` or `qcnn_w1000` comparison has p < 0.05. `qcnn` against historical simulation has
  p = 0.61 / 0.41 / 0.40, and `qcnn_w1000` against historical p = 0.16 / 0.16 / 0.10.
- Over all 84 pooled pinball tests, EWC rejects 1 at 5% unadjusted (hdi_empirical against student_t at 5%,
  p = 0.020). That is fewer than the 4.2 expected under a global null.
- Per symbol, EWC rejects 60 of 1,680 tests (3.6%), against 643 under NW.
- This is the low-power signature the docs describe (EWC power 18% for delta = 0.10 in the 500/150-day
  simulation). The notebook says it well: "the data cannot separate most of these methods".

**Failure scenario.** "Moves the loss" and "vanish" read as findings ("the CNN changes the loss; the other
differences are not there"), when the data cannot tell. The coordinator's rule is that pinball conclusions
rest on `ewc_p`. Under it, neither the CNN's gain nor its absence elsewhere is established.

**Fix.**
- Conclusions: "The quantile CNN has the largest point-estimate change in loss (-2.4% to -3.2%), not
  significant under EWC, and one episode gives it most of it."
- Significance paragraph: "differences that EWC does not confirm" instead of "vanish".

### P2-M6. The empirical HDI's excess over its level is not "mostly clustering" (Low-Medium)

**Claim.** HDI section: "The excess comes mostly from the clustering seen in every 1000-day method. For the
empirical HDI it has a second source: on i.i.d. data the sample HDI violates 0.2 to 0.4 points more often than
its own level, because the interval is chosen on the same points that define its level."

**Evidence.**
- Table 10: realised minus implied level for hdi_empirical is 0.42 / 0.52 / 0.52 points.
- The i.i.d. gap is 0.22 / 0.28 / 0.36 points (normal) and 0.20 / 0.25 / 0.30 (t3) (`hdi_bound.md` section 7;
  Pass 1 M1).
- So the built-in bias is 40-70% of the empirical HDI's excess: not a second source next to "mostly
  clustering", but the larger part.
- Of the 0.2-0.4 points, about 0.1 is the order-statistic offset, which historical simulation shares. The
  rest is the selection effect the sentence names. So "this is why the empirical HDI has a higher pooled rate
  than historical simulation" is right only for the selection part.

**Failure scenario.** A reader attributes the empirical HDI's level-test z of 18 / 14 / 10 to volatility
clustering, as for every method. About half of it would appear on i.i.d. data.

**Fix.** "For the KDE HDI the excess is mostly clustering. For the empirical HDI about half of it is a
finite-sample bias of the estimator (0.2-0.4 points on i.i.d. data: an order-statistic offset that historical
simulation shares, plus a selection effect that it does not)."

### P2-M7. IBM's -29% on 2026-07-14 is verifiable and genuine (Low-Medium)

**Claim.** Limitations, and notebook section 2: "We could not verify them against a second source"
(IBM 2026-07-14 and SAP.DE 2000-01-03). The notebook says "we found no second source".

**Evidence.**
- IBM: contemporaneous press reports a fall of about 25% on 14 July 2026 after preliminary Q2 results
  (revenue $17.2bn against about $17.9bn expected), the largest one-day fall in the company's history.
  Sources: Axios (axios.com/2026/07/14/ibm-stock-ai-arvind-krishna); Fortune
  (fortune.com/2026/07/15/ibm-stock-price-crash-25-percent-analyst-reaction).
  - The log return of -0.2905 is a simple return of -25.2%, which matches.
  - The data agree. The day opens with a log gap of -0.25 on 9.8 times the usual volume, and the price does not
    revert (next days -2.7%, +3.7%, -3.0%).
  - The return is a genuine shock. It is scored: all 8 methods violate at all three levels, and its share of
    the pooled qcnn-minus-historical pinball sum is -0.3% at 1% and 0.0% at 2.5% and 5%, so negligible.
  - It enters IBM's windows for the last 85 forecasts (2026-07-15 to 2026-11-13).
- SAP.DE 2000-01-03 stays unverified. A web search finds no report of the move.
  - The data show -26.1% after a dropped zero-volume 1999-12-31, then -4.9% and -12.9%, then +3.2% and
    +19.3%.
  - Volume jumps to 5-22 times its median of the 60 days before and stays 7.6 times higher afterwards. That looks like a
    change in the quoted line (SAP had ordinary and preference shares until 2001) rather than a firm event.
  - The report's "may be a data artefact" is fair. But the whole first week is suspect, not one day.
- "It stays in SAP's first estimation windows" holds for the 1000-day methods (forecasts to 2004-01-27).
  `qcnn` keeps it in its training set until about 2009-12. SAP.DE contributes against `qcnn` in 2007-12
  (+3% of that period's sum), so it does not drive the headline.

**Failure scenario.** A reader of a public report sees a -29% IBM day labelled "not verified" next to a
suspected artefact, and suspects the data source of IBM's largest move in the sample. The
opposite is true.

**Fix.** Say that the IBM move is a documented event (preliminary Q2 results, about -25% simple, the log return
-29%), and keep SAP as unverified. State that SAP's first week of 2000 is suspect and that the 2500-day
`qcnn` keeps it in training until 2009. The Figure 2 caption could say "log return" so that -29% and the press
figure of 25% are not read as a contradiction.

### P2-L1. Smaller wording and precision points (Low)

1. **Crash onsets and regimes.** "The regimes are defined before each forecast, so the first days of a
   crash fall in the calm or middle group." This is true for some crashes and false for others
   (`out/pass2_extra.txt`, section 3).
   - Calm or middle: 2020-02-24 and 02-27, 2018-02-05, 2015-08-24, 2011-08-04 and 08-08, 2007-02-27.
   - Turbulent: 1987-10-16 and 10-19, 2008-09-15 (Lehman), 1998-08-04, 2001-09-17.
   - 27 of the 30 worst equal-weighted days are labelled turbulent.

   Say "can fall".
2. **Where the CNN gains.** "The gain of `qcnn` in pinball loss comes mainly in calm days" is true in ratio
   (0.932 against 1.002 at 1%) and in total (calm days give 75% / 59% / 50% of the total difference). The
   period x regime split shows that the picture has two parts (`out/pass2_extra.txt`, section 4; shares of
   the total at 1%):
   - 2007-12 turbulent days give +104%;
   - turbulent days elsewhere give -108%.

   `qcnn` is much better than historical simulation in the 2008 turbulence and much worse in the other
   turbulent spells. The regime and the sub-period statements need each other to be read correctly.
3. **Mechanical clustering.** "The shares also rise with the violation rate, so part of the ordering is
   mechanical" is wrong for `qcnn`. It violates more than historical simulation (1.47% against 1.30%) yet has
   the lowest share (25.7% against 29.0%). Its low clustering is the opposite of mechanical. The notebook
   says outright "part of the ranking (`qcnn` lowest, `qcnn_w1000` highest) is mechanical".
4. **EWC size range.** "EWC in 6.5% to 8.5%" is the range over all B in `backtesting.md`. For the B = 16
   that the report uses it is 6.5% to 7.5% (8.5% is the B = 24 column). `quoted.py` checks that the
   evidence line exists, not which column the value comes from.
5. **Seed spread.** "The pooled rates differ by at most 0.07 points at 5%" quotes the level with the
   smallest spread. The spreads are 0.077 / 0.110 / 0.071 points at 1% / 2.5% / 5%.
6. **Figure 11 and Table 5 weight days differently.** Figure 11's cells are the date-weighted DM
   `mean_diff` divided by the symbol-day-weighted historical loss. Table 5's differences are
   symbol-day-weighted. For qcnn against historical at 1%, Figure 11 shows about -1.8% and Table 5 shows
   -2.4%. The DM tests test the date-weighted mean. The report should say so once.
7. **Per-symbol bootstrap blocks.** The per-symbol bootstrap uses automatic blocks of 1 to 284 days. For
   seven `qcnn` rows the rule picks blocks of 1-13 days, because qcnn's violations are the least
   autocorrelated. Those intervals are Wilson intervals in practice, and six of the seven exclude alpha.
   - The rows: JNJ, PG, MO and DBK.DE at 5%; MCD, ALV.DE and SAP.DE at 2.5%.
   - Effect: `qcnn`'s 8 / 5 / 5 in the bootstrap column of Table 3 is partly an artefact of block
     selection.
   - Also, "blocks of 201 to 272 days" in the protocol is the range of the pooled rows only.
8. **Kupiec sentence.**
   - The number is right. At n = 9,493 a true rate of 1.2% passes the 5% Kupiec test with probability
     0.528 (own exact binomial).
   - It assumes independent days. Say so, because the next figure's caption explains that clustering
     inflates the rejections.
   - "Passes at 1%" can be read as a 1% test size. "At alpha = 1%" is unambiguous.
   - The same paragraph area quotes 76% power at about 9,000 days, which is 79% at 9,493 days. Harmless,
     but the two sentences use different n.
9. **"The better calibration on these days"** (detached days) is close to mechanical. On flagged days the
   HDI VaR is above the quantile VaR (ratio 1.11), so its violations are nearly a subset of the quantile's.
   With every method over-violating, the more conservative bound is closer to 1% by construction. Only the
   pinball comparison is informative, and the report does give it.
10. **The 2022 run** is "48 trading days" out of 50 in the span (see P2-M3).
11. **"Six simple estimators and a small neural network forecast both"** (VaR and ES). The CNN forecasts
    VaR only.
12. **Notebook, section 2.** "The largest autocorrelation of IBM returns over 60 lags is 0.035, about the 95%
    band of ±0.018." That is about twice the band. The report says "against".
13. **Skewness.** Sample skewness of data with kurtosis 64 is set by one or two days. PG's -2.16 comes
    largely from 2000-03-07. "The most skewed is PG" is a statement about one day.
14. **The abstract says the HDI KDE "is slightly worse in pinball loss"** without the EWC qualifier the body
    gives (p = 0.07 / 0.08 / 0.18). Add "(not significant under EWC)".

### P2-L2. The build-time checks test less than the text says (Low; process)

`facts.py` turns about 80 statements into assertions. Most do test the sentence they guard. The ones that
do not:

| text | check | gap |
|---|---|---|
| "negative only in 2007 to 2012" | `qcnn_share_0712 > 1` | does not test the sign per period (P2-M1) |
| "the first days of a crash fall in the calm or middle group" | none | false for 1987 and 2008 (P2-L1.1) |
| "for 48 trading days (2022-01-26 to 2022-04-06)" | `flagged == 1.0`, `hdi > 1.3 * control` | contiguity not tested |
| "part of the ordering is mechanical" | none | wrong for `qcnn` (P2-L1.3) |
| "The QCNN violates most" | `qcnn_w1000` max at every alpha; `qcnn` vs the rest only at 1%, Gaussian excepted | `qcnn` is not the maximum at 1% (Gaussian 1.79%); the bullet heading is wider than the check |
| "The kernel methods are closest to nominal" | a kernel method is closest *above* alpha | weaker than the text; it holds anyway |
| "No QCNN difference is significant under EWC" | tests `qcnn` pairs only | `qcnn_w1000` pairs untested; true (0 of 13) |
| quoted docs numbers (`quoted.py`) | the evidence line exists | not which column, nor that it is the min/max of the set (P2-L1.4) |

The detached-flag cache (`reports/forecasts/_cache/detached_lower.parquet`) is keyed only on the number of
symbols and returns (`"20-209862"`). A change to `KDEHDI` (grid, bandwidth, padding) would reuse stale flags
without warning. Key it on the forecasts' hash or the method's hyperparameters.

### P2-L3. Robustness checks that came out fine (Low; for the record)

- **Bootstrap stars and block length** (`out/pass2_bootstrap.txt`).
  - My own circular block bootstrap reproduces the Table 2 intervals exactly at the table's blocks.
  - With blocks of 2x, 3x and 750 days, every exclusion survives.
  - Two become marginal at 1%: `qcnn` (lower bound 1.01-1.02%) and `hdi_empirical` (1.02%). The abstract's
    "excludes the nominal level" is fair for both, but "only just" for these two.
- **Holm.** It is applied separately to `dm_p` and `ewc_p`, each over the 84 pooled pinball tests (45 for
  FZ0). The step-down and the monotonicity are implemented correctly (same counts as my own). Holm within
  each alpha (28 tests) would give 8 / 8 / 10 NW survivors and still 0 EWC.
- **Kupiec cross-implementations** in `facts.py` agree with mine.
- **The Table 1 data** (scored days, dropped rows, first dates) match my loader.

## The coordinator's points

| point | status | where |
|---|---|---|
| Abstract and coverage section: point estimates against the bootstrap interval | **correct and clearly separated**: "the point estimate exceeds" for 23 of 24 cells, "the interval excludes" only for the 8 starred cells, "not shown to differ" and "does not mean correct conditional quantiles" for the rest. The stars survive longer blocks; two are marginal at 1% | P2-L3 |
| Kupiec sentence ("passes at 1% in 53% of samples, 9,493 days") | **number correct** (0.528, own exact binomial and LR). It assumes independent days, "at 1%" is ambiguous, and the next sentence uses a different n | P2-L1.8 |
| Newey-West against EWC; Holm | **pinball conclusions in the body rest on EWC** (Table 6, Table 7, control comparison, detached test, seeds). Holm is correct, separately for NW and EWC over 84 (and 45 for FZ0). Exceptions: "the only method that moves the loss" and "vanish" | P2-M5, P2-L3 |
| The detached-lower-piece test (new) | **valid design, correct implementation, conclusion holds**. It lacks the flag's own null (which supports the conclusion), the per-symbol lead, the run structure, and a note on instability. The 2022 illustration is the wrong mechanism | P2-M3, P2-M4 |
| IBM -29% on 2026-07-14, SAP.DE -26% on 2000-01-03 | **IBM is a documented, genuine event** (stated as unverified). SAP is unverified and suspicious over the whole first week of 2000, and stays in `qcnn`'s training set until 2009. Neither drives a headline | P2-M7 |
| HDI rows: nominal alpha against implied level | **not confused anywhere** (Table 2, Figure 7, Table 10, text) | verdict |
| `qcnn` presented with its history | **yes**, everywhere it is ranked; contradicted by two general sentences | P2-M2 |
| Figures against captions | **all 16 checked**. The captions describe what is drawn. Figure 11's cell values use a different weighting from Table 5 | P2-L1.6 |

## Pass 2 ranked findings (summary)

1. **P2-M1 (Medium).** "Negative only in 2007 to 2012" (report and notebook) is false at 2.5% and 5%. Table 12
   shows -1.0 and -0.1 at 5% right under the sentence. The conclusion (172% / 123% / 121% of the edge in 2007-12)
   stands. Not covered by `facts.py`.
2. **P2-M2 (Medium).** "Every method gets the last 1000 returns before t and nothing else" (report Notation and
   Evaluation protocol, notebook sections 1 and 3) contradicts the `qcnn` decision (up to 2500 days) that the rest
   of the report discloses.
3. **P2-M3 (Medium).** The 2022 IBM HDI episode, offered as "the mechanism of the hypothesis" and as "a crash
   staying in the window", is a near-zero-mass sliver (0.01-0.1 points wide). Unrelated returns switch it on and
   off, and the VaR rises 2.5 points when a -4.2% return leaves the window. The 2020 crash is in the window
   throughout.
4. **P2-M4 (Medium-Low).** The new detached-piece test is valid and its conclusion holds. But it has no null for
   its own flag: i.i.d. t4/t3 give 22-38% at 1%, against 24% in the data. It hides the IBM-5% and QQQ-2.5%
   excess, treats 45,621 days that form 468 runs as if they were independent, and does not mention the 8.6%
   median day-to-day VaR jump when the flag switches.
5. **P2-M5 (Low-Medium).** "The quantile CNN is the only method that moves the loss" and differences that
   "vanish" over-read point estimates. EWC confirms no CNN difference, and rejects 1 of 84 pooled tests (fewer
   than chance), which is low power and not absence.
6. **P2-M6 (Low-Medium).** For the empirical HDI, the built-in finite-sample bias is 40-70% of its excess over
   its level, not a minor "second source" next to "mostly clustering". About 0.1 point of it is shared with
   historical simulation.
7. **P2-M7 (Low-Medium).** IBM's -29% (log) on 2026-07-14 is a documented event (preliminary Q2 results,
   about -25% simple), not "unverified". SAP.DE's first week of 2000 stays suspect, and it stays in `qcnn`'s
   training set until 2009. Neither drives a result.
8. **P2-L1 (Low).** Fourteen wording and precision points. The main ones:
   - crash onsets are not generally calm or middle;
   - "mechanical" is wrong for `qcnn`'s low clustering;
   - EWC size 6.5-7.5% for B = 16, not 6.5-8.5%;
   - the seed-spread level is cherry-picked;
   - Figure 11 weights days and Table 5 weights symbol-days;
   - tiny per-symbol bootstrap blocks for `qcnn`;
   - Kupiec wording;
   - the "better calibration" on flagged days is mechanical;
   - "48 days" is not a block;
   - the CNN has no ES;
   - the notebook's "about the band";
   - skewness driven by single days;
   - the abstract lacks the EWC qualifier.
9. **P2-L2 (Low, process).** Seven text claims are untested or tested more weakly than stated in `facts.py`.
   `quoted.py` checks evidence lines but not columns or ranges. The detached-flag cache is keyed only on data
   size.
10. **P2-L3 (Low, verified).** The bootstrap stars hold with blocks up to 3x and 750 days (marginal for `qcnn`
    and `hdi_empirical` at 1%). Holm is correct. The Kupiec cross-checks and the Table 1 data match.

## Limits of Pass 2

- The flag's null uses 300 windows per law, so the Monte Carlo standard error is about 2.4 points at 1%, and
  only Student-t and normal laws. A fitted-t or bootstrap null per symbol would be sharper.
- I did not rebuild the report or the notebook. I checked the saved outputs, and their text against the CSVs,
  forecasts and my own scripts.
- The SAP.DE 2000-01-03 move remains unverified against a second price source.
- The PDF was spot-checked (title, abstract, data, conclusions and references pages). The `.tex` carries the
  same numbers as the `.md`: an automated comparison of all numerals found differences only in figure and
  table numbering.
