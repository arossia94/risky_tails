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
