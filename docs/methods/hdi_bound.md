# The HDI bound

Code: `src/tailrisk/methods/hdi.py` (`EmpiricalHDI`, `KDEHDI`). Tests: `tests/test_hdi.py`.
Figure: `docs/methods/img/hdi_cases.png`, made by `docs/methods/img/hdi_figures.py`.

## 1. What is reported

For each day t and level alpha, take the predictive density of tomorrow's log return. Here that is
the density of the last 1000 returns, either raw (empirical) or smoothed (KDE). Take its
highest-density region of mass `m = 1 - alpha`. The **bound** is the lowest point of that region.
It goes into the `"var"` column as `-bound`, so the backtest counts a violation when `r_t < bound`,
as for any VaR. This mapping (5% VaR <-> 95% HDI) was decided by the author.

Both models also report `"es" = -E[r | r <= bound]`, the mean loss on days that breach the bound
(section 6).

## 2. Definitions

**HDR.** For a density f and a mass m, the highest-density region is the level set
`R_m = {x : f(x) >= c_m}`, with `c_m` chosen so that `P(R_m) = m`. It is the smallest set
(by length) holding mass m. When f is unimodal, `R_m` is one interval, the **HDI** `[L, U]`.
Minimising `U - L` subject to `F(U) - F(L) = m` gives the Lagrange condition `f(L) = f(U)`: the
two ends have equal density. When f is multimodal, `R_m` can be several intervals, and the bound is
the lowest endpoint of the lowest one.

**Sample HDI** (`EmpiricalHDI`). With n sorted points `s_1 <= ... <= s_n`, take
`k = ceil(m n)` and choose the shortest `[s_i, s_{i+k-1}]`. This is the standard estimator
(`arviz.hdi(method="nearest")`), and it is one interval by construction.

**KDE HDR** (`KDEHDI`). The level set of a Gaussian kernel density estimate. It can be several
intervals.

## 3. How the bound relates to the VaR quantile

Call `p = F(bound)` the bound's **implied level**: the probability, under the predictive density,
of a breach. The complement of `R_m` has mass alpha, and the part below the bound is a subset of it,
so

    0 <= p <= alpha,   hence   bound <= q_alpha   and   HDI-VaR >= VaR_alpha.

Under the same density, the HDI bound is never less conservative than the VaR at the same alpha.
Where p falls in `[0, alpha]` depends on the shape (figure, panels a-c).

![HDI bound vs quantiles](img/hdi_cases.png)

**Symmetric unimodal (a).** `f(L) = f(U)` and symmetry give `L = q_{alpha/2}`. The 95% HDI bound
of N(0, 1) is -1.96, not -1.645, and `p = alpha/2`.

**Skewed unimodal (b).** Start from the equal-tailed interval `[q_{alpha/2}, q_{1-alpha/2}]`, which
has the right mass, and slide it while keeping the mass fixed. `dU/dL = f(L)/f(U)`, so sliding to
the right shortens the interval exactly when `f(q_{alpha/2}) < f(q_{1-alpha/2})`. It keeps sliding
until the two densities are equal. Hence:

- the density is *lower* at the left alpha/2-quantile than at the right one (long left tail, as for
  equity returns): **p > alpha/2**, and the bound lies *above* `q_{alpha/2}`, between
  `q_{alpha/2}` and `q_alpha`;
- the long tail is on the right: **p < alpha/2**, and the bound lies *below* `q_{alpha/2}`.

For a skew-normal with shape -5, the 95% bound is -1.05, between `q_0.025 = -1.24` and
`q_0.05 = -0.96`. Tests `test_exact_hdi_of_skew_normal_direction` and `test_skew_normal_estimates`
check both signs on the exact law and on both estimators.

**Multimodal (c).** A small left mode (4% of the mass) lies in the 95% region if its peak density
is above the level `c_m`. Then the bound is the left edge of that mode (-5.23) and p is small
(about 1%, well below alpha/2 = 2.5%). If its peak is below `c_m`, the whole mode is outside the
region, and its mass counts toward p, up to alpha. The reaction is **all or nothing**. As the window
changes and the mode's peak crosses `c_m`, the bound jumps by the width of the gap. This is what
lets the KDE bound react to a secondary lower-tail mode (the author's hypothesis), and it is also
why the bound can be jumpy (section 8). The sample HDI is a single interval, so it never contains a
detached mode. On a 20,000-point sample of this mixture it reports -2.66 and ignores the mode, while the KDE
region is `[-5.26, -4.72] ∪ [-2.16, 2.11]`
(`test_bimodal_kde_region_has_the_left_mode`).

## 4. What violation rate to expect

If the predictive density on day t were correct, the violation would be Bernoulli(`p_t`), with
`p_t` changing from day to day. The expected rate is `mean(p_t)`, not alpha:

| case | expected violation rate |
|---|---|
| symmetric unimodal | alpha/2 |
| long left tail (equities) | between alpha/2 and alpha |
| long right tail | below alpha/2 |
| left mode inside the region | well below alpha/2 |
| left mode outside the region | up to alpha |

Measured over the full period (1000-day window). "implied" is the in-window `mean(p_t)`, "viol" is
the out-of-sample violation rate, and "hist" is the violation rate of the historical-simulation
quantile at the same alpha:

| symbol | alpha | KDE implied | KDE viol | Emp. implied | Emp. viol | hist viol |
|---|---|---|---|---|---|---|
| IBM | 1%   | 0.36% | 0.63% | 0.61% | 0.82% | 1.37% |
| IBM | 2.5% | 1.17% | 1.63% | 1.44% | 2.08% | 3.10% |
| IBM | 5%   | 2.60% | 3.10% | 2.73% | 3.35% | 5.56% |
| MO  | 1%   | 0.47% | 0.68% | 0.66% | 0.87% | 1.27% |
| MO  | 5%   | 2.65% | 2.92% | 2.80% | 3.22% | 5.37% |
| QQQ | 1%   | 0.45% | 0.67% | 0.57% | 0.89% | 1.41% |
| QQQ | 5%   | 2.57% | 2.75% | 2.69% | 3.00% | 4.69% |

Across all 20 symbols the 5% violation rate is 2.4-3.2% for KDEHDI and 2.7-3.7% for EmpiricalHDI.
Three points stand out:

1. At 5% and 2.5% the implied level is close to alpha/2, slightly above it at 5%, as the mild
   negative skew predicts.
2. At 1% the KDE implied level is *below* alpha/2 (0.36-0.47%). Small detached pieces in the far
   tail pull the bound down (section 8).
3. Observed rates exceed the implied ones by a factor of 1.1-1.8. Historical simulation also
   exceeds alpha (1.37% at 1%). This is volatility clustering, which a 1000-day i.i.d. window
   ignores, and is not an HDI effect.

## 5. Consequences for backtesting

- **Kupiec against alpha tests the wrong null.** A perfect HDI model has violation rate
  `mean(p_t)`, about alpha/2, so Kupiec at alpha will reject it. That rejection says nothing about
  the model's quality. A fair coverage test compares the violation count with the
  Poisson-binomial law of independent Bernoulli(`p_t`) trials, whose mean is `sum p_t`. This needs
  `p_t`, which both models can compute (KDE: `mean Phi((bound - x_i)/h)`; empirical: the share of
  window points `<= bound`), but the current output contract has no column for it. **Suggestion
  for the coordinator:** add an optional `"level"` measure, or have the backtest compute `p_t`.
- **Christoffersen independence** is unaffected: clustering of violations is meaningful for any
  threshold.
- **Pinball loss and FZ0 at alpha** are consistent scoring functions for the pair
  (alpha-quantile, alpha-ES). The HDI pair is (quantile, ES) at level `p_t` instead, so scored at
  alpha it is penalised as a mis-specified quantile. Diebold-Mariano comparisons against true VaR
  estimators under these losses favour the quantile methods mechanically. They do not test the
  author's hypothesis.
- **What can test the hypothesis:** on days when the KDE region has a detached lower piece, do
  violations or large losses occur more often than `p_t` predicts? And is that more often than
  for the same statistic computed on i.i.d. data with no lower mode (section 8)?

## 6. ES under the same density

`ES = -E[r | r <= bound]`: the expected loss on a breach day. For `EmpiricalHDI` it is the mean of
the window points `<= bound` (the bound point is included, so the set is never empty). For
`KDEHDI` it is exact under the Gaussian mixture:
`E[r 1{r <= b}] = mean_i (x_i Phi(z_i) - h phi(z_i))`, with `z_i = (b - x_i)/h`. ES >= VaR holds by
construction. I included it because breach severity is the natural companion of a breach
probability, and it costs little. It is the ES at level `p_t`, not alpha, so the FZ0 score of the
backtest (which uses alpha) does not apply to it (section 5). Treat it as a diagnostic.

## 7. The two estimators in detail

### EmpiricalHDI
- `k = ceil((1 - alpha) n)` points: the smallest count whose share reaches the mass. arviz holds
  `floor(m n) + 1` points, one more when `m n` is an integer. With n = 1000 that is the case at
  every configured alpha (990/975/950 here vs 991/976/951 in arviz). The tests check equality with
  arviz at the same count.
- Ties in width go to the leftmost interval (arviz's `argmin`).
- Fully vectorised (`forecast_windows`): one sort per window. About 0.5 s per symbol.

### KDEHDI
- **Bandwidth: Silverman's robust rule** `h = 0.9 min(sd, IQR/1.349) n^(-1/5)` (default), with
  Scott's `1.06 sd n^(-1/5)` or a fixed float as options. Reasons for fat-tailed returns:
  (i) the sd is dominated by a few crashes, so Scott's h jumps when a crash enters or leaves the
  window, while the IQR term ignores them; (ii) for heavier-than-normal tails the optimal h is
  below the normal reference, and Scott oversmooths: on IBM, Scott's h is 1.54x Silverman's
  (median), about 0.0042 vs 0.0027; (iii) the author's smefit HDI also uses Silverman's rule.
  The cost is more small bumps in the far tail (section 8). Note that scipy's
  `gaussian_kde(bw_method="silverman")` is *not* this rule: it scales the sd alone.
- **Density:** the points are linearly binned onto a uniform grid running from the window minimum
  minus `pad` bandwidths to its maximum plus `pad` bandwidths (default `grid_size = 2048`,
  `pad = 6`), then convolved with the sampled Gaussian by FFT, zero-padded so it does not wrap
  around. The density is normalised to unit integral on its grid.
- **Level:** between grid points the density is taken as linear. For that density the mass of
  `{f >= c}` is exact and piecewise quadratic in c. In a cell rising from lo to hi, the part above
  c holds `dx (hi^2 - c^2) / (2 (hi - lo))`. One sorted sweep over the cell values gives the mass
  at every breakpoint, and c is solved in closed form in the bracketing segment. No bisection is
  needed, and there is no O(dx) step error from counting whole grid cells.
- **Region:** the stretches where `f >= c`, with each edge linearly interpolated (as in smefit's
  `_above`). The bound is the first crossing.
- Checks: the region holds `1 - alpha` under the *exact* (ungridded) KDE to within 2e-5, and the
  exact density at every edge equals c to within 0.2% (`test_region_mass_and_level`).

**Grid convergence.** Maximum bound error against a 32768-point grid, over 217 IBM windows spread
across 1984-2026, in log-return units:

| grid | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|
| max error | 4.0e-4 | 1.1e-4 | 2.3e-5 | 5.4e-6 | 1.7e-6 | 3.8e-7 |

That is second order (about 4x per doubling). At 2048 the error is about 1e-4 of a typical bound
(0.03). On synthetic t(3) windows the *median* error behaves the same way (3e-4 h at 2048). The
*maximum* is not smooth: where a small tail piece barely clears the level, the bound moves by
`dc / f'(bound)` and f' is small there. If the piece appears or vanishes between grids, the bound
jumps by a whole gap (2.2 h at 256 points, 1.5% of h at 2048). `pad` beyond 4 makes no
difference. Runtime: about 1-1.5 ms per window, so 10-15 s for one symbol over 1980-2026 (10,814
forecasts), split between gridding, the level sweep and the ES. The vectorised path is
bit-identical to the loop.

## 8. Monotonicity in alpha, and the tail pieces

**KDEHDI is monotone by construction.** For one density, a larger mass needs a lower level, and
level sets are nested: `c' < c` implies `{f >= c} ⊆ {f >= c'}`. The lowest point of a larger set
can only be lower. Pieces merging as the level falls does not break this, because merging enlarges
the region (it could move "the lower end of the main piece", but not the lowest endpoint). The
same argument holds for the gridded, piecewise-linear density, and the first-crossing interpolation
is monotone in c, so this is exact in floating point. Observed: 0 breaks on all 20 symbols over the
full period, and 0 on a 150-level alpha grid in multimodal tests.

**EmpiricalHDI is not monotone.** The shortest interval with k points need not contain the
shortest interval with fewer points. With points `0, 0.05 | 1, 1.1, 1.2`, the 2-point HDI is
`[0, 0.05]` and the 3-point HDI is `[1, 1.2]`. On real data the split of the excluded tail points
between left and right flips between levels. The engine's `validate_output` fails for
EmpiricalHDI on 19 of the 20 symbols (all but IBM). Over 10,814 forecast days, MO has 279 days
with `VaR_1% < VaR_2.5%` and 46 with `VaR_2.5% < VaR_5%`, and CAT has 233 and 87. Most symbols
have tens of such days. Nothing is clipped. The
tests run every other contract check on EmpiricalHDI and assert the ordering failure explicitly. A
"nested" sample HDI (each interval forced to contain the previous one) would make the 1% bound
depend on whether 5% was also requested, so I did not add one. That decision is for the author.

**Tail pieces are common, and mostly noise.** A single isolated return makes a bump of height
`1/(n h sqrt(2 pi))`, about 0.15 for IBM. The 99% level is about 0.39, so roughly three returns
within a bandwidth or so clear it and form a detached piece (figure, panel d: three returns near
-6% in the window from 2012 to April 2016). Share of windows whose region has more than one piece (Silverman):

| data | 99% | 97.5% | 95% |
|---|---|---|---|
| IBM (217 windows, 1984-2026) | 78% | 38% | 7% |
| i.i.d. Student-t(4), n = 1000 | 71% | 28% | 8% |
| i.i.d. Student-t(3), n = 1000 | 86% | 54% | 17% |
| i.i.d. normal | 0% | 0% | 0% |
| (Scott, t(4)) | 31% | 4% | 0% |

So multi-piece regions occur at real-data rates on i.i.d. samples from a **unimodal** fat-tailed
law. A detached lower piece is not, by itself, evidence of a lower-tail mode: it is the KDE
resolving the random clustering of the few tail points. To support the hypothesis, the real-data
statistic has to beat a null like this one (e.g. a bootstrap of the window, or a fitted Student-t).
These pieces also make the 1% bound jumpy: the 99.9th percentile of the daily change in the KDE
1% bound is 32-42% of its level (IBM, MO), against about 10% for the historical quantile.
EmpiricalHDI is jumpy too (about 20% at every level), because the tail split flips.

## 9. What I took from the author's smefit HDI (PR #137), and what I changed

Source: `LucaMantani/new_smefit` PR #137 "HDI credible intervals", `smefit/credible_intervals.py`
at commit `af809d5`. Reused with the author's permission and credited in the module docstring.

**Taken:**
- One **common density threshold** for all pieces of the region, rather than gluing per-mode
  intervals. The PR review showed that gluing inflates the mass, and that is why the PR switched.
- The region as the stretches where the density is at least the threshold, with **each edge
  linearly interpolated** between grid points (`_above` there, `_pieces` here, nearly verbatim).
- The density **normalised to unit integral on its own grid**.
- **Silverman's rule** as the default bandwidth, and its stated cost: it can merge a narrow mode
  behind a shallow dip. For the *lowest endpoint* this matters less than for the pieces, because a
  merged mode still pulls the region's lowest point down to it.
- Testing the mass inside the region **from both sides** (not more, not less than `1 - alpha`).

**Changed, and why:**
- **No arviz or getdist at runtime.** The module must stay numpy/scipy only. arviz is used only in
  the tests, as a reference for the sample HDI.
- **No mode count and no per-mode KDE.** smefit splits the draws by mode so that each narrow
  posterior mode gets its own bandwidth. Here the "modes" of interest are a handful of tail
  returns. Splitting there would give each cluster a bandwidth estimated from 3-5 points, which is
  noise. One KDE of the whole window is the honest estimator.
- **The threshold comes from the mass of the region under the grid density, not from a percentile
  of the densities at the draws.** The percentile rule puts the threshold between draws, so its
  resolution is 1/n. That is fine for posteriors with thousands of draws, but at n = 1000 and
  alpha = 1% only 10 points lie outside the region. The grid integral is exact for the
  interpolated density and converges at second order.
- **No hard bounds.** Returns have no support edge, so getdist's boundary correction is not needed.
- **No Kish effective size.** smefit sizes the bandwidth with Kish's effective number of draws
  because nested sampling repeats draws artificially. Here the repeats are almost all zero returns
  (6-12% of the early windows: price unchanged), which are real outcomes. On the first
  window of each US symbol, Kish gives `n_eff` of 70-350 instead of 1000, which would widen h by
  1.2-1.7x for no reason.
- **No zero-width-point special case.** A repeated value (the zero returns) gets an ordinary
  kernel bump. It never reaches the lower tail.
