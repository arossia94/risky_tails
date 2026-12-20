# The HDI bound (HDI-VaR)

Code: `src/tailrisk/methods/hdi.py` (`EmpiricalHDI`, `KDEHDI`, and the control `KDEQuantile`, section 10).
Tests: `tests/test_hdi.py`.
Figure: `docs/methods/img/hdi_cases.png`, made by `docs/methods/img/hdi_figures.py`.

## 1. What is reported

For each day $t$ and level $\alpha$, take the predictive density of tomorrow's log return. Here that is
the density of the last 1000 returns, either raw (empirical) or smoothed (KDE). Take its
highest-density region (HDR) of mass $m = 1 - 2 \alpha$. The HDI-VaR is minus the lowest point of
that region:

$$\text{HDI-VaR}_\alpha = -(\text{lower end of the HDR with mass } 1 - 2 \alpha)$$

So a 5% VaR is compared with the 90% HDI, 2.5% with the 95% HDI, and 1% with the 98% HDI. The author
decided this mapping on 2026-11-22. It replaces the first version, which used mass $1 - \alpha$. The
reason for $2 \alpha$: the region leaves out mass $2 \alpha$ in total, $\alpha$ on each side when the
density is symmetric. For a symmetric unimodal density the lower end is then the $\alpha$-quantile, and
the HDI-VaR *equals* the ordinary VaR (section 3).

Each model reports three measures per $\alpha$:

| measure | meaning |
|---|---|
| `var` | $-\text{bound}$ |
| `es` | $-E[r \mid r \le \text{bound}]$ under the same density: the mean loss on a breach day |
| `level` | the model's own mass below the bound, $P(r < \text{bound})$, always in $[0, 2 \alpha]$ |

## 2. Definitions

**HDR.** For a density $f$ and a mass $m$, the highest-density region is the level set
$R_m = \lbrace x : f(x) \ge c_m \rbrace$, with $c_m$ chosen so that $P(R_m) = m$. It is the shortest set holding
mass $m$. When $f$ is unimodal, $R_m$ is one interval, the **HDI** $[L, U]$. Minimising $U - L$ subject to
$F(U) - F(L) = m$ gives the Lagrange condition $f(L) = f(U)$: the two ends have equal density. When
$f$ is multimodal, $R_m$ can be several intervals, and the bound is the lowest endpoint of the lowest
one.

**Sample HDI** (`EmpiricalHDI`). With $n$ sorted points $s_1 \le ... \le s_n$, take
$k = \lceil m n \rceil$ and choose the shortest $[s_i, s_{i+k-1}]$. This is the standard estimator
(`arviz.hdi(method="nearest")`), and it is one interval by construction. The model uses a *nested*
version across the requested values of $\alpha$ (section 7).

**KDE HDR** (`KDEHDI`). The level set of a Gaussian kernel density estimate. It can be several
intervals.

## 3. How the HDI-VaR relates to the VaR

Call $p = F(\text{bound})$ the **implied level**: the predictive probability of a breach. The `level`
column reports it. The HDR leaves out mass $2 \alpha$, and the part below the bound is a subset of
that, so

$$0 \le p \le 2 \alpha, \qquad \text{equivalently} \qquad \text{bound} \le q_{2 \alpha}.$$

Unlike the VaR, $p$ is not fixed at $\alpha$. Where it falls in $[0, 2 \alpha]$ depends on the shape
(figure, panels a-c).

![HDI-VaR vs quantiles](img/hdi_cases.png)

**Symmetric unimodal (a).** $f(L) = f(U)$ and symmetry give $L = q_\alpha$ exactly. The 5% HDI-VaR
of $N(0, 1)$ is 1.645, the same as the 5% VaR, and $p = \alpha$.

**Skewed unimodal (b).** Start from the equal-tailed interval $[q_\alpha, q_{1-\alpha}]$, which has
the right mass, and slide it while keeping the mass fixed. $dU/dL = f(L)/f(U)$, so sliding right
shortens the interval exactly when $f(q_\alpha) < f(q_{1-\alpha})$. It keeps sliding until the two
densities are equal. Hence:

- **Long left tail** (as for equity returns). The density is lower at $q_\alpha$ than at
  $q_{1-\alpha}$, so $\alpha < p \le 2 \alpha$. The bound lies *above* $q_\alpha$, between $q_\alpha$
  and $q_{2 \alpha}$, and the HDI-VaR is *smaller* than the VaR. It reports less risk.
- **Long right tail.** $p < \alpha$: the bound lies *below* $q_\alpha$, and the HDI-VaR is
  larger than the VaR.

For a skew-normal with shape -5 and $\alpha$ = 5%, the bound is -0.75, between $q_{0.05} = -0.96$ and
$q_{0.10} = -0.64$. The tests check both signs on the exact law and on both estimators, for both the
bound and the level.

**Multimodal (c).** A small left mode (4% of the mass) at $\alpha$ = 2.5% (the 95% region) lies inside
the region because its peak density is above the level $c_m$. The bound is then the mode's left edge
(-5.23), below $q_\alpha = -4.90$, and $p$ is about 0.9%. If its peak is below $c_m$, the whole mode lies
outside the region and its mass counts toward $p$, up to $2 \alpha$. On the same mixture at $\alpha$ = 10%
the bound jumps to the main mode (`test_bimodal_mode_below_level_is_excluded`). The reaction is **all
or nothing**. As the window changes and the mode's peak crosses $c_m$, the bound jumps by the width of
the gap. This is how the KDE bound can react to a secondary lower-tail mode (the author's
hypothesis), and it is also why it can be jumpy (section 9). The sample HDI is a single interval, so
it never contains a detached mode. On a 20,000-point sample of this mixture it reports -2.66 and
ignores the mode, while the KDE region is $[-5.26, -4.72] \cup [-2.16, 2.11]$.

## 4. What violation rate to expect

If the predictive density on day $t$ were correct, the violation on day $t$ would be $\text{Bernoulli}(p_t)$, and
the expected rate would be $\text{mean}(p_t)$, the mean of the `level` column:

| shape | implied level $p$ | HDI-VaR vs VaR |
|---|---|---|
| symmetric unimodal | $= \alpha$ | equal |
| long left tail (equities) | in $(\alpha, 2 \alpha]$ | smaller |
| long right tail | $< \alpha$ | larger |
| left mode inside the region | well below $\alpha$ | larger |
| left mode just outside the region | up to $2 \alpha$ | smaller |

Over the full period for all 20 symbols (1000-day window), as the mean across symbols with the range
in brackets. "level" is $\text{mean}(p_t)$; "viol" is the out-of-sample violation rate. The last column is
historical simulation at the same $\alpha$, for comparison:

| $\alpha$ | KDE level | KDE viol | Emp. level | Emp. viol | hist. sim. viol |
|---|---|---|---|---|---|
| 1%   | 0.94% (0.82-1.04) | 1.18% (0.98-1.38) | 1.02% (0.87-1.13) | 1.44% (1.26-1.76) | 1.30% (1.14-1.52) |
| 2.5% | 2.51% (2.36-2.65) | 2.73% (2.42-3.21) | 2.55% (2.36-2.72) | 3.06% (2.75-3.68) | 2.83% (2.52-3.35) |
| 5%   | 5.08% (4.83-5.45) | 5.13% (4.74-5.70) | 5.11% (4.72-5.53) | 5.59% (4.98-6.38) | 5.25% (4.69-5.88) |

The implied levels sit close to $\alpha$: daily returns over a 1000-day window are nearly symmetric in
the body. At 5% they are slightly above $\alpha$, which fits a mild left skew. At 1% the KDE level is
slightly *below* $\alpha$, because small detached pieces in the far tail pull the bound down
(section 9). Realised rates exceed the implied ones. Historical simulation exceeds $\alpha$ in the same
way: the i.i.d. window ignores volatility clustering, so this is not an HDI effect. EmpiricalHDI has
the highest violation rates of the three. Its bound is a single sample point, and the split of the
excluded points between the tails is noisy (section 7).

## 5. Consequences for scoring at nominal $\alpha$

The author decided to score the HDI-VaR at the nominal $\alpha$ with the same tests and losses as every
other VaR (Kupiec, Christoffersen, pinball, FZ0, DM). What that means:

- **Kupiec at $\alpha$** asks whether the HDI-VaR has the right coverage *as a VaR*. A correct
  predictive density passes when it is close to symmetric. When it is skewed or multimodal it fails,
  because $p$ differs from $\alpha$. The rejection then reflects the shape of the density, not a bad model.
- **The `level` column separates the two.** The expected number of violations is $\sum_t p_t$, and a
  Poisson-binomial coverage test against the time-varying $p_t$ asks whether the model is right
  about *its own* breach probability. The backtest runs this as a diagnostic.
- **Christoffersen independence** is unaffected: clustering of violations matters for any threshold.
- **Pinball loss and FZ0 at $\alpha$** are consistent scores for the ($\alpha$-quantile, $\alpha$-ES) pair.
  The HDI pair is (quantile, ES) at level $p_t$, so these losses charge it for the distance between
  $p_t$ and $\alpha$. With levels this close to $\alpha$ on real data (section 4) the charge is small, but
  part of any loss gap is this mismatch, not a forecasting failure.
- **Testing the hypothesis.** On days when the KDE region has a detached lower piece, do violations
  or large losses occur more often than $p_t$ predicts? And is that more often than on i.i.d. data
  with no lower mode (section 9)? For coverage and losses at nominal $\alpha$, compare `hdi_kde` with
  its control `kde_quantile` (section 10), not with historical simulation.

## 6. ES under the same density

$\text{ES} = -E[r | r \le \text{bound}]$, the expected loss on a breach day. For `EmpiricalHDI` it is the mean of the
window points $\le \text{bound}$ (the bound point is included, so the set is never empty). For `KDEHDI` it is
exact under the Gaussian mixture: $E[r 1[r \le b]] = \frac{1}{n} \sum_i (x_i \Phi(z_i) - h \phi(z_i))$, with
$z_i = (b - x_i)/h$. $\text{ES} \ge \text{VaR}$ holds by construction. Breach severity is the natural companion of a
breach probability, and it costs little. It is the ES at level $p_t$, so the same caveat about FZ0 at
$\alpha$ applies (section 5).

## 7. EmpiricalHDI: finite-sample reversal and the nested fix

**Point count.** $k = \lceil (1 - 2 \alpha) n \rceil$: 980 / 950 / 900 of 1000. arviz holds
$\lfloor m n \rfloor + 1$ points, one more when $m n$ is an integer, which is the case here. With one $\alpha$
requested, the interval equals arviz's at the same count (tested). The author kept $\lceil m n \rceil$ (decision
of 2026-11-22): it excludes exactly $2 \alpha n$ points (20 / 50 / 100), so in the symmetric case about
$\alpha n$ fall in each tail and the implied level is centred on $\alpha$. arviz's count excludes
$2 \alpha n - 1$, which biases the level down by half a point (0.95% instead of 1% at $\alpha$ = 1%).

**The reversal.** The population HDRs are nested: a smaller mass gives a subset. The *sample*
shortest intervals need not be. Example with five points $0, 1/16 \mid 1, 9/8, 5/4$: the shortest
2-point interval is $[0, 1/16]$ and the shortest 3-point interval is $[1, 5/4]$. The bound for the
smaller mass (larger $\alpha$) is 0, *below* the bound for the larger mass, which is 1. So
$\text{VaR}_ {0.2} = -1 < \text{VaR}_ {0.3} = 0$: the VaR rises with $\alpha$. This happens when two candidate
intervals have nearly the same width, so a few points decide which side the excluded points come
from.

**It vanishes as $n$ grows.** The sample HDI converges to the population HDR, which is nested, and
near-ties between distant intervals become rare. Rate and size for the plain estimator on i.i.d.
Student-t(3) windows (unit scale; multiply by about 0.015 for return units), counting windows where
any of the three configured values of $\alpha$ is out of order:

| $n$ | windows | reversal rate | median size | max size |
|---|---|---|---|---|
| 250   | 40,000 | 2.09% | 0.14  | 1.35 |
| 1000  | 20,000 | 0.10% | 0.047 | 0.12 (about $1.7 \times 10^{-3}$ in returns) |
| 4000  | 5,000  | 0 | - | - |
| 16000 | 1,500  | 0 | - | - |

On the real data the plain estimator reverses on 348 of 190,368 symbol-days (0.18%). TXN has
the most, 50 of 10,814, and 8 symbols have none. A larger window would also cure this, but it is not
the fix used. The window is shared by all methods (`config.WINDOW`), and a longer one trades a
0.1% ordering defect for more non-stationarity in every forecast.

**The nested fix (author's decision).** Sort the requested values of $\alpha$ ascending, so the masses are
descending. The largest-mass interval is the plain shortest one. Each next interval is the shortest
one with its point count *inside the previous interval*. The intervals are then nested, and the
HDI-VaR is non-increasing in $\alpha$ at any $n$, so `validate_output` holds with no exemption. In the
example, the 2-point interval is searched inside $[1, 5/4]$ and gives bound 1, with no reversal.
On $t_3$ windows with $n = 1000$ the nested and plain lower ends agree in **99.74%** of windows, for all
three values of $\alpha$ at once. The cost: **the bound at one $\alpha$ depends on which other values of $\alpha$ were
requested.** The smallest $\alpha$ (largest mass) always gets the plain interval, but a 5% bound
computed alone can differ from the 5% bound computed together with 1% and 2.5%. That happens in
about 0.3% of $t_3$ windows. The engine always passes `config.ALPHAS`, so the outputs are
reproducible.

**A second finite-sample effect: a noisy split.** The width of the $k$-point interval, as a function
of its start, is flat near its minimum. The start, and with it the split of the excluded points
between the tails, converges only at rate $n^{-1/3}$, not $n^{-1/2}$ (cube-root asymptotics). On
$N(0, 1)$ at $\alpha$ = 5%, the standard deviation of the level is:

| $n$ | EmpiricalHDI | KDEHDI | binomial $\sqrt{\alpha (1 - \alpha) / n}$ |
|---|---|---|---|
| 1000 | 0.0098 | 0.0043 | 0.0069 |
| 4000 | 0.0063 | 0.0025 | 0.0034 |
| 20,000 | 0.0039 | 0.0014 | 0.0015 |

So the empirical level is noisier than binomial, and the KDE level is less noisy at small $n$.

**The reported level is not the true chance of a violation.** On i.i.d. data (4000 windows of $n = 1000$)
the true chance is known. The average over windows, in %, is:

| data | $\alpha$ | EmpiricalHDI level / true | KDEHDI level / true | historical true |
|---|---|---|---|---|
| normal | 1% | 1.01 / 1.23 | 1.00 / 0.90 | 1.10 |
| normal | 2.5% | 2.50 / 2.79 | 2.50 / 2.28 | 2.60 |
| normal | 5% | 4.98 / 5.34 | 5.00 / 4.65 | 5.09 |
| $t_3$ | 1% | 1.00 / 1.20 | 0.87 / 0.96 | 1.10 |
| $t_3$ | 2.5% | 2.49 / 2.74 | 2.43 / 2.45 | 2.60 |
| $t_3$ | 5% | 4.99 / 5.30 | 4.98 / 4.88 | 5.08 |

EmpiricalHDI violates 0.2 to 0.4 points more often than its level says, even with no volatility
clustering. KDE smoothing widens the fitted density, which tends to lower its true chance.

**Where the EmpiricalHDI gap comes from.** (This decomposition is from the review, `reports/review.md`
finding M1. I checked it with a separate simulation.) Index the bound as an order statistic: the
bound is $s_{(i+1)}$, the $(i+1)$-th smallest of the $n$ window points, so $i$ points lie strictly below it
and the level is $i/n$. The true chance is $F(s_{(i+1)})$. Add and subtract $(i+1)/(n+1)$:

$$\text{true} - \text{level} = \underbrace{\left[ F(s_{(i+1)}) - \frac{i+1}{n+1} \right]}_{\text{(b) selection}} + \underbrace{\left[ \frac{i+1}{n+1} - \frac{i}{n} \right]}_{\text{(a) order-statistic offset}}$$

- **(a) The order-statistic offset.** For a continuous $F$ and an index $j$ fixed in advance, $F(s_{(j)})$ is
  $\text{Beta}(j, n + 1 - j)$, with mean $j/(n+1)$. So even a data-independent rule has true chance
  $(i+1)/(n+1)$ while the level says $i/n$. The difference is $(n - i)/(n(n+1))$, about $(1 - p)/(n+1)$:
  0.099 / 0.097 / 0.095 points at $\alpha$ 1 / 2.5 / 5% and $n = 1000$. This part is not specific to the
  HDI. Historical simulation has it too: on the same i.i.d. windows its true chance is 1.10 / 2.60 /
  5.09% (normal) at nominal 1 / 2.5 / 5%.
- **(b) The selection effect.** The start $i$ is not fixed. It is the argmin of the width over the
  same points the level is computed from. The shortest $k$-point interval tends to be one that holds
  *more* points than its true probability warrants, an in-sample optimism (a winner's curse). Its true
  mass is below that of a fixed-index interval, by 0.24 / 0.38 / 0.52 points (normal). The deficit is
  shared about equally by the two tails, so the lower end sits higher in $F$ than its index suggests.
  The effect grows with $\alpha$ because the start wanders more: its standard deviation is 3.3 / 6.1 /
  9.9 positions on normal windows.
- **Nesting does not contribute.** The nested and the plain estimators differ by at most 0.002 points.
  arviz's count $\lfloor m n \rfloor + 1$ lowers level and truth together and leaves the gap unchanged.

My simulation: 20,000 i.i.d. windows of $n = 1000$ per law, in percentage points. Standard errors are
0.002 to 0.005.

| law | $\alpha$ | level | true | gap | (a) offset | (b) selection | control: fixed $i = \alpha n$ |
|---|---|---|---|---|---|---|---|
| normal | 1%   | 1.001 | 1.223 | +0.222 | +0.099 | +0.123 | gap +0.101, selection +0.002 |
| normal | 2.5% | 2.500 | 2.788 | +0.289 | +0.097 | +0.191 | gap +0.100, selection +0.003 |
| normal | 5%   | 4.998 | 5.351 | +0.353 | +0.095 | +0.258 | gap +0.093, selection -0.002 |
| $t_3$     | 1%   | 1.000 | 1.192 | +0.193 | +0.099 | +0.094 | gap +0.095, selection -0.004 |
| $t_3$     | 2.5% | 2.496 | 2.743 | +0.247 | +0.097 | +0.149 | gap +0.091, selection -0.006 |
| $t_3$     | 5%   | 5.009 | 5.312 | +0.303 | +0.095 | +0.208 | gap +0.087, selection -0.008 |

The control column fixes the start at $\alpha n$ in advance. Its selection term is zero within
noise, and the offset (a) is all that remains. This confirms the split.

**What can be removed, and how.**
- **Part (a) is a matter of definition.** Reporting the level as $(i+1)/(n+1)$ instead of $i/n$
  removes it: that is the exact mean true chance for any start fixed in advance. Two costs. The
  level would no longer be "the share of window points below the bound". And it can exceed $2 \alpha$
  by a hair when the interval sits at the top of the sample, since $(2 \alpha n + 1)/(n+1) > 2 \alpha$.
  The model keeps $i/n$, and its outputs are unchanged. Read the level as about 0.1 points low at
  $n = 1000$, as you would for historical simulation.
- **Part (b) needs a different estimator.** It lives in the bound itself, not in its label. The
  bound is biased upward in $F$ because it was chosen on the same points. No relabelling of the same
  bound removes it without a model of $F$, since its size depends on the law (+0.12 normal against
  +0.09 $t_3$ at 1%). Some estimators avoid it. One option is to choose the start on one part of the
  data and read the bound on another, which costs variance. Smoothing before choosing, as KDEHDI does,
  averages over the gaps the argmin exploits. A simulation-calibrated correction is a third option.
  None of these is used for `hdi_empirical`, which stays as defined.

On real data both parts are present, on top of the clustering excess that every 1000-day i.i.d.
window has. So part of hdi_empirical's over-violation at nominal $\alpha$ is this built-in bias. It is
not evidence of asymmetry or of lower-tail modes.

## 8. KDEHDI in detail

- **Bandwidth: Silverman's robust rule** $h = 0.9 \min(\text{sd}, \text{IQR}/1.349) n^{-1/5}$ (default), with
  Scott's $1.06 \cdot \text{sd} \cdot n^{-1/5}$ or a fixed float as options. Reasons for fat-tailed returns:
  (i) the sd is dominated by a few crashes, so Scott's $h$ jumps when a crash enters or leaves the
  window, while the IQR term ignores them; (ii) for heavier-than-normal tails the optimal $h$ is below
  the normal reference, and Scott oversmooths: on IBM, Scott's $h$ is 1.54x Silverman's (median), about
  0.0042 vs 0.0027; (iii) the author's smefit HDI also uses Silverman's rule. The cost is more small
  bumps in the far tail (section 9). scipy's `gaussian_kde(bw_method="silverman")` is *not* this rule:
  it scales the sd alone.
- **Density:** the points are linearly binned onto a uniform grid running from the window minimum
  minus `pad` bandwidths to its maximum plus `pad` bandwidths (default `grid_size = 2048`,
  `pad = 6`), then convolved with the sampled Gaussian by FFT, zero-padded so it does not wrap
  around. The density is normalised to unit integral on its grid.
- **Level $c$:** between grid points the density is taken as linear. For that density the mass of
  $\lbrace f \ge c \rbrace$ is exact and piecewise quadratic in $c$. In a cell rising from $\text{lo}$ to $\text{hi}$, the part above $c$
  holds $dx (\text{hi}^2 - c^2) / (2 (\text{hi} - \text{lo}))$. One sorted sweep over the cell values gives the mass at
  every breakpoint, and $c$ is solved in closed form in the bracketing segment. No bisection is needed,
  and there is no $O(dx)$ error from counting whole grid cells.
- **Region and bound:** the stretches where $f \ge c$, with each edge linearly interpolated (as in
  smefit's `_above`). The bound is the first crossing.
- **Level and ES:** from the exact (ungridded) KDE, $p = \frac{1}{n} \sum_i \Phi((\text{bound} - x_i)/h)$.
- **Checks:** the region holds $1 - 2 \alpha$ under the exact KDE to within $2 \times 10^{-5}$; the exact density
  at every edge equals $c$ to within 0.2%; and the reported level equals the exact CDF at the bound.

**Grid convergence.** Maximum bound error against a 32768-point grid, over 217 IBM windows spread
across 1984-2026, in log-return units:

| grid | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|
| $\alpha$ 2.5% | $3.9 \times 10^{-4}$ | $8.5 \times 10^{-5}$ | $1.9 \times 10^{-5}$ | $4.7 \times 10^{-6}$ | $8.7 \times 10^{-7}$ | $3.9 \times 10^{-7}$ |
| $\alpha$ 1%   | $2.5 \times 10^{-2}$ | $2.4 \times 10^{-4}$ | $3.0 \times 10^{-5}$ | $8.3 \times 10^{-6}$ | $2.0 \times 10^{-6}$ | $5.7 \times 10^{-7}$ |

The error is second order, about 4x per doubling. At 2048 points it is about $3 \times 10^{-4}$ of a typical
bound (0.03). The $2.5 \times 10^{-2}$ at 256 points and $\alpha$ 1% is a *jump*: on one window a small tail piece
clears the level on the coarse grid but not on the fine one. Near such a piece the bound moves by
$dc / f'(\text{bound})$, with $f'$ small, so the maximum error is not smooth. The median is ($3 \times 10^{-4} h$ at 2048 on
synthetic $t_3$ windows). `pad` beyond 4 makes no difference. Runtime: about 1 ms per window, so 9-20 s
for one symbol over 1980-2026 (10,814 forecasts), on a machine shared with other jobs. The vectorised
path is bit-identical to the loop.

## 9. Monotonicity, and the tail pieces

**KDEHDI is monotone by construction.** For one density, a larger mass needs a lower level, and level
sets are nested: $c' < c$ implies $\lbrace f \ge c \rbrace \subseteq \lbrace f \ge c' \rbrace$. The lowest point of a larger set can only
be lower. Pieces merging as the level falls does not break this, because merging enlarges the region.
It could move "the lower end of the main piece", but not the lowest endpoint. The same argument holds
for the gridded density, and the first-crossing interpolation is monotone in $c$, so this is exact in
floating point. Observed: 0 breaks on all 20 symbols over the full period, and 0 on a 150-level $\alpha$
grid in multimodal tests. EmpiricalHDI is monotone because it is nested (section 7).

**Tail pieces are common, and mostly noise.** A single isolated return makes a bump of height
$1/(n h \sqrt{2 \pi})$, about 0.15 for IBM. The 98% level ($\alpha$ 1%) is about 0.77, so a handful of
returns within a bandwidth or so clear it and form a detached piece. Panel (d) of the figure shows
IBM's window to August 2009: the 2008 crash days around -6% to -4.5% form two detached pieces, and
the 1% bound moves out to -5.9%. Share of windows whose region has more than one piece (Silverman):

| data | $\alpha$ 1% (98%) | 2.5% (95%) | 5% (90%) |
|---|---|---|---|
| IBM (217 windows, 1984-2026) | 50% | 6% | 7% |
| i.i.d. Student-t(4), $n = 1000$ | 34% | 8% | 1% |
| i.i.d. Student-t(3), $n = 1000$ | 63% | 17% | 2% |
| i.i.d. normal | 0% | 0% | 0% |
| (Scott, Student-t(4)) | 7% | 0% | 0% |

So multi-piece regions occur on i.i.d. samples from a **unimodal** fat-tailed law at rates similar to
IBM's. A detached lower piece is not, by itself, evidence of a lower-tail mode: often it is the KDE
resolving the random clustering of the few tail points. To support the hypothesis, the real-data
statistic has to beat a null like this one (for example a bootstrap of the window, or a fitted
Student-t). One cell does exceed the null: at $\alpha$ 5%, IBM has detached lower pieces in 7% of the
sampled windows, against 1-2% for $t_3$ and $t_4$. All of them are a cluster of returns near -3% just below the
main body. They come from one stretch of consecutive windows, so this is one or two episodes rather
than 15 independent cases. It is the kind of signal the hypothesis needs, but it is weak evidence
until compared with a null fitted to IBM itself. These pieces make the 1% bound jumpy. The 99.9th percentile of
its daily change is about 50% of its level on IBM, against 10% for the historical quantile.

## 10. The control: the $\alpha$-quantile of the same KDE (`kde_quantile`)

**What it is.** `KDEQuantile` takes the same Gaussian KDE as `KDEHDI`, with the same window, the same
bandwidth rule and the same default (Silverman). It reports that KDE's ordinary $\alpha$-quantile as the
VaR, instead of the lower end of its HDR of mass $1 - 2 \alpha$. The KDE is a mixture of $n$ normals, so
its CDF is exact:

$$F(q) = \frac{1}{n} \sum_i \Phi\left( \frac{q - x_i}{h} \right).$$

The quantile solves $F(q) = \alpha$ by Newton's method with a bracket (safeguarded Newton, falling
back to bisection), to $|F(q) - \alpha| \le 10^{-12}$. It uses no grid. The ES is the exact mixture ES
below $q$, the same formula as `KDEHDI`'s (section 6). There is no `level` column, because the level is
$\alpha$ by construction.

**Why it is the right comparison.** `hdi_kde` differs from historical simulation in two ways at once.
(i) It smooths: the KDE has variance $s^2 + h^2$ and tails fatter than the sample's, so its lower
quantiles sit further out. (ii) It reads the bound off the HDR instead of a quantile. Any difference
between `hdi_kde` and historical simulation mixes the two. `kde_quantile` keeps (i) and drops (ii), so
`hdi_kde` minus `kde_quantile` isolates what the highest-density construction adds: the skew effect of
section 3 and the reaction to detached lower pieces (section 9). The review found that the good
coverage of `hdi_kde` may come from (i) alone (`reports/review.md`, finding H1). Only this comparison
can tell. Pinball, FZ0, Diebold-Mariano and the coverage tests all apply to it unchanged.

What to expect where the two should agree:
- **Symmetric unimodal KDE.** The HDR is $[q_\alpha, q_{1-\alpha}]$, so the two coincide up to
  `hdi_kde`'s grid error (tested on mirrored windows, to $10^{-4} h$).
- **i.i.d. windows.** Same 4000 windows of $n = 1000$ per law. The control's true chance is 0.89 / 2.26 /
  4.63% (normal) and 1.03 / 2.48 / 4.87% ($t_3$), at $\alpha$ 1 / 2.5 / 5%. `hdi_kde`'s is 0.89 / 2.28 / 4.64%
  and 0.96 / 2.46 / 4.90%. Smoothing makes both conservative on normal data. The HDR changes little,
  except at 1% on $t_3$, where the detached tail pieces push `hdi_kde`'s bound further out.
- **Where they differ.** A left-skewed KDE puts the HDI bound *above* the quantile (smaller VaR,
  section 3). A detached lower piece inside the region puts it *below* (larger VaR). If the hypothesis
  holds, `hdi_kde` should beat `kde_quantile` on the days with a detached lower piece. That is the
  conditional comparison to make, against the null of section 9.

On three symbols over the full period (IBM, TXN, KO), the violation counts reproduce the reviewer's
independent KDE quantile exactly, at all three values of $\alpha$. Runtime: about 8-9 s per symbol over 1980-2026
(10,814 forecasts). Each Newton step evaluates the full mixture CDF, and a handful of steps reach the
tolerance. The vectorised path is bit-identical to the loop.

## 11. What I took from the author's smefit HDI (PR #137), and what I changed

Source: `LucaMantani/new_smefit` PR #137 "HDI credible intervals", `smefit/credible_intervals.py`
at commit `af809d5`. Reused with the author's permission and credited in the module docstring.

**Taken:**
- One **common density threshold** for all pieces of the region, rather than gluing per-mode
  intervals. The PR review showed that gluing inflates the mass, and that is why the PR switched.
- The region as the stretches where the density is at least the threshold, with **each edge linearly
  interpolated** between grid points (`_above` there, `_pieces` here, nearly verbatim).
- The density **normalised to unit integral on its own grid**.
- **Silverman's rule** as the default bandwidth, and its stated cost: it can merge a narrow mode behind
  a shallow dip. For the *lowest endpoint* this matters less than for the pieces, because a merged mode
  still pulls the region's lowest point down to it.
- Testing the mass inside the region **from both sides** (not more, not less than $1 - 2 \alpha$).

**Changed, and why:**
- **No arviz or getdist at runtime.** The module must stay numpy/scipy only. arviz is used only in the
  tests, as a reference for the sample HDI.
- **No mode count and no per-mode KDE.** smefit splits the draws by mode so that each narrow posterior
  mode gets its own bandwidth. Here the "modes" of interest are a handful of tail returns. Splitting
  there would give each cluster a bandwidth estimated from 3-5 points, which is noise. One KDE of the
  whole window is the honest estimator.
- **The threshold comes from the mass of the region under the grid density, not from a percentile of
  the densities at the draws.** The percentile rule puts the threshold between draws, so its
  resolution is $1/n$. That is fine for posteriors with thousands of draws, but at $n = 1000$ and $\alpha$ =
  1% only 20 points lie outside the region. The grid integral is exact for the interpolated density
  and converges at second order.
- **No hard bounds.** Returns have no support edge, so getdist's boundary correction is not needed.
- **No Kish effective size.** smefit sizes the bandwidth with Kish's effective number of draws because
  nested sampling repeats draws artificially. Here the repeats are almost all zero returns (6-12% of
  the early windows: price unchanged), which are real outcomes. On the first window of each US symbol,
  Kish gives $n_{\text{eff}}$ of 70-350 instead of 1000, which would widen $h$ by 1.2-1.7x for no reason.
- **No zero-width-point special case.** A repeated value (the zero returns) gets an ordinary kernel
  bump. It never reaches the lower tail.
