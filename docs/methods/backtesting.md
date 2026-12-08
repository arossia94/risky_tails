# Backtesting: what the tests check and how to read the tables

Code: `src/tailrisk/backtest.py` (pure functions), `src/tailrisk/run.py` (CLI). Run with
`python -m tailrisk.run [--methods ...] [--symbols ...]`.

## Setup
Each day t a method gives `VaR_t(alpha)`, a positive loss, from data before t. Define the violation
indicator

    I_t = 1[ r_t < -VaR_t ]

If the forecast is a correct conditional alpha-quantile, then `P(I_t = 1 | F_{t-1}) = alpha` for every t.
That single statement has two parts, and the tests split it:

1. **Coverage**: `E[I_t] = alpha` (the right frequency).
2. **Independence**: `I_t` is not predictable from the past (violations do not cluster).

A good VaR forecast has `I_t` i.i.d. Bernoulli(alpha). The tests below check this hypothesis; the scoring
rules compare forecasts without needing it to hold.

### Why a correct forecast gives i.i.d. violations
Independence is not automatic. `I_t` depends on `r_t` and on `VaR_t`, which is computed from past returns, and
returns are not independent (volatility clusters). Each `I_t` being Bernoulli(alpha) on its own says nothing
about the joint law. What gives independence is the condition on the *conditional* probability.

Let `F_{t-1}` be the information up to day t-1. It contains all past returns and forecasts, so it also
contains `I_1, ..., I_{t-1}`. Assume

    P(I_t = 1 | F_{t-1}) = alpha   for every t, whatever the past.

Take `A = {I_1 = i_1, ..., I_{n-1} = i_{n-1}}` and `B = {I_n = i_n}`. Then

    P(A and B) = E[ 1_A 1_B ]                  (a probability is the expectation of an indicator)
               = E[ E[ 1_A 1_B | F_{n-1} ] ]   (tower property)
               = E[ 1_A P(B | F_{n-1}) ]       (A is known given F_{n-1}, so 1_A comes out)

The expectation is there because `P(B | F_{n-1})` is in general a random variable: the chance of a violation
tomorrow depends on which past occurred. It is the law of total probability for a continuous past; with
countably many pasts it reads `sum over pasts w in A of P(B | past = w) P(past = w)`.

Under the assumption, `P(B | F_{n-1}) = alpha^{i_n} (1 - alpha)^{1 - i_n}` is the same constant for every past,
so it comes out of the expectation:

    P(A and B) = alpha^{i_n} (1 - alpha)^{1 - i_n} P(A)

and by induction `P(I_1 = i_1, ..., I_n = i_n) = prod_t alpha^{i_t} (1 - alpha)^{1 - i_t}`: the `I_t` are
i.i.d. Bernoulli(alpha), and the count is Binomial(n, alpha).

- **The martingale wording.** The literature (Christoffersen 1998) writes the condition as
  `E[I_t - alpha | F_{t-1}] = 0`, i.e. `I_t - alpha` is a martingale difference sequence. In general a
  martingale difference sequence only has *uncorrelated* terms (ARCH returns have conditional mean 0 but a
  conditional variance that depends on the past). The binary case is special: a {0, 1} variable's
  distribution is fixed by its mean, so a constant conditional mean fixes the whole conditional law, which
  is the step the induction uses.
- **Volatility clustering alone does not make violations dependent.** If the forecast tracks the conditional
  quantile exactly, the `I_t` are independent even though the returns are not. Violations cluster only when
  `P(I_t = 1 | F_{t-1})` moves with the past, for example for a model that reacts slowly to volatility: the
  true probability rises above alpha in turbulent periods and falls below it in calm ones.
- **What the tests split.** A wrong *level* (the conditional probability differs from alpha on average) is what
  Kupiec detects; a wrong *timing* (alpha on average but varying with the past) is what Christoffersen detects.
- **Varying levels (the HDI implied-level test, below).** Now `P(I_t = 1 | F_{t-1}) = p_t`, where `p_t` is
  computed from the past. The expectation step leaves `E[ 1_A p_n^{i_n} (1 - p_n)^{1 - i_n} ]`, and `p_n` is a
  random variable that depends on the past, *including* `I_1, ..., I_{n-1}`, so it does not come out as a
  constant and the joint law does not factorize. Only if the `p_t` were fixed numbers would the `I_t` be
  independent Bernoulli(`p_t`) with a Poisson-binomial count. What does hold in general: `M_n = sum_t (I_t - p_t)`
  is a martingale with mean 0 and predictable variance `sum_t p_t (1 - p_t)`, so `level_z` is asymptotically
  N(0, 1) by the martingale central limit theorem (when that variance grows without bound). The exact
  Poisson-binomial p-value treats the realised `p_t` as fixed: it is a close approximation, not an exact
  result.

## Kupiec proportion of failures (unconditional coverage)
- Null: `I_t` i.i.d. Bernoulli(alpha). With x violations in n days, the likelihood ratio is
  `LR_uc = -2 [ l(alpha) - l(x/n) ]`, `l(p) = x ln p + (n-x) ln(1-p)`, asymptotically chi2(1).
- It only looks at the count, not the timing. Two methods can have identical counts, one with isolated
  violations and the other with a crisis cluster.
- Zero or all violations are handled with the convention `0 ln 0 = 0` (no NaN). Example: x = 0 gives
  `LR = -2 n ln(1-alpha)`.
- **Power at 1% with about 9,000 days.** Expected violations are 90, with standard deviation about 9.5.
  Exact power of the 5% test against true violation rates:

  | true rate | 0.75% | 0.85% | 1.2% | 1.3% | 1.5% | 2% |
  |---|---|---|---|---|---|---|
  | power | 0.73 | 0.33 | 0.44 | 0.76 | 0.99 | 1.00 |

  So a method that is off by 30% (1.3% instead of 1%) is only caught three times in four, and an error
  of 15% is mostly missed. Over-conservative methods (rate under alpha) are as hard to flag as
  over-aggressive ones. With the 1000-day window and a short sample (DAX names, QQQ: about 6,000 days) power
  is lower. Failing to reject is not evidence of correctness.

## Christoffersen independence and conditional coverage
- Model the violation sequence as a first-order Markov chain with transition probabilities
  `pi_01 = P(I_t=1 | I_{t-1}=0)` and `pi_11 = P(I_t=1 | I_{t-1}=1)`. Null: `pi_01 = pi_11`
  (yesterday's violation tells nothing about today's).
- `LR_ind` compares the likelihood under one common `pi` to the one with separate `pi_01`, `pi_11`;
  chi2(1). Inputs are the four transition counts `n00, n01, n10, n11`.
- **What it catches**: violation clustering, typically volatility clustering that the method did not
  track. A method with a long window reacts slowly after a shock, so one violation is followed by more
  (`pi_11 >> pi_01`). Historical simulation with 1000 days is the textbook example.
- It does not test the frequency. Constant violations (always or never) have `LR_ind = 0`.
- Conditional coverage: `LR_cc = LR_uc + LR_ind`, chi2(2). It rejects when either part fails.
- Empty cells (for example no violation ever followed by a violation) are handled with `0 ln 0 = 0`; rows
  with no observations contribute nothing.
- This only sees dependence at lag 1. Clusters that come in on a weekly scale are partly picked up,
  but it is not a general independence test.

## Scoring rules: pinball loss, Fissler-Ziegel
Coverage tests answer "is the forecast calibrated?". They cannot rank two calibrated forecasts, and a
constant unconditional quantile also passes Kupiec. A **scoring rule** compares forecasts directly.

- **Pinball loss** of `q_t = -VaR_t`: `rho_alpha(r - q) = (alpha - 1[r < q]) (r - q)`. Under-prediction
  of a loss is penalised with weight `1-alpha`, over-prediction with weight `alpha`.
- **Proper** (in fact consistent for the alpha-quantile): `E[rho_alpha(Y - q)]` is minimised at the true
  alpha-quantile of Y, because its derivative in q is `F(q) - alpha`, which is zero at the quantile, negative
  below and positive above (convex, so a unique minimum when F is strictly increasing). Reporting
  anything else costs expected loss. A forecaster cannot gain by hedging. The test suite verifies the
  argmin on simulated data.
- **Example.** alpha = 5%, VaR = 2%, so q = -0.02. A day with r = -0.05 is a violation and costs
  `0.95 x 0.03 = 0.0285`; a day with r = +0.01 costs `0.05 x 0.03 = 0.0015`. Per unit of distance a violation
  costs `(1 - alpha) / alpha = 19` times more, and that 19:1 balance is what puts the minimum at the
  5% quantile.
- **How much a wrong forecast costs.** Integrating the derivative from the true quantile `q*` to a
  forecast q gives the exact excess expected loss:

      E[rho_alpha(Y - q)] - E[rho_alpha(Y - q*)] = integral from q* to q of (F(x) - alpha) dx
                                                 ~ f(q*) (q - q*)^2 / 2

  It is quadratic in the error near `q*`: small errors cost little, large ones a lot.
- **Fissler-Ziegel FZ0**: the quantile alone is not enough for ES, because ES is not elicitable on its
  own, but the pair (VaR, ES) is. With `v = -VaR`, `e = -ES` (both negative):

      S(v, e, y) = 1[y <= v] (y - v) / (alpha e) + v / e + log(-e) - 1

  This is the FZ0 member of Patton, Ziegel and Chen (2019), strictly consistent for (quantile, ES) and
  homogeneous of degree 0, so scores are comparable across volatility regimes. Lower is better; values
  are negative because of the `log(-e)` term, so only differences matter. It needs `ES > 0`.
  Pinball and FZ0 are only defined for methods that report the necessary columns: `fz0` is empty for VaR-only
  methods.
- Pinball depends on the volatility level of the symbol. Compare methods within a symbol, never levels
  between symbols.

### Coverage and pinball can disagree
The coverage tests ask "is the violation rate right?". Pinball asks "how close is the forecast to the true
conditional quantile, day by day?". Because the excess loss is quadratic in the daily error, the two can rank
methods differently:

- A forecast that is slightly too aggressive on every day misses `q*` by a small amount each day. Its
  violation rate is too high, so Kupiec rejects it, but the pinball cost is small.
- A forecast that does not follow volatility (for example a long-window historical quantile) misses `q*` by a
  lot in turbulent periods, and by a lot in the other direction in calm ones. Its overall violation rate can
  be exactly alpha, so it passes Kupiec, but the large errors make its pinball loss high. Christoffersen
  may catch the clustering of its violations.

So a method can over-violate and still have the lowest pinball loss, if it tracks the changes in volatility
better than the others. This is the pattern to check before reading a pinball ranking as "the best risk
forecast": report the violation rate next to it, and test the pinball differences with Diebold-Mariano.

## Diebold-Mariano
- For methods A and B on the same symbol and alpha, `d_t = L_A,t - L_B,t` with L the pinball loss.
  Null: `E[d_t] = 0` (equal expected loss).
- `DM = mean(d) / sqrt(LRV / n)`, asymptotically N(0, 1), where LRV is a Newey-West long-run variance
  with Bartlett weights and `floor(n^(1/3))` lags. Daily losses are autocorrelated (shared volatility),
  so a plain standard error would be too small.
- **Sign**: `dm_stat > 0` means A has the larger loss (B better).
- The `POOLED` row applies the test to the cross-sectional average (over symbols present that day) of the
  daily loss differences. This accounts for the cross-sectional dependence that a naive sum of per-symbol
  tests would ignore. Note that it weights symbols by their raw loss scale, so high-volatility names
  dominate.
- Many pairs and alphas are tested; p-values are not adjusted for multiplicity.

## Reading the HDI rows
The HDI-VaR at level alpha is the lower end of the highest-density region with mass `1 - 2 alpha` (a 5% VaR
is the 90% HDI, see `docs/engine_spec.md`). For a symmetric unimodal density that is the alpha-quantile, but
in general it is not: when the density is skewed or has a lower-tail mode, the mass below the bound differs
from alpha (it lies in `[0, 2 alpha]`). The author wants to see the actual rate, so every method, HDI or not,
gets the same treatment, and HDI rows get one extra diagnostic.

**Scored at nominal alpha (all methods).**
- `rate` is the empirical violation rate with its 95% Wilson interval (`rate_ci_low`, `rate_ci_high`);
  `rate_over_alpha = rate / alpha` shows the ratio directly. `alpha_in_ci` is True if alpha is in the interval.
- Kupiec, Christoffersen and conditional coverage run against the nominal alpha. For an HDI row a rejection
  means "this bound is not an alpha-quantile". That is a finding about the bound, not a bug.
- Pinball, FZ0 and Diebold-Mariano use only `var` / `es` at nominal alpha. They ask "which forecast is the
  better alpha-quantile", so an HDI bound pays if its true level differs from alpha. The `level` measure never
  enters them (tested).
- `is_hdi` marks HDI methods (set by `run.py` for names beginning with `hdi`; override with
  `run(..., hdi_methods=[...])`).

**Implied-level test (rows whose frame has a `level` measure).** On day t the HDI model says "the probability
that tomorrow's return falls below my bound is `p_t`" (`level_t`, the model's own predictive mass below the
bound). The question is whether the realised violations are consistent with those probabilities.
- Null: `P(I_t = 1 | F_{t-1}) = p_t`, with `p_t` different each day. If the `p_t` were fixed numbers, the
  count `V = sum I_t` would be Poisson-binomial, with mean `sum p_t` and variance `sum p_t (1 - p_t)`. Here
  `p_t` is computed from the past, so that law is an approximation, conditional on the realised levels (see
  "Varying levels" in the Setup section).
- `level_z = (V - sum p_t) / sqrt(sum p_t (1 - p_t))` is a standardised excess (positive: more violations than
  the model implied). Asymptotically N(0, 1) by the martingale central limit theorem.
- `level_p` is the two-sided Poisson-binomial p-value: the total probability of all counts k whose probability
  `f(k)` is not larger than `f(V)`, i.e. `p = sum_{k: f(k) <= f(V)} f(k)` (as in `scipy.stats.binomtest`). For
  a discrete, possibly skewed law, "two-sided" has no canonical definition (doubling the smaller tail is the
  main alternative; it can exceed 1); this one is "how surprising is V, in probability terms", is never below
  `f(V)`, and reduces to the usual exact binomial test when all `p_t` are equal.
- **How good the approximation is.** The review (`reports/review.md`, finding M5) simulated the null exactly,
  with each day's return drawn from the model's own predictive distribution, so the levels feed back on past
  violations. A 5% test then rejected 5.0-5.3% of the time for EmpiricalHDI and 5.7-7.3% for KDEHDI (Monte
  Carlo error about 1 point). Close to nominal, slightly liberal for the KDE.
- Computation: the exact DP recursion `f_t[k] = (1 - p_t) f_{t-1}[k] + p_t f_{t-1}[k-1]`, truncated at
  `mean + 12 sd` (or V if larger). It adds non-negative numbers only, so it is stable, and underflowing entries
  are below 1e-300. About 0.1 s for 10,000 days. (The DFT of the characteristic function is equally exact
  but has absolute error ~1e-16 on every entry, which blurs very small tail probabilities.)
- **How it differs from Kupiec.** Kupiec asks "is the violation rate equal to the fixed number alpha?". This
  test asks "is the violation count what the model itself predicted, day by day?". For a correct
  alpha-quantile `p_t = alpha` and the two coincide (it is then the exact binomial test). For an HDI bound they
  answer different questions: a method can fail Kupiec (its rate is 0.7 alpha because that is what an HDI does)
  and pass the level test (the model knew that), or the other way round (the model's predictive density is
  miscalibrated in the tail).
- **Reading a row.** Compare `rate` with `level_mean` (the average implied rate) and `violations` with
  `level_expected_viol`. If `level_p` is large and `kupiec_p` small, the HDI bound is a consistent but
  different-level bound: the actual rate (`rate`, with its CI) is the quantity to report. If `level_p` is
  small, the predictive distribution is wrong in the lower tail, whatever alpha says. If `level_z < 0`, the
  model over-predicted its own violations (too cautious), and `> 0` means it was too aggressive.
- Power and caveats: volatility clustering alone does not break the null (see Setup), but a model whose
  levels have the wrong timing produces clustered violations and a more dispersed count, so the test can
  reject for timing rather than level, like Kupiec; the Christoffersen columns remain the check on
  clustering. The levels are
  estimated from a window, so they carry estimation error that the test ignores. The pooled row convolves the
  per-symbol distributions and assumes independence across symbols, so treat its p-value as descriptive.
- Methods without `level` have these five columns empty (NaN).

## Output files (`reports/backtest/`)
`by_symbol.csv` (one row per symbol, method, alpha), `pooled.csv` (same columns, `symbol = POOLED`, one row
per method and alpha), `dm_pairwise.csv`, `manifest.json`. Forecasts: `reports/forecasts/<symbol>/<method>.parquet`.

### `by_symbol.csv` and `pooled.csv`
| column | meaning |
|---|---|
| `symbol` | ticker, or `POOLED` |
| `method` | registry name |
| `alpha` | nominal level (0.01, 0.025, 0.05) |
| `is_hdi` | True for HDI methods (the expected rate is not alpha) |
| `n` | number of forecast days |
| `violations` | number of days with `r_t < -VaR_t` |
| `rate` | `violations / n` |
| `rate_ci_low`, `rate_ci_high` | 95% Wilson interval for the rate |
| `alpha_in_ci` | alpha inside that interval |
| `rate_over_alpha` | `rate / alpha` |
| `kupiec_lr`, `kupiec_p` | Kupiec LR_uc and chi2(1) p-value, against nominal alpha |
| `ind_lr`, `ind_p` | Christoffersen independence LR and chi2(1) p-value |
| `cc_lr`, `cc_p` | conditional coverage `kupiec_lr + ind_lr`, chi2(2) p-value |
| `n00`, `n01`, `n10`, `n11` | Markov transition counts (`n01`: no violation then violation) |
| `pinball` | mean pinball loss of `-VaR` at alpha |
| `fz0` | mean FZ0 loss, empty without an ES column |
| `mean_var`, `mean_es` | average forecast VaR and ES (positive losses) |
| `level_mean` | mean implied level `mean_t level_t`; NaN without a `level` measure (all `level_*` columns) |
| `level_expected_viol` | expected violation count `sum_t level_t` |
| `level_var` | `sum_t level_t (1 - level_t)`, the variance of the count under the level null |
| `level_z` | `(violations - level_expected_viol) / sqrt(level_var)` |
| `level_p` | two-sided Poisson-binomial p-value, conditional on the realised levels (probability of all counts no more likely than the observed) |

Pooled rows sum `n`, `violations` and the transition counts across symbols and weight mean losses by `n`.
Pooled level columns: `level_mean` weighted by `n`, expected counts and variances summed, `level_p` from
the convolution of the per-symbol distributions. The pooled tests treat symbols as independent; cross-sectional correlation (common crashes) makes them
reject too often, so treat pooled p-values as descriptive.

### `dm_pairwise.csv`
| column | meaning |
|---|---|
| `symbol` | ticker or `POOLED` |
| `alpha` | level |
| `loss` | scoring rule used (`pinball`) |
| `method_a`, `method_b` | pair, in alphabetical order |
| `n` | days compared |
| `mean_diff` | mean of `L_a - L_b` |
| `dm_stat`, `dm_p` | DM statistic (positive: A worse) and two-sided p-value |

### `manifest.json`
Run time (UTC), git commit and dirty flag, data repo and pinned revision, first/last return dates,
config (window, alphas, seed, refit period, date range), symbols, per-method class and hyperparameters,
timings per (symbol, method) in seconds.
