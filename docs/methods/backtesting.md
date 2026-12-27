# Backtesting

- __Code__: 
  - `src/tailrisk/backtest.py`: pure functions
  - `src/tailrisk/run.py`: CLI (command-line interface)   
- __Usage__: `python -m tailrisk.run [--methods ...] [--symbols ...]`

## Setup
Each day $t$ a method gives $\text{VaR}_t(\alpha)$, a positive loss, from data before $t$. Define the violation
indicator
  $$I_t = 1[ r_t < -\text{VaR}_t ]$$
(Function that is 1 if $r_t<-\text{VaR}_t$, 0 otherwise)

If the forecast is a correct conditional $\alpha$-quantile, then $P(I_t = 1 | F_{t-1}) = \alpha$ for every $t$.
That single statement has two parts:

1. **Coverage**: $E[I_t] = \alpha$ (right frequency).
2. **Independence**: $I_t$ is not predictable from the past (violations do not cluster).

A good VaR forecast has $I_t \sim \text{i.i.d. Bernoulli}(\alpha)$. The tests below check this hypothesis; the scoring
rules compare forecasts without needing it to hold.

### Why a correct forecast gives i.i.d. violations
Independence is not automatic. $I_t$ depends on $r_t$ and on $\text{VaR}_t$, which is computed from past returns, and
returns are not independent (volatility clusters). Each $I_t$ being $\text{Bernoulli}(\alpha)$ on its own says nothing
about the joint law. What gives independence is the condition on the *conditional* probability.

Let $F_{t-1}$ be the information up to day $t-1$. It contains all past returns and forecasts, so it also
contains $I_1, ..., I_{t-1}$. Assume

  $P(I_t = 1 | F_{t-1}) = \alpha$     
for every $t$, whatever the past.

Take $A = \lbrace I_1 = i_1, ..., I_{n-1} = i_{n-1} \rbrace$ and $B = \lbrace I_n = i_n \rbrace$. Then

$$P(A \cap B) = E[ 1_A 1_B ] = E[ E[ 1_A 1_B | F_{n-1} ] ] = E[ 1_A P(B | F_{n-1}) ]$$

The first step holds because a probability is the expectation of an indicator. The second is the tower property.
The third holds because $A$ is known given $F_{n-1}$, so $1_A$ comes out.

The expectation is there because $P(B | F_{n-1})$ is in general a random variable: the chance of a violation
tomorrow depends on which past occurred. It is the law of total probability for a continuous past; with
countably many pasts it reads $\sum_{w \in A} P(B | \text{past} = w) P(\text{past} = w)$, a sum over the pasts $w$ in $A$.

Under the assumption, $P(B | F_{n-1}) = \alpha^{i_n} (1 - \alpha)^{1 - i_n}$ is the same constant for every past,
so it comes out of the expectation:

$$P(A \cap B) = \alpha^{i_n} (1 - \alpha)^{1 - i_n} P(A)$$

and by induction $P(I_1 = i_1, ..., I_n = i_n) = \prod_t \alpha^{i_t} (1 - \alpha)^{1 - i_t}$: the $I_t$ are
i.i.d. $\text{Bernoulli}(\alpha)$, and the count is $\text{Binomial}(n, \alpha)$.

- **The martingale wording.** The literature (Christoffersen 1998) writes the condition as
  $E[I_t - \alpha | F_{t-1}] = 0$, i.e. $I_t - \alpha$ is a martingale difference sequence. In general a
  martingale difference sequence only has *uncorrelated* terms (ARCH returns have conditional mean 0 but a
  conditional variance that depends on the past). The binary case is special: a $\lbrace 0, 1 \rbrace$ variable's
  distribution is fixed by its mean, so a constant conditional mean fixes the whole conditional law, which
  is the step the induction uses.
- **Volatility clustering alone does not make violations dependent.** If the forecast tracks the conditional
  quantile exactly, the $I_t$ are independent even though the returns are not. Violations cluster only when
  $P(I_t = 1 | F_{t-1})$ moves with the past, for example for a model that reacts slowly to volatility: the
  true probability rises above $\alpha$ in turbulent periods and falls below it in calm ones.
- **What the tests split.** A wrong *level* (the conditional probability differs from $\alpha$ on average) is what
  Kupiec detects; a wrong *timing* ($\alpha$ on average but varying with the past) is what Christoffersen detects.
- **Varying levels (important for the HDI implied-level test).** Now $P(I_t = 1 | F_{t-1}) = p_t$, where $p_t$ is
  computed from the past. The expectation step leaves $E[ 1_A p_n^{i_n} (1 - p_n)^{1 - i_n} ]$, and $p_n$ is a
  random variable that depends on the past, *including* $I_1, ..., I_{n-1}$, so it does not come out as a
  constant and the joint law does not factorize. Only if the $p_t$ were fixed numbers would the $I_t$ be
  independent $\text{Bernoulli}(p_t)$ with a Poisson-binomial count. What does hold in general: $M_n = \sum_t (I_t - p_t)$
  is a martingale with mean 0 and predictable variance $\sum_t p_t (1 - p_t)$, so `level_z` is asymptotically
  $N(0, 1)$ by the martingale central limit theorem (when that variance grows without bound). The exact
  Poisson-binomial p-value treats the realised $p_t$ as fixed: it is a close approximation, not an exact
  result.

  Why $M_n$ has these properties? Write $D_t = I_t - p_t$ for the term added on day $t$.
  - *Martingale with mean 0.* $p_t$ is known given $F_{t-1}$, so $E[D_t | F_{t-1}] = P(I_t = 1 | F_{t-1}) - p_t = 0$.
    The earlier terms are also known, so $E[M_n | F_{n-1}] = M_{n-1} + E[D_n | F_{n-1}] = M_{n-1}$, which is the
    definition of a martingale. Taking expectations, $E[M_n] = E[M_{n-1}] = ... = 0$.
  - *Predictable variance.* Given $F_{t-1}$, $I_t$ is $\text{Bernoulli}(p_t)$, so $E[D_t^2 | F_{t-1}] = p_t (1 - p_t)$. The
    predictable variance is the sum of these conditional variances. It is called predictable because each term is
    known the day before. It is itself random, since the $p_t$ are.
  - *Link to the ordinary variance.* For $s < t$, $E[D_s D_t] = E[ D_s E[D_t | F_{t-1}] ] = 0$, because $D_s$ is known
    given $F_{t-1}$. The cross terms vanish, so $\text{Var}(M_n) = E[ \sum_t p_t (1 - p_t) ]$: the predictable variance
    is an unbiased estimate of $\text{Var}(M_n)$.
    

## Kupiec proportion of failures (unconditional coverage)
- **Goal.** Check whether the violation rate is the nominal one: are $x$ violations in $n$ days compatible with
  a probability $\alpha$ per day? It only looks at the count, not the timing. Two methods can have identical
  counts, one with isolated violations and the other with a crisis cluster.
- **Assumption.** It takes the violations as independent, so clustering alone can make it reject, even if the
  long-run rate is $\alpha$. See "Intervals for the violation rate when violations are dependent" for details.
- **Statistic.** The null is $I_t \sim \text{i.i.d. Bernoulli}(\alpha)$; the alternative is
  $I_t \sim \text{i.i.d. Bernoulli}(p)$ with $p$ free. Under $\text{Bernoulli}(p)$, the observed sequence has probability
  $\prod_t p^{I_t} (1-p)^{1-I_t} = p^x (1-p)^{n-x}$. Its logarithm, as a function of $p$, is the log-likelihood:

  $$\ell(p) = x \ln p + (n-x) \ln(1-p)$$

  - $\ell(\alpha)$ is its value at the nominal rate, i.e. how well the null explains the data.
  - $\ell(x/n)$ is its value at the observed rate. This is the maximum of $\ell$, since
    $\ell'(p) = x/p - (n-x)/(1-p)$ vanishes at $p = x/n$.

  The likelihood ratio statistic compares the two:

  $$\text{LR}_{\text{uc}} = -2 [ \ell(\alpha) - \ell(x/n) ]$$

  It has an absolute minimum of 0 at $x/n = \alpha$.
  Under the null it is asymptotically $\chi^2(1)$, with one degree of freedom for the one free parameter $p$.
- **Decision rule.** The p-value is the probability, under the null, of a statistic at least as large as the
  observed one: $P(\chi^2(1) \ge \text{LR}_ {\text{uc}})$. A *5% test* rejects when the p-value is below 5%, i.e. when
  $\text{LR}_ {\text{uc}} > 3.84$, the 95% quantile of $\chi^2(1)$. This 5% is the significance level: the probability of
  rejecting a correct forecast (type I error). It is a convention, unrelated to the VaR level $\alpha$, and the
  same 5% applies whether $\alpha$ is 1%, 2.5% or 5%.
- Zero or all violations are handled with the convention $0 \ln 0 = 0$ (no NaN). Example: $x = 0$ gives
  $\text{LR} = -2 n \ln(1-\alpha)$.
- **Power of a 5% test at $\alpha=$ 1% with about 9,000 days.** Power is the probability that the test rejects when the true rate is
  some $p \neq \alpha$, i.e. that it catches a wrong method (1 minus the type II error probability). Expected
  violations are 90, with standard deviation about 9.5. The 5% test rejects when $\text{LR}_{\text{uc}} > 3.84$, which for
  $n = 9000$ means $x \le 72$ or $x \ge 110$. The power is the probability that $x \sim \text{Binomial}(n, p)$ falls in
  that region:

  | true rate | 0.75% | 0.85% | 1.2% | 1.3% | 1.5% | 2% |
  |---|---|---|---|---|---|---|
  | power | 0.73 | 0.33 | 0.44 | 0.76 | 0.99 | 1.00 |

  So a method that is off by 30% (1.3% instead of 1%) is only caught three times in four, and an error
  of 15% is mostly missed. Over-conservative methods (rate under $\alpha$) are as hard to flag as
  over-aggressive ones. With the 1000-day window and a short sample (DAX names, QQQ: about 6,000 days) power
  is lower. Failing to reject is not evidence of correctness.

## Christoffersen independence and conditional coverage
### Independence
- **Goal.** Check whether violations cluster: does a violation today change the probability of one tomorrow?
  It only looks at the timing, not the frequency, so it complements Kupiec. The typical cause of clustering is
  volatility that the method does not track: with a long window it reacts slowly after a shock, so one
  violation is followed by more. Historical simulation with 1000 days is the textbook example.
- **Assumption.** The violations follow a first-order Markov chain: the probability of a violation depends on the
  past only through the previous day,

  $$\pi_{01} = P(I_t = 1 | I_{t-1} = 0), \qquad \pi_{11} = P(I_t = 1 | I_{t-1} = 1)$$

  So the test only sees dependence at lag 1. Clusters on a weekly scale are partly picked up, but it is not a
  general independence test.
- **Statistic.** The null is $\pi_{01} = \pi_{11}$ (yesterday's violation tells nothing about today's); the alternative
  leaves both free. Let $n_{ij}$ be the number of days in state $j$ that follow a day in state $i$ (1 is a violation,
  0 is not). Given the first day, the log-likelihood of the sequence is

  $$\ell(\pi_{01}, \pi_{11}) = n_{00} \ln(1-\pi_{01}) + n_{01} \ln \pi_{01} + n_{10} \ln(1-\pi_{11}) + n_{11} \ln \pi_{11}$$

  - Its maximum with both free is at the observed frequencies, $\hat\pi_{01} = n_{01} / (n_{00} + n_{01})$ and
    $\hat\pi_{11} = n_{11} / (n_{10} + n_{11})$.
  - Its maximum under the null is at one common frequency, $\hat\pi = (n_{01} + n_{11}) / (n_{00} + n_{01} + n_{10} + n_{11})$.

  The likelihood ratio statistic compares the two:

  $$\text{LR}_{\text{ind}} = -2 [ \ell(\hat\pi, \hat\pi) - \ell(\hat\pi_{01}, \hat\pi_{11}) ]$$

  It has a minimum of 0 at $\hat\pi_{01} = \hat\pi_{11}$. Under the null it is asymptotically $\chi^2(1)$: two free parameters
  minus one. The level $\alpha$ does not appear, which is why the test says nothing about the frequency.
- **Decision rule.** A 5% test rejects when $\text{LR}_{\text{ind}} > 3.84$. A rejection means that the two
  probabilities differ; $\hat\pi_{11} > \hat\pi_{01}$ is clustering.
- **Example.** IBM, historical simulation, $\alpha$ = 1%: $n_{00} = 10525$, $n_{01} = n_{10} = 139$,
  $n_{11} = 9$. Then $\hat\pi_{01}$ = 1.3% and $\hat\pi_{11}$ = 6.1%: a violation is almost five times as likely the day
  after another one. The statistic is 13.6 (p-value 0.0002), so independence is rejected.
- Empty cells (for example no violation ever followed by a violation) are handled with $0 \ln 0 = 0$; rows with no
  observations contribute nothing. If there are no violations, or only violations, the statistic is 0.
- **Power of a 5% test at a violation rate of 1% with 9,000 days.** The test hinges on $n_{11}$, which is small: under
  independence only about $n \alpha^2 = 0.9$ pairs of consecutive violations are expected. With 90 violations it rejects
  when $n_{11} \ge 4$. Exact power with a 1%  violation rate over the whole sample depends on the true $\pi_{11}$ as:

  | true $\pi_{11}$ | 2% | 3% | 4% | 5% | 6% | 8% | 10% |
  |---|---|---|---|---|---|---|---|
  | power | 0.13 | 0.33 | 0.53 | 0.70 | 0.82 | 0.94 | 0.98 |

  So even when a violation is three times as likely after another one, the test misses it two times in three.
  With counts this small the $\chi^2$ approximation is also poor: under independence the test rejects 2% of the
  time, not 5%. Failing to reject does not imply independence.

## Conditional coverage
- **Goal.** Test both properties at once: the right frequency and no clustering.
- **Statistic.** The null is $\pi_{01} = \pi_{11} = \alpha$; the alternative leaves both free. The two previous tests are
  the two steps from one to the other (first free the common rate, then let it depend on yesterday), so
  their statistics add up:

  $$\text{LR}_ {\text{cc}} = \text{LR}_ {\text{uc}} + \text{LR}_ {\text{ind}}$$

  Under the null it is asymptotically $\chi^2(2)$: two free parameters against none. (The sum is exact up to the
  first day, which Kupiec counts and the Markov likelihood does not.)
- **Decision rule.** A 5% test rejects when $\text{LR}_ {\text{cc}} > 5.99$, the 95% quantile of $\chi^2(2)$. A failure in one
  part can be diluted by the other: with $\text{LR}_ {\text{uc}} = 5$ and $\text{LR}_ {\text{ind}} = 0$, Kupiec rejects but the
  joint test does not. So read it together with the two separate tests, which also say which part fails.


## Intervals for the violation rate when violations are dependent
The tables give two 95% intervals for the violation rate: the Wilson interval (`rate_ci_low`, `rate_ci_high`)
and a block-bootstrap interval (`rate_bb_low`, `rate_bb_high`). They answer different questions, and on
this data they differ by a factor of several.

### When the count is binomial, and when it is not
Kupiec and the Wilson interval both assume that the count $V = \sum_t I_t$ is $\text{Binomial}(n, p)$, so that
$\text{Var}(V / n) = p (1 - p) / n$. In general

$$\text{Var}(V) = \sum_t \text{Var}(I_t) + 2 \sum_{s < t} \text{Cov}(I_s, I_t),$$

and for a stationary sequence with summable autocorrelations $\rho_k$ and large $n$,

$$\text{Var}(V / n) \approx \frac{p (1 - p)}{n} \left( 1 + 2 \sum_{k \ge 1} \rho_k \right)$$

This is the binomial variance times an inflation factor. Positive correlations make the factor larger than 1, and
the binomial variance is then too small.

When is the binomial right? Under the null of a correct conditional $\alpha$-quantile, the violations of one
symbol are i.i.d. $\text{Bernoulli}(\alpha)$ (see the Setup section). So per symbol, Wilson and Kupiec are valid
*tests of that null*. Two things break the binomial:

1. **Across symbols.** Even if every symbol's forecast is a correct conditional quantile, two symbols'
   violations on the same day are dependent: a market crash breaches many at once, so
   $P(I_{s,t} = 1, I_{u,t} = 1) \neq \alpha^2$. The null says nothing about independence across symbols. The
   pooled Wilson interval and pooled Kupiec test, which treat all symbol-days as independent, are therefore
   too narrow even when every forecast is correct.
2. **Over time.** A method that is not a correct conditional quantile has clustered violations: it reacts
   slowly to a change in volatility, so violations come in runs. Christoffersen rejects independence for
   every method in this project. For such a method, the Wilson interval is not a valid interval for its
   long-run rate $p = E[I_t]$.

So there are two questions:

- **(A) Is this forecast a correct conditional $\alpha$-quantile?** Kupiec and Christoffersen, per symbol, are the
  right tools. A Kupiec rejection can come from a wrong rate *or* from clustering alone, because clustering
  makes the count more dispersed than the binomial.
- **(B) Is its long-run violation rate $\alpha$, whatever the timing?** This needs an interval that allows
  for dependence. For pooled rows only this kind of interval is valid.

The Wilson columns answer (A); the bootstrap columns answer (B). The next two sections explain how each is computed.

### The Wilson interval
- **Idea.** We want to find all the values of the rate $p$ that are not rejected by the data. This data gives us an
  estimator, the observed rate $\hat p = V / n$, which is approximately normal with mean $p$ and variance
  $p (1 - p) / n$ under the assumption that $V \sim \text{Binomial}(n, p)$ with large $n$. The interval is the set of
  all $p$ within $z$ standard deviations of $\hat p$, where $z = 1.96$ for 95%:

  $$|\hat p - p| \le z \sqrt{\frac{p (1 - p)}{n}}$$

  This is called inverting a test (here the binomial score test): $\alpha$ is inside the interval exactly when
  the 5% score test of $p = \alpha$ does not reject. Kupiec tests the same null with another statistic, so the two
  almost always agree.
- **Computation.** Squaring both sides gives a quadratic inequality in $p$. Its two roots are the ends of the
  interval:

  $$\frac{1}{1 + z^2 / n} \left( \hat p + \frac{z^2}{2 n} \pm z \sqrt{\frac{\hat p (1 - \hat p)}{n} + \frac{z^2}{4 n^2}} \right)$$

- **Why not the simpler** $\hat p \pm z \sqrt{\hat p (1 - \hat p) / n}$? That one puts the estimate $\hat p$ in the variance
  instead of the candidate $p$. For large $n$ the two agree, but with few violations it is unreliable: with
  $V = 0$ it has zero width, while Wilson gives $[0, z^2 / (n + z^2)]$.
- **Example.** IBM, historical simulation, $\alpha$ = 1%: $V = 148$ and $n = 10813$, so $\hat p$ = 1.37% and the interval is
  [1.17%, 1.61%]. It excludes 1%, in agreement with Kupiec (p-value 0.0003). The block-bootstrap interval,
  explained next, is wider: [1.05%, 1.73%].

### The block bootstrap
For each date $t$, let $x_t$ be the number of violations that day and $n_t$ the number of forecasts
($n_t = 1$ for a single symbol, the number of symbols present for a pooled row). The rate is
$\sum_t x_t / \sum_t n_t$.

- **Circular block bootstrap** (Politis and Romano 1992). Draw $\lceil T / b \rceil$ start dates uniformly, take $b$
  consecutive dates from each (wrapping around the end of the sample), and recompute the rate. Repeat 2,000
  times, and take the 2.5% and 97.5% percentiles. Notice that the date blocks can overlap.
- **Resampling whole dates** keeps the dependence across symbols. 
- **Resampling blocks** keeps the dependence over time up to about lag $b$.
  Dependence beyond the block length is lost, which makes the interval too narrow.
- **Block length.** $b$ is chosen automatically for each row, as explained in the next section. It is in the
  `bb_block` column.
- With $b = 1$, only the cross-sectional dependence is kept. Comparing intervals with $b = 1$ and the full
  block length separates the two effects.
- The bootstrap is seeded (seed 0), so the tables are reproducible.

### Choosing the block length
The rule is that of [Politis and White (2004)](https://doi.org/10.1081/ETC-120028836) ([free preprint](https://mathweb.ucsd.edu/~politis/SBblock-revER.pdf)), with the
correction of [Patton, Politis and White (2009)](https://doi.org/10.1080/07474930802459016).

**Notation.**
- $T$: number of days.
- $z_t = x_t - p n_t$: the number of violations on day $t$ minus the number expected from the long-run rate $p$. It has
  mean 0. In practice, $p$ is replaced by the observed rate.
- $R(k) = \text{Cov}(z_t, z_{t+k}) = E[z_t \thinspace z_{t+k}]$ is the *autocovariance at lag $k$*: how much the violations of one day vary
  together with those $k$ days later. Assumed to be the same for every $t$ (stationarity), and $R(-k) = R(k)$.
- For a single symbol $z_t = I_t - p$, so $R(0) = p (1 - p)$ is the variance of $I_t$, and for $k \ge 1$,
  $R(k) = P(I_t = 1, I_{t+k} = 1) - p^2$: how much more often two days at distance $k$ are both violations than if they were
  independent. Dividing by the variance gives the autocorrelation used above, $\rho_k = R(k) / R(0)$.


**What is being estimated.** The width of the interval depends on the *long-run variance*,

$$S = \sum_{k=-\infty}^{\infty} R(k),$$

the limit of $T \cdot \text{Var}(\bar z)$, where $\bar z$ is the mean of $z_t$. For a single symbol, $S = p (1 - p) (1 + 2 \sum_{k \ge 1} \rho_k)$,
the expression found above. The bootstrap estimates $S$ implicitly, and $b$ controls two errors:

- **Bias: $-G / b$, with $G = \sum_k |k| R(k)$.** Two days at distance $k$ fall in the same block only a fraction
  $1 - |k| / b$ of the time. Otherwise their covariance is lost. On average the bootstrap therefore gives
  $\sum_k (1 - |k| / b) R(k) = S - G / b$. So $G$ measures how much covariance is lost at the block edges. It is large when the dependence reaches far.
- **Variance: $D \thinspace b / T$, with $D = \frac{4}{3} S^2$.** Longer blocks mean fewer of them (about $T / b$), so the estimate
  of $S$ is noisier. $D$ is the size of that noise. With separate blocks the factor would be 2, as for the
  variance of a normal sample; blocks that may start on any day overlap, which reduces it to 4/3.

The optimal value of the block size, $b$, comes from minimizing the mean squared error, which equals the squared bias plus the variance, $G^2 / b^2 + D b / T$. Its critical point is,

$$b = \left( \frac{2 G^2}{D} \right)^{1/3} T^{1/3} = \left( \frac{3}{2} \left( \frac{G}{S} \right)^2 T \right)^{1/3}$$

$G / S$ is the average distance $|k|$ weighted by $R(k)$, i.e. the typical reach
of the dependence in days, and $b$ grows as its power 2/3. Example: IBM, historical simulation, $\alpha$ = 1%, has $b$ = 58 with
$T$ = 10813, which corresponds to $G / S \approx 3.5$ days. The block is much longer than the typical reach because the bias
only falls as $1 / b$.

**Estimating $G$ and $S$: the kernel $\lambda$.** 

The true $R(k)$ is unknown. It is estimated from the data by the sample
autocovariance, for $k \ge 0$,

$$\hat R(k) = \frac{1}{T} \sum_{t=1}^{T-k} z_t \thinspace z_{t+k}, \qquad \hat R(-k) = \hat R(k)$$

These estimates cannot simply be summed over all lags: each carries noise of similar size, and at long lags there is
nothing else. So each lag gets a weight $\lambda(k / M)$. The function $\lambda$ is called the *kernel*, and $M$, the lag at which
the weights reach zero, the *bandwidth*:

$$\hat G = \sum_{|k| \le M} \lambda(k / M) |k| \hat R(k), \qquad \hat S = \sum_{|k| \le M} \lambda(k / M) \hat R(k), \qquad \hat D = \frac{4}{3} \hat S^2$$

**Requirements on $\lambda$.** 
- Symmetric, because $R$ is.
- Bounded, with $\lambda(0) = 1$; and zero beyond 1, to cut off
  the noise. 
- With a *flat top*: $\lambda = 1$ on a whole interval around 0. If the kernel decreased from the start, such as the triangle $1 - |t|$, it'd shrink the short lags, where the signal is. That adds a bias even when the dependence is short. With a flat top, those lags enter at full weight, and the only bias comes from the lags beyond the flat part. The flat top has the price of a $\hat S$ not guaranteed to be positive, unlike with the triangle. That matters little here, since only $\hat S^2$ is used.

**The kernel in this project** is the trapezoid: $\lambda(t) = 1$ for $|t| \le 1/2$, $2 (1 - |t|)$ for $1/2 < |t| \le 1$, and 0 beyond.


**Choosing the bandwidth $M$ from the data.** The idea is to find the lag $m$ after which the autocorrelations
$\hat \rho(k) = \hat R(k) / \hat R(0)$ are indistinguishable from noise:

1. Call $\hat \rho(k)$ negligible if $|\hat \rho(k)| < 2 \sqrt{\log_{10}(T) / T}$. For uncorrelated data the standard deviation of
   $\hat \rho(k)$ is about $1 / \sqrt{T}$, so for $T$ = 10813 this is a strict threshold of 4 standard deviations (0.039).
2. Take $m$ as the smallest lag, starting from 1, such that the next 5 autocorrelations are all negligible. Asking
   for 5 in a row avoids stopping at a single low value.
3. Set $M = 2 m$. The flat part of $\lambda$ then covers exactly the lags up to $m$, and the lags from $m$ to $2 m$ are
   phased out.

The constants 2 and 5 are practical values recommended by [Politis and White (2004, footnote c)](https://doi.org/10.1081/ETC-120028836), not estimated from
the data. They warn that $m$ can be sensitive to them, and suggest looking at the plot of $\hat \rho(k)$ when the
result is unusually large.

**Limits.** Two caps keep the rule from giving extreme values. They are rules of thumb from [Andrew Patton's code](https://web.archive.org/web/20260611105146/https://public.econ.duke.edu/~ap172/opt_block_length_REV_dec07.txt) (archived copy) for this method, and used by others too.
- $M \le \sqrt{T} + 5$, which is 109 days for $T$ = 10813. Dependence beyond that is not seen, so $b$ can come out too short when clusters last longer.
- $b \le \min(3 \sqrt{T}, T / 3)$, which is 312 days for $T$ = 10813. The second term only matters for very short samples ($T < 81$). Also $b \ge 1$, since a block has at least one day.

### How well each interval covers
The script `docs/methods/sims/bootstrap_coverage.py` builds a case where the true rate is known. A calm and a
turbulent volatility regime ($\sigma = 1$ and $\sigma = 2.5$) alternate as a Markov chain shared by all symbols. Shocks are
normal, with correlation 0.4 across symbols. The forecast is the constant 5% quantile of the stationary
return distribution, so the violation probability is exactly 5% on every day for every symbol. But
violations cluster in the turbulent regime and coincide across symbols. $T$ = 10,000 days and 600
replications, so the Monte Carlo standard error of a 95% coverage is 0.9 points.

For each replication, the four intervals are computed at the 95% level. The tables summarise them with two numbers:

- **Coverage of 5%**: the share of the 600 replicas whose interval contains the true rate, 5%.
- **Mean half-width**: half-length of the interval, averaged over the replicas, in
  percentage points.

**Regimes with mean durations of 100 days (calm) and 30 days (turbulent):**

| setting | interval | coverage of 5% | mean half-width (pts) |
|---|---|---|---|
| 1 symbol | Wilson | 57.0% | 0.43 |
| 1 symbol | bootstrap, block 1 | 57.3% | 0.43 |
| 1 symbol | bootstrap, block 20 | 78.3% | 0.67 |
| 1 symbol | bootstrap, automatic block (median 122) | 91.3% | 0.92 |
| 20 symbols | Wilson | 14.7% | 0.10 |
| 20 symbols | bootstrap, block 1 | 39.0% | 0.24 |
| 20 symbols | bootstrap, block 20 | 76.5% | 0.57 |
| 20 symbols | bootstrap, automatic block (median 167) | 94.3% | 0.88 |

**Regimes with mean durations of 500 and 150 days:**

| setting | interval | coverage of 5% | mean half-width (pts) |
|---|---|---|---|
| 1 symbol | Wilson | 32.7% | 0.43 |
| 1 symbol | bootstrap, block 1 | 32.7% | 0.42 |
| 1 symbol | bootstrap, block 20 | 49.2% | 0.72 |
| 1 symbol | bootstrap, automatic block (median 252) | 84.8% | 1.60 |
| 20 symbols | Wilson | 6.3% | 0.10 |
| 20 symbols | bootstrap, block 1 | 16.7% | 0.24 |
| 20 symbols | bootstrap, block 20 | 44.0% | 0.63 |
| 20 symbols | bootstrap, automatic block (median 262) | 86.2% | 1.59 |

What this shows:

- **Wilson fails badly**: it covers 5% in 6%-57% of the samples instead
  of 95%. Equivalently, Kupiec rejects the right rate most of the time. Pooling makes this worse: twenty times
  more symbol-days narrow the Wilson interval by a factor of about 4.5, while the information grows much
  less, because the symbols breach together.
- **Block 1** corrects only the cross-sectional part. It changes nothing for one symbol and helps the pooled
  rate, but not enough.
- **Fixed 20-day blocks** are too short for regimes that last months.
- **The automatic block** comes close to 95% (91% to 94%) when the regimes last weeks to months. With regimes
  that last more than a year it reaches about 85%: with blocks of about 250 days there are only about 40 blocks
  in the sample, and the dependence beyond one block is lost. So the bootstrap interval is still too
  narrow when the dependence is very persistent, as expected from the limits.
- **On this project's data,** the automatic block lengths are long, often about a year for the pooled rows.
  The interval widths keep growing with the block length, without levelling off, up to a year. That is the
  signature of long-range dependence in the violations. 

### Reading the two intervals together
- `alpha_in_ci` and `alpha_in_bb` both True: no evidence against $\alpha$.
- `alpha_in_ci` False, `alpha_in_bb` True: the count is off by more than the binomial allows, but not by more
  than the dependence allows. The long-run rate may well be $\alpha$; the method is not a correct conditional
  quantile (question A), but its average rate is not shown to be wrong (question B).
- `alpha_in_bb` False: the long-run rate differs from $\alpha$ even after allowing for dependence. This is the
  strong finding.
- For pooled rows, use only the bootstrap interval. The pooled Wilson interval and pooled Kupiec are kept
  as descriptive numbers, for comparison.

## Scoring rules: pinball loss, Fissler-Ziegel
Coverage tests answer "is the forecast calibrated?". They cannot rank two calibrated forecasts, and a
constant unconditional quantile also passes Kupiec. A **scoring rule** compares forecasts directly.

- **Pinball loss**, $\rho_\alpha$, of $q_t = -\text{VaR}_ t$: 
  - $\rho_\alpha(r - q) = (\alpha - 1[r < q]) (r - q)$. Under-prediction
  of a loss is penalised with weight $1 - \alpha$, over-prediction with weight $\alpha$.
  - **Proper**: $E[\rho_\alpha(Y - q)]$ is minimised at the true
  $\alpha$-quantile of $Y$, because its derivative in $q$ is $F(q) - \alpha$, which is zero at the quantile, negative
  below and positive above (convex, so a unique minimum when $F$ is strictly increasing). A forecaster cannot gain by hedging.
  - **Example.** $\alpha$ = 5%, VaR = 2%, so $q = -0.02$. A day with $r = -0.05$ is a violation and costs
  $0.95 \times 0.03 = 0.0285$; a day with $r = +0.01$ costs $0.05 \times 0.03 = 0.0015$. Per unit of distance a violation
  costs $(1 - \alpha) / \alpha = 19$ times more, and that 19:1 balance is what puts the minimum at the
  5% quantile.
  - **How much a wrong forecast costs.** Integrating the derivative from the true quantile $q^\ast$ to a
  forecast $q$ gives the exact excess expected loss:

  $$E[\rho_\alpha(Y - q)] - E[\rho_\alpha(Y - q^\ast)] = \int_{q^\ast}^{q} (F(x) - \alpha) dx \approx \frac{1}{2} f(q^\ast) (q - q^\ast)^2$$


- **Fissler-Ziegel FZ0**: the quantile alone is not enough for ES, because ES is not elicitable on its
  own, but the pair (VaR, ES) is. With $v = -\text{VaR}$, $e = -\text{ES}$ (both negative):

  $$S(v, e, y) = \frac{1[y \le v] (y - v)}{\alpha e} + \frac{v}{e} + \log(-e) - 1$$

  This is the FZ0 member of Patton, Ziegel and Chen (2019), strictly consistent for (quantile, ES) and
  homogeneous of degree 0, so scores are comparable across volatility regimes. Lower is better; values
  are negative because of the $\log(-e)$ term, so only differences matter. It needs $\text{ES} > 0$.
  Pinball and FZ0 are only defined for methods that report the necessary columns: `fz0` is empty for VaR-only methods.

### Coverage and pinball can disagree
The coverage tests ask "is the violation rate right?". Pinball asks "how close is the forecast to the true
conditional quantile, day by day?". Because the excess loss is quadratic in the daily error, the two can rank
methods differently:

- A forecast that is slightly too aggressive on every day misses $q^\ast$ by a small amount each day. Its
  violation rate is too high, so Kupiec rejects it, but the pinball cost is small.
- A forecast that does not follow volatility (for example a long-window historical quantile) misses $q^\ast$ by a
  lot in turbulent periods, and by a lot in the other direction in calm ones. Its overall violation rate can
  be exactly $\alpha$, so it passes Kupiec, but the large errors make its pinball loss high. Christoffersen
  may catch the clustering of its violations.

So a method can over-violate and still have the lowest pinball loss, if it tracks the changes in volatility
better than the others. This is the pattern to check before reading a pinball ranking: report the violation rate next to it, and test the pinball differences with Diebold-Mariano.

  **ANR: Reviewed up to here (27-12-2026, 15:43 CET)**


## Diebold-Mariano
- For methods A and B on the same symbol and $\alpha$, $d_t = L_{A,t} - L_{B,t}$ with $L$ the pinball loss.
  Null: $E[d_t] = 0$ (equal expected loss).
- $\text{DM} = \text{mean}(d) / \sqrt{\text{LRV} / n}$, asymptotically $N(0, 1)$, where LRV is a Newey-West long-run variance
  with Bartlett weights and $\lfloor n^{1/3} \rfloor$ lags. Daily losses are autocorrelated (shared volatility),
  so a plain standard error would be too small.
- **Sign**: `dm_stat > 0` means A has the larger loss (B better).
- The `POOLED` row applies the test to the cross-sectional average (over symbols present that day) of the
  daily loss differences. This accounts for the cross-sectional dependence that a naive sum of per-symbol
  tests would ignore. Note that it weights symbols by their raw loss scale, so high-volatility names
  dominate.
- Many pairs and values of $\alpha$ are tested; p-values are not adjusted for multiplicity.
- Every row has a second version of the test, `ewc_stat` / `ewc_p`, robust to long-lasting dependence. The
  next subsection explains why it is needed and how to read the two side by side.

### Diebold-Mariano when losses depend on long-lasting regimes
**The problem.** The Newey-West variance with $\lfloor n^{1/3} \rfloor$ lags (about 22 for 11,000 days) assumes that
the loss differences forget their past within a few weeks. They don't. One method is typically better in
calm periods and the other in turbulent ones, and volatility regimes last months to years, so $d_t$
inherits that persistence. On this project's pooled pinball differences, the first autocorrelation is
0.06-0.28, and the first 250 autocorrelations sum to 3.5-17. The variance of the mean is then
$(1 + 2 \sum_k \rho_k)$ times the i.i.d. one, roughly 8 to 35 times. Twenty-two lags capture only part of
that, so the standard error is too small and the p-values are too optimistic. It is the same mechanism
that makes the Wilson interval too narrow.

**The robust version: equal-weighted cosine (EWC).** Project $d$ on the $B$ lowest-frequency cosines,

$$\Lambda_j = \sqrt{\frac{2}{n}} \sum_t \cos\left( \frac{\pi j (t + 1/2)}{n} \right) d_t, \qquad j = 1, ..., B,$$

and estimate the long-run variance by $\Omega = \frac{1}{B} \sum_j \Lambda_j^2$. The statistic
$t = \sqrt{n} \cdot \text{mean}(d) / \sqrt{\Omega}$ is compared with a Student $t$ with $B$ degrees of freedom, not with $N(0, 1)$.

- **Why it works.** The long-run variance is the spectral density of $d$ at frequency 0. The $\Lambda_j$ are
  approximately independent $N(0, \Omega)$ for frequencies near 0, so $\Omega$ is an average of $B$ squared
  normals: a scaled $\chi^2(B) / B$. The $t$ distribution accounts for that estimation noise exactly, instead of
  pretending the variance is known (fixed-smoothing asymptotics: Mueller 2004; Lazarus, Lewis, Stock and
  Watson 2018; for forecast comparisons, Coroneo and Iacone 2020). For i.i.d. normal $d$ the statistic is
  exactly $t$ with $B$ degrees of freedom, and the test suite checks this.
- **Choice of $B$.** A small $B$ uses only the lowest frequencies. The lowest cosine has a period of $2n$, and the
  $B$-th one a period of $2n / B$; with $B = 16$ and $n$ = 11,000 that is about 1,400 days, longer than the regimes.
  That makes the test robust to strong persistence, but it estimates the variance from fewer terms, which
  costs power. $B = 16$ was chosen by the simulation below.

**Simulation** (`docs/methods/sims/dm_size.py`). The loss difference is $d_t = \mu_{s_t} + \sigma_{s_t} \varepsilon_t$,
with a calm/turbulent Markov regime, Student-t noise, and regime means that cancel on average. So
$E[d] = 0$ (the null is true), and A wins in calm periods and loses in turbulent ones. The three settings
are calibrated to the autocorrelation of the real differences. There are 400 replications, so the Monte
Carlo standard error is 1.1 points. Rejection rates of the true null at nominal 5%:

| regime durations (calm, turbulent) | $\rho_1$ | $\sum_{k=1}^{250} \rho_k$ | NW, 22 lags | NW, 250 lags | block bootstrap | EWC, $B = 8$ | $B = 12$ | $B = 16$ | $B = 24$ | $B = 32$ |
|---|---|---|---|---|---|---|---|---|---|---|
| 100, 30 days | 0.08 | 1.7 | 16.2% | 8.5% | 9.5% | 6.5% | 6.5% | 6.8% | 7.8% | 7.5% |
| 500, 150 days | 0.12 | 11.6 | 48.2% | 12.2% | 11.8% | 7.0% | 6.8% | 7.5% | 8.5% | 8.2% |
| 250, 80 days | 0.23 | 13.9 | 42.2% | 13.5% | 12.8% | 7.0% | 6.8% | 6.5% | 6.5% | 7.0% |

Power of EWC when $d$ is shifted by a constant $\delta$ (500/150-day regimes):

| $\delta$ | $B = 8$ | $B = 12$ | $B = 16$ | $B = 24$ | $B = 32$ |
|---|---|---|---|---|---|
| 0.05 | 6% | 6% | 6% | 8% | 10% |
| 0.10 | 13% | 15% | 18% | 21% | 23% |
| 0.15 | 30% | 35% | 40% | 46% | 51% |

What this shows:

- **The current DM test rejects a true null 16% to 48% of the time.** In the persistent settings, about half
  of its "significant" differences would be false.
- **More lags help, but not enough:** 250 lags still give 8.5-13.5%. The block bootstrap does no better,
  for two reasons. Its automatic block length (about 250 days) loses the dependence beyond one block. And when
  the dependence is weak at each lag but long-lasting, the block-length rule sees only small autocorrelations
  and picks blocks that are far too short.
- **EWC stays at 6.5-8.5% for every $B$.** $B = 16$ keeps the size at or below 7.5% while losing little power
  against $B = 24$. Power is modest in all cases: a mean difference has to be large compared with its
  regime-driven variation to be detected.

**Reading the two columns together.**
- `dm_p` small and `ewc_p` small: the difference in mean loss is robust to the dependence.
- `dm_p` small but `ewc_p` not: the evidence rests on treating weeks as independent. Report it as not
  established.
- `ewc_p` large does not mean the methods are equal. EWC has low power, and a difference concentrated in a few
  crisis years is genuinely hard to establish. On these data, a few years often carry most of the total mean
  difference.
- A different question can still have a clear answer. "Is A better in a typical year?" is answered by counting
  the years in which A has the lower mean loss (a sign test across years). The answer can be yes, while the
  mean difference, dominated by a few crisis years, stays uncertain.

## Reading the HDI rows
The HDI-VaR at level $\alpha$ is the lower end of the highest-density region with mass $1 - 2 \alpha$ (a 5% VaR
is the 90% HDI, see `docs/engine_spec.md`). For a symmetric unimodal density that is the $\alpha$-quantile, but
in general it is not: when the density is skewed or has a lower-tail mode, the mass below the bound differs
from $\alpha$ (it lies in $[0, 2 \alpha]$). The author wants to see the actual rate, so every method, HDI or not,
gets the same treatment, and HDI rows get one extra diagnostic.

**Scored at nominal $\alpha$ (all methods).**
- `rate` is the empirical violation rate with its 95% Wilson interval (`rate_ci_low`, `rate_ci_high`) and its
  95% block-bootstrap interval (`rate_bb_low`, `rate_bb_high`); `rate_over_alpha = rate / alpha` shows the
  ratio directly. `alpha_in_ci` and `alpha_in_bb` are True if $\alpha$ is in the interval. See "Intervals for
  the violation rate when violations are dependent" for which interval answers which question.
- Kupiec, Christoffersen and conditional coverage run against the nominal $\alpha$. For an HDI row a rejection
  means "this bound is not an $\alpha$-quantile". That is a finding about the bound, not a bug.
- Pinball, FZ0 and Diebold-Mariano use only `var` / `es` at nominal $\alpha$. They ask "which forecast is the
  better $\alpha$-quantile", so an HDI bound pays if its true level differs from $\alpha$. The `level` measure never
  enters them (tested).
- `is_hdi` marks HDI methods (set by `run.py` for names beginning with `hdi`; override with
  `run(..., hdi_methods=[...])`).

**Implied-level test (rows whose frame has a `level` measure).** On day $t$ the HDI model says "the probability
that tomorrow's return falls below my bound is $p_t$" (`level_t`, the model's own predictive mass below the
bound). The question is whether the realised violations are consistent with those probabilities.
- Null: $P(I_t = 1 | F_{t-1}) = p_t$, with $p_t$ different each day. If the $p_t$ were fixed numbers, the
  count $V = \sum_t I_t$ would be Poisson-binomial, with mean $\sum_t p_t$ and variance $\sum_t p_t (1 - p_t)$. Here
  $p_t$ is computed from the past, so that law is an approximation, conditional on the realised levels (see
  "Varying levels" in the Setup section).
- `level_z` $= (V - \sum_t p_t) / \sqrt{\sum_t p_t (1 - p_t)}$ is a standardised excess (positive: more violations than
  the model implied). Asymptotically $N(0, 1)$ by the martingale central limit theorem.
- `level_p` is the two-sided Poisson-binomial p-value: the total probability of all counts $k$ whose probability
  $f(k)$ is not larger than $f(V)$, i.e. $p = \sum_{k: f(k) \le f(V)} f(k)$ (as in `scipy.stats.binomtest`). For
  a discrete, possibly skewed law, "two-sided" has no canonical definition (doubling the smaller tail is the
  main alternative; it can exceed 1); this one is "how surprising is $V$, in probability terms", is never below
  $f(V)$, and reduces to the usual exact binomial test when all $p_t$ are equal.
- **How good the approximation is.** The review (`reports/review.md`, finding M5) simulated the null exactly,
  with each day's return drawn from the model's own predictive distribution, so the levels feed back on past
  violations. A 5% test then rejected 5.0-5.3% of the time for EmpiricalHDI and 5.7-7.3% for KDEHDI (Monte
  Carlo error about 1 point). Close to nominal, slightly liberal for the KDE.
- Computation: the exact DP recursion $f_t(k) = (1 - p_t) f_{t-1}(k) + p_t f_{t-1}(k-1)$, truncated at
  $\text{mean} + 12 \cdot \text{sd}$ (or $V$ if larger). It adds non-negative numbers only, so it is stable, and underflowing entries
  are below $10^{-300}$. About 0.1 s for 10,000 days. (The DFT of the characteristic function is equally exact
  but has absolute error of about $10^{-16}$ on every entry, which blurs very small tail probabilities.)
- **How it differs from Kupiec.** Kupiec asks "is the violation rate equal to the fixed number $\alpha$?". This
  test asks "is the violation count what the model itself predicted, day by day?". For a correct
  $\alpha$-quantile $p_t = \alpha$ and the two coincide (it is then the exact binomial test). For an HDI bound they
  answer different questions: a method can fail Kupiec (its rate is $0.7 \alpha$ because that is what an HDI does)
  and pass the level test (the model knew that), or the other way round (the model's predictive density is
  miscalibrated in the tail).
- **Reading a row.** Compare `rate` with `level_mean` (the average implied rate) and `violations` with
  `level_expected_viol`. If `level_p` is large and `kupiec_p` small, the HDI bound is a consistent but
  different-level bound: the actual rate (`rate`, with its CI) is the quantity to report. If `level_p` is
  small, the predictive distribution is wrong in the lower tail, whatever $\alpha$ says. If `level_z < 0`, the
  model over-predicted its own violations (too cautious), and `> 0` means it was too aggressive.
- Power and caveats: volatility clustering alone does not break the null (see Setup), but a model whose
  levels have the wrong timing produces clustered violations and a more dispersed count, so the test can
  reject for timing rather than level, like Kupiec; the Christoffersen columns remain the check on
  clustering. The levels are
  estimated from a window, so they carry estimation error that the test ignores. The pooled row convolves the
  per-symbol distributions and assumes independence across symbols, so treat its p-value as descriptive.
- Methods without `level` have these five columns empty (NaN).

## Output files (`reports/backtest/`)
`by_symbol.csv` (one row per symbol, method, $\alpha$), `pooled.csv` (same columns, `symbol = POOLED`, one row
per method and $\alpha$), `dm_pairwise.csv`, `manifest.json`. Forecasts: `reports/forecasts/<symbol>/<method>.parquet`.

### `by_symbol.csv` and `pooled.csv`
| column | meaning |
|---|---|
| `symbol` | ticker, or `POOLED` |
| `method` | registry name |
| `alpha` | nominal level (0.01, 0.025, 0.05) |
| `is_hdi` | True for HDI methods (the expected rate is not $\alpha$) |
| `n` | number of forecast days |
| `violations` | number of days with $r_t < -\text{VaR}_t$ |
| `rate` | `violations / n` |
| `rate_ci_low`, `rate_ci_high` | 95% Wilson interval for the rate (assumes independent violations) |
| `alpha_in_ci` | $\alpha$ inside that interval |
| `rate_bb_low`, `rate_bb_high` | 95% circular block-bootstrap interval for the rate (resamples blocks of dates; allows dependence over time and across symbols) |
| `alpha_in_bb` | $\alpha$ inside the bootstrap interval |
| `bb_block` | block length in days chosen by the Politis-White rule; 0 where the interval was not computed |
| `rate_over_alpha` | `rate / alpha` |
| `kupiec_lr`, `kupiec_p` | Kupiec $\text{LR}_{\text{uc}}$ and $\chi^2(1)$ p-value, against nominal $\alpha$ |
| `ind_lr`, `ind_p` | Christoffersen independence LR and $\chi^2(1)$ p-value |
| `cc_lr`, `cc_p` | conditional coverage `kupiec_lr + ind_lr`, $\chi^2(2)$ p-value |
| `n00`, `n01`, `n10`, `n11` | Markov transition counts (`n01`: no violation then violation) |
| `pinball` | mean pinball loss of $-\text{VaR}$ at $\alpha$ |
| `fz0` | mean FZ0 loss, empty without an ES column |
| `mean_var`, `mean_es` | average forecast VaR and ES (positive losses) |
| `level_mean` | mean implied level $\frac{1}{n} \sum_t p_t$, where $p_t$ is the day's `level`; NaN without a `level` measure (all `level_*` columns) |
| `level_expected_viol` | expected violation count $\sum_t p_t$ |
| `level_var` | $\sum_t p_t (1 - p_t)$, the variance of the count under the level null |
| `level_z` | `(violations - level_expected_viol) / sqrt(level_var)` |
| `level_p` | two-sided Poisson-binomial p-value, conditional on the realised levels (probability of all counts no more likely than the observed) |

Pooled rows sum `n`, `violations` and the transition counts across symbols and weight mean losses by `n`.
Pooled level columns: `level_mean` weighted by `n`, expected counts and variances summed, `level_p` from
the convolution of the per-symbol distributions. The pooled tests treat symbols as independent; cross-sectional correlation (common crashes) makes them
reject too often, so treat pooled p-values as descriptive. The pooled bootstrap interval is the exception:
it resamples whole dates, with all symbols together, and needs the forecasts and returns
(`pooled_table(table, forecasts, returns)`; without them its columns are empty).

### `dm_pairwise.csv`
| column | meaning |
|---|---|
| `symbol` | ticker or `POOLED` |
| `alpha` | level |
| `loss` | scoring rule used (`pinball`) |
| `method_a`, `method_b` | pair, in alphabetical order |
| `n` | days compared |
| `mean_diff` | mean of $L_a - L_b$ |
| `dm_stat`, `dm_p` | DM statistic (positive: A worse) and two-sided p-value, Newey-West variance with $\lfloor n^{1/3} \rfloor$ lags, $N(0, 1)$ reference |
| `ewc_stat`, `ewc_p` | the same test with the equal-weighted cosine variance ($B = 16$) and a $t(16)$ reference; robust to long-lasting dependence |

### `manifest.json`
Run time (UTC), git commit and dirty flag, data repo and pinned revision, first/last return dates,
config (window, alphas, seed, refit period, date range), symbols, per-method class and hyperparameters,
timings per (symbol, method) in seconds. The `tables` entry records when the tables were computed and from
which commit. It differs from the top-level commit after `python -m tailrisk.run --tables-only`, which
recomputes the tables from the saved forecasts without refitting.
