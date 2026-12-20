# Classical VaR and ES: historical, Gaussian, Student-t

Written for a reader who knows probability but is new to risk management.

## 1. What is being forecast

Let $r_t$ be the daily log return and $F_{t-1}$ the information before day $t$. Risk is a statement about the
**lower tail** of the conditional law of $r_t$. With a tail level $\alpha$ (here 1%, 2.5%, 5%):

- **Value at Risk**: $\text{VaR}_ \alpha = -q_\alpha$, where $q_\alpha$ is the $\alpha$-quantile of $r_t | F_{t-1}$.
  "With probability $1 - \alpha$, tomorrow's loss will not exceed VaR." It is a quantile, reported as a
  positive loss. A **violation** is $r_t < -\text{VaR}_ \alpha$; for a correct model it happens with frequency $\alpha$.
- **Expected Shortfall** (ES, CVaR): $\text{ES}_ \alpha = -E[r_t | r_t \le q_\alpha]$. "How bad is it on average
  *when* the VaR is breached." Equivalently $\text{ES}_ \alpha = -\frac{1}{\alpha} \int_0^\alpha q_u du$, an average of
  VaRs over all deeper levels. So $\text{ES}_ \alpha \ge \text{VaR}_ \alpha$ always.

VaR says where the tail starts; it says nothing about how heavy it is beyond that point. ES does.

## 2. Why ES is coherent and VaR is not

A risk measure $\rho$ on losses is *coherent* if it is monotone, translation-invariant, positively
homogeneous and **subadditive**: $\rho(X + Y) \le \rho(X) + \rho(Y)$ (diversification never hurts). ES
satisfies all four. VaR satisfies the first three but not subadditivity in general.

Counterexample. Two independent bonds, each loses 100 with probability 4% and 0 otherwise. At $\alpha$ = 5%:
each alone has $\text{VaR}_ {0.05} = 0$ (the 4% event is beyond the 5% quantile). The portfolio $X + Y$ loses at least
100 with probability $1 - 0.96^2$ = 7.84% > 5%, so $\text{VaR}_ {0.05}(X + Y) = 100 > 0 + 0$. VaR penalizes diversification
here. For elliptical laws (Gaussian, $t$ with common shape) VaR is subadditive; the failure shows up with
skewed or discrete, heavy-tailed risks. ES averages the whole tail and cannot do this.
(Practical caveat: ES is not *elicitable* alone, but the pair (VaR, ES) is jointly elicitable, which is
what the Fissler-Ziegel loss in the backtest uses.)

## 3. The three estimators

All use a rolling window of the last $W = 1000$ returns and forecast one day ahead. All three
assume the window is a sample from one **stationary i.i.d.** law, the same law as tomorrow's return.

### Historical simulation (`HistoricalSimulation`)
No distribution is assumed. $q_\alpha$ is the empirical quantile of the window (numpy `method="linear"`,
Hyndman-Fan type 7: interpolation at position $(W - 1) \alpha$ of the sorted sample). ES is the mean of the
window returns $\le q_\alpha$.
- With $W = 1000$ and $\alpha$ = 1% the ES rests on about 10 observations, VaR on two neighbours: noisy.
- It cannot extrapolate: the forecast is never worse than the worst return in the window.
- Slow to react: a volatility jump enters the quantile only gradually, and a crisis day leaving the window
  makes VaR drop abruptly ("ghost" effects, $W$ days later).

### Gaussian (`Gaussian`)
$r \sim N(\mu, \sigma^2)$ with $\mu$ the sample mean and $\sigma$ the sample std (`ddof = 1`). With
$z_\alpha = \Phi^{-1}(\alpha)$ (negative):

$$\text{VaR}_\alpha = -(\mu + \sigma z_\alpha), \qquad \text{ES}_\alpha = -\left( \mu - \frac{\sigma \phi(z_\alpha)}{\alpha} \right).$$

Check: $\alpha$ = 5% gives $\text{VaR} = 1.645 \sigma$, $\text{ES} = 2.063 \sigma$ (for $\mu = 0$).
- Fat tails: real returns have excess kurtosis, so extreme quantiles (1%) and ES are **underestimated**
  while the 5% level can even be overestimated (mass sits in the centre and far tail, less in between).
- Skew: a symmetric law cannot represent a longer left tail.
- Variance is a window average: it is too high after calm follows storm, too low when a storm begins.

### Student-t (`StudentT`)
Location-scale $t$, $r = \mu + s T_\nu$, $(\mu, s, \nu)$ by maximum likelihood on the window. **$s$ is the scale,
not the std**: $\text{std} = s \sqrt{\nu / (\nu - 2)}$, which is why $\nu > 2$ is imposed (we bound $\nu$ to $[2.05, 100]$;
$\nu = 100$ is effectively Gaussian). With $t_a = t_\nu^{-1}(\alpha)$ and $g_\nu$ the standard $t$ density
(McNeil-Frey-Embrechts, *QRM*, Example 2.14):

$$\text{VaR}_\alpha = -(\mu + s t_a), \qquad \text{ES}_\alpha = -\mu + s \cdot \frac{g_\nu(t_a)}{\alpha} \cdot \frac{\nu + t_a^2}{\nu - 1}.$$

ES needs $\nu > 1$; we keep $\nu > 2$. The $t$ captures symmetric fat tails with one extra parameter, so it
usually fixes the Gaussian's 1% and ES underestimate. But a single $\nu$ is fitted to the whole
distribution, the centre dominates the likelihood, and the tail index is poorly identified from 1000 points.
Still symmetric (no skew), still i.i.d.

## 4. Where all of them fail: volatility clustering

Returns are close to uncorrelated but their *magnitudes* are strongly autocorrelated: calm and turbulent
regimes persist. The conditional law of $r_t$ is not the unconditional law of the window. A rolling window
over $W$ days is a slow, equal-weight volatility estimate, so all three methods lag regime changes:
violations come in **clusters** right after a volatility jump (the Christoffersen independence test targets
this) and VaR is too conservative as turbulence fades. Models that filter volatility (GARCH, filtered
historical simulation) address this and are out of scope here.

## 5. Practical notes

- Defaults: historical and Gaussian refit daily (cost is negligible, both have a vectorized fast path).
  Student-t refits every 5 days by default; the fit is a bounded L-BFGS-B with analytic gradient and a
  data-driven start, so a fit never depends on an earlier one.
- Sign convention throughout: VaR and ES are positive losses in log-return units.
