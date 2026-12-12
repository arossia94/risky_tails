# Lower-tail risk forecasts for daily equity returns: VaR, expected shortfall, the HDI bound and a quantile CNN

Alejo Nahuel Rossia, 2026-12-12

## Abstract

We compare one-day-ahead lower-tail risk forecasts for daily equity returns: historical simulation, Gaussian
and Student-t estimates of Value at Risk (VaR) and expected shortfall (ES), the lower end of a
highest-density interval (HDI) of the predictive distribution, and a quantile convolutional neural network
(QCNN). The universe is 14 US large caps, one ETF and 5 DAX stocks, from 1980 to
2026: 189,862 forecasts per method and level, at 1%, 2.5% and 5%. Forecasts roll over a
1000-day window and are scored with Kupiec and Christoffersen tests, pinball and Fissler-Ziegel
losses and Diebold-Mariano tests, using intervals and variances that allow for long-lasting dependence.

In pooled data the point estimate of the violation rate exceeds the nominal level for every method, except
the Gaussian at 5%. At 1% the point estimates run from 1.19% (HDI KDE) to
1.86% (QCNN, 1000 days). The block-bootstrap interval excludes the nominal
level only for both QCNNs at every level and for the Gaussian and the empirical HDI at 1%. Violations cluster in all methods: Christoffersen's test rejects independence in
467 of 480 symbol-method-level cells. The HDI bound of
the kernel density estimate matches the plain quantile of the same density in coverage
(5.13% against 5.02% at 5%) and is slightly
worse in pinball loss (not significant under EWC), so the data give no support to the hypothesis that it picks up lower-tail modes. The
QCNN with up to 2500 training days has the lowest pinball loss
(-2.5% against historical
simulation at 5%). It sees more history than the other methods, it over-violates, its edge comes from 2007
to 2012, and no pairwise difference in pinball loss survives a multiplicity adjustment once long-lasting
dependence is allowed for. That test has low power, so the data cannot separate most of the methods.

# Introduction

A risk forecast for tomorrow is a statement about the lower tail of tomorrow's return. Value at Risk (VaR)
is the loss that is exceeded with probability $\alpha$. Expected shortfall (ES) is the average loss when it
is exceeded. We ask how well six simple estimators and a small neural network forecast VaR, and for the estimators ES, one day ahead,
on 20 equity series over more than four decades.

The estimators are historical simulation, a Gaussian and a Student-t model, and an HDI bound. The HDI
bound takes the lower end of the highest-density interval of the predictive return distribution. It is the
idea under test: the author's hypothesis is that it picks up lower-tail modes that a quantile misses. A
plain quantile of the same kernel density serves as control. The network is the quantile CNN of
Petneházi (2019), trained on one stock at a time.

The report has three aims.

- Describe the data and the methods precisely enough to rebuild every number.
- Judge coverage, independence and loss with tests that stay valid when violations cluster in time and
  across stocks. Ordinary binomial and Newey-West tools do not.
- Say plainly where the evidence is thin.

The code, the explainers of each method and the saved forecasts are in the repository. Every number below
is generated from the saved backtest tables, the stored forecasts or the documents in `docs/`. The
claims of the text are checked against the same data when the report is built.

# Data

## Source and preparation

The prices come from the TroveLedger dataset (Traders-Lab, Hugging Face; Yahoo Finance via `yfinance`),
licensed CC BY-NC-SA 4.0. We pin it to revision `43318d304e`. The series are daily closes adjusted
for splits and dividends. Returns are daily log returns, computed on each symbol's own trading days.

The source forward-fills some exchange holidays: rows with zero volume and a close equal to the previous
close. They are dropped, because a return of exactly zero on a non-trading day would count as a day without
a violation. Within the period this removes 80 to 113 rows per DAX
name and one row each for IBM, MO, AXP. The return across a dropped day is the
move from the last real close.

Figure 1 and Table 1 show the universe: 14 US large caps from 1980, the
Nasdaq-100 ETF (QQQ) from 1999, and 5 DAX names from 1996 to 1998, all until
2026-11-13. The first 1000 returns of each symbol are the first estimation window, so
forecasts start between 1983-12-14 and 2003-03-05. All methods are scored on the same dates.

![Figure 1. Coverage of the universe](figures/universe.png)

*Figure 1. Coverage of the universe. Light bars: the first 1000 returns of each symbol, used only as the first estimation window. Dark bars: the scored out-of-sample forecasts. The number at the right is the count of scored days.*

**Table 1.** The universe. Scored days are forecast days; volatility is annualised; skew and excess kurtosis are for daily log returns; "Rows dropped" counts forward-filled source rows removed within the period. Data: TroveLedger (CC BY-NC-SA 4.0), derived statistics under the same licence.

| Symbol | Group | First return | First forecast | Scored days | Ann. vol | Skew | Ex. kurt. | Min | Rows dropped |
|:---|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| IBM | US | 1980-01-02 | 1983-12-15 | 10,813 | 27.3% | -0.79 | 19.0 | -29.0% | 1 |
| TXN | US | 1980-01-02 | 1983-12-14 | 10,814 | 38.8% | -0.19 | 8.6 | -31.7% | 0 |
| GE | US | 1980-01-02 | 1983-12-14 | 10,814 | 29.5% | -0.14 | 8.2 | -19.2% | 0 |
| BA | US | 1980-01-02 | 1983-12-14 | 10,814 | 33.1% | -0.31 | 11.9 | -27.2% | 0 |
| CAT | US | 1980-01-02 | 1983-12-14 | 10,814 | 31.6% | -0.30 | 6.5 | -24.4% | 0 |
| JNJ | US | 1980-01-02 | 1983-12-14 | 10,814 | 22.4% | -0.35 | 9.4 | -20.3% | 0 |
| MRK | US | 1980-01-02 | 1983-12-14 | 10,814 | 25.9% | -0.78 | 17.2 | -31.2% | 0 |
| KO | US | 1980-01-02 | 1983-12-14 | 10,814 | 23.0% | -0.50 | 19.6 | -28.4% | 0 |
| PG | US | 1980-01-02 | 1983-12-14 | 10,814 | 22.5% | -2.16 | 63.9 | -36.0% | 0 |
| MO | US | 1980-01-02 | 1983-12-14 | 10,813 | 25.9% | -0.68 | 14.2 | -26.1% | 1 |
| MCD | US | 1980-01-02 | 1983-12-14 | 10,814 | 24.0% | -0.18 | 8.9 | -18.2% | 0 |
| DIS | US | 1980-01-02 | 1983-12-14 | 10,814 | 30.3% | -0.63 | 17.8 | -34.4% | 0 |
| AXP | US | 1980-01-02 | 1983-12-15 | 10,813 | 34.4% | -0.15 | 11.7 | -30.4% | 1 |
| HAL | US | 1980-01-02 | 1983-12-14 | 10,814 | 42.4% | -1.32 | 30.1 | -55.2% | 0 |
| QQQ | index ETF | 1999-03-11 | 2003-03-05 | 5,964 | 26.9% | 0.00 | 6.6 | -12.8% | 0 |
| SIE.DE | DAX | 1996-11-11 | 2000-11-07 | 6,607 | 33.0% | -0.03 | 7.0 | -18.7% | 80 |
| ALV.DE | DAX | 1996-12-17 | 2001-01-03 | 6,555 | 32.6% | 0.10 | 10.3 | -16.6% | 106 |
| DBK.DE | DAX | 1996-11-19 | 2000-12-07 | 6,568 | 39.8% | -0.03 | 6.6 | -20.4% | 113 |
| BAS.DE | DAX | 1996-12-17 | 2001-01-09 | 6,549 | 29.3% | 0.08 | 5.7 | -14.7% | 112 |
| SAP.DE | DAX | 1998-04-14 | 2002-05-03 | 6,226 | 36.7% | -0.17 | 14.0 | -26.1% | 92 |

## Stylised facts

Three properties of daily returns shape every result below. We show them for IBM, which has the full
history, and summarise the universe.

**Fat tails.** The histogram on a log scale (Figure 3) departs from the Gaussian well
before the tails. A Student-t fit to IBM has 3.3 degrees of freedom. The QQ plot
against the Gaussian bends away on both sides. Across the universe the excess kurtosis runs from
5.7 (BAS.DE) to 63.9 (PG), with a
median of 11.0; the Gaussian value is 0 (Figure 5).

**Skew.** The left tail is longer for 15 of 20 symbols (skewness below
$-0.1$). The most skewed is PG, with -2.2. Only 2
symbols lean right, both DAX names. A symmetric model cannot represent this, and the HDI bound reads it
(see the Methods section). With such heavy tails, sample skewness rests on single days: without its worst day
(2000-03-07), the skewness of PG is -0.8.

**Volatility clustering.** Returns are almost uncorrelated: the largest autocorrelation of IBM returns over
60 lags is 0.035, against a 95% band of ±0.018. Absolute
returns are strongly autocorrelated: 0.19 at lag 1 and 0.08
at lag 60 (Figure 4). All 20 symbols have a
significantly positive lag-1 autocorrelation of $|r_t|$. Calm and turbulent regimes persist. A rolling
window that treats its returns as exchangeable cannot follow them, and this explains most of the
results that follow.

![Figure 2. IBM adjusted close (log scale, top) and daily log returns (bottom)](figures/price.png)

*Figure 2. IBM adjusted close (log scale, top) and daily log returns (bottom). Shaded bands are the four windows examined in the VaR paths figure. The two worst log returns are -29% on 2026-07-14 and -27% in the crash of 19 October 1987.*

![Figure 3. IBM daily returns](figures/distribution.png)

*Figure 3. IBM daily returns. (a) Histogram on a log scale against the Gaussian and a Student-t fitted by maximum likelihood. (b) QQ plot against the Gaussian fit. (c) QQ plot against the t fit. Tails far heavier than Gaussian; the t fits the body and most of the tails.*

![Figure 4. IBM volatility clustering](figures/volatility.png)

*Figure 4. IBM volatility clustering. (a) 21-day rolling volatility, annualised. (b) Autocorrelation of returns (grey) and of absolute returns (blue) up to 60 lags; the grey band is the 95% interval for white noise.*

![Figure 5. Skewness (a) and excess kurtosis (b) of the daily returns of each symbol, over the full period](figures/moments.png)

*Figure 5. Skewness (a) and excess kurtosis (b) of the daily returns of each symbol, over the full period. The Gaussian reference is 0 in both panels.*

# Methods

## Notation

Let $r_t$ be the daily log return and $\mathcal{F}_{t-1}$ the information before day $t$. For a level
$\alpha \in \{1\%, 2.5\%, 5\%\}$ the forecasts are positive losses:

$$
\mathrm{VaR}_t(\alpha) = -q_t(\alpha),\qquad
\mathrm{ES}_t(\alpha) = -\mathbb{E}\left[ r_t \mid r_t \le q_t(\alpha), \mathcal{F}_{t-1} \right],
$$

where $q_t(\alpha)$ is the $\alpha$-quantile of $r_t$ given $\mathcal{F}_{t-1}$. A *violation* on day $t$
is $r_t < -\mathrm{VaR}_t(\alpha)$. Every method uses only returns before $t$: the last 1000, except `qcnn`, which trains on up to
2500 days. No method sees the full series, which rules out look-ahead by construction.

## Classical estimators

All three treat the window as an i.i.d. sample from the law of tomorrow's return.

**Historical simulation.** $\widehat{q}$ is the empirical $\alpha$-quantile of the window (linear
interpolation), and ES is the mean of the window returns at or below it. It cannot forecast a loss larger
than the worst one in the window.

**Gaussian.** With sample mean $\mu$, standard deviation $\sigma$ and $z_\alpha = \Phi^{-1}(\alpha)$,

$$
\mathrm{VaR}_\alpha = -(\mu + \sigma z_\alpha),\qquad
\mathrm{ES}_\alpha = -\mu + \sigma\,\frac{\varphi(z_\alpha)}{\alpha}.
$$

**Student-t.** The return is $\mu + s\,T_\nu$ with $T_\nu$ a standard t variable. The parameters
$(\mu, s, \nu)$ come from maximum likelihood on the window, with $\nu \in [2.05, 100]$. With $t_\alpha$ the
$\alpha$-quantile of $T_\nu$ and $g_\nu$ its density,

$$
\mathrm{VaR}_\alpha = -(\mu + s\,t_\alpha),\qquad
\mathrm{ES}_\alpha = -\mu + s\,\frac{g_\nu(t_\alpha)}{\alpha}\,\frac{\nu + t_\alpha^2}{\nu - 1}.
$$

The Student-t refits every 5 days, the others daily.

## The HDI bound

The highest-density region (HDR) of mass $m$ of a density $f$ is $R_m = \{x : f(x) \ge c_m\}$, with $c_m$
chosen so that $R_m$ holds mass $m$. It is the shortest set with that mass. For a unimodal density it is an
interval, the HDI $[L, U]$, with $f(L) = f(U)$. We define

$$
\text{HDI-VaR}(\alpha) = -\inf R_{1 - 2\alpha}\,,
$$

the lower end of the HDR of mass $1 - 2\alpha$ of the predictive density. A 5% VaR is thus compared with the
90% HDI. The region leaves out mass $2\alpha$, and the part below the bound is a share of it.

- For a **symmetric unimodal** density the lower end is exactly the $\alpha$-quantile: the HDI-VaR equals
  the VaR.
- For a density with a **longer left tail** the lower end sits above the $\alpha$-quantile: the HDI-VaR is
  smaller, and the mass below the bound lies in $(\alpha, 2\alpha]$.
- For a density with a small **separate mode** in the lower tail the region can include the mode. The bound
  then jumps to the mode's lower edge, below the quantile (Figure 6).

The mass below the bound, $p_t = \widehat F_t(-\mathrm{HDI\text{-}VaR}_t)$, is the *implied level*. It lies in
$[0, 2\alpha]$ and is reported with each forecast. The HDI-VaR is scored at the nominal $\alpha$ like any
VaR, so a departure of $p_t$ from $\alpha$ counts against it.

Two predictive densities are used, both from the same window.

- **Empirical HDI.** The shortest interval that contains $\lceil (1 - 2\alpha)\,n \rceil$ of the $n$ window
  points. It is one interval by construction. The intervals for the three levels are nested, so the VaR is
  monotone in $\alpha$.
- **KDE HDI.** The HDR of a Gaussian kernel density estimate, $\hat f(x) = \frac{1}{nh}\sum_i
  \varphi\!\left(\frac{x - x_i}{h}\right)$, with Silverman's bandwidth
  $h = 0.9\,\min(s, \mathrm{IQR}/1.349)\,n^{-1/5}$. The region can have several pieces. The hypothesis lives
  here: a detached piece in the lower tail moves the bound outwards.

**Control.** `kde_quantile` is the plain $\alpha$-quantile of the same kernel density: it solves
$\frac{1}{n}\sum_i \Phi\!\left(\frac{q - x_i}{h}\right) = \alpha$. It differs from the KDE HDI only in the
last step, so their difference isolates what the highest-density construction adds beyond the smoothing.
The HDR construction follows the implementation of the author's `smefit` HDI module.

![Figure 6. The HDI idea](figures/hdi_cases.png)

*Figure 6. The HDI idea. Black: a predictive density; shaded: its HDR of mass 1 - 2 alpha. Pink line: the HDI lower end; green dashed line: the alpha-quantile. (a) Symmetric: they coincide. (b) Left-skewed: the HDI lower end is inside the quantile, so the HDI-VaR is smaller. (c) A 4% mode in the lower tail: the region includes it and the lower end jumps below the quantile. (d) A real return window (IBM, last 1000 returns before August 2009) smoothed by a kernel: at 1% the region has several pieces, at 5% one.*

## Quantile CNN

The network of Petneházi (2019) estimates a conditional quantile as a function of the recent path of
returns. It is trained on the pinball loss $\rho_\tau(u) = u\,(\tau - \mathbf{1}[u < 0])$ of the residual
$u = y - q$, whose expected value is minimised at the $\tau$-quantile (Koenker and Bassett, 1978).

The architecture is a WaveNet-style stack of six causal dilated convolutions (8 filters, kernel size 2,
dilations 1 to 32), 731 parameters in all. It reads the last 128 standardised returns and has a receptive
field of 64 days. One network outputs the three levels through a monotone head, so quantiles cannot cross.
It trains with Adadelta, early stopping on a chronological validation block and a refit every 250 trading
days. Two versions differ only in the training history:

- `qcnn` trains on 1000 days at the first fit, growing by 250 days per refit up to 2500, and then rolls.
- `qcnn_w1000` always trains on the last 1000 days, like every other method.

**`qcnn` sees more history than the other methods.** A difference between `qcnn` and `qcnn_w1000` mixes more
data with more gradient steps per epoch, a longer validation block and a larger standardisation sample. It
does not isolate history alone. The network is trained on one symbol at a time, the single-stock variant of
the paper. The paper's headline result uses one network trained on 100 stocks at once, and that variant is
out of scope here. The single-stock version is the one the paper reports as under-covering.

The network outputs a VaR only. It has no ES, so it has no FZ0 score.

# Evaluation protocol

**Rolling forecasts.** For each symbol and day $t \ge 1001$, each method forecasts from
returns before $t$: the previous 1000, except `qcnn`, which trains on up to 2500 days. Parameters can be a
few days old (the Student-t refits every 5 days) or up to 250 days (the CNNs). The tables score 189,862 symbol-days per method and level.

**Coverage.** If $\mathrm{VaR}_t$ is a correct conditional quantile, the violations $I_t$ are i.i.d.
Bernoulli($\alpha$). Kupiec's test checks the frequency with the likelihood ratio
$\mathrm{LR}_{uc} = -2[\ell(\alpha) - \ell(x/n)]$, where $x$ is the number of violations in $n$ days and
$\ell(p) = x\ln p + (n - x)\ln(1 - p)$. Christoffersen's test checks independence against a first-order
Markov chain; the conditional coverage test adds the two. Both are $\chi^2$-distributed under the null.
They are run per symbol. Failing to reject is weak evidence. Take a VaR at $\alpha$ = 1% and independent days, with
9,493 days, the mean number of scored days per symbol. An exact binomial calculation of the
Kupiec test at the 5% level shows that a true rate of 1.3% is flagged in 79% of samples and a true rate of 0.85% in
33%.

**Two intervals for a violation rate.** The Wilson interval assumes independent days. It is valid for a
single symbol only under the null of a correct conditional quantile. It fails when violations cluster in
time (a slow method) or coincide across stocks (a crash). We therefore report next to it a circular block
bootstrap (Politis and Romano, 1992) that resamples whole dates, so all symbols of a day stay together,
in blocks of 201 to 272 days (pooled rows) chosen by the rule of Politis and
White (2004). Per-symbol rows use the same rule on one series, with blocks of 1 to
284 days. For 7 `qcnn` rows the rule picks blocks of
13 days or less, because its violations are the least autocorrelated. Those
intervals are close to Wilson intervals, and 6 of them exclude $\alpha$, so the
`qcnn` counts in the bootstrap column of Table 3 are partly an artefact of block selection.

In a simulation with a known, correct 5% rate and regime-switching volatility
(`docs/methods/backtesting.md`), the Wilson interval contained the true rate in only 6.3% to
57.0% of samples. The bootstrap with automatic blocks did in 84.8% to
94.3%: better, still somewhat narrow when dependence lasts more than a year. Pooled rows
use only the bootstrap interval for inference.

**Scores.** The pinball loss of the quantile $-\mathrm{VaR}_t$ is $\rho_\alpha(r_t + \mathrm{VaR}_t)$. It is
consistent for the $\alpha$-quantile. The Fissler-Ziegel loss FZ0 scores the pair (VaR, ES) jointly
(Fissler and Ziegel, 2016; Patton, Ziegel and Chen, 2019). With $v = -\mathrm{VaR}$ and $e = -\mathrm{ES}$,

$$
S(v, e, y) = \frac{\mathbf{1}[y \le v]\,(y - v)}{\alpha\, e} + \frac{v}{e} + \ln(-e) - 1.
$$

Lower is better, and only differences matter.

**Comparing losses.** For two methods, $d_t = L^A_t - L^B_t$, and the Diebold-Mariano test (1995) checks
$\mathbb{E}[d_t] = 0$. Pooled tests use the cross-sectional mean of $d_t$ over the symbols present on day
$t$, which accounts for dependence across stocks. Two variance estimators are reported.

- **Newey-West (NW)**, with $\lfloor n^{1/3}\rfloor$ lags, standard normal reference.
- **Equal-weighted cosine (EWC)**. With $\Lambda_j = \sqrt{2/n}\sum_{t}\cos(\pi j (t - \tfrac12)/n)\,d_t$ for
  $j = 1, \dots, B$, the long-run variance is $\hat\Omega = \frac{1}{B}\sum_j \Lambda_j^2$ and
  $\sqrt{n}\,\bar d / \sqrt{\hat\Omega}$ is compared with a Student-t with $B = 16$ degrees of freedom
  (Müller, 2007; Lazarus et al., 2018; Coroneo and Iacone, 2020).

The loss differences are persistent because volatility regimes last years. In a simulation calibrated to this
data (`docs/methods/backtesting.md`), NW rejected a true null in 16.2% to 48.2%
of samples at a nominal 5%, and EWC ($B$ = 16) in 6.5% to 7.5%. EWC has low power, so a difference it does
not confirm may still be real. A NW rejection that EWC does not confirm rests on treating weeks as independent. Multiplicity is handled with
Holm's (1979) step-down adjustment over all 84
pooled tests for pinball (28 pairs and three levels), and over the 45 pooled tests for FZ0.

The pooled tests average over the symbols present on each date, so they weight dates. Table 5
pools symbol-days instead, and Figure 11 divides the date-weighted difference by the symbol-day loss of
historical simulation. The two weightings give different percentages: for `qcnn` against historical simulation
at 1% it is -1.8% in Figure 11 and -2.4% in
Table 5. The tests concern the date-weighted mean.

**HDI methods.** The HDI-VaR is scored at the nominal $\alpha$ with the same tests and losses. A rejection
means "this bound is not an $\alpha$-quantile", a statement about the bound and not a bug. As a diagnostic
we compare the violation count with the model's own prediction: $z = (V - \sum_t p_t)/\sqrt{\sum_t p_t(1 -
p_t)}$ over the realised implied levels $p_t$, with an approximate $N(0, 1)$ reference.

**Regimes.** To compare calm and turbulent periods, each date gets the cross-sectional mean of the trailing
60-day volatility, known before the forecast is made. Terciles of this measure define calm, middle and
turbulent days (68,257, 60,389 and 61,216
symbol-days).

# Results

## Coverage

Figure 7 and Table 2 give the pooled violation rates. Four facts stand out.

- **Every point estimate is above nominal at 1%.** The pooled rates run from 1.19%
  (HDI KDE) and 1.20% (KDE quantile) to
  1.79% (Gaussian) and 1.86% (QCNN, 1000 days).
  Historical simulation and the Student-t sit at 1.30% and
  1.27%.
- **The Gaussian changes sign.** It over-violates at 1% (1.79
  times $\alpha$) and under-violates at 5% (0.87 times $\alpha$).
  Fat tails put real 1% quantiles further out than a Gaussian with the same variance and real 5% quantiles closer in.
- **The kernel methods are closest to nominal.** At 5%, the KDE quantile is at
  5.02% and the HDI KDE at 5.13%. Both
  smooth the window, which pushes the quantile outwards. This offsets part of the slow reaction of any
  1000-day window to volatility, and the cancellation is accidental.
- **The QCNNs violate most at 2.5% and 5%.** 6.19% at 5% for `qcnn` and
  6.62% for `qcnn_w1000`. At 1% `qcnn_w1000` is highest and the Gaussian second.
  The bootstrap interval excludes $\alpha$ at all three levels for both QCNNs.

The Wilson interval is much narrower than the bootstrap one: for historical simulation at 1% its half-width
is 0.05 points and the bootstrap's 0.44.
The bootstrap interval contains $\alpha$ for most rows. It excludes it only for both QCNNs at every level and for the Gaussian and the empirical HDI at 1%. Taken
together, "the long-run rate is not shown to differ from $\alpha$" holds for historical simulation, Student-t, HDI KDE and KDE quantile at
all levels. It does not mean they
are correct conditional quantiles.

![Figure 7. Pooled violation rate of each method against the nominal level (dashed line)](figures/rates.png)

*Figure 7. Pooled violation rate of each method against the nominal level (dashed line). Thick light bar: 95% circular block-bootstrap interval; thin dark bar: 95% Wilson interval, which assumes independent days and is far too narrow here. Hollow diamond: the mean implied level of the HDI methods, the rate the model itself predicts. Grey dots: the rate of each of the 20 symbols.*

**Table 2.** Pooled violation rate in percent, with the 95% block-bootstrap interval in brackets. A star marks intervals that exclude the nominal level.

| Method | $\alpha$ = 1% | $\alpha$ = 2.5% | $\alpha$ = 5% |
|:---|---:|---:|---:|
| Historical | 1.30 [0.92, 1.80] | 2.84 [2.16, 3.67] | 5.27 [4.23, 6.46] |
| Gaussian | 1.79 [1.29, 2.41] \* | 2.83 [2.14, 3.66] | 4.34 [3.46, 5.37] |
| Student-t | 1.27 [0.89, 1.79] | 2.83 [2.12, 3.69] | 5.28 [4.21, 6.49] |
| HDI empirical | 1.45 [1.06, 1.96] \* | 3.07 [2.34, 3.94] | 5.60 [4.51, 6.80] |
| HDI KDE | 1.19 [0.85, 1.61] | 2.73 [2.07, 3.50] | 5.13 [4.08, 6.30] |
| KDE quantile | 1.20 [0.85, 1.64] | 2.69 [2.04, 3.46] | 5.02 [4.00, 6.18] |
| QCNN (2500 d) | 1.47 [1.13, 1.89] \* | 3.37 [2.76, 4.00] \* | 6.19 [5.43, 7.08] \* |
| QCNN (1000 d) | 1.86 [1.16, 2.81] \* | 3.79 [2.81, 5.05] \* | 6.62 [5.41, 8.03] \* |

Per symbol (Table 3, Figure 8), Kupiec's test rejects the nominal rate for most symbols under most methods. The KDE quantile is not rejected on 14,
17 and 19
of 20 symbols at 1%, 2.5% and 5%, the HDI KDE on 11,
16 and 18,
historical simulation on 3,
10 and 15.
`qcnn_w1000` is rejected everywhere. These counts describe, they do not certify: a method whose true rate is
20% above $\alpha$ = 1% passes a 5% Kupiec test in 53% of samples
(9,493 days, the mean number of scored days per symbol; independent days assumed).

![Figure 8. Kupiec test per symbol, method and level](figures/kupiec.png)

*Figure 8. Kupiec test per symbol, method and level. Dark: strong rejection of the nominal rate. Light grey: not rejected at 5%. The number under each column counts the symbols not rejected. Rejections combine a wrong frequency with clustering, which inflates the count variance.*

**Table 3.** Symbols (out of 20) for which the nominal level is not rejected, by test: Kupiec / Christoffersen independence / bootstrap interval containing alpha. Tests at 5%, per symbol, not adjusted for multiplicity.

| Method | $\alpha$ = 1% | $\alpha$ = 2.5% | $\alpha$ = 5% |
|:---|---:|---:|---:|
| Historical | 3 / 1 / 17 | 10 / 0 / 20 | 15 / 0 / 20 |
| Gaussian | 0 / 1 / 0 | 10 / 0 / 20 | 6 / 0 / 16 |
| Student-t | 6 / 1 / 17 | 9 / 0 / 20 | 13 / 0 / 20 |
| HDI empirical | 0 / 1 / 9 | 1 / 0 / 16 | 6 / 0 / 20 |
| HDI KDE | 11 / 0 / 20 | 16 / 0 / 20 | 18 / 0 / 20 |
| KDE quantile | 14 / 1 / 20 | 17 / 0 / 20 | 19 / 0 / 20 |
| QCNN (2500 d) | 6 / 3 / 8 | 3 / 2 / 5 | 2 / 3 / 5 |
| QCNN (1000 d) | 0 / 0 / 8 | 0 / 0 / 5 | 0 / 0 / 6 |

## Independence

Violations cluster in every method. Christoffersen's independence test is rejected in
467 of 480 symbol-method-level cells. Of the
13 cells that pass, 8 belong to `qcnn`. Historical simulation
is not special: the Gaussian, Student-t, HDI and kernel methods all follow volatility slowly.

The time between violations shows it directly (Figure 9, Table 4). If days were
independent, the share of violations followed by another within 5 trading days would be
4.9% at 1% and
22.6% at 5%. Historical
simulation has 29.0% and
41.7%. The curves cross the
independent benchmark: more short gaps (clusters), and more long gaps (calm years without a violation).
By this measure `qcnn` clusters least (25.7% at 1%)
and `qcnn_w1000` most (39.2%). The shares tend to rise with the
violation rate, but not for `qcnn`: it violates more often than historical simulation
(1.47% against 1.30% at 1%) and yet has the lowest
share of short gaps (25.7% against 29.0%). Its low clustering is not a
by-product of its rate.

![Figure 9. Time between consecutive violations of the same symbol: share of gaps longer than k days, on a log scale](figures/gaps.png)

*Figure 9. Time between consecutive violations of the same symbol: share of gaps longer than k days, on a log scale. The dotted line is the benchmark for independent days, (1 - alpha)^k. A curve below it at small k and above it at large k means clusters separated by quiet spells.*

**Table 4.** Share of violations followed by another violation of the same symbol within 5 trading days.

| Method | $\alpha$ = 1% | $\alpha$ = 2.5% | $\alpha$ = 5% |
|:---|---:|---:|---:|
| Historical | 29.0% | 34.9% | 41.7% |
| Gaussian | 32.1% | 35.5% | 39.4% |
| Student-t | 31.0% | 36.0% | 42.1% |
| HDI empirical | 30.0% | 36.2% | 43.1% |
| HDI KDE | 29.5% | 35.2% | 41.6% |
| KDE quantile | 28.9% | 34.6% | 41.0% |
| QCNN (2500 d) | 25.7% | 30.4% | 37.9% |
| QCNN (1000 d) | 39.2% | 40.3% | 45.0% |
| Independent days | 4.9% | 11.9% | 22.6% |

## Scoring

**Pinball loss.** The pooled losses differ by little among the 1000-day methods (Table 5). The
classical and HDI methods lie within about 1% of historical simulation at 2.5% and 5%, and the Gaussian is
3.2% worse at 1%.
Two methods stand out. The `qcnn` has the lowest loss at every level:
-2.4%,
-3.2% and
-2.5% against historical
simulation. And `qcnn_w1000` has the highest loss at every level
(10.7%,
5.3% and
3.1%). Note that
`qcnn` sees up to 2500 days against 1000 for every other method. The KDE quantile has the lowest pooled loss of the
1000-day methods at 1% and 5%, and is level with the Gaussian at 2.5%. Per symbol, the best method varies: `qcnn` beats historical simulation
on 14, 14 and 15 of 20 symbols.

**Table 5.** Pooled mean pinball loss times $10^4$ (in brackets: difference to historical simulation) and mean rank over the 20 symbols (1 = best). Pinball depends on volatility, so compare methods within a column only.

| Method | $\alpha$ = 1% | $\alpha$ = 2.5% | $\alpha$ = 5% | rank 1% | rank 2.5% | rank 5% |
|:---|---:|---:|---:|---:|---:|---:|
| Historical | 7.46 (+0.0%) | 13.82 (+0.0%) | 21.71 (+0.0%) | 3.2 | 3.8 | 4.0 |
| Gaussian | 7.70 (+3.2%) | 13.81 (-0.1%) | 21.78 (+0.3%) | 6.7 | 3.4 | 5.0 |
| Student-t | 7.55 (+1.2%) | 13.88 (+0.4%) | 21.71 (-0.0%) | 4.7 | 4.6 | 3.5 |
| HDI empirical | 7.56 (+1.3%) | 13.92 (+0.8%) | 21.82 (+0.5%) | 4.9 | 6.1 | 5.5 |
| HDI KDE | 7.54 (+1.0%) | 13.88 (+0.4%) | 21.77 (+0.3%) | 3.6 | 5.0 | 4.8 |
| KDE quantile | 7.44 (-0.3%) | 13.81 (-0.1%) | 21.70 (-0.1%) | 2.5 | 2.9 | 3.5 |
| QCNN (2500 d) | 7.28 (-2.4%) | 13.38 (-3.2%) | 21.18 (-2.5%) | 2.5 | 2.5 | 2.3 |
| QCNN (1000 d) | 8.26 (+10.7%) | 14.55 (+5.3%) | 22.39 (+3.1%) | 7.9 | 7.8 | 7.5 |

![Figure 10. Top: rank of the mean pinball loss across the 20 symbols (1 = best)](figures/ranks.png)

*Figure 10. Top: rank of the mean pinball loss across the 20 symbols (1 = best). Bottom: pinball loss relative to historical simulation. Dots: mean over symbols; light bars: 10th to 90th percentile over symbols. Differences among the 1000-day methods are small; only the two QCNNs separate.*

**Significance.** Figure 11 shows all pairwise comparisons. Table 6 counts the pooled tests that reject
equal loss. With Newey-West, 45 of
84 comparisons are significant at 5% before adjustment and
20 after Holm. With the cosine variance the counts are
1 before adjustment and
0 after. The gap is the point: the tests that treat
weeks as independent find differences that the cosine variance does not confirm.
No comparison involving a QCNN is significant under EWC, not even `qcnn` against `qcnn_w1000`. EWC has low
power, though: it rejects 1 of the 84 pooled tests, no more than
the 4.2 expected by chance. No significance is not equality, and the data
cannot separate most of these methods.
The `qcnn` against `qcnn_w1000` test has Newey-West $p$ of 0.002,
<0.001 and <0.001, and EWC $p$ of
0.235, 0.200 and
0.171. The few per-symbol exceptions are in the repository tables:
`qcnn` is significantly better than historical simulation under NW on 2,
5 and 4 symbols at the three levels, and under
EWC on 0, 0 and 0.

![Figure 11. Pooled pairwise comparison of pinball loss](figures/dm.png)

*Figure 11. Pooled pairwise comparison of pinball loss. Cell (row i, column j): date-weighted mean loss of i minus that of j (the quantity tested), in percent of the pooled symbol-day loss of historical simulation; blue means the row method is better. Stars: two-sided p-value below 0.05, 0.01 and 0.001, without multiplicity adjustment. Top: Newey-West variance. Bottom: equal-weighted cosine variance, valid for long-lasting dependence.*

**Table 6.** Pooled Diebold-Mariano tests on pinball loss that reject equal loss at 5%, by variance estimator, before and after the Holm adjustment over all 84 tests.

| $\alpha$ | Pairs | NW, p < 0.05 | NW, Holm | EWC, p < 0.05 | EWC, Holm |
|:---|---:|---:|---:|---:|---:|
| 1% | 28 | 15 | 6 | 0 | 0 |
| 2.5% | 28 | 14 | 6 | 0 | 0 |
| 5% | 28 | 16 | 8 | 1 | 0 |

**Table 7.** Pooled Diebold-Mariano p-values on pinball loss: Newey-West / EWC. The sign says which method has the lower mean loss: + the first, - the second. Unadjusted.

| Pair | $\alpha$ = 1% | $\alpha$ = 2.5% | $\alpha$ = 5% |
|:---|---:|---:|---:|
| QCNN (2500 d) vs Historical | + 0.328 / 0.613 | + 0.082 / 0.406 | + 0.073 / 0.405 |
| QCNN (2500 d) vs KDE quantile | + 0.412 / 0.676 | + 0.091 / 0.431 | + 0.080 / 0.424 |
| QCNN (2500 d) vs QCNN (1000 d) | + 0.002 / 0.235 | + <0.001 / 0.200 | + <0.001 / 0.171 |
| HDI KDE vs KDE quantile | - <0.001 / 0.072 | - 0.001 / 0.077 | - 0.004 / 0.180 |
| KDE quantile vs Historical | + 0.062 / 0.392 | + 0.218 / 0.633 | + 0.236 / 0.687 |
| HDI empirical vs Historical | - 0.004 / 0.090 | - 0.003 / 0.176 | - <0.001 / 0.128 |
| Student-t vs Historical | - 0.085 / 0.273 | - 0.273 / 0.562 | + 0.691 / 0.871 |

**Expected shortfall.** Table 8 gives the pooled FZ0 loss of the six methods with an ES. The ordering is
KDE quantile, Historical, HDI KDE, HDI empirical, Student-t, Gaussian at 1%. The Gaussian is worst at every level. Of the 45 pooled FZ0
comparisons, 30 are significant under NW (6 after Holm) and
4 under EWC (0 after Holm). The QCNN has no ES.

**Table 8.** Pooled mean FZ0 loss (lower is better; values are negative by construction, only differences matter).

| Method | $\alpha$ = 1% | $\alpha$ = 2.5% | $\alpha$ = 5% |
|:---|---:|---:|---:|
| Historical | -2.5987 | -2.9157 | -3.1652 |
| Gaussian | -2.4107 | -2.8697 | -3.1495 |
| Student-t | -2.5743 | -2.9021 | -3.1587 |
| HDI empirical | -2.5755 | -2.9018 | -3.1558 |
| HDI KDE | -2.5979 | -2.9106 | -3.1629 |
| KDE quantile | -2.6057 | -2.9191 | -3.1675 |

## Calm and turbulent periods

The failures concentrate in a few years (Figure 12). For historical simulation at 1% the ratio of
violations to $\alpha$ exceeds 1 in 20 of 43 years and reaches
8.3 in 2008. In 11
years it is below one half. At 1% every method is above 1 in 1987, 2008 and 2020.

![Figure 12. Violation rate divided by alpha, by calendar year and method, pooled over the symbols present](figures/years.png)

*Figure 12. Violation rate divided by alpha, by calendar year and method, pooled over the symbols present. Red: more violations than nominal; blue: fewer. At 1% (top) every method is red in 1987, 2008 and 2020. Calm stretches, such as 2003 to 2006, are blue for most methods.*

By volatility regime (Figure 13, Table 9), historical simulation violates
0.58 times $\alpha$ in calm days and
1.63 times in turbulent days at 5%, and
0.65 and
2.21 at 1%. A 1000-day window is too
cautious in calm periods and too bold once turbulence has started. All methods share the pattern, and
`qcnn_w1000` is the worst in turbulent days at every level. The regimes are defined before each forecast, so
the first days of a crash can fall in the calm or middle group. Of the 30 worst days of the
equal-weighted market, 27 are labelled turbulent. The gain of `qcnn` in pinball loss comes
mainly in calm days: its ratio to historical simulation is
0.932, 0.931
and 0.954 at the three levels in calm days, and
1.002, 0.984
and 0.980 in turbulent days. Calm days carry
75%, 59% and
50% of its total advantage. The regime and the period have to be read
together: at 1%, the turbulent days of 2007 to 2012 give 104% of
the total advantage and the turbulent days of all other years -108%
(a loss). The network is much better than historical simulation in the 2008 turbulence and worse in the other
turbulent spells.

![Figure 13. By volatility regime (terciles of the trailing 60-day market volatility, known before each forecast)](figures/regimes.png)

*Figure 13. By volatility regime (terciles of the trailing 60-day market volatility, known before each forecast). Top: violation rate divided by alpha. Bottom: pinball loss relative to historical simulation. Every method is too bold in turbulent periods and too cautious in calm ones.*

**Table 9.** Violation rate divided by alpha in calm and turbulent regimes (the lowest and the highest tercile of trailing market volatility).

| Method | 1% calm | 1% turb. | 2.5% calm | 2.5% turb. | 5% calm | 5% turb. |
|:---|---:|---:|---:|---:|---:|---:|
| Historical | 0.65 | 2.21 | 0.58 | 1.86 | 0.58 | 1.63 |
| Gaussian | 0.97 | 2.92 | 0.61 | 1.80 | 0.48 | 1.33 |
| Student-t | 0.65 | 2.16 | 0.60 | 1.82 | 0.60 | 1.61 |
| HDI empirical | 0.74 | 2.40 | 0.65 | 1.99 | 0.63 | 1.72 |
| HDI KDE | 0.60 | 1.98 | 0.57 | 1.79 | 0.57 | 1.58 |
| KDE quantile | 0.60 | 2.05 | 0.55 | 1.77 | 0.55 | 1.55 |
| QCNN (2500 d) | 0.65 | 2.78 | 0.78 | 2.18 | 0.86 | 1.78 |
| QCNN (1000 d) | 0.73 | 3.62 | 0.78 | 2.59 | 0.83 | 2.01 |

## One symbol in detail

Figure 14 follows IBM at 1% through four windows. A correct 1% VaR is breached about once per 100
days. Historical simulation is breached on 10 of the
136 days of the 1987 window, 15 of
230 in 2008, 8 of
138 in 2020 and 1 of
251 in 2022. In the 2008 window the mean VaR of `qcnn` is
5.9% and that of `qcnn_w1000` 3.1%,
against 4.5% for historical simulation: the network trained on more
history reacts most, the one trained on 1000 days least. In early 2022 the HDI KDE
jumps to 8.0% on 48 of the 50 trading days from
2022-01-26 to 2022-04-06, against 5.7% for the KDE quantile.
This is a fragility of the bound, not the hypothesis at work. The lower end of the region sits on a piece of the
kernel density that is 0.01 to 0.10 points wide and
holds at most 0.04% of the mass, against the 1% of the tail it is meant to
describe: the bump of 4 window returns between -8.6% and
-7.8%, whose density just exceeds the level of the region. The piece appears on
2022-01-26, when the window drops a -4.2% return
(2018-02-05) and adds a 5.5% one
(2022-01-25), and it goes away when a -7.8% return
(2018-04-18) leaves. It is also absent on 2022-01-27 and 2022-01-28, which is why
the episode has 48 days out of 50. Removing a loss from the window
therefore raised the VaR, from 5.5% to 8.0%.
The worst return of the window (-13.8% on 2020-03-12) stays in
every window of the episode, so the jump has nothing to do with a crash entering or leaving the window. The
HDI-VaR responds here to a grid-scale threshold crossing, and it is not monotone in the data. The next section
asks whether following such pieces pays.

![Figure 14. IBM: daily loss (grey bars) and 1% VaR of all methods in four windows](figures/paths.png)

*Figure 14. IBM: daily loss (grey bars) and 1% VaR of all methods in four windows. Below each window, one row of ticks per method marks the days on which the loss exceeded that method's VaR. The VaR paths of the HDI KDE (pink dashed) and the QCNNs (dash-dot) are the least smooth. The plateau of the HDI KDE in the 2022 window is a sliver of the density with almost no mass (see text), not a tail mode.*

# The HDI bound

## What the bound does

The mean implied level lies close to $\alpha$ (Table 10): between
0.95% and 1.03% at 1%. A
predictive density that is nearly symmetric in the body gives a bound close to the quantile. On a given day
the HDI-VaR departs from the matching quantile VaR by 3.9%
on average at 5% for the KDE pair and by 6.7% at 1%
(Figure 15). The direction is mixed. The left-skew mechanism predicts a smaller HDI-VaR, and it
holds on 55% and
53% of days at 2.5% and 5%. At 1% the opposite
holds on most days (56% of days have a larger
HDI-VaR): this is consistent with the detached lower pieces of the next subsection.

![Figure 15. Relative gap between the HDI-VaR and the matching quantile VaR over all symbol-days: pink, HDI KDE against the KDE quantile; orange, empirical HDI against historical simulation](figures/hdi_gap.png)

*Figure 15. Relative gap between the HDI-VaR and the matching quantile VaR over all symbol-days: pink, HDI KDE against the KDE quantile; orange, empirical HDI against historical simulation. Dotted lines mark the medians.*

**Table 10.** HDI methods: the mean implied level (the violation rate the model predicts), the realised violation rate, expected and realised violation counts, and the standardised excess z of the level test. z is approximate under data-dependent levels, and pooled symbols are treated as independent, so it is descriptive.

| Method | $\alpha$ | Mean implied level | Violation rate | Expected violations | Violations | $z$ |
|:---|:---|---:|---:|---:|---:|---:|
| HDI empirical | 1% | 1.03% | 1.45% | 1,950 | 2,758 | 18.4 |
| HDI empirical | 2.5% | 2.55% | 3.07% | 4,841 | 5,827 | 14.4 |
| HDI empirical | 5% | 5.08% | 5.60% | 9,643 | 10,634 | 10.4 |
| HDI KDE | 1% | 0.95% | 1.19% | 1,798 | 2,257 | 10.9 |
| HDI KDE | 2.5% | 2.51% | 2.73% | 4,765 | 5,188 | 6.2 |
| HDI KDE | 5% | 5.06% | 5.13% | 9,600 | 9,733 | 1.4 |

The realised rates exceed the implied levels at every level, for both methods. The HDI KDE at 5% is the
closest (5.06% predicted, 5.13% realised,
$z$ = 1.4). For the KDE HDI the excess is mostly the clustering seen in every 1000-day method. For the empirical HDI,
between 45% and 68% of the excess in
Table 10 is a finite-sample bias of the estimator: on i.i.d. data the sample HDI violates
0.2 to 0.4 points more often than its own level
(`docs/methods/hdi_bound.md`). The bias has two parts: an order-statistic offset, which historical simulation
shares, and a selection effect, because the interval is chosen on the same points that define its level.
The selection part probably adds to the higher pooled rate of the empirical HDI than of historical simulation at every level
(1.45% against 1.30% at 1%). Both are
properties of the estimator, not evidence about the data.

## Against its control

The comparison that matters pairs the HDI KDE with the KDE quantile. Both share the window and the
smoothing and differ only in the last step.

- **Coverage.** The pooled rates are 1.19% against
  1.20% at 1%, 2.73% against
  2.69% at 2.5% and 5.13% against
  5.02% at 5%. Per symbol, Kupiec leaves the HDI KDE unrejected on
  11, 16 and
  18 symbols, the quantile on
  14, 17 and
  19 symbols. The coverage of the HDI KDE is the
  coverage of the smoothing, which the control shares, not a gain from the highest-density construction.
- **Loss.** The HDI KDE has the higher pinball loss at every level
  (1.3%,
  0.5% and
  0.3%). Newey-West
  calls the difference significant (p <0.001,
  0.001, 0.004).
  EWC does not (p 0.072,
  0.077, 0.180).
  The HDI KDE has the lower loss on 8, 2 and
  7 of 20 symbols, and in 14,
  16 and 15 of
  43 calendar years.

## Days with a detached lower piece

The hypothesis needs a sharper test: on days when the region has a lower piece detached from the main body,
does the HDI bound do better than the quantile? Table 11 splits the days. A piece counts as
detached if the region leaves a gap between its lowest point and the window median. At 1% this occurs on
24% of symbol-days, but at 2.5% and 5% on only
5.0% and 0.8%.

A piece is often a few random extreme returns. The same flag fires on i.i.d. unimodal windows: at 1% on
21% of Student-t windows with 4 degrees of freedom and
39% with 3 (IBM's fitted value is 3.3), but on
0.1% of normal windows; at 2.5% on 4%
and 10%, and at 5% on 0.2% and
0.7% (3,000 simulated windows of 1000 returns per law, seeded). The pooled
shares in the data (24%, 5.0% and
0.8%) are what a unimodal fat-tailed law produces, so a flagged piece is not
by itself evidence of a lower-tail mode. Per symbol, the share exceeds that of the t(3) law for
1, 5 and 7 symbols at the three levels. The clearest
excess by ratio is IBM at 5.0%: 6.7% against
0.7% for t(3). One exception among 60 symbol-level pairs is a lead, not
evidence, and the pooled split of Table 11 averages over symbols without it.

On the flagged days at 1%, the HDI KDE is the more conservative bound
(1.11 times the quantile VaR on average). Its violation rate is 0.95%
against 1.13% for the quantile. That is close to mechanical: its VaR is above the quantile's on these days,
so its violations are nearly a subset of the quantile's, and with every method over-violating the more
conservative bound is nearer to 1%. Only the pinball comparison is informative: the HDI KDE is worse by
3.3 $\times 10^{-5}$. The extra protection costs more than the violations it saves. The contribution of the flagged days to the
overall difference is significant under Newey-West at 1% and 2.5% (p <0.001 and
0.004) and not under EWC (p 0.147 and
0.282).

The flagged days are not independent draws. At 1% the 45,621 flagged symbol-days form
468 runs of consecutive days, with a median length of 23 days;
54 runs last more than 250 days and carry 62% of
the flagged days. The rates of Table 11 rest on these episodes, and only the EWC test above allows
for that. The bound is also unstable: on the 928 days when the flag switches at 1%, the HDI-VaR
changes by a median 8.6% from one day to the next (90th percentile
27%), against a 99th percentile of 2.8% for the
daily change of the KDE quantile. Pinball loss does not price such jumps, but a risk number that can move by a
quarter overnight has a practical cost.

This test does not separate a genuine second mode from these effects, and Figure 14 shows one case
where the piece is a sliver. It says only that following the detached pieces did not improve the forecasts on
these data.

**Table 11.** HDI KDE against the KDE quantile on days with and without a detached lower piece of the KDE region. Rates are violation rates, and the flagged days form few long episodes (see text); the last column is the mean pinball loss of the HDI KDE minus that of the quantile, in units of $10^{-5}$ (positive: the HDI is worse).

| $\alpha$ | Days | Symbol-days | Share | Rate, HDI KDE | Rate, KDE quantile | VaR ratio | Pinball diff. |
|:---|:---|---:|---:|---:|---:|---:|---:|
| 1% | detached lower piece | 45,621 | 24.0% | 0.95% | 1.13% | 1.114 | +3.28 |
| 1% | no detached piece | 144,241 | 76.0% | 1.27% | 1.22% | 0.987 | +0.24 |
| 2.5% | detached lower piece | 9,461 | 5.0% | 1.73% | 2.09% | 1.078 | +3.54 |
| 2.5% | no detached piece | 180,401 | 95.0% | 2.78% | 2.72% | 0.992 | +0.59 |
| 5% | detached lower piece | 1,613 | 0.8% | 2.98% | 3.29% | 1.082 | +1.09 |
| 5% | no detached piece | 188,249 | 99.2% | 5.14% | 5.03% | 0.991 | +0.67 |

# The quantile CNN

**More history.** The `qcnn` has the best pinball loss and over-violates (6.19% at
5%). It trains on up to 2500 days, the 1000-day version on 1000. The difference between them mixes history
with the training budget (15 against 6 gradient steps per epoch), the size of the validation block and the
standardisation sample. Their forecasts coincide for the first 250 days of each symbol, and they separate
afterwards. `qcnn_w1000`, which sees the same 1000 days as every other method, is the worst on pinball at
every level and violates most. The network, trained on one stock with 800 effective days, does not match
the classical estimators.

**One episode.** The mean pinball difference of `qcnn` against historical simulation, by sub-period
(Table 12), is clearly negative only in 2007 to 2012 (-40.4 to
-19.6 $\times 10^{-5}$ over the three levels). In the other periods it is small and mostly
positive. The exceptions are 2013-19 at 2.5% and 5% and 2020-26 at 5%, and none is below -1.0
$\times 10^{-5}$. In 2007 to 2012 `qcnn` gains a loss reduction that is
172%, 123% and
121% of its total advantage at 1%, 2.5% and 5%. A share above 100%
means that outside 2007 to 2012 `qcnn` is on balance worse than historical simulation. In calendar years,
`qcnn` has the lower pooled loss in 22, 24 and
21 of 43 years, about half. A plausible reason
(not tested here) is that in 2008 its 2500-day window still contains the 1998 to 2002 turbulence, while the
1000-day windows hold only the calm 2004 to 2007.

**Table 12.** Mean pooled pinball loss minus that of historical simulation, by sub-period, in units of $10^{-5}$ (negative: better than historical simulation).

| $\alpha$ | Method | 1984-94 | 1995-2006 | 2007-12 | 2013-19 | 2020-26 |
|:---|:---|---:|---:|---:|---:|---:|
| 1% | QCNN (2500 d) | +0.3 | +3.8 | -19.6 | +0.4 | +0.9 |
| 1% | QCNN (1000 d) | +1.6 | +1.8 | +35.7 | +1.6 | +6.4 |
| 1% | KDE quantile | +0.1 | -0.3 | -0.9 | +0.0 | -0.2 |
| 2.5% | QCNN (2500 d) | +0.0 | +4.0 | -33.7 | -0.9 | +0.5 |
| 2.5% | QCNN (1000 d) | +2.3 | +2.4 | +28.5 | +1.4 | +7.3 |
| 2.5% | KDE quantile | +0.1 | +0.0 | -0.6 | +0.0 | -0.2 |
| 5% | QCNN (2500 d) | +1.0 | +4.2 | -40.4 | -1.0 | -0.1 |
| 5% | QCNN (1000 d) | +3.4 | +3.3 | +20.8 | +1.2 | +9.0 |
| 5% | KDE quantile | +0.1 | +0.0 | -0.7 | +0.1 | -0.3 |

**Seeds.** The main tables use one network seed. To see how much the conclusions depend on it, `qcnn` was
rerun with three more seeds on all 20 symbols. The pooled conclusions hold in all four seeds
(Figure 16, Table 13). The pooled rate is above nominal at every level, and differs across
seeds by at most 0.08, 0.11 and
0.07 points at 1%, 2.5% and 5%. The pooled pinball loss is below that of
historical simulation, with ratios between 0.959 and
0.981. `qcnn` has a lower loss than `qcnn_w1000`, with Newey-West $p \le$
0.002, but EWC $p$ between 0.139 and 0.235, so not significant under EWC. Two things depend on the seed (Table 14):

- **Newey-West significance against historical simulation.** Its $p$ ranges from
  0.028 to 0.401 across seeds and levels. Under EWC no seed is
  significant against historical simulation or the KDE quantile (smallest $p$ 0.301).
- **Per-symbol rankings.** `qcnn` beats historical simulation in 43 to
  50 of the 60 (symbol, level) cells, depending on the seed. It wins
  in all four seeds in 30 cells, in none in 2, and in only some
  in 28.

So the pooled statements of this section do not hinge on the seed, but "the QCNN beats historical
simulation on this stock" does, in about half of the cases. The per-seed backtest tables are in
`reports/seeds/`, and `reports/seeds/compare_seeds.txt` gives the details side by side:

- pooled rates and pinball losses per seed;
- pooled Newey-West and EWC $p$ against every method;
- per-symbol win counts against every method.

![Figure 16. The QCNN under four seeds (violet crosses), the circle marking the seed of the main tables, against the other methods](figures/seeds.png)

*Figure 16. The QCNN under four seeds (violet crosses), the circle marking the seed of the main tables, against the other methods. Top: pooled violation rate divided by alpha. Bottom: pooled pinball loss divided by that of historical simulation. Seeds move the pooled results little.*

**Table 13.** Pooled violation rate and pinball loss relative to historical simulation, for the four QCNN seeds and reference methods.

| Method | rate 1% | rate 2.5% | rate 5% | pinball ratio 1% | pinball ratio 2.5% | pinball ratio 5% |
|:---|---:|---:|---:|---:|---:|---:|
| QCNN, seed of the main run | 1.47% | 3.37% | 6.19% | 0.976 | 0.968 | 0.975 |
| QCNN, seed +1 | 1.45% | 3.40% | 6.22% | 0.964 | 0.961 | 0.971 |
| QCNN, seed +2 | 1.53% | 3.47% | 6.25% | 0.978 | 0.975 | 0.981 |
| QCNN, seed +3 | 1.47% | 3.36% | 6.18% | 0.967 | 0.959 | 0.968 |
| QCNN (1000 d) | 1.86% | 3.79% | 6.62% | 1.107 | 1.053 | 1.031 |
| Historical | 1.30% | 2.84% | 5.27% | 1.000 | 1.000 | 1.000 |
| KDE quantile | 1.20% | 2.69% | 5.02% | 0.997 | 0.999 | 0.999 |

**Table 14.** Pooled Diebold-Mariano p-values for the four QCNN seeds against three references (range over seeds).

| QCNN against | $\alpha$ | Newey-West p, range over 4 seeds | EWC p, range over 4 seeds |
|:---|:---|---:|---:|
| Historical | 1% | 0.106 to 0.401 | 0.424 to 0.630 |
| Historical | 2.5% | 0.028 to 0.190 | 0.301 to 0.486 |
| Historical | 5% | 0.028 to 0.192 | 0.313 to 0.514 |
| KDE quantile | 1% | 0.138 to 0.501 | 0.473 to 0.707 |
| KDE quantile | 2.5% | 0.031 to 0.212 | 0.321 to 0.520 |
| KDE quantile | 5% | 0.031 to 0.212 | 0.330 to 0.541 |
| QCNN (1000 d) | 1% | <0.001 to 0.002 | 0.198 to 0.235 |
| QCNN (1000 d) | 2.5% | <0.001 to 0.002 | 0.168 to 0.206 |
| QCNN (1000 d) | 5% | <0.001 to 0.002 | 0.139 to 0.189 |

**Negative VaR.** The networks can forecast a gain: `qcnn` produces a negative VaR on
22 days and `qcnn_w1000` on 36, mostly after large
shocks, when inputs fall far outside the training scale. They are kept as forecast and not clipped. No other
method has any.

# Performance

The methods share a rolling engine, and the speed-ups of `docs/performance.md` leave the outputs bit-identical
(golden tests). Table 15 gives the totals for three symbols (QQQ, KO, PG, with KO in brackets). The Student-t
fit gains 1.53x (1.52x) from one scipy call for all levels, and the KDE HDI
1.88x (1.90x) from smaller blocks (cache locality), a mirrored kernel, a flat
gather and `scipy.fft`. The CNN gains little: convolution dominates, and the optimiser step is only 9% of a fit.
Running symbols in worker processes took 454 s serially and 229 s on
6 workers (1.98x), limited by the clock speed of the laptop under load. The
full backtest (20 symbols, 8 methods) ran in 88 minutes on 6 workers.

**Table 15.** Seconds per method, summed over QQQ, KO and PG (KO in brackets), before and after the optimisations of docs/performance.md. The CNN rows use a reduced configuration (the first 2751 returns).

| Method | Baseline (s) | Final (s) | Speed-up |
|:---|---:|---:|---:|
| `historical` | 1.045 (0.413) | unchanged | 1.00x |
| `gaussian` | 0.115 (0.046) | unchanged | 1.00x |
| `student_t` | 42.945 (16.604) | 28.146 (10.917) | 1.53x (1.52x) |
| `hdi_empirical` | 0.914 (0.360) | unchanged | 1.00x |
| `hdi_kde` | 21.169 (8.421) | 11.249 (4.437) | 1.88x (1.90x) |
| `qcnn` (reduced config) | 177.657 (50.154) | 168.880 (48.113) | 1.05x (1.04x) |
| `qcnn_w1000` (reduced config) | 99.609 (25.104) | 95.832 (23.845) | 1.04x (1.05x) |
| `all, serial` | 343.45 | 306.18 | 1.12x |

# Limitations

- **Survivorship.** The universe is today's large caps. Stocks that were delisted or left the indices are
  absent, which probably understates the left tail. Results are not an estimate for a portfolio held in the
  past.
- **Data quality.** The prices are Yahoo Finance data through a third-party mirror. We dropped the
  forward-filled rows and kept extreme returns. IBM's -29% log return on
  2026-07-14 (a simple return of -25%) is a documented event: Fortune
  (Sataua, 2026, see the references) reports a fall of about 25% on that day after a surprise earnings miss
  announced ahead of the full second-quarter results. We did not verify SAP's -26% on 2000-01-03
  against a second source. It follows a zero-volume day, and the volume of the first five days of 2000 is
  5 to 18 times its 60-day median, so the whole first week looks unusual.
  It stays in the first estimation windows of the 1000-day methods, and in the training window of `qcnn` until
  about 2009-12-15. It does not drive a headline result.
- **Low power at $\alpha$ = 1%.** For independent days, 9,493 of them per symbol, a 5% Kupiec test flags a
  true rate 30% above $\alpha$ in 79% of samples and a rate 15% below it in only
  33%; a rate 20% above passes in 53%. Pass counts are
  descriptive.
- **Multiple testing.** Hundreds of tests are run. Per-symbol p-values are not adjusted. Pooled
  Diebold-Mariano tests use Holm over the pooled family only.
- **Dependence.** The Kupiec and Christoffersen tests assume independent days, and the pooled versions also
  independence across symbols. The bootstrap intervals and the EWC variance allow for dependence, but the
  bootstrap is still somewhat narrow when dependence lasts more than a year, and EWC has low power.
- **CNN: seeds.** The main tables use one seed. Three more seeds, run on all symbols, leave the pooled
  conclusions unchanged. Newey-West significance against historical simulation and per-symbol rankings
  depend on the seed (Section "The quantile CNN"; details in `reports/seeds/compare_seeds.txt`). Four seeds
  give the rough size of the seed effect, not its distribution. We did not tune the network or its seed.
- **CNN: not the paper's setting.** We train one network per stock, the single-stock variant, not the paper's
  network trained on 100 stocks at once. A cross-asset network might behave differently. The comparison with
  `qcnn` also carries the confound of history and training budget.
- **HDI.** The conditional test uses one flag (a detached lower piece) and one control. The empirical HDI
  has a built-in finite-sample bias. A genuine lower-tail mode might exist on days the flag does not capture.
- **Regimes** are defined from the data themselves (terciles of trailing volatility of the same universe) and
  periods such as 2007 to 2012 are post-hoc.
- **Not covered.** No GARCH or filtered historical simulation, which address volatility clustering directly,
  no extreme value theory and no portfolio of positions.

# Conclusions and outlook

Volatility clusters, and a window of 1000 days does not know it. This one fact explains most of what we
see. Every i.i.d. method under-reacts when turbulence starts and over-reacts when it ends. Historical simulation violates
0.58 to 0.65 times its nominal rate in calm days and
1.63 to 2.21 times in turbulent days, over the three levels. Violations
cluster, the independence test fails nearly everywhere, and differences between methods are small compared
with this common flaw.

The HDI bound does not escape it. Its kernel version is as good as the plain quantile of the same kernel
density in coverage, and slightly worse in loss. Following a detached lower piece of the density gives a bound that jumps with single returns, as in the 2022
sliver, and whose extra conservatism the pinball loss does not reward. The flag fires on i.i.d. fat-tailed
windows about as often as in the data. This
does not refute the idea that tail modes carry information. It says that a window of 1000 daily returns of a
single stock holds too few tail points to tell a mode from a few extreme days.

The quantile CNN, which sees up to 2500 days, has the largest point-estimate change in loss (-3.2% to
-2.4% against historical simulation). EWC does not confirm it, and a single episode
gives it most of its advantage.
The same network with the same data as the others is the worst of all. Whether it learns volatility dynamics
that the rolling window cannot, or only profits from a longer memory in 2008, is not settled here, and the low
power of the tests means that the data cannot separate most of the methods. The natural
next experiments are the paper's cross-asset training, volatility-filtered baselines (GARCH and filtered
historical simulation) to give the networks a fair rival, and expected-shortfall backtests. A fair verdict on
the HDI hypothesis would use a model of the tail, such as extreme value theory, that can tell modes from
noise.

# Reproducibility, licence and authorship

The code is MIT-licensed. The data come from TroveLedger (CC BY-NC-SA 4.0). The tables, figures and report
that derive from it are distributed under the same licence: non-commercial use, with attribution and
share-alike. Raw prices are not redistributed. The forecasts of the main run were produced at commit
`3d2151a` (2026-12-08) and the tables at commit `ef900ba`
(2026-12-10), with seed 20261122. To rebuild this report from saved outputs:
`python -m tailrisk.report`. To regenerate the outputs, see the README.

Developed by Dr. Alejo Nahuel Rossia, with the help of Claude Code.

# References

- Basel Committee on Banking Supervision. Minimum capital requirements for market risk, 2019 (Expected
  Shortfall at the 97.5% level).
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review* 39(4), 841-862.
- Coroneo, L. and Iacone, F. (2020). Comparing predictive accuracy in small samples using fixed-smoothing
  asymptotics. *Journal of Applied Econometrics* 35(4), 391-409.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and
  Economic Statistics* 13(3), 253-263.
- Fissler, T. and Ziegel, J. F. (2016). Higher order elicitability and Osband's principle. *Annals of
  Statistics* 44(4), 1680-1707.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
  Statistics* 6(2), 65-70.
- Hyndman, R. J. (1996). Computing and graphing highest density regions. *The American Statistician*
  50(2), 120-126.
- Koenker, R. and Bassett, G. (1978). Regression quantiles. *Econometrica* 46(1), 33-50.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of
  Derivatives* 3(2), 73-84.
- Lazarus, E., Lewis, D. J., Stock, J. H. and Watson, M. W. (2018). HAR inference: recommendations for
  practice. *Journal of Business and Economic Statistics* 36(4), 541-559.
- McNeil, A. J., Frey, R. and Embrechts, P. (2015). *Quantitative Risk Management*, revised edition.
  Princeton University Press.
- Müller, U. K. (2007). A theory of robust long-run variance estimation. *Journal of Econometrics* 141(2),
  1331-1352.
- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and
  autocorrelation consistent covariance matrix. *Econometrica* 55(3), 703-708.
- Patton, A. J., Ziegel, J. F. and Chen, R. (2019). Dynamic semiparametric models for expected shortfall
  (and value-at-risk). *Journal of Econometrics* 211(2), 388-413.
- Petneházi, G. (2019). Quantile convolutional neural networks for Value at Risk forecasting.
  arXiv:1908.07978.
- Politis, D. N. and Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In
  *Exploring the Limits of Bootstrap*, Wiley, 263-270.
- Politis, D. N. and White, H. (2004). Automatic block-length selection for the dependent bootstrap.
  *Econometric Reviews* 23(1), 53-70.
- Sataua, T. (2026-07-15). IBM shares plunge 25% after CEO admits company fell behind. *Fortune*.
  https://fortune.com/2026/07/15/ibm-stock-price-crash-25-percent-analyst-reaction/
- Silverman, B. W. (1986). *Density Estimation for Statistics and Data Analysis*. Chapman and Hall.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of
  the American Statistical Association* 22(158), 209-212.
- Zeiler, M. D. (2012). ADADELTA: an adaptive learning rate method. arXiv:1212.5701.
- Data: TroveLedger, Traders-Lab, Hugging Face (CC BY-NC-SA 4.0), with prices from Yahoo Finance via
  `yfinance`.
