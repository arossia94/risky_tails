"""Builds and executes ``notebooks/overview.ipynb``.

The notebook is generated, not hand-edited. Markdown cells are Jinja templates rendered with the same
facts as the report, so every number in the text comes from the saved backtest tables and forecasts.
Code cells are short: they call ``tailrisk.plots`` on tables that are already saved, and never run a
backtest. Rebuild with ``python -m tailrisk.report --notebook``.
"""

from __future__ import annotations

import re
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from . import build as B
from . import facts as Fa
from .context import load_context
from .derived import Derived

NOTEBOOK = B.ROOT / "notebooks" / "overview.ipynb"

# ---------------------------------------------------------------------------------------------
# Cells. ("md", text) is rendered with Jinja; ("code", text) is taken literally.
# ---------------------------------------------------------------------------------------------

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("md", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md(r"""
# Lower-tail risk of daily equity returns: VaR, expected shortfall, the HDI bound and a quantile CNN

*Alejo Nahuel Rossia. Built {{ today }}. The full write-up is `reports/report.pdf`; this notebook is its
visual companion.*

**Contents.**
1. [Overview](#1.-Overview)
2. [The data](#2.-The-data)
3. [The methods](#3.-The-methods)
4. [Results](#4.-Results)
5. [Conclusions and limitations](#5.-Conclusions-and-limitations)
6. [Authorship](#6.-Authorship)
7. [Bibliographic references](#7.-Bibliographic-references)
""")

# ---- 1. Overview -----------------------------------------------------------------------------

md(r"""
## 1. Overview

**The question.** Tomorrow's return is random. A *risk forecast* summarises the lower tail of its
distribution with one number. We compare ways to produce that number, one day ahead, on
{{ F.n_symbols }} equity series ({{ F.n_us }} US large caps, one ETF and {{ F.n_dax }} DAX stocks), from 1980 to
2026, and ask which forecasts are well calibrated and which lose least.

Two quantities are forecast (the CNN forecasts VaR only), always as positive losses in log-return units.

- **Value at Risk (VaR)** at level $\alpha$: the loss exceeded with probability $\alpha$. A *violation*
  is a day on which the realised loss is larger than the forecast.
- **Expected shortfall (ES)**: the average loss on the days when VaR is exceeded.

**The methods.** Each forecast uses only past returns of the same stock: the last {{ window }}, except for `qcnn`, which trains on up to 2500 days.

- **Historical simulation.** The empirical quantile of the window (McNeil, Frey and Embrechts, 2015).
- **Gaussian.** A normal law fitted to the window.
- **Student-t.** A fat-tailed law fitted by maximum likelihood.
- **HDI bound.** The lower end of the highest-density interval of the predictive distribution
  (Hyndman, 1996), computed from the window itself (`hdi_empirical`) or from a kernel density estimate
  (`hdi_kde`). This is the idea under test. Its control is `kde_quantile`, the plain quantile of the
  same kernel density.
- **Quantile CNN.** A small convolutional network trained to output the quantile directly
  (Petneházi, 2019). It comes in two versions, `qcnn` (up to 2500 training days) and `qcnn_w1000` (the
  same {{ window }} days as every other method).

**How the forecasts are judged.** Calibration: the violation rate should be close to $\alpha$ (Kupiec,
1995) and violations should not cluster (Christoffersen, 1998). Accuracy: the pinball loss, whose
minimiser is the quantile (Koenker and Bassett, 1978), and for ES the Fissler-Ziegel loss (Fissler and
Ziegel, 2016). Differences in loss are tested with Diebold-Mariano tests (1995).

**How to read this notebook.** Each section alternates text, a figure or table, and a discussion that
says what the figure shows and what it does not. Code cells are short: they call `tailrisk.plots` on
the saved tables in `reports/backtest/` and on the saved forecasts. The backtest is never re-run here.
Figures and numbers are the ones of the report. All outputs are saved, so the notebook reads without a
kernel.
""")

code(r"""
import warnings

%matplotlib inline
%config InlineBackend.print_figure_kwargs = {"bbox_inches": "tight", "dpi": 130}
import pandas as pd
from IPython.display import Markdown, display

from tailrisk import config, plots
from tailrisk.report import figures, tables
from tailrisk.report.context import load_context
from tailrisk.report.derived import Derived

warnings.filterwarnings("ignore")
ctx = load_context()  # reads reports/backtest/*.csv, reports/forecasts/*/*.parquet, reports/seeds/
D = Derived(ctx)      # tables derived from them (pooled DM tests, gaps, regimes, ...)
res = ctx.results
show = lambda md_table: display(Markdown(md_table))
""")

# ---- 2. Data ---------------------------------------------------------------------------------

md(r"""
## 2. The data

**Source.** TroveLedger (Traders-Lab, Hugging Face), a mirror of Yahoo Finance prices fetched with
`yfinance`, pinned to revision `{{ revision[:10] }}`. The licence is **CC BY-NC-SA 4.0**: non-commercial
use, with attribution and share-alike. Everything derived from it here keeps that licence, and raw
prices are not redistributed.

**Adjustment.** Daily closes adjusted for splits and dividends. Returns are daily log returns on each
symbol's own trading days.

**Cleaning.** The source forward-fills some exchange holidays (zero volume, unchanged close), mostly
DAX holidays. We drop those rows: a return of exactly zero on a non-trading day would count as a day
without a violation. That removes {{ F.dax_dropped_min }} to {{ F.dax_dropped_max }} rows per DAX name and one
row each for {{ F.other_dropped.keys()|join(', ') }}.

**Universe and period.** {{ F.n_us }} US large caps from 1980, the Nasdaq-100 ETF (QQQ) from 1999 and
{{ F.n_dax }} DAX names from 1996 to 1998, all until {{ F.last_date }}. The first {{ window }} returns of each
symbol are the first estimation window, so scored forecasts start between {{ F.first_forecast }} and
{{ F.last_first_forecast }}. All methods are scored on the same dates: {{ F.n_pooled|thou }} symbol-days per
method and level.

**Survivorship.** The stocks are today's large caps. Delisted names are absent, which probably understates
the left tail.
""")

code(r"""
plots.universe_timeline(ctx.returns)
""")

code(r"""
show(tables.universe_table(D))
""")

md(r"""
**Discussion.** The first figure shows how much history each symbol brings; the table adds the
moments of its returns. The US names have more than ten thousand scored days. QQQ and the DAX names have
about six thousand. The pooled results below weight every symbol-day equally, so the US names dominate
them. The skewness and kurtosis columns already show the departures from a normal law that the next
three plots make visible. The table cannot say whether the extreme returns, such as IBM's
{{ (100 * F.ibm_min)|num(0) }}% on {{ F.ibm_min_date }} or SAP's {{ (100 * F.sap_min)|num(0) }}% on
{{ F.sap_min_date }}, are genuine: we found no second source.

### Three stylised facts

Three properties of daily returns shape every result. We show them for IBM, which has the full history.
""")

code(r"""
plots.price_and_returns(ctx.prices["IBM"], ctx.returns["IBM"], "IBM")
""")

md(r"""
**Fat tails.** Next, the return histogram against the Gaussian and Student-t laws fitted to it, and
QQ plots against both.
""")

code(r"""
plots.return_distribution(ctx.returns["IBM"], "IBM")
""")

md(r"""
**What it shows.** The Gaussian misses the tails by orders of magnitude. A Student-t fit has
{{ F.ibm_nu|num(1) }} degrees of freedom and follows both tails far better. Across the universe the
excess kurtosis runs from {{ F.kurt_min|num(1) }} ({{ F.kurt_min_symbol }}) to {{ F.kurt_max|num(1) }}
({{ F.kurt_max_symbol }}), with a median of {{ F.kurt_median|num(1) }}; the Gaussian value is 0.
**What it does not show.** That the t law is the right model: the few most extreme returns still sit
off the line.

**Volatility clustering.** Returns are almost uncorrelated, but their size is not.
""")

code(r"""
plots.volatility_clustering(ctx.returns["IBM"], "IBM")
""")

md(r"""
**What it shows.** The largest autocorrelation of IBM returns over 60 lags is
{{ F.ibm_acf_r_maxabs|num(3) }}, about {{ (F.ibm_acf_r_maxabs / F.ibm_acf_band)|num(1) }} times the 95% band of ±{{ F.ibm_acf_band|num(3) }}: small, but over 10,000 days not zero. Absolute returns
have an autocorrelation of {{ F.ibm_acf_abs_1|num(2) }} at lag 1 and {{ F.ibm_acf_abs_60|num(2) }} at lag
60. {% if F.n_abs_acf_sig == F.n_symbols %}All {{ F.n_symbols }}{% else %}{{ F.n_abs_acf_sig }} of {{ F.n_symbols }}{% endif %} symbols have a significantly positive lag-1
autocorrelation of $|r_t|$. Calm and turbulent regimes persist for months. **Why it matters.** A rolling
window that treats its {{ window }} returns as exchangeable cannot follow them. This explains most of the
results below.

**Skew.** The last stylised fact is asymmetry.
""")

code(r"""
plots.universe_moments(ctx.returns)
""")

md(r"""
**What it shows.** The left tail is longer for {{ F.n_neg_skew }} of {{ F.n_symbols }} symbols (skewness below
$-0.1$); the most skewed is {{ F.skew_min_symbol }} ({{ F.skew_min|num(1) }}). Only {{ F.n_skew_pos }} symbols
lean right, both DAX names. A symmetric model cannot represent this, and the HDI bound reads it. The
statistics are full-period, so they say nothing about *when* the asymmetry appears, and with such heavy
tails they rest on single days: without its worst day ({{ F.skew_worst_date }}), the skewness of
{{ F.skew_min_symbol }} is {{ F.skew_without_worst|num(1) }}.
""")

# ---- 3. Methods ------------------------------------------------------------------------------

md(r"""
## 3. The methods

Notation. $r_t$ is the daily log return, $q_t(\alpha)$ the $\alpha$-quantile of $r_t$ given the past,
and

$$\mathrm{VaR}_t(\alpha) = -q_t(\alpha),\qquad
\mathrm{ES}_t(\alpha) = -\mathbb{E}\left[ r_t \mid r_t \le q_t(\alpha) \right].$$

Every method sees only returns before day $t$: the last {{ window }}, except `qcnn`, which trains on up to
2500 days. The engine enforces it, so look-ahead is impossible by construction. A longer explainer of each method, written for a reader who
knows probability but not risk management, is in [`docs/methods/`](../docs/methods/).

**Historical simulation** ([`var_es_classical.md`](../docs/methods/var_es_classical.md)). The
empirical $\alpha$-quantile of the window. Intuition: the next day looks like one of the last
{{ window }}. It cannot forecast a loss larger than the worst one in the window.

**Gaussian.** With sample mean $\mu$ and standard deviation $\sigma$:
$\mathrm{VaR}_\alpha = -(\mu + \sigma z_\alpha)$ with $z_\alpha = \Phi^{-1}(\alpha)$. Intuition: only mean and
variance matter. It under-states tails by construction.

**Student-t.** The return is $\mu + s\,T_\nu$, with parameters from maximum likelihood on the window:
$\mathrm{VaR}_\alpha = -(\mu + s\,t_\alpha)$ where $t_\alpha$ is the $\alpha$-quantile of $T_\nu$.
Intuition: the same idea with a tail weight $\nu$ learnt from the data.

**HDI bound** ([`hdi_bound.md`](../docs/methods/hdi_bound.md)). The highest-density region (HDR) of mass
$m$ of a density $f$ is $\{x : f(x) \ge c_m\}$, the shortest set with mass $m$. The **HDI-VaR at level
$\alpha$ is the lower end of the HDR of mass $1 - 2\alpha$** (a 5% VaR uses the 90% HDI). For a symmetric
unimodal density it equals the usual $\alpha$-quantile. A departure measures asymmetry or multimodality.
The mass below the bound, the *implied level*, lies in $[0, 2\alpha]$. The bound is scored at the nominal
$\alpha$ like any VaR. Two densities are used: the window itself (`hdi_empirical`, the shortest interval
holding a fraction $1 - 2\alpha$ of the points) and a Gaussian kernel density estimate
(`hdi_kde`; Silverman, 1986). **Control**: `kde_quantile` is the $\alpha$-quantile of the same kernel
density, so the difference with `hdi_kde` isolates the highest-density construction.
""")

code(r"""
plots.hdi_cases(window=ctx.ibm_window("2009-08-22"), window_label=" (IBM, to 2009-08)")
""")

md(r"""
**What it shows.** Panel (a): for a symmetric density the HDI lower end and the quantile coincide.
Panel (b): for a left-skewed density the lower end sits inside the quantile, so the HDI-VaR is smaller.
Panel (c): a small mode in the lower tail enters the region, and the lower end jumps below the quantile.
This is the hypothesis: the bound should *see* a tail mode that a quantile ignores. Panel (d): a real
IBM window smoothed by a kernel has several pieces at 1% and one at 5%. **What it does not show.** That
such a piece is a genuine second mode, rather than a handful of extreme returns. The results section tests
whether following it pays.

**Quantile CNN** ([`quantile_cnn.md`](../docs/methods/quantile_cnn.md)). A network of six causal dilated
convolutions (731 parameters) reads the last 128 standardised returns and outputs the three quantiles. It
is trained on the pinball loss $\rho_\tau(u) = u(\tau - \mathbb{1}[u<0])$, whose expectation is minimised by
the $\tau$-quantile (Koenker and Bassett, 1978), and is refitted every 250 days. We train one network per
stock, the single-stock variant of Petneházi (2019), not the paper's network trained on 100 stocks at once.
Two versions exist:

| version | training history | role |
|:---|:---|:---|
| `qcnn` | 1000 days at the first fit, growing by 250 days per refit up to **2500**, then rolling | the main CNN |
| `qcnn_w1000` | always the last **1000** days, like every other method | same-data comparison |

**`qcnn` sees more history than the other methods.** The difference between `qcnn` and `qcnn_w1000`
mixes more data with more gradient steps per epoch, a longer validation block and a larger standardisation
sample. It does not isolate history alone. The network outputs a VaR only, so it has no ES and no
Fissler-Ziegel score.

**Evaluation.** Violation rates come with a Wilson interval, which assumes independent days, and a
circular block bootstrap (Politis and Romano, 1992; block length by Politis and White, 2004) that resamples
whole dates. Loss differences use Diebold-Mariano tests with a Newey-West variance and with an
equal-weighted cosine variance (Müller, 2007; Lazarus et al., 2018), which stays valid when loss
differences are persistent. Pooled tests use Holm's (1979) adjustment.
""")

# ---- 4. Results ------------------------------------------------------------------------------

md(r"""
## 4. Results

### 4.1 Coverage: do the forecasts violate at the nominal rate?

For each method and level, the figure shows the pooled violation rate, a Wilson interval (thin) and a block
bootstrap interval (thick), the rate of each symbol (grey dots) and, for the HDI methods, the mean implied
level (hollow diamond), the rate the model itself predicts.
""")

code(r"""
plots.violation_rates(res.pooled, res.by_symbol)
""")

code(r"""
show(tables.pooled_rates_table(D))
""")

md(r"""
**What it shows.** The point estimate of the pooled violation rate is above nominal at 1% for every method, from
{{ P('hdi_kde', 0.01, 'rate')|pct }} (HDI KDE) to {{ P('qcnn_w1000', 0.01, 'rate')|pct }} (`qcnn_w1000`). It is
above nominal at every level for every method except {{ F.except_text }}.
The Gaussian changes sign: {{ P('gaussian', 0.01, 'rate_over_alpha')|num(2) }} times $\alpha$ at 1%
and {{ P('gaussian', 0.05, 'rate_over_alpha')|num(2) }} times at 5%, because real 1% quantiles lie further
out than a Gaussian with the same variance and real 5% quantiles closer in. The kernel methods are
closest to nominal ({{ P('kde_quantile', 0.05, 'rate')|pct }} for the KDE quantile and
{{ P('hdi_kde', 0.05, 'rate')|pct }} for the HDI KDE at 5%); both smooth the window, and the
cancellation of that smoothing against the slow reaction of the window is accidental. The Wilson interval is far
too narrow: for historical simulation at 1% its half-width is {{ F.wilson_halfwidth_hist_1|num(2) }} points
and the bootstrap's is {{ F.boot_halfwidth_hist_1|num(2) }}. The bootstrap interval excludes $\alpha$ only for
{{ F.excl_text }}. **What it does not show.** That
a method whose interval contains $\alpha$ is a correct conditional quantile: only that its long-run rate is
not shown to differ from $\alpha$.

Per symbol, Kupiec's test gives the following map (dark: strong rejection).
""")

code(r"""
plots.pvalue_heatmap(res.by_symbol, "kupiec_p", "Kupiec test")
""")

code(r"""
show(tables.pass_table(D))
""")

md(r"""
**What it shows.** The KDE quantile is not rejected on {{ D.pass_counts.loc[('kde_quantile', 0.01), 'kupiec'] }},
{{ D.pass_counts.loc[('kde_quantile', 0.025), 'kupiec'] }} and {{ D.pass_counts.loc[('kde_quantile', 0.05), 'kupiec'] }}
of {{ F.n_symbols }} symbols at 1%, 2.5% and 5%, historical simulation on
{{ D.pass_counts.loc[('historical', 0.01), 'kupiec'] }}, {{ D.pass_counts.loc[('historical', 0.025), 'kupiec'] }}
and {{ D.pass_counts.loc[('historical', 0.05), 'kupiec'] }}. The `qcnn_w1000` is rejected everywhere.
The table lists, per cell, the symbols that pass Kupiec, Christoffersen's independence test and the
bootstrap interval. **What it does not show.** That a pass means correctness. For a 1% VaR and independent days, a 5% Kupiec test flags a true rate 30% above $\alpha$ in {{ F.kupiec_power_13|pct(0) }} of
samples, and a true rate 20% above $\alpha$ = 1% passes in {{ F.kupiec_pass_12|pct(0) }} of samples
({{ F.kupiec_n|thou }} days, the mean per symbol).
Passing is weak evidence, and the tests are not adjusted for multiplicity.

### 4.2 Independence: do violations cluster?
""")

code(r"""
plots.violation_gaps(D.gap_curves)
""")

code(r"""
show(tables.gap_table(D))
""")

md(r"""
**What it shows.** For each violation, the gap to the next violation of the same symbol. If days were
independent, the share of gaps longer than $k$ days would follow $(1-\alpha)^k$ (dotted). The curves lie
below it for small $k$ and above it for large $k$: violations come in clusters separated by calm spells.
Christoffersen's independence test rejects in {{ F.n_rows_tests - F.ind_pass_total }} of
{{ F.n_rows_tests }} symbol-method-level cells. Of the {{ F.ind_pass_total }} that pass,
{{ F.ind_pass_by_method['qcnn'] }} belong to `qcnn`. In the table, the share of violations followed by
another within 5 days is {{ D.gap_share.query("method == 'historical' and alpha == 0.01")['share'].iloc[0]|pct(1) }}
for historical simulation at 1%, against
{{ D.gap_share.query("method == 'historical' and alpha == 0.01")['iid'].iloc[0]|pct(1) }} for independent days.
**What it does not show.** A cause. The shares tend to rise with the violation rate, but not for `qcnn`: it
violates more often than historical simulation and yet has the lowest share of short gaps, so its low
clustering is not a by-product of its rate.

### 4.3 Scoring: who loses least?

Pinball loss ranks the methods by symbol (top) and shows the loss relative to historical simulation
(bottom).
""")

code(r"""
plots.pinball_ranks(res.by_symbol)
""")

code(r"""
show(tables.pinball_table(D))
""")

md(r"""
**What it shows.** Differences among the {{ window }}-day methods are small: the classical and HDI
methods are within about 1% of historical simulation at 2.5% and 5%. The `qcnn` has the lowest pooled
loss at every level ({{ (100 * (P('qcnn', 0.01, 'pinball') / P('historical', 0.01, 'pinball') - 1))|num(1) }}%,
{{ (100 * (P('qcnn', 0.025, 'pinball') / P('historical', 0.025, 'pinball') - 1))|num(1) }}% and
{{ (100 * (P('qcnn', 0.05, 'pinball') / P('historical', 0.05, 'pinball') - 1))|num(1) }}% against
historical simulation), and `qcnn_w1000` the highest
({{ (100 * (P('qcnn_w1000', 0.01, 'pinball') / P('historical', 0.01, 'pinball') - 1))|num(1) }}% at 1%).
Remember that `qcnn` sees up to 2500 days against 1000 for every other method. The KDE quantile has the
lowest pooled loss of the {{ window }}-day methods at 1% and 5%. **What it does not show.** Whether these
gaps are statistically solid. The next figure asks.

Pairwise Diebold-Mariano tests on pooled pinball loss, with two variance estimators:
""")

code(r"""
scale = {a: D.P("historical", a, "pinball") for a in config.ALPHAS}
plots.dm_matrix(res.dm, scale)
""")

code(r"""
show(tables.dm_counts_table(D))
""")

md(r"""
**What it shows.** With Newey-West, {{ D.pooled_dm_holm.query("dm_p < 0.05")|length }} of
{{ D.pooled_dm_holm|length }} pairwise comparisons are significant at 5%, and
{{ D.pooled_dm_holm.query("dm_p_holm < 0.05")|length }} after Holm's adjustment. With the cosine variance the counts are
{{ D.pooled_dm_holm.query("ewc_p < 0.05")|length }} and
{{ D.pooled_dm_holm.query("ewc_p_holm < 0.05")|length }}. The tests that treat weeks
as independent find differences that the cosine variance does not confirm. Even `qcnn` against
`qcnn_w1000` has Newey-West $p$ = {{ dm('qcnn', 'qcnn_w1000', 0.01, 'dm_p')|pval }} at 1% and EWC
$p$ = {{ dm('qcnn', 'qcnn_w1000', 0.01, 'ewc_p')|pval }}. **What it does not show.** That the EWC test is
the final word: it has low power: it rejects {{ F.n_ewc_reject_pooled }} of {{ F.n_pooled_tests }} pooled tests, no more than the
{{ (0.05 * F.n_pooled_tests)|num(1) }} expected by chance. No significance is not equality. The honest reading
is that the data cannot separate most of these methods.

Expected shortfall, scored by the Fissler-Ziegel loss FZ0 (the CNNs have no ES):
""")

code(r"""
show(tables.fz0_table(D))
""")

md(r"""
The ordering at 1% is {{ F.fz0_order[0.01] }}. The Gaussian is worst at every level.
Of {{ F.fz0_counts.pairs }} pooled FZ0 comparisons, {{ F.fz0_counts.nw }} are significant under
Newey-West ({{ F.fz0_counts.nw_holm }} after Holm) and {{ F.fz0_counts.ewc }} under EWC
({{ F.fz0_counts.ewc_holm }} after Holm).

### 4.4 Calm against crisis

The failures concentrate in a few years. The figure shows violations divided by $\alpha$, by calendar year.
""")

code(r"""
plots.rate_by_year({a: D.year_ratios[a] for a in (0.01, 0.05)})
""")

md(r"""
**What it shows.** Red years have more violations than nominal, blue years fewer. For historical simulation
at 1%, the ratio exceeds 1 in {{ F.years_above[0.01] }} of {{ F.n_years }} years and reaches
{{ F.hist_worst_year_ratio[0.01]|num(1) }} in {{ F.hist_worst_year[0.01] }}. At 1% every method is above 1 in 1987, 2008
and 2020. In years such as 2003 to 2006 the rate is below $\alpha$ for most methods.

Volatility regimes make the same point without hindsight: each date is assigned to a tercile of the
trailing 60-day volatility of the market (the mean across symbols), known before the forecast.
""")

code(r"""
plots.regime_performance(D.regimes)
""")

code(r"""
show(tables.regime_table(D))
""")

md(r"""
**What it shows.** Every method is too bold in turbulent periods and too cautious in calm ones.
Historical simulation violates {{ F.reg.loc[('historical', 0.05, 'calm'), 'rate_over_alpha']|num(2) }} times $\alpha$ in calm days and
{{ F.reg.loc[('historical', 0.05, 'turbulent'), 'rate_over_alpha']|num(2) }} times in turbulent days at 5%, and
{{ F.reg.loc[('historical', 0.01, 'calm'), 'rate_over_alpha']|num(2) }} and
{{ F.reg.loc[('historical', 0.01, 'turbulent'), 'rate_over_alpha']|num(2) }} at 1%. The `qcnn_w1000` is the worst in turbulent days at every level.
The pinball gain of `qcnn` over historical simulation is concentrated in calm days: its ratio is
{{ F.reg.loc[('qcnn', 0.01, 'calm'), 'pinball_ratio']|num(3) }} at 1% in calm days, against
{{ F.reg.loc[('qcnn', 0.01, 'turbulent'), 'pinball_ratio']|num(3) }} in turbulent days. **What it does not
show.** The first days of a crash. Regimes are set before each forecast, so those days can fall in the calm or
middle group ({{ F.worst30.turbulent }} of the {{ F.worst30.n }} worst days of the market are labelled turbulent).
The gain of `qcnn` is not a calm-day effect alone: at 1%, the turbulent days of 2007 to 2012 give
{{ (100 * F.qcnn_split[0.01][('in', 'turbulent')])|num(0) }}% of its total advantage and the turbulent days of
other years {{ (100 * F.qcnn_split[0.01][('out', 'turbulent')])|num(0) }}%.

One symbol, one day at a time. IBM's 1% VaR in four stress windows, with the days each method was breached:
""")

code(r"""
plots.var_paths(ctx.returns["IBM"], ctx.case_var(0.01), "IBM", 0.01)
""")

md(r"""
**What it shows.** Historical simulation is breached on {{ F.paths_hist['1987 crash'][0] }} of the
{{ F.paths_hist['1987 crash'][1] }} days of the 1987 window and {{ F.paths_hist['2008 crisis'][0] }} of
{{ F.paths_hist['2008 crisis'][1] }} in 2008, against about one expected breach per 100 days. In 2008 the
mean VaR of `qcnn` is {{ (100 * F.paths_2008['qcnn'])|num(1) }}%, that of `qcnn_w1000`
{{ (100 * F.paths_2008['qcnn_w1000'])|num(1) }}% and that of historical simulation
{{ (100 * F.paths_2008['historical'])|num(1) }}%. In early 2022 the HDI KDE jumps to
{{ (100 * F.episode.var_on)|num(1) }}% on {{ F.episode.n_big }} of {{ F.episode.n_span }} trading days, against
{{ (100 * F.episode.control)|num(1) }}% for the KDE quantile. Its lower end sits on a piece of the density that
holds at most {{ (100 * F.episode.mass_max)|num(2) }}% of the mass: a sliver that switches on when a
{{ (100 * F.episode.dropped_on[1])|num(1) }}% return leaves the window. The worst return of the window
({{ (100 * F.episode.worst_ret)|num(1) }}%, {{ F.episode.worst_date }}) stays in every window of the episode. This is a
fragility of the bound, not the hypothesis at work. **What it does not show.** Whether following such
pieces pays. That is the next question.

**Optional: look at any symbol and level.** Set `RUN_WIDGET = True` in a live kernel to get dropdowns. The
saved output shows KO at 5%.
""")

code(r"""
RUN_WIDGET = False  # True: interactive dropdowns (needs ipywidgets and a running kernel)


def paths_for(symbol: str, alpha: float):
    var = pd.DataFrame({m: ctx.forecasts[(symbol, m)][("var", alpha)] for m in ctx.methods})
    windows = {k: w for k, w in plots.ZOOM_WINDOWS.items() if var.index[0] <= pd.Timestamp(w[0])}
    return plots.var_paths(ctx.returns[symbol], var, symbol, alpha, windows=windows)


if RUN_WIDGET:
    import ipywidgets as widgets

    widgets.interact(lambda symbol, alpha: display(paths_for(symbol, alpha)),
                     symbol=list(ctx.returns), alpha=list(config.ALPHAS))
else:
    display(paths_for("KO", 0.05))
""")

md(r"""
### 4.5 The HDI bound against its control

The question of the project: does the lower end of the highest-density region add anything to the plain
quantile of the same kernel density?

First, how far apart are the two bounds, day by day?
""")

code(r"""
plots.hdi_vs_quantile(D.hdi_gaps)
""")

code(r"""
show(tables.hdi_level_table(D))
""")

md(r"""
**What it shows.** The mean implied level lies close to $\alpha$ ({{ P('hdi_kde', 0.01, 'level_mean')|pct }} for the HDI KDE and {{ P('hdi_empirical', 0.01, 'level_mean')|pct }} for the empirical HDI at 1%). On a given day
the HDI-VaR of the KDE departs from the matching quantile by
{{ (100 * F.hdi_gap.loc[('KDE', 0.05), 'mean_abs'])|num(1) }}% on average at 5% and
{{ (100 * F.hdi_gap.loc[('KDE', 0.01), 'mean_abs'])|num(1) }}% at 1%. The left-skew mechanism predicts a
smaller HDI-VaR and holds on {{ (100 * F.hdi_gap.loc[('KDE', 0.025), 'share_hdi_smaller'])|num(0) }}% and
{{ (100 * F.hdi_gap.loc[('KDE', 0.05), 'share_hdi_smaller'])|num(0) }}% of days at 2.5% and 5%. At 1%
the opposite holds on most days, consistent with detached lower pieces. The realised violation rates
exceed the implied levels for both HDI methods. **What it does not show.** That the empirical HDI's excess
is evidence about the data: on i.i.d. data the sample HDI violates more often than its own level because the
interval is chosen on the same points that define it. That bias accounts for between
{{ (100 * F.hdi_bias_share[0])|num(0) }}% and {{ (100 * F.hdi_bias_share[1])|num(0) }}% of the excess of the empirical HDI.

The head-to-head comparison with the control:

- **Coverage.** The pooled rates are {{ P('hdi_kde', 0.01, 'rate')|pct }} against
  {{ P('kde_quantile', 0.01, 'rate')|pct }} at 1% and {{ P('hdi_kde', 0.05, 'rate')|pct }} against
  {{ P('kde_quantile', 0.05, 'rate')|pct }} at 5%. The coverage of the HDI KDE is the coverage of the
  smoothing, which the control shares.
- **Loss.** The HDI KDE has the higher pinball loss at every level
  ({{ (100 * (P('hdi_kde', 0.01, 'pinball') / P('kde_quantile', 0.01, 'pinball') - 1))|num(1) }}% at 1%).
  Newey-West calls the difference significant (p {{ dm('hdi_kde', 'kde_quantile', 0.01, 'dm_p')|pval }} at
  1%), EWC does not (p {{ dm('hdi_kde', 'kde_quantile', 0.01, 'ewc_p')|pval }}).

A sharper test: on days when the KDE region has a lower piece detached from the main body, does the HDI
bound do better than the quantile?
""")

code(r"""
show(tables.detached_table(D))
""")

md(r"""
**What it shows.** At 1% the detached piece occurs on {{ (100 * F.detached_share[0.01])|num(0) }}% of
symbol-days, at 5% on {{ (100 * F.detached_share[0.05])|num(1) }}%. On the flagged days at 1% the HDI KDE is
the more conservative bound and its violation rate is closer to $\alpha$, but its pinball loss is higher:
the extra protection costs more than the violations it saves. **What it does not show.** The cause. A piece
is often a few random extreme returns: the same flag fires on {{ (100 * F.flag_null.loc['t4', 0.01])|num(0) }}% to
{{ (100 * F.flag_null.loc['t3', 0.01])|num(0) }}% of simulated i.i.d. Student-t windows at 1% (4 and 3 degrees of
freedom), against {{ (100 * F.flag_real[0.01])|num(0) }}% in the data. The flagged days form
{{ F.flag_runs[0.01].n_runs }} long runs of consecutive days (a median of {{ F.flag_runs[0.01].median_len|num(0) }} days;
{{ F.flag_runs[0.01].n_long }} runs of more than 250 days carry {{ (100 * F.flag_runs[0.01].share_days_long)|num(0) }}% of
the flagged days), and when the flag switches the HDI-VaR moves by a median
{{ (100 * F.flag_jump.median)|num(1) }}% in one day. We cannot tell a genuine second mode from these effects.
Per symbol, the flag exceeds the t(3) share for {{ F.flag_above_t3[0.01] }}, {{ F.flag_above_t3[0.025] }} and
{{ F.flag_above_t3[0.05] }} symbols at 1%, 2.5% and 5%; the clearest by ratio is {{ F.flag_best[0] }} at
{{ (100 * F.flag_best[1])|num(1) }}%. The data give no support to the hypothesis
that the HDI bound picks up lower-tail modes in a way that improves forecasts.

### 4.6 The quantile CNN
""")

code(r"""
show(tables.period_table(D))
""")

md(r"""
**What it shows.** The mean pinball difference of `qcnn` against historical simulation is clearly negative only in
2007 to 2012 ({{ F.qcnn_0712_range[0]|num(1) }} to {{ F.qcnn_0712_range[1]|num(1) }} $\times 10^{-5}$ over the three
levels), and small and mostly positive elsewhere, with exceptions at {{ F.qcnn_other_neg_text }}. In 2007 to 2012 `qcnn` gains {{ (100 * F.qcnn_share_0712[0.01])|num(0) }}%,
{{ (100 * F.qcnn_share_0712[0.025])|num(0) }}% and {{ (100 * F.qcnn_share_0712[0.05])|num(0) }}% of its
total advantage at 1%, 2.5% and 5%. A share above 100% means that outside 2007 to 2012 `qcnn` is on
balance worse than historical simulation. By calendar year `qcnn` has the lower loss in
{{ F.qcnn_years_better[0.01][0] }}, {{ F.qcnn_years_better[0.025][0] }} and {{ F.qcnn_years_better[0.05][0] }} of
{{ F.n_years }} years. **What it does not show.** Why. A plausible reason, not tested here, is that in 2008
its 2500-day window still contains the 1998 to 2002 turbulence while the 1000-day windows hold only the
calm years 2004 to 2007. The `qcnn_w1000`, trained on the same data as the others, is the worst method
on pinball at every level.

The main run uses one network seed. Three more seeds were run for `qcnn` on all symbols:
""")

code(r"""
plots.seed_spread(D.seed_pooled.reset_index())
""")

md(r"""
**What it shows.** The pooled conclusions hold in all four seeds. The pooled rate is above nominal at every
level, and the pooled pinball ratio to historical simulation lies between {{ F.seed_pool_ratio_min|num(3) }}
and {{ F.seed_pool_ratio_max|num(3) }}. `qcnn` has a lower loss than `qcnn_w1000`, with Newey-West $p \le$
{{ F.seed_nw_w1000_max|num(3) }}, but EWC $p$ between {{ F.seed_ewc_w1000[0]|pval }} and {{ F.seed_ewc_w1000[1]|pval }}, so not significant under EWC. What depends on the seed:

- the Newey-West $p$ against historical simulation, from {{ F.seed_nw_hist[0]|pval }} to
  {{ F.seed_nw_hist[1]|pval }} across seeds and levels; no seed is significant under EWC
  (smallest $p$ {{ F.seed_ewc_min|pval }});
- how many of the {{ F.seed_cells }} (symbol, level) cells `qcnn` wins against historical simulation:
  {{ F.seed_cell_wins|min }} to {{ F.seed_cell_wins|max }}, depending on the seed;
- which cells it wins. It wins in all four seeds in {{ F.seed_all_better }} cells, in none in
  {{ F.seed_none_better }}, and in only some in {{ F.seed_mixed }}.

Details per seed are in `reports/seeds/compare_seeds.txt`.

**What it does not show.** A tuned network: we tuned neither the architecture nor the seed. Four seeds give
the rough size of the seed effect, not its distribution.
""")

# ---- 5. Conclusions --------------------------------------------------------------------------

md(r"""
## 5. Conclusions and limitations

**Conclusions.**

1. **Volatility clusters, and a window of {{ window }} days does not know it.** Historical simulation
   violates {{ F.hist_calm[0]|num(2) }} to {{ F.hist_calm[1]|num(2) }} times its nominal rate in calm days
   and {{ F.hist_turb[0]|num(2) }} to {{ F.hist_turb[1]|num(2) }} times in turbulent days. Violations
   cluster, and differences among methods are small compared with this common flaw.
2. **The HDI bound does not escape it.** Its kernel version matches the plain quantile of the same
   density in coverage and is slightly worse in loss. This does not refute the idea that tail modes carry
   information. It says that a window of {{ window }} daily returns of a single stock holds too few tail
   points to tell a mode from a few extreme days.
3. **The quantile CNN has the largest point-estimate change in loss, and one episode (2007 to 2012) gives it
   most of its edge.** It sees more history than the others, the same network with the same data is the worst
   method, and no difference involving it survives a long-run-variance test, and that test has low power. Whether it
   learns volatility dynamics or only profits from a longer memory in 2008 is not settled here.

**Next experiments.** The paper's cross-asset training, volatility-filtered baselines (GARCH, filtered
historical simulation) that give the networks a fair rival, expected-shortfall backtests, and extreme value
theory as a model of the tail that can tell modes from noise.

**Limitations.**

- **Survivorship**: today's large caps only.
- **Data quality**: Yahoo Finance data through a mirror; extreme returns were kept. IBM's
  {{ F.ibm_min_date }} fall is a documented event (Sataua, 2026, in the references: a fall of about 25% after a surprise earnings miss). SAP's
  {{ F.sap_min_date }} return is not checked against a second source.
- **Low power at 1%**: for independent days, Kupiec flags a true rate 30% above $\alpha$ in
  {{ F.kupiec_power_13|pct(0) }} of samples. Pass counts are descriptive.
- **Multiple testing**: hundreds of tests; per-symbol p-values are not adjusted; Holm covers the pooled
  Diebold-Mariano family only.
- **Dependence**: Kupiec and Christoffersen assume independent days. The bootstrap and the EWC variance allow
  for dependence, but the bootstrap is still somewhat narrow when dependence lasts more than a year.
- **CNN seeds**: four seeds (the main run and three more), not a distribution. Pooled conclusions are
  unchanged and pooled rates differ by at most {{ F.seed_rate_spread[0.01]|num(2) }}, {{ F.seed_rate_spread[0.025]|num(2) }} and {{ F.seed_rate_spread[0.05]|num(2) }} points at 1%, 2.5% and 5%. Newey-West significance and per-symbol rankings
  depend on the seed (`reports/seeds/compare_seeds.txt`).
- **CNN setting**: one network per stock, not the paper's cross-asset network; the `qcnn` comparison
  carries the confound of history and training budget.
- **HDI**: one flag and one control for the conditional test; a genuine mode may exist on days the flag
  does not capture.
- **Regimes** are defined from the same data, and periods such as 2007 to 2012 are post-hoc.
""")

md(r"""
## 6. Authorship

Developed by Dr. Alejo Nahuel Rossia, with the help of Claude Code. The code is MIT-licensed. The data
come from TroveLedger (Traders-Lab, Hugging Face; prices from Yahoo Finance via `yfinance`) under CC BY-NC-SA 4.0;
the tables, figures and notebook derived from them carry the same licence: non-commercial use, with
attribution and share-alike. Forecasts of the main run were produced at commit `{{ F.run_commit }}` and
the tables at commit `{{ F.tables_commit }}`, with seed {{ seed }}.
""")


def _references() -> str:
    text = (B.HERE / "report.md.j2").read_text(encoding="utf8")
    return text.split("# References", 1)[1].strip()


md("## 7. Bibliographic references\n\n" + "{{ REFERENCES }}")


# ---------------------------------------------------------------------------------------------
# Build and execute
# ---------------------------------------------------------------------------------------------


def render_cells(D: Derived, F) -> list:
    env, _ = B.make_env(D, F, "github")
    env.globals["REFERENCES"] = _references()
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(new_markdown_cell(env.from_string(text).render().strip()))
        else:
            cells.append(new_code_cell(text))
    return cells


def build_notebook() -> nbformat.NotebookNode:
    ctx = load_context()
    D = Derived(ctx)
    F = Fa.compute_facts(D)
    failed = Fa.check_claims(D, F)
    if failed:
        raise RuntimeError("claims of the text no longer hold:\n  - " + "\n  - ".join(failed))
    nb = new_notebook(cells=render_cells(D, F))
    nb.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    })
    return nb


def build_and_execute(path: Path = NOTEBOOK, execute: bool = True) -> Path:
    from nbconvert.preprocessors import ExecutePreprocessor

    nb = build_notebook()
    path.parent.mkdir(parents=True, exist_ok=True)
    if execute:
        ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(path.parent)}})
    for cell in nb.cells:  # stable diffs: no execution counters or ids that change at every run
        if cell.cell_type == "code":
            cell.execution_count = None
            for out in cell.get("outputs", []):
                if out.output_type == "execute_result":
                    out.execution_count = None
    nbformat.validate(nb)
    nbformat.write(nb, path)
    print(f"wrote {path.relative_to(B.ROOT)}")
    return path


if __name__ == "__main__":
    build_and_execute()
