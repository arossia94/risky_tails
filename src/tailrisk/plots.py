"""Figure functions shared by the notebook and the report.

Every function takes data frames (or series, or small dicts of them) and returns a
``matplotlib.figure.Figure``. Nothing here reads files or runs a backtest: the callers load the
saved tables and forecasts (``tailrisk.report.loaders``) and derive what a figure needs
(``tailrisk.report.analysis``).

Colour. One colour per method in every figure, fixed in ``METHOD_COLORS``: the eight categorical
slots of the dataviz reference palette, in slot order (the order that passes the colour-blindness
checks for neighbours). Colour is never the only code: dot plots use one marker shape per method and
line plots one line style per method family (classical solid, HDI family dashed, CNN dash-dot).
Sequential encodings use one blue ramp, diverging ones blue and red around a grey midpoint.

Figures are built on ``Figure`` objects, not on pyplot, so they leave no global state behind and
work with any backend. In a notebook the last expression of a cell displays the figure.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

# ----------------------------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------------------------

INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4"

METHODS = ["historical", "gaussian", "student_t", "hdi_empirical", "hdi_kde", "kde_quantile", "qcnn", "qcnn_w1000"]
_SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_COLORS = dict(zip(METHODS, _SLOTS))
METHOD_LABELS = {
    "historical": "Historical", "gaussian": "Gaussian", "student_t": "Student-t",
    "hdi_empirical": "HDI empirical", "hdi_kde": "HDI KDE", "kde_quantile": "KDE quantile (control)",
    "qcnn": "QCNN (up to 2500 d)", "qcnn_w1000": "QCNN (1000 d)",
}
METHOD_SHORT = {
    "historical": "Hist.", "gaussian": "Gauss.", "student_t": "Stud.-t", "hdi_empirical": "HDI emp.",
    "hdi_kde": "HDI KDE", "kde_quantile": "KDE q.", "qcnn": "QCNN", "qcnn_w1000": "QCNN w1000",
}
METHOD_MARKERS = dict(zip(METHODS, ["o", "s", "^", "D", "v", "P", "X", "h"]))
METHOD_LINESTYLES = {
    "historical": "-", "gaussian": "-", "student_t": "-",
    "hdi_empirical": "--", "hdi_kde": "--", "kde_quantile": "--",
    "qcnn": "-.", "qcnn_w1000": "-.",
}
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#519ced", "#1b64be", "#0e3d7e"]  # sequential, light to dark
DIVERGING = mcolors.LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#efefef", "#ec4647"])

ZOOM_WINDOWS = {
    "1987 crash": ("1987-08-15", "1988-02-29"),
    "2008 crisis": ("2008-08-01", "2009-06-30"),
    "2020 pandemic": ("2020-01-15", "2020-07-31"),
    "2022 rate shock": ("2022-01-01", "2022-12-31"),
}

_RC = {
    "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.2, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "DejaVu Sans", "mathtext.default": "regular",
}


def _styled(fn):
    """Run a figure function under the module's rc settings."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with mpl.rc_context(_RC):
            return fn(*args, **kwargs)

    return wrapper


def _fig(width: float, height: float) -> Figure:
    return Figure(figsize=(width, height), layout="constrained", dpi=110)


def _methods_in(df: pd.DataFrame, col: str = "method") -> list[str]:
    present = set(df[col])
    return [m for m in METHODS if m in present]


def _method_legend(fig: Figure, methods: Sequence[str], kind: str = "marker", ncol: int | None = None,
                   loc: str = "outside lower center") -> None:
    if kind == "marker":
        handles = [Line2D([], [], color=METHOD_COLORS[m], marker=METHOD_MARKERS[m], ls="", ms=5,
                          label=METHOD_LABELS[m]) for m in methods]
    else:
        handles = [Line2D([], [], color=METHOD_COLORS[m], ls=METHOD_LINESTYLES[m], lw=1.6,
                          label=METHOD_LABELS[m]) for m in methods]
    fig.legend(handles=handles, loc=loc, ncol=ncol or min(4, len(handles)), columnspacing=1.4,
               handletextpad=0.5)


def _pct(x, _pos=None) -> str:
    return f"{100 * x:g}%"


# ----------------------------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------------------------


@_styled
def universe_timeline(returns: Mapping[str, pd.Series], window: int = 1000) -> Figure:
    """Coverage of the universe: return history (light) and out-of-sample forecast period (dark)."""
    symbols = list(returns)
    fig = _fig(6.8, 0.2 * len(symbols) + 1.1)
    ax = fig.subplots()
    for i, s in enumerate(symbols):
        r = returns[s]
        start, fstart, end = r.index[0], r.index[window], r.index[-1]
        ax.barh(i, (end - start).days, left=mpl.dates.date2num(start), height=0.62, color=BLUE_RAMP[0])
        ax.barh(i, (end - fstart).days, left=mpl.dates.date2num(fstart), height=0.62, color=BLUE_RAMP[3])
        ax.text(mpl.dates.date2num(end) + 250, i, f"{len(r) - window:,}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(symbols)), symbols)
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.set_xlim(right=mpl.dates.date2num(max(r.index[-1] for r in returns.values())) + 2600)
    ax.set_xticks([mpl.dates.date2num(pd.Timestamp(f"{y}-01-01")) for y in range(1980, 2030, 10)],
                  [str(y) for y in range(1980, 2030, 10)])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("year; number on the right = scored forecast days")
    ax.legend(handles=[Patch(color=BLUE_RAMP[0], label="history before the first forecast (first 1000 returns)"),
                       Patch(color=BLUE_RAMP[3], label="scored out-of-sample forecasts")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7)
    return fig


@_styled
def price_and_returns(prices: pd.Series, returns: pd.Series, symbol: str,
                      windows: Mapping[str, tuple[str, str]] = ZOOM_WINDOWS) -> Figure:
    """Adjusted close (log scale) and daily log returns of one symbol, with the zoom windows shaded."""
    fig = _fig(6.8, 4.0)
    ax1, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    ax1.plot(prices.index, prices.to_numpy(), color=INK, lw=0.9)
    ax1.set_yscale("log")
    ax1.set_ylabel("adjusted close (log scale)")
    ax1.set_title(f"{symbol}: price and daily log return")
    ax2.plot(returns.index, 100 * returns.to_numpy(), color=INK, lw=0.5)
    ax2.set_ylabel("daily log return (%)")
    for name, (a, b) in windows.items():
        for ax in (ax1, ax2):
            ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=BLUE_RAMP[1], alpha=0.45, lw=0)
        mid = pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2
        label = name.split()[0]
        # neighbouring windows (2020, 2022) would collide: put the earlier label left of its band, the later right
        ha, x = {"2020": ("right", pd.Timestamp(a)), "2022": ("left", pd.Timestamp(b))}.get(label, ("center", mid))
        ax2.text(x, ax2.get_ylim()[0] * 0.97, label, ha=ha, va="bottom", fontsize=7, color=INK2)
    return fig


@_styled
def return_distribution(returns: pd.Series, symbol: str) -> Figure:
    """Histogram on a log scale against fitted Gaussian and Student-t, and two QQ plots."""
    x = returns.dropna().to_numpy()
    mu, sd = x.mean(), x.std(ddof=1)
    nu, loc, scale = stats.t.fit(x)
    fig = _fig(6.8, 2.7)
    ax, qn, qt = fig.subplots(1, 3)
    grid = np.linspace(x.min() - 0.01, x.max() + 0.01, 600)
    ax.hist(100 * x, bins=140, density=True, color=BLUE_RAMP[1], lw=0, label="daily returns")
    ax.plot(100 * grid, stats.norm.pdf(grid, mu, sd) / 100, color=INK, lw=1.2, label="Gaussian")
    ax.plot(100 * grid, stats.t.pdf(grid, nu, loc, scale) / 100, color=METHOD_COLORS["student_t"], lw=1.4,
            label=f"Student-t ($\\nu$ = {nu:.1f})")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1e2)
    ax.set_xlabel("daily log return (%)")
    ax.set_ylabel("density (log scale)")
    ax.set_title(f"{symbol}: (a) histogram")
    ax.legend(loc="upper right")
    p = (np.arange(1, len(x) + 1) - 0.5) / len(x)
    xs = np.sort(x)
    for a, q, name in ((qn, stats.norm.ppf(p, mu, sd), "(b) QQ vs Gaussian"),
                       (qt, stats.t.ppf(p, nu, loc, scale), "(c) QQ vs Student-t")):
        a.plot(100 * q, 100 * xs, ".", ms=2.2, color=BLUE_RAMP[3], rasterized=True)
        lim = 100 * np.array([min(q.min(), xs.min()), max(q.max(), xs.max())])
        a.plot(lim, lim, color=INK, lw=0.8)
        a.set_title(name)
        a.set_xlabel("theoretical quantile (%)")
    qn.set_ylabel("sample quantile (%)")
    qt.set_ylabel("sample quantile (%)")
    return fig


def _acf(x: np.ndarray, nlags: int) -> np.ndarray:
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    denom = np.dot(x, x)
    return np.array([np.dot(x[: n - k], x[k:]) / denom for k in range(1, nlags + 1)])


@_styled
def volatility_clustering(returns: pd.Series, symbol: str, span: int = 21, nlags: int = 60) -> Figure:
    """Rolling volatility (annualised) and the autocorrelation of returns against absolute returns."""
    fig = _fig(6.8, 2.7)
    ax, ac = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    vol = returns.rolling(span).std() * np.sqrt(252)
    ax.plot(vol.index, 100 * vol.to_numpy(), color=INK, lw=0.7)
    ax.set_ylabel(f"{span}-day volatility, annualised (%)")
    ax.set_title(f"{symbol}: (a) rolling volatility")
    lags = np.arange(1, nlags + 1)
    ac.vlines(lags - 0.18, 0, _acf(returns.to_numpy(), nlags), color=MUTED, lw=2.0, label="$r_t$")
    ac.vlines(lags + 0.18, 0, _acf(np.abs(returns.to_numpy()), nlags), color=BLUE_RAMP[3], lw=2.0,
              label="$|r_t|$")
    band = 1.96 / np.sqrt(len(returns))
    ac.axhspan(-band, band, color=GRID, zorder=0)
    ac.set_xlabel("lag (trading days)")
    ac.set_ylabel("autocorrelation")
    ac.set_title("(b) autocorrelation")
    ac.legend(loc="upper right")
    return fig


@_styled
def universe_moments(returns: Mapping[str, pd.Series]) -> Figure:
    """Skewness and excess kurtosis of the daily returns of every symbol."""
    rows = pd.DataFrame({s: {"skew": stats.skew(r.to_numpy()), "kurt": stats.kurtosis(r.to_numpy())}
                         for s, r in returns.items()}).T
    fig = _fig(6.8, 3.4)
    a1, a2 = fig.subplots(1, 2)
    for ax, col, title, ref in ((a1, "skew", "(a) skewness", 0.0), (a2, "kurt", "(b) excess kurtosis", 0.0)):
        d = rows[col].sort_values()
        ax.scatter(d.to_numpy(), range(len(d)), s=22, color=BLUE_RAMP[3], zorder=3)
        ax.hlines(range(len(d)), ref, d.to_numpy(), color=BLUE_RAMP[1], lw=1.2, zorder=2)
        ax.axvline(ref, color=INK, lw=0.8)
        ax.set_yticks(range(len(d)), d.index)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    a2.set_xscale("symlog", linthresh=10)
    a2.set_xlim(-1, 120)
    a2.set_xticks([0, 5, 10, 30, 100], ["0", "5", "10", "30", "100"])
    a2.set_xlabel("excess kurtosis (Gaussian = 0, log scale above 10)")
    a1.set_xlabel("skewness (Gaussian = 0)")
    return fig


# ----------------------------------------------------------------------------------------------
# 2. Methods
# ----------------------------------------------------------------------------------------------


def _hdr_on_grid(x: np.ndarray, f: np.ndarray, mass: float):
    dx = x[1] - x[0]
    order = np.argsort(-f)
    c = f[order][np.searchsorted(np.cumsum(f[order]) * dx, mass)]
    inside = np.r_[False, f >= c, False]
    starts = np.flatnonzero(~inside[:-1] & inside[1:])
    stops = np.flatnonzero(inside[:-1] & ~inside[1:]) - 1
    return c, [(x[s], x[e]) for s, e in zip(starts, stops)]


def _case_panel(ax, x, f, ppf, title, alpha, xlim=None):
    c, pieces = _hdr_on_grid(x, f, 1 - 2 * alpha)
    hdi_col, q_col = METHOD_COLORS["hdi_kde"], METHOD_COLORS["kde_quantile"]
    ax.plot(x, f, color=INK, lw=1.1)
    for lo, hi in pieces:
        m = (x >= lo) & (x <= hi)
        ax.fill_between(x[m], f[m], color=hdi_col, alpha=0.25, lw=0)
    ax.axhline(c, color=hdi_col, lw=0.8, ls=":")
    low, q = pieces[0][0], ppf(alpha)
    ax.axvline(low, color=hdi_col, lw=1.8, label=f"HDI lower end {low:.2f}")
    ax.axvline(q, color=q_col, lw=1.4, ls="--", label=f"$\\alpha$-quantile {q:.2f}")
    ax.set_title(title, loc="left")
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(loc="upper right", fontsize=7)
    if xlim:
        ax.set_xlim(*xlim)


@_styled
def hdi_cases(alpha: float = 0.05, window: np.ndarray | None = None, window_label: str = "") -> Figure:
    """One predictive density in three shapes with the alpha-quantile and the HDI lower end overlaid.

    (a) symmetric: the two coincide. (b) left-skewed: the HDI lower end moves inside the quantile.
    (c) a small separate left mode: the lower end jumps to the mode. (d) optional, a real return window
    smoothed by a Gaussian kernel (``window``: the last 1000 returns before a date).
    """
    from scipy import optimize

    ncols = 2
    fig = _fig(6.8, 5.2 if window is not None else 2.7)
    axes = np.atleast_2d(fig.subplots(2 if window is not None else 1, ncols)).ravel() if window is not None \
        else fig.subplots(1, 3)
    x = np.linspace(-5, 5, 200001)
    _case_panel(axes[0], x, stats.norm.pdf(x), stats.norm.ppf,
                f"(a) symmetric: N(0, 1), $\\alpha$ = {100 * alpha:g}%", alpha)
    sk = stats.skewnorm(-5, loc=1.0)
    x = np.linspace(-5, 2.5, 200001)
    _case_panel(axes[1], x, sk.pdf(x), sk.ppf, f"(b) left-skewed: skew-normal, $\\alpha$ = {100 * alpha:g}%", alpha)
    w, mu, sd, a3 = 0.04, -5.0, 0.3, 0.025
    x = np.linspace(-7, 4, 400001)
    f = (1 - w) * stats.norm.pdf(x) + w * stats.norm.pdf(x, mu, sd)

    def mix_ppf(p):
        return optimize.brentq(lambda t: (1 - w) * stats.norm.cdf(t) + w * stats.norm.cdf(t, mu, sd) - p, -10, 10)

    _case_panel(axes[2], x, f, mix_ppf, f"(c) 4% left mode, $\\alpha$ = {100 * a3:g}%", a3)
    if window is not None:
        from tailrisk.methods.hdi import bandwidth, kde_hdr

        ax = axes[3]
        win = np.asarray(window, dtype=float)
        h = float(bandwidth(win[None, :])[0])
        grid = np.linspace(win.min() - 6 * h, win.max() + 6 * h, 6000)
        dens = stats.norm.pdf((grid[:, None] - win[None, :]) / h).sum(axis=1) / (len(win) * h)
        ax.plot(100 * grid, dens / 100, color=INK, lw=0.9)
        hdi_col = METHOD_COLORS["hdi_kde"]
        for a, ls in ((0.01, "-"), (0.05, "--")):
            pieces, c = kde_hdr(win, a)
            for lo, hi in pieces:
                ax.hlines(c / 100, 100 * lo, 100 * hi, color=hdi_col, lw=3, ls="-")
            ax.axvline(100 * pieces[0][0], color=hdi_col, lw=1.2, ls=ls,
                       label=f"$\\alpha$ = {100 * a:g}%: {len(pieces)} piece(s), lower end {100 * pieces[0][0]:.1f}%")
        ax.plot(100 * win, np.full(win.size, 1.6e-3), "|", color=MUTED, ms=7)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 6.0)
        ax.set_xlim(-9, 8)
        ax.set_xlabel("daily log return (%)")
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"(d) a real window{window_label}", loc="left")
        ax.legend(loc="upper right", fontsize=7)
    return fig


# ----------------------------------------------------------------------------------------------
# 3. Forecast paths
# ----------------------------------------------------------------------------------------------


@_styled
def var_paths(returns: pd.Series, var: pd.DataFrame, symbol: str, alpha: float,
              windows: Mapping[str, tuple[str, str]] = ZOOM_WINDOWS) -> Figure:
    """VaR of every method over zoom windows of one symbol, with the violations of each method.

    ``var``: dates x methods, positive losses at one alpha. Above each window the daily loss (grey
    bars) and the VaR paths; below it one row of ticks per method at the days where the loss exceeded
    that method's VaR.
    """
    methods = [m for m in METHODS if m in var.columns]
    names = list(windows)
    fig = _fig(6.8, 6.6)
    outer = fig.add_gridspec(2, 2)
    for k, name in enumerate(names):
        a, b = (pd.Timestamp(t) for t in windows[name])
        sub = outer[k // 2, k % 2].subgridspec(2, 1, height_ratios=[4.2, 1.6], hspace=0.04)
        ax, rug = fig.add_subplot(sub[0]), fig.add_subplot(sub[1], sharex=None)
        v = var.loc[a:b]
        loss = -returns.reindex(v.index)
        top = 1.35 * float(np.nanmax(v.to_numpy()))
        ax.bar(v.index, 100 * loss.clip(lower=0, upper=top).to_numpy(), width=1.0, color=MUTED, lw=0)
        if (loss > top).any():
            t = loss.idxmax()
            ax.annotate(f"loss {100 * loss[t]:.0f}%", (t, 100 * top), xytext=(3, -2), textcoords="offset points",
                        fontsize=6.5, color=INK2, va="top")
        ax.set_ylim(0, 100 * top)
        for m in methods:
            ax.plot(v.index, 100 * v[m].to_numpy(), color=METHOD_COLORS[m], ls=METHOD_LINESTYLES[m], lw=1.1)
        ax.set_title(name, loc="left")
        ax.set_xlim(v.index[0], v.index[-1])
        ax.tick_params(labelbottom=False)
        if k % 2 == 0:
            ax.set_ylabel(f"loss and VaR at $\\alpha$ = {100 * alpha:g}% (%)")
        for j, m in enumerate(methods):
            hit = v.index[(loss.to_numpy() > v[m].to_numpy())]
            rug.vlines(hit, j - 0.4, j + 0.4, color=METHOD_COLORS[m], lw=1.1)
        rug.set_ylim(-0.6, len(methods) - 0.4)
        rug.invert_yaxis()
        rug.set_xlim(v.index[0], v.index[-1])
        rug.set_yticks(range(len(methods)), [METHOD_SHORT[m] if k % 2 == 0 else "" for m in methods], fontsize=6)
        rug.grid(False)
        rug.tick_params(axis="x", labelsize=7)
        rug.xaxis.set_major_formatter(mpl.dates.ConciseDateFormatter(rug.xaxis.get_major_locator()))
    _method_legend(fig, methods, kind="line", ncol=4)
    fig.suptitle(f"{symbol}: VaR paths at $\\alpha$ = {100 * alpha:g}%, and the days each method was breached",
                 fontsize=9, fontweight="bold")
    return fig


# ----------------------------------------------------------------------------------------------
# 4. Results
# ----------------------------------------------------------------------------------------------


@_styled
def violation_rates(pooled: pd.DataFrame, by_symbol: pd.DataFrame | None = None) -> Figure:
    """Pooled violation rate with Wilson and block-bootstrap intervals against the nominal alpha.

    Thin dark bar: 95% Wilson interval (assumes independent days and symbols). Thick light bar: 95%
    circular block-bootstrap interval. Hollow diamond (HDI methods only): mean implied level, the
    violation rate the model itself predicts. Grey dots: the rate of each of the 20 symbols.
    """
    alphas = sorted(pooled["alpha"].unique())
    methods = _methods_in(pooled)
    fig = _fig(6.8, 4.1)
    axes = fig.subplots(1, len(alphas), sharey=True)
    for ax, a in zip(np.atleast_1d(axes), alphas):
        d = pooled[pooled["alpha"] == a].set_index("method")
        for i, m in enumerate(methods):
            row, col = d.loc[m], METHOD_COLORS[m]
            if by_symbol is not None:
                s = by_symbol[(by_symbol["alpha"] == a) & (by_symbol["method"] == m)]["rate"]
                ax.plot(s, np.full(len(s), i), "o", ms=2.0, color=MUTED, alpha=0.7, zorder=1, mew=0)
            if not np.isnan(row["rate_bb_low"]):
                ax.hlines(i, row["rate_bb_low"], row["rate_bb_high"], color=col, lw=6, alpha=0.30, zorder=2)
            ax.hlines(i, row["rate_ci_low"], row["rate_ci_high"], color=INK, lw=1.4, zorder=3)
            ax.plot(row["rate"], i, METHOD_MARKERS[m], color=col, ms=6, mec="white", mew=0.6, zorder=4)
            if not np.isnan(row.get("level_mean", np.nan)):
                ax.plot(row["level_mean"], i, "d", mfc="white", mec=INK, ms=6, mew=1.0, zorder=5)
        ax.axvline(a, color=INK, lw=0.9, ls="--")
        ax.set_yticks(range(len(methods)), [METHOD_LABELS[m] for m in methods])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(_pct))
        ax.set_title(f"$\\alpha$ = {100 * a:g}%")
        ax.set_xlabel("violation rate")
        ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], color=INK, ls="--", lw=0.9, label="nominal $\\alpha$"),
               Line2D([], [], color=INK, lw=1.4, label="Wilson 95%"),
               Line2D([], [], color=INK2, lw=6, alpha=0.3, label="block bootstrap 95%"),
               Line2D([], [], marker="d", mfc="white", mec=INK, ls="", ms=6, label="mean implied level"),
               Line2D([], [], marker="o", color=MUTED, ls="", ms=3, label="single symbols")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, columnspacing=1.2)
    return fig


def _pvalue_cmap():
    cols = ["#f4f4f4", BLUE_RAMP[1], BLUE_RAMP[2], BLUE_RAMP[4]]
    return mcolors.ListedColormap(cols), mcolors.BoundaryNorm([0, 0.001, 0.01, 0.05, 1.0001], 4)


@_styled
def pvalue_heatmap(by_symbol: pd.DataFrame, column: str = "kupiec_p", title: str = "Kupiec test") -> Figure:
    """Symbol x method map of one test's p-value, one panel per alpha. Dark means a strong rejection."""
    alphas = sorted(by_symbol["alpha"].unique())
    methods = _methods_in(by_symbol)
    symbols = list(dict.fromkeys(by_symbol["symbol"]))
    fig = _fig(6.8, 0.2 * len(symbols) + 1.9)
    axes = np.atleast_1d(fig.subplots(1, len(alphas), sharey=True))
    cmap, _ = _pvalue_cmap()
    levels = np.array([0.001, 0.01, 0.05])
    for ax, a in zip(axes, alphas):
        d = by_symbol[by_symbol["alpha"] == a].pivot(index="symbol", columns="method", values=column)
        d = d.reindex(index=symbols, columns=methods)
        cls = 3 - np.searchsorted(levels, d.to_numpy(), side="right")  # 0 not rejected ... 3 p < 0.001
        cls = np.where(np.isnan(d.to_numpy()), np.nan, cls)
        ax.pcolormesh(np.arange(len(methods) + 1), np.arange(len(symbols) + 1), cls, cmap=cmap, vmin=0, vmax=3,
                      edgecolors="white", linewidth=0.8)
        ax.set_xticks(np.arange(len(methods)) + 0.5, [METHOD_SHORT[m] for m in methods], rotation=50, ha="right")
        ax.set_yticks(np.arange(len(symbols)) + 0.5, symbols)
        ax.set_ylim(len(symbols), 0)
        ax.set_title(f"$\\alpha$ = {100 * a:g}%")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        kept = (d >= 0.05).sum()
        for j, m in enumerate(methods):
            ax.text(j + 0.5, len(symbols) + 0.45, f"{int(kept[m])}", ha="center", va="top", fontsize=7, color=INK)
        ax.text(-0.15, len(symbols) + 0.45, "not\nrejected", ha="right", va="top", fontsize=6.5, color=INK2)
        ax.set_ylim(len(symbols) + 1.8, 0)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in
                        zip(cmap.colors, ["p $\\geq$ 0.05 (not rejected)", "0.01 - 0.05", "0.001 - 0.01", "p < 0.001"])],
               loc="outside lower center", ncol=4, columnspacing=1.2, title=f"{title}: p-value", alignment="center")
    return fig


@_styled
def pinball_ranks(by_symbol: pd.DataFrame) -> Figure:
    """Mean pinball rank across symbols (top) and pinball loss relative to historical simulation (bottom)."""
    alphas = sorted(by_symbol["alpha"].unique())
    methods = _methods_in(by_symbol)
    fig = _fig(6.8, 4.6)
    axes = fig.subplots(2, len(alphas), sharey=True)
    for k, a in enumerate(alphas):
        pv = by_symbol[by_symbol["alpha"] == a].pivot(index="symbol", columns="method", values="pinball")[methods]
        rank = pv.rank(axis=1)
        ratio = pv.div(pv["historical"], axis=0)
        for r, (frame, ref) in enumerate(((rank, None), (ratio, 1.0))):
            ax = axes[r, k]
            for i, m in enumerate(methods):
                lo, hi = frame[m].quantile([0.1, 0.9])
                ax.hlines(i, lo, hi, color=METHOD_COLORS[m], lw=3.5, alpha=0.3)
                ax.plot(frame[m].mean(), i, METHOD_MARKERS[m], color=METHOD_COLORS[m], ms=6, mec="white", mew=0.6,
                        zorder=3)
            if ref is not None:
                ax.axvline(ref, color=INK, lw=0.8, ls="--")
            ax.set_yticks(range(len(methods)), [METHOD_LABELS[m] for m in methods])
            ax.grid(axis="y", visible=False)
            if r == 0:
                ax.set_title(f"$\\alpha$ = {100 * a:g}%")
                ax.set_xlim(0.5, len(methods) + 0.5)
                ax.set_xlabel("rank of mean pinball (1 = best)")
            else:
                ax.set_xlabel("pinball / historical pinball")
    axes[0, 0].invert_yaxis()
    fig.legend(handles=[Line2D([], [], color=INK2, lw=3.5, alpha=0.3, label="10th to 90th percentile over the 20 symbols"),
                        Line2D([], [], color=INK2, marker="o", ls="", ms=5, label="mean over symbols")],
               loc="outside lower center", ncol=2)
    return fig


@_styled
def dm_matrix(dm: pd.DataFrame, scale: Mapping[float, float], p_columns: Sequence[tuple[str, str]] = (
        ("dm_p", "Newey-West"), ("ewc_p", "equal-weighted cosine"))) -> Figure:
    """Pairwise Diebold-Mariano comparison of pooled pinball loss, one row per test, one column per alpha.

    Cell (row i, column j): mean loss of i minus mean loss of j, in percent of the pooled loss of
    historical simulation. Blue: the row method has the lower loss. Stars: two-sided p-value below 0.05
    (one), 0.01 (two), 0.001 (three), unadjusted for multiplicity.
    """
    d = dm[dm["symbol"] == "POOLED"]
    alphas = sorted(d["alpha"].unique())
    methods = _methods_in(d, "method_a")
    methods = [m for m in METHODS if m in set(d["method_a"]) | set(d["method_b"])]
    k = len(methods)
    fig = _fig(6.8, 2.5 * len(p_columns) + 0.8)
    axes = fig.subplots(len(p_columns), len(alphas), squeeze=False)
    vmax = 6.0
    norm = mcolors.TwoSlopeNorm(0.0, -vmax, vmax)
    for c, a in enumerate(alphas):
        da = d[d["alpha"] == a]
        for r, (pcol, pname) in enumerate(p_columns):
            diff = np.full((k, k), np.nan)
            pval = np.full((k, k), np.nan)
            for _, row in da.iterrows():
                i, j = methods.index(row["method_a"]), methods.index(row["method_b"])
                v = 100 * row["mean_diff"] / scale[a]
                diff[i, j], diff[j, i] = v, -v
                pval[i, j] = pval[j, i] = row[pcol]
            ax = axes[r, c]
            im = ax.pcolormesh(np.arange(k + 1), np.arange(k + 1), diff, cmap=DIVERGING, norm=norm,
                               edgecolors="white", linewidth=0.8)
            for i in range(k):
                for j in range(k):
                    p = pval[i, j]
                    if not np.isnan(p):
                        s = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                        ax.text(j + 0.5, i + 0.55, s, ha="center", va="center", fontsize=7, color=INK)
            ax.set_xticks(np.arange(k) + 0.5, [METHOD_SHORT[m] for m in methods] if r == len(p_columns) - 1 else [],
                          rotation=60, ha="right", fontsize=6.5)
            ax.set_yticks(np.arange(k) + 0.5, [METHOD_SHORT[m] for m in methods] if c == 0 else [], fontsize=6.5)
            ax.set_ylim(k, 0)
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(f"$\\alpha$ = {100 * a:g}%")
            if c == 0:
                ax.set_ylabel(pname, fontsize=7.5)
    fig.colorbar(im, ax=axes, orientation="horizontal", location="bottom", shrink=0.55, aspect=40, pad=0.02,
                 label="mean pinball loss, row minus column (% of historical's loss); blue: row better")
    return fig


@_styled
def violation_gaps(curves: Mapping[float, pd.DataFrame]) -> Figure:
    """Time between violations: P(gap > k days) per method, against the i.i.d. benchmark (1 - alpha)^k."""
    alphas = sorted(curves)
    fig = _fig(6.8, 3.3)
    axes = np.atleast_1d(fig.subplots(1, len(alphas)))
    for ax, a in zip(axes, alphas):
        df = curves[a]
        k = df.index.to_numpy()
        ax.plot(k, (1 - a) ** k, color=INK, lw=1.0, ls=":", label="independent days", zorder=5)
        for m in METHODS:
            if m in df.columns:
                ax.plot(k, df[m].to_numpy(), color=METHOD_COLORS[m], ls=METHOD_LINESTYLES[m], lw=1.1)
        ax.set_yscale("log")
        ax.set_ylim(2e-3, 1.05)
        ax.set_xlim(0, k.max())
        ax.set_title(f"$\\alpha$ = {100 * a:g}%")
        ax.set_xlabel("days since previous violation, k")
    axes[0].set_ylabel("share of gaps longer than k days")
    methods = [m for m in METHODS if m in curves[alphas[0]].columns]
    handles = [Line2D([], [], color=METHOD_COLORS[m], ls=METHOD_LINESTYLES[m], lw=1.6, label=METHOD_LABELS[m])
               for m in methods] + [Line2D([], [], color=INK, ls=":", lw=1.0, label="independent days")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, columnspacing=1.2, handletextpad=0.5)
    return fig


@_styled
def rate_by_year(ratio: Mapping[float, pd.DataFrame]) -> Figure:
    """Violation rate / alpha by calendar year and method (pooled over the symbols present)."""
    alphas = sorted(ratio)
    fig = _fig(6.8, 2.6 * len(alphas) + 0.7)
    axes = np.atleast_1d(fig.subplots(len(alphas), 1, sharex=True))
    norm = mcolors.TwoSlopeNorm(1.0, 0.25, 4.0)
    for ax, a in zip(axes, alphas):
        d = ratio[a].reindex([m for m in METHODS if m in ratio[a].index])
        years = d.columns.to_numpy()
        im = ax.pcolormesh(np.arange(len(years) + 1), np.arange(len(d) + 1), d.to_numpy(), cmap=DIVERGING,
                           norm=norm, edgecolors="white", linewidth=0.4)
        ax.set_yticks(np.arange(len(d)) + 0.5, [METHOD_LABELS[m] for m in d.index], fontsize=6.8)
        ax.set_ylim(len(d), 0)
        ax.set_title(f"$\\alpha$ = {100 * a:g}%")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    ticks = np.arange(0, len(years), 4)
    axes[-1].set_xticks(ticks + 0.5, [str(years[i]) for i in ticks], rotation=0)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", location="bottom", shrink=0.5, aspect=40, pad=0.02,
                      label="violation rate / alpha (red: too many violations, blue: too few)")
    cb.set_ticks([0.25, 0.5, 1, 2, 4], labels=["1/4", "1/2", "1", "2", "4"])
    return fig


@_styled
def regime_performance(reg: pd.DataFrame, regimes: Sequence[str] = ("calm", "middle", "turbulent")) -> Figure:
    """Violation rate / alpha (top) and pinball relative to historical (bottom) by volatility regime.

    ``reg`` columns: alpha, method, regime, rate_over_alpha, pinball_ratio.
    """
    alphas = sorted(reg["alpha"].unique())
    methods = _methods_in(reg)
    fig = _fig(6.8, 5.0)
    axes = fig.subplots(2, len(alphas), sharex=True)
    x = np.arange(len(regimes))
    for k, a in enumerate(alphas):
        for r, (col, ylabel) in enumerate((("rate_over_alpha", "violation rate / alpha"),
                                           ("pinball_ratio", "pinball / historical pinball"))):
            ax = axes[r, k]
            for m in methods:
                d = reg[(reg["alpha"] == a) & (reg["method"] == m)].set_index("regime").reindex(list(regimes))
                ax.plot(x, d[col].to_numpy(), color=METHOD_COLORS[m], ls=METHOD_LINESTYLES[m],
                        marker=METHOD_MARKERS[m], ms=4.5, mec="white", mew=0.5, lw=1.1)
            ax.axhline(1.0, color=INK, lw=0.8, ls=":")
            if k == 0:
                ax.set_ylabel(ylabel)
            if r == 0:
                ax.set_title(f"$\\alpha$ = {100 * a:g}%")
                ax.set_yscale("log", base=2)
                ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            else:
                ax.set_xticks(x, regimes)
                ax.set_xlabel("trailing volatility of the market")
    _method_legend(fig, methods, kind="line", ncol=4)
    return fig


@_styled
def hdi_vs_quantile(diffs: pd.DataFrame) -> Figure:
    """Relative gap between the HDI bound and the matching alpha-quantile, over all symbol-days.

    ``diffs`` columns: alpha, pair ('KDE' or 'empirical'), rel_diff = VaR_hdi / VaR_quantile - 1.
    """
    alphas = sorted(diffs["alpha"].unique())
    fig = _fig(6.8, 2.8)
    axes = np.atleast_1d(fig.subplots(1, len(alphas), sharey=True))
    cols = {"KDE": METHOD_COLORS["hdi_kde"], "empirical": METHOD_COLORS["hdi_empirical"]}
    labels = {"KDE": "HDI KDE vs KDE quantile", "empirical": "HDI empirical vs historical"}
    bins = np.linspace(-0.4, 0.4, 81)
    for ax, a in zip(axes, alphas):
        for pair, col in cols.items():
            x = diffs[(diffs["alpha"] == a) & (diffs["pair"] == pair)]["rel_diff"].to_numpy()
            ax.hist(np.clip(x, -0.4, 0.4), bins=bins, histtype="step", color=col, lw=1.2, density=True,
                    label=labels[pair])
            ax.axvline(np.median(x), color=col, lw=1.0, ls=":")
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(f"$\\alpha$ = {100 * a:g}%")
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("HDI-VaR / quantile VaR - 1")
    axes[0].set_ylabel("density")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return fig


@_styled
def seed_spread(seeds: pd.DataFrame) -> Figure:
    """The quantile CNN under four seeds, against the other methods.

    ``seeds`` columns: method, alpha, rate_over_alpha, pinball_ratio; the CNN seeds are named
    ``qcnn_s0`` (project seed) to ``qcnn_s3``, the others by their registry name.
    """
    alphas = sorted(seeds["alpha"].unique())
    fig = _fig(6.8, 4.8)
    axes = fig.subplots(2, len(alphas), sharey=True)
    for k, a in enumerate(alphas):
        d = seeds[seeds["alpha"] == a].set_index("method")
        for r, col in enumerate(("rate_over_alpha", "pinball_ratio")):
            ax = axes[r, k]
            for i, m in enumerate(METHODS):
                if m == "qcnn":
                    vals = d.loc[[f"qcnn_s{j}" for j in range(4)], col]
                    ax.plot(vals.to_numpy(), np.full(4, i), METHOD_MARKERS[m], color=METHOD_COLORS[m], ms=5,
                            mec="white", mew=0.5, alpha=0.9)
                    ax.plot(vals.iloc[0], i, "o", mfc="none", mec=INK, ms=9, mew=0.9)
                else:
                    ax.plot(d.loc[m, col], i, METHOD_MARKERS[m], color=METHOD_COLORS[m], ms=6, mec="white", mew=0.5)
            ax.axvline(1.0, color=INK, lw=0.8, ls="--")
            ax.set_yticks(range(len(METHODS)), [METHOD_LABELS[m] for m in METHODS])
            ax.grid(axis="y", visible=False)
            if r == 0:
                ax.set_title(f"$\\alpha$ = {100 * a:g}%")
                ax.set_xlabel("pooled violation rate / alpha")
            else:
                ax.set_xlabel("pinball ratio")
    axes[0, 0].invert_yaxis()
    fig.legend(handles=[Line2D([], [], marker="X", color=METHOD_COLORS["qcnn"], ls="", ms=5, label="QCNN, one seed each"),
                        Line2D([], [], marker="o", mfc="none", mec=INK, ls="", ms=8, label="seed used in the main tables")],
               loc="outside lower center", ncol=2)
    return fig
