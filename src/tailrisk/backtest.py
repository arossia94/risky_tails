"""Coverage tests and scoring rules for VaR / ES forecasts.

Everything here is a pure function of (returns, forecast frame). Nothing knows about specific
methods. Sign convention (docs/engine_spec.md): VaR and ES are positive losses, a violation on
day t is ``r_t < -VaR_t``. A forecast frame has MultiIndex columns ``(measure, alpha)``.

Column dictionary of the output tables: docs/methods/backtesting.md.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

# ----------------------------------------------------------------------------------------------
# Violations
# ----------------------------------------------------------------------------------------------


def violations(returns: pd.Series, var: pd.Series) -> pd.Series:
    """``I_t = 1[r_t < -VaR_t]`` as a 0/1 int series on ``var.index`` (returns are aligned to it)."""
    r = returns.reindex(var.index)
    if r.isna().any():
        raise ValueError("returns missing for some forecast dates")
    return pd.Series((r.to_numpy() < -var.to_numpy()).astype(int), index=var.index, name="violation")


# ----------------------------------------------------------------------------------------------
# Coverage tests
# ----------------------------------------------------------------------------------------------


def wilson_interval(x: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Well behaved at x = 0 and x = n."""
    if n <= 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(0.5 + level / 2)
    p = x / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def optimal_block_length(z: np.ndarray) -> float:
    """Block length for the circular block bootstrap of the mean of ``z`` (Politis and White 2004,
    with the correction of Patton, Politis and White 2009).

    ``b = (2 G^2 / D)^(1/3) n^(1/3)`` with ``G = sum_k lambda(k/M) |k| R(k)``, ``D = (4/3) g^2`` and
    ``g = sum_k lambda(k/M) R(k)`` (the long-run variance), where R is the sample autocovariance and
    lambda the flat-top kernel. The bandwidth ``M = 2 m``, where m is the first lag after which
    ``K = max(5, sqrt(log10 n))`` consecutive autocorrelations are all below ``2 sqrt(log10(n) / n)``.
    The result is capped at ``min(3 sqrt(n), n / 3)`` and is at least 1.
    """
    z = np.asarray(z, dtype=float)
    n = len(z)
    if n < 4:
        return 1.0
    u = z - z.mean()
    acov0 = float(u @ u) / n
    if acov0 <= 0:
        return 1.0
    kn = max(5, int(np.sqrt(np.log10(n))))
    mmax = min(int(np.ceil(np.sqrt(n))) + kn, n - 1)
    acov = np.array([acov0] + [float(u[: n - k] @ u[k:]) / n for k in range(1, mmax + 1)])
    small = np.abs(acov / acov0) < 2.0 * np.sqrt(np.log10(n) / n)
    mhat = mmax
    for m in range(1, mmax - kn + 1):
        if small[m + 1: m + kn + 1].all():
            mhat = m
            break
    big_m = min(2 * mhat, mmax)
    k = np.arange(-big_m, big_m + 1)
    t = np.abs(k) / big_m
    lam = np.where(t <= 0.5, 1.0, 2.0 * (1.0 - t))
    r = acov[np.abs(k)]
    g = float(np.sum(lam * np.abs(k) * r))
    d = (4.0 / 3.0) * float(np.sum(lam * r)) ** 2
    if d <= 0:
        return 1.0
    b = (2.0 * g * g / d) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return float(min(max(b, 1.0), np.ceil(min(3.0 * np.sqrt(n), n / 3.0))))


def block_bootstrap_rate_interval(x: np.ndarray, n: np.ndarray, level: float = 0.95,
                                  block: int | None = None, n_boot: int = 2000,
                                  seed: int = 0) -> tuple[float, float, int]:
    """Percentile interval for the rate ``sum x / sum n`` by a circular block bootstrap over dates.

    ``x[t]`` is the number of violations on date t and ``n[t]`` the number of forecasts that day (1 for
    a single symbol, the number of symbols present for the pooled rate). Resampling whole dates keeps
    the dependence across symbols, and blocks of ``block`` consecutive dates (wrapping around the end)
    keep the dependence over time up to that length. ``block=None`` uses ``optimal_block_length`` on
    the linearised series ``x - rate * n``. Returns ``(low, high, block)``. Deterministic given
    ``seed``.
    """
    x = np.asarray(x, dtype=float)
    n = np.asarray(n, dtype=float)
    t_len = len(x)
    if t_len == 0 or n.sum() <= 0:
        return (np.nan, np.nan, 0)
    if block is None:
        block = int(round(optimal_block_length(x - (x.sum() / n.sum()) * n)))
    block = int(min(max(block, 1), t_len))
    # sum of x and n over the block starting at each date, wrapping around the end
    cx = np.concatenate([[0.0], np.concatenate([x, x[: block - 1]]).cumsum()])
    cn = np.concatenate([[0.0], np.concatenate([n, n[: block - 1]]).cumsum()])
    bx = cx[block: block + t_len] - cx[:t_len]
    bn = cn[block: block + t_len] - cn[:t_len]
    n_blocks = int(np.ceil(t_len / block))
    rng = np.random.default_rng(seed)
    rates = np.empty(n_boot)
    chunk = max(1, 2_000_000 // n_blocks)
    for i in range(0, n_boot, chunk):
        starts = rng.integers(0, t_len, size=(min(chunk, n_boot - i), n_blocks))
        rates[i: i + len(starts)] = bx[starts].sum(axis=1) / bn[starts].sum(axis=1)
    lo, hi = np.quantile(rates, [(1 - level) / 2, (1 + level) / 2])
    return (float(lo), float(hi), block)


def _loglik_bernoulli(x: float, n: float, p: float) -> float:
    """x ln p + (n-x) ln(1-p), with 0 ln 0 = 0."""
    return float(xlogy(x, p) + xlogy(n - x, 1 - p))


def kupiec_pof(x: int, n: int, alpha: float) -> tuple[float, float]:
    """Kupiec proportion-of-failures test. H0: P(violation) = alpha.

    ``LR_uc = -2 [ l(alpha) - l(x/n) ] ~ chi2(1)``. Finite for x = 0 and x = n.
    """
    if n <= 0:
        return (np.nan, np.nan)
    lr = -2.0 * (_loglik_bernoulli(x, n, alpha) - _loglik_bernoulli(x, n, x / n))
    lr = max(lr, 0.0)
    return lr, float(stats.chi2.sf(lr, 1))


def transition_counts(viol: Iterable[int]) -> tuple[int, int, int, int]:
    """(n00, n01, n10, n11): n_ij = number of days with state i followed by state j."""
    v = np.asarray(viol if isinstance(viol, (np.ndarray, pd.Series)) else list(viol), dtype=int)
    a, b = v[:-1], v[1:]
    return (int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum()),
            int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum()))


def christoffersen_ind_from_counts(n00: int, n01: int, n10: int, n11: int) -> tuple[float, float]:
    """First-order Markov independence test from transition counts. H0: pi_01 = pi_11.

    Empty cells are fine (0 ln 0 = 0, empty rows contribute nothing). Returns (0, 1) when there is
    no information (no transitions, or a constant series).
    """
    total = n00 + n01 + n10 + n11
    if total == 0:
        return (np.nan, np.nan)
    pi = (n01 + n11) / total
    row0, row1 = n00 + n01, n10 + n11
    pi01 = n01 / row0 if row0 else 0.0
    pi11 = n11 / row1 if row1 else 0.0
    ll0 = _loglik_bernoulli(n01 + n11, total, pi)
    ll1 = _loglik_bernoulli(n01, row0, pi01) + _loglik_bernoulli(n11, row1, pi11)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return lr, float(stats.chi2.sf(lr, 1))


def christoffersen_ind(viol: Iterable[int]) -> tuple[float, float]:
    """Christoffersen independence test on a 0/1 violation sequence. Statistic ~ chi2(1)."""
    return christoffersen_ind_from_counts(*transition_counts(viol))


def christoffersen_cc(viol: Iterable[int], alpha: float) -> tuple[float, float]:
    """Conditional coverage: ``LR_cc = LR_uc + LR_ind ~ chi2(2)``."""
    v = np.asarray(viol, dtype=int)
    lr_uc, _ = kupiec_pof(int(v.sum()), len(v), alpha)
    lr_ind, _ = christoffersen_ind(v)
    if np.isnan(lr_ind):
        lr_ind = 0.0
    lr = lr_uc + lr_ind
    return lr, float(stats.chi2.sf(lr, 2))


# ----------------------------------------------------------------------------------------------
# Coverage against time-varying levels (HDI "implied level")
# ----------------------------------------------------------------------------------------------


def poisson_binomial_pmf(p: np.ndarray, kmax: int | None = None) -> np.ndarray:
    """pmf of ``sum_t B_t``, ``B_t ~ Bernoulli(p_t)`` independent, on ``0..kmax`` (exact DP).

    Recursion ``f_t[k] = (1 - p_t) f_{t-1}[k] + p_t f_{t-1}[k-1]``, truncated at ``kmax``. Only
    additions of non-negative terms, so it is numerically stable (relative accuracy ~1e-15 for every
    entry that does not underflow; entries that underflow are below 1e-300). Truncation at kmax
    never contaminates lower entries. Cost O(n * kmax); with kmax ~ mean + 12 sd that is about
    1e7 operations for n = 10,000 and levels up to 10%.
    """
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    n = len(p)
    kmax = n if kmax is None else min(int(kmax), n)
    f = np.zeros(kmax + 1)
    f[0] = 1.0
    for pt in p:
        if pt == 0.0:
            continue
        f[1:] = f[1:] * (1.0 - pt) + f[:-1] * pt
        f[0] *= 1.0 - pt
    return f


def _pb_kmax(p: np.ndarray, x: int = 0) -> int:
    mu, var = float(p.sum()), float((p * (1 - p)).sum())
    return min(len(p), int(np.ceil(max(mu, x) + 12.0 * np.sqrt(var) + 10.0)))


def poisson_binomial_two_sided_p(pmf: np.ndarray, x: int, rtol: float = 1e-7) -> float:
    """Two-sided exact p-value: total probability of outcomes no more likely than the observed one.

    ``p = sum_{k : f(k) <= f(x)} f(k)`` (the "minimum likelihood" definition, as in
    ``scipy.stats.binomtest``; ``rtol`` guards against rounding ties). Well defined for any
    discrete, possibly skewed distribution, and never smaller than ``f(x)``.
    """
    if x < 0 or x >= len(pmf):
        return 0.0
    thr = pmf[x] * (1.0 + rtol)
    return float(min(1.0, pmf[pmf <= thr].sum() / pmf.sum()))


def level_coverage_test(viol: np.ndarray, level: np.ndarray) -> dict:
    """Coverage of realised violations against per-day predicted probabilities ``level_t``.

    H0: ``P(I_t = 1 | F_{t-1}) = level_t``. Returns the mean level, expected count
    ``sum level_t``, variance ``sum level_t (1 - level_t)``, the z statistic
    ``(V - sum p) / sqrt(var)`` and the two-sided Poisson-binomial p-value conditional on the
    realised levels. That p-value is exact if the levels are fixed numbers; with levels computed from
    the past (as here) it is an approximation, with simulated size 5.0-7.3% at a nominal 5%
    (``reports/review.md``, finding M5). The z statistic is asymptotically N(0, 1) by the martingale
    central limit theorem.
    """
    p = np.clip(np.asarray(level, dtype=float), 0.0, 1.0)
    v = np.asarray(viol, dtype=int)
    ok = ~np.isnan(p)
    p, v = p[ok], v[ok]
    x = int(v.sum())
    mu, var = float(p.sum()), float((p * (1 - p)).sum())
    z = (x - mu) / np.sqrt(var) if var > 0 else np.nan
    pval = poisson_binomial_two_sided_p(poisson_binomial_pmf(p, _pb_kmax(p, x)), x) if len(p) else np.nan
    return {"level_mean": float(p.mean()) if len(p) else np.nan, "level_expected_viol": mu,
            "level_var": var, "level_z": float(z), "level_p": pval}


LEVEL_COLUMNS = ["level_mean", "level_expected_viol", "level_var", "level_z", "level_p"]
_NO_LEVEL = {c: np.nan for c in LEVEL_COLUMNS}

# ----------------------------------------------------------------------------------------------
# Scoring rules
# ----------------------------------------------------------------------------------------------


def pinball_loss(returns: pd.Series, var: pd.Series, alpha: float) -> pd.Series:
    """Per-day pinball (quantile) loss of the forecast ``q_t = -VaR_t`` at level alpha.

    ``rho_alpha(r - q) = (alpha - 1[r < q]) (r - q)``; non-negative, minimised in expectation by
    the true alpha-quantile.
    """
    r = returns.reindex(var.index).to_numpy()
    q = -var.to_numpy()
    u = r - q
    return pd.Series((alpha - (u < 0)) * u, index=var.index, name="pinball")


def fz0_loss(returns: pd.Series, var: pd.Series, es: pd.Series, alpha: float) -> pd.Series:
    """Fissler-Ziegel FZ0 loss (Patton, Ziegel and Chen 2019) for the pair (VaR, ES).

    With ``v = -VaR`` and ``e = -ES`` (both negative quantities, e <= v):
    ``S(v, e, y) = 1[y <= v] (y - v) / (alpha e) + v / e + log(-e) - 1``.
    Strictly consistent for (quantile, ES) jointly, homogeneous of degree 0 up to a constant.
    Days with ES <= 0 are undefined (NaN).
    """
    y = returns.reindex(var.index).to_numpy()
    v = -var.to_numpy()
    e = -es.reindex(var.index).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (y <= v) * (y - v) / (alpha * e) + v / e + np.log(-e) - 1.0
    s = np.where(e < 0, s, np.nan)
    return pd.Series(s, index=var.index, name="fz0")


def _newey_west_var(d: np.ndarray, lags: int) -> float:
    """Long-run variance of the mean's summand with Bartlett weights."""
    n = len(d)
    u = d - d.mean()
    lrv = float(u @ u) / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1.0 - k / (lags + 1.0)
        lrv += 2.0 * w * float(u[k:] @ u[:-k]) / n
    return lrv


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int | None = None) -> tuple[float, float, float]:
    """Diebold-Mariano test on ``d_t = L_a,t - L_b,t`` with a Newey-West (Bartlett) HAC variance.

    H0: E[d_t] = 0. Returns ``(mean_diff, statistic, two-sided p-value)``; the statistic is
    asymptotically N(0, 1). A positive statistic means A has the larger loss (B is better).
    ``lags`` defaults to ``floor(n ** (1/3))``. Dates are intersected; NaN days dropped.
    """
    d = (loss_a - loss_b).dropna().to_numpy()
    n = len(d)
    if n < 2:
        return (np.nan, np.nan, np.nan)
    if lags is None:
        lags = int(np.floor(n ** (1 / 3)))
    mean = float(d.mean())
    var = _newey_west_var(d, lags) / n
    if var <= 1e-300:
        if abs(mean) <= 1e-15:
            return (mean, 0.0, 1.0)
        return (mean, np.sign(mean) * np.inf, 0.0)
    stat = mean / np.sqrt(var)
    return (mean, float(stat), float(2 * stats.norm.sf(abs(stat))))


EWC_TERMS = 16


def ewc_test(loss_a: pd.Series, loss_b: pd.Series, n_terms: int = EWC_TERMS) -> tuple[float, float, float]:
    """Equal-loss test on ``d_t = L_a,t - L_b,t`` with an equal-weighted cosine (EWC) long-run variance.

    ``Lambda_j = sqrt(2/n) sum_t cos(pi j (t + 1/2) / n) d_t`` for ``j = 1..B`` are the projections of d on
    the B lowest-frequency cosines; ``Omega = mean_j Lambda_j^2`` estimates the long-run variance, and
    ``t = sqrt(n) mean(d) / sqrt(Omega)`` follows a Student t with B degrees of freedom under the null
    (fixed-smoothing asymptotics: Mueller 2004, Lazarus, Lewis, Stock and Watson 2018; for forecast
    comparisons, Coroneo and Iacone 2020). Using only the lowest frequencies makes it robust to strong,
    long-lasting dependence, at some cost in power. ``B = 16`` was chosen by simulation calibrated to
    this project's loss differences (docs/methods/backtesting.md). Same sign and return convention as
    ``diebold_mariano``: ``(mean_diff, statistic, two-sided p-value)``.
    """
    d = (loss_a - loss_b).dropna().to_numpy()
    n = len(d)
    if n < 2 * n_terms:
        return (np.nan, np.nan, np.nan)
    mean = float(d.mean())
    t = (np.arange(n) + 0.5) / n
    lam = np.sqrt(2.0 / n) * (np.cos(np.pi * np.arange(1, n_terms + 1)[:, None] * t[None, :]) @ (d - mean))
    omega = float(np.mean(lam ** 2))
    if omega <= 1e-300:
        if abs(mean) <= 1e-15:
            return (mean, 0.0, 1.0)
        return (mean, np.sign(mean) * np.inf, 0.0)
    stat = mean * np.sqrt(n) / np.sqrt(omega)
    return (mean, float(stat), float(2 * stats.t.sf(abs(stat), n_terms)))


# ----------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------

TABLE_COLUMNS = [
    "symbol", "method", "alpha", "is_hdi", "n", "violations", "rate", "rate_ci_low", "rate_ci_high",
    "alpha_in_ci", "rate_bb_low", "rate_bb_high", "alpha_in_bb", "bb_block", "rate_over_alpha", "kupiec_lr", "kupiec_p", "ind_lr", "ind_p", "cc_lr", "cc_p",
    "n00", "n01", "n10", "n11", "pinball", "fz0", "mean_var", "mean_es",
    *LEVEL_COLUMNS,
]


def _row_from_stats(symbol, method, alpha, is_hdi, n, x, counts, pinball, fz0, mean_var, mean_es,
                    level=None, bb=None, ci_level=0.95) -> dict:
    lo, hi = wilson_interval(x, n, ci_level)
    bb_lo, bb_hi, bb_block = bb if bb is not None else (np.nan, np.nan, 0)
    kup_lr, kup_p = kupiec_pof(x, n, alpha)
    ind_lr, ind_p = christoffersen_ind_from_counts(*counts)
    if np.isnan(ind_lr):
        ind_lr, ind_p = 0.0, 1.0
    cc_lr = kup_lr + ind_lr
    return {
        "symbol": symbol, "method": method, "alpha": alpha, "is_hdi": bool(is_hdi), "n": int(n),
        "violations": int(x), "rate": x / n if n else np.nan, "rate_ci_low": lo, "rate_ci_high": hi,
        "alpha_in_ci": bool(lo <= alpha <= hi), "rate_bb_low": bb_lo, "rate_bb_high": bb_hi,
        "alpha_in_bb": bool(bb_lo <= alpha <= bb_hi), "bb_block": int(bb_block),
        "rate_over_alpha": (x / n) / alpha if n else np.nan,
        "kupiec_lr": kup_lr, "kupiec_p": kup_p, "ind_lr": ind_lr, "ind_p": ind_p,
        "cc_lr": cc_lr, "cc_p": float(stats.chi2.sf(cc_lr, 2)),
        "n00": counts[0], "n01": counts[1], "n10": counts[2], "n11": counts[3],
        "pinball": pinball, "fz0": fz0, "mean_var": mean_var, "mean_es": mean_es,
        **(level if level is not None else _NO_LEVEL),
    }


def backtest_rows(returns: pd.Series, fc: pd.DataFrame, symbol: str, method: str,
                  is_hdi: bool = False, boot_seed: int = 0) -> list[dict]:
    """One table row per alpha for a single (symbol, method) forecast frame.

    The block-bootstrap interval (``rate_bb_*``) uses ``boot_seed``, so tables are deterministic.
    """
    rows = []
    has_es = "es" in fc.columns.get_level_values(0)
    for alpha in sorted(fc["var"].columns):
        var = fc[("var", alpha)]
        v = violations(returns, var).to_numpy()
        pin = pinball_loss(returns, var, alpha).mean()
        fz = es_mean = np.nan
        if has_es and ("es", alpha) in fc.columns:
            fz = float(fz0_loss(returns, var, fc[("es", alpha)], alpha).mean())
            es_mean = float(fc[("es", alpha)].mean())
        lev = None
        if ("level", alpha) in fc.columns:  # only the diagnostic columns; never used in the losses
            lev = level_coverage_test(v, fc[("level", alpha)].to_numpy())
        bb = block_bootstrap_rate_interval(v, np.ones(len(v)), seed=boot_seed)
        rows.append(_row_from_stats(symbol, method, float(alpha), is_hdi, len(v), int(v.sum()),
                                    transition_counts(v), float(pin), fz, float(var.mean()), es_mean, lev, bb))
    return rows


def backtest_table(returns_by_symbol: Mapping[str, pd.Series],
                   forecasts: Mapping[tuple[str, str], pd.DataFrame],
                   hdi_methods: Iterable[str] = (), boot_seed: int = 0) -> pd.DataFrame:
    """Per (symbol, method, alpha) table. ``forecasts`` maps (symbol, method) to a forecast frame."""
    hdi = set(hdi_methods)
    rows = []
    for (symbol, method), fc in forecasts.items():
        rows += backtest_rows(returns_by_symbol[symbol], fc, symbol, method, method in hdi, boot_seed)
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def pooled_table(table: pd.DataFrame,
                 forecasts: Mapping[tuple[str, str], pd.DataFrame] | None = None,
                 returns_by_symbol: Mapping[str, pd.Series] | None = None,
                 boot_seed: int = 0) -> pd.DataFrame:
    """Pool across symbols per (method, alpha), from the per-symbol table.

    Violation counts and days are summed; Christoffersen uses the sum of within-symbol transition
    counts (no transition crosses a symbol boundary). Mean losses are weighted by n. The pooled
    Kupiec test and Wilson interval treat all symbol-days as independent, which cross-sectional
    correlation and clustering violate (too narrow, over-rejects); read them as descriptive.

    Block bootstrap (``rate_bb_*``): needs ``forecasts`` and ``returns_by_symbol``. The violations
    of all symbols are summed per date, and dates are resampled in blocks
    (``block_bootstrap_rate_interval``), which keeps both dependences. Without them it is NaN.

    Level columns: mean level weighted by n, expected counts and variances summed, z from those sums.
    The p-value needs the daily levels, so pass ``forecasts``: the per-symbol Poisson-binomial
    pmfs are convolved (independence across symbols again assumed). Without ``forecasts`` it is NaN.
    """
    rows = []
    for (method, alpha), g in table.groupby(["method", "alpha"], sort=False):
        n, x = int(g["n"].sum()), int(g["violations"].sum())
        counts = tuple(int(g[c].sum()) for c in ("n00", "n01", "n10", "n11"))

        def wmean(col):
            m = g[col].notna()
            return float(np.average(g.loc[m, col], weights=g.loc[m, "n"])) if m.any() else np.nan

        lev = None
        if g["level_mean"].notna().any():
            gl = g[g["level_mean"].notna()]
            mu, var = float(gl["level_expected_viol"].sum()), float(gl["level_var"].sum())
            lev = {"level_mean": wmean("level_mean"), "level_expected_viol": mu, "level_var": var,
                   "level_z": (float(gl["violations"].sum()) - mu) / np.sqrt(var) if var > 0 else np.nan,
                   "level_p": np.nan}
            if forecasts is not None:
                pmf = np.ones(1)
                for sym in gl["symbol"]:
                    lv = forecasts[(sym, method)][("level", alpha)].to_numpy()
                    lv = lv[~np.isnan(lv)]
                    pmf = np.convolve(pmf, poisson_binomial_pmf(lv, _pb_kmax(lv)))
                lev["level_p"] = poisson_binomial_two_sided_p(pmf, int(gl["violations"].sum()))
        bb = None
        if forecasts is not None and returns_by_symbol is not None:
            per_date = pd.concat([violations(returns_by_symbol[s], forecasts[(s, method)][("var", alpha)])
                                  for s in g["symbol"]], axis=1).sort_index()
            bb = block_bootstrap_rate_interval(per_date.sum(axis=1).to_numpy(),
                                               per_date.notna().sum(axis=1).to_numpy(), seed=boot_seed)
        rows.append(_row_from_stats("POOLED", method, alpha, bool(g["is_hdi"].any()), n, x, counts,
                                    wmean("pinball"), wmean("fz0"), wmean("mean_var"), wmean("mean_es"), lev, bb))
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


DM_COLUMNS = ["symbol", "alpha", "loss", "method_a", "method_b", "n", "mean_diff", "dm_stat", "dm_p",
              "ewc_stat", "ewc_p"]


def dm_table(returns_by_symbol: Mapping[str, pd.Series],
             forecasts: Mapping[tuple[str, str], pd.DataFrame], lags: int | None = None) -> pd.DataFrame:
    """Pairwise Diebold-Mariano on pinball loss, per (symbol, alpha), plus a ``POOLED`` view.

    ``POOLED`` applies the DM test to the cross-sectional mean (over symbols available that day) of
    the daily loss differences. Positive ``dm_stat``: ``method_a`` has the larger loss. Each row has
    two versions of the test on the same differences: Newey-West (``dm_stat``, ``dm_p``) and the
    equal-weighted cosine variance (``ewc_stat``, ``ewc_p``), which is robust to long-lasting dependence.
    """
    methods = sorted({m for _, m in forecasts})
    symbols = sorted({s for s, _ in forecasts})
    alphas = sorted({a for fc in forecasts.values() for a in fc["var"].columns})
    losses: dict[tuple[str, str, float], pd.Series] = {}
    for (s, m), fc in forecasts.items():
        for a in fc["var"].columns:
            losses[(s, m, a)] = pinball_loss(returns_by_symbol[s], fc[("var", a)], a)
    rows = []
    for a in alphas:
        for i, ma in enumerate(methods):
            for mb in methods[i + 1:]:
                diffs = {}
                for s in symbols:
                    if (s, ma, a) in losses and (s, mb, a) in losses:
                        d = (losses[(s, ma, a)] - losses[(s, mb, a)]).dropna()
                        diffs[s] = d
                        mean, stat, p = diebold_mariano(losses[(s, ma, a)], losses[(s, mb, a)], lags)
                        _, e_stat, e_p = ewc_test(losses[(s, ma, a)], losses[(s, mb, a)])
                        rows.append([s, a, "pinball", ma, mb, len(d), mean, stat, p, e_stat, e_p])
                if diffs:
                    avg = pd.DataFrame(diffs).mean(axis=1).dropna().sort_index()
                    zero = pd.Series(0.0, index=avg.index)
                    mean, stat, p = diebold_mariano(avg, zero, lags)
                    _, e_stat, e_p = ewc_test(avg, zero)
                    rows.append(["POOLED", a, "pinball", ma, mb, len(avg), mean, stat, p, e_stat, e_p])
    return pd.DataFrame(rows, columns=DM_COLUMNS)
