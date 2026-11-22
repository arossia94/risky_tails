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


# ----------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------

TABLE_COLUMNS = [
    "symbol", "method", "alpha", "is_hdi", "n", "violations", "rate", "rate_ci_low", "rate_ci_high",
    "alpha_in_ci", "rate_over_alpha", "kupiec_lr", "kupiec_p", "ind_lr", "ind_p", "cc_lr", "cc_p",
    "n00", "n01", "n10", "n11", "pinball", "fz0", "mean_var", "mean_es",
]


def _row_from_stats(symbol, method, alpha, is_hdi, n, x, counts, pinball, fz0, mean_var, mean_es,
                    ci_level=0.95) -> dict:
    lo, hi = wilson_interval(x, n, ci_level)
    kup_lr, kup_p = kupiec_pof(x, n, alpha)
    ind_lr, ind_p = christoffersen_ind_from_counts(*counts)
    if np.isnan(ind_lr):
        ind_lr, ind_p = 0.0, 1.0
    cc_lr = kup_lr + ind_lr
    return {
        "symbol": symbol, "method": method, "alpha": alpha, "is_hdi": bool(is_hdi), "n": int(n),
        "violations": int(x), "rate": x / n if n else np.nan, "rate_ci_low": lo, "rate_ci_high": hi,
        "alpha_in_ci": bool(lo <= alpha <= hi), "rate_over_alpha": (x / n) / alpha if n else np.nan,
        "kupiec_lr": kup_lr, "kupiec_p": kup_p, "ind_lr": ind_lr, "ind_p": ind_p,
        "cc_lr": cc_lr, "cc_p": float(stats.chi2.sf(cc_lr, 2)),
        "n00": counts[0], "n01": counts[1], "n10": counts[2], "n11": counts[3],
        "pinball": pinball, "fz0": fz0, "mean_var": mean_var, "mean_es": mean_es,
    }


def backtest_rows(returns: pd.Series, fc: pd.DataFrame, symbol: str, method: str,
                  is_hdi: bool = False) -> list[dict]:
    """One table row per alpha for a single (symbol, method) forecast frame."""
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
        rows.append(_row_from_stats(symbol, method, float(alpha), is_hdi, len(v), int(v.sum()),
                                    transition_counts(v), float(pin), fz, float(var.mean()), es_mean))
    return rows


def backtest_table(returns_by_symbol: Mapping[str, pd.Series],
                   forecasts: Mapping[tuple[str, str], pd.DataFrame],
                   hdi_methods: Iterable[str] = ()) -> pd.DataFrame:
    """Per (symbol, method, alpha) table. ``forecasts`` maps (symbol, method) to a forecast frame."""
    hdi = set(hdi_methods)
    rows = []
    for (symbol, method), fc in forecasts.items():
        rows += backtest_rows(returns_by_symbol[symbol], fc, symbol, method, method in hdi)
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def pooled_table(table: pd.DataFrame) -> pd.DataFrame:
    """Pool across symbols per (method, alpha), from the per-symbol table.

    Violation counts and days are summed; Christoffersen uses the sum of within-symbol transition
    counts (no transition crosses a symbol boundary). Mean losses are weighted by n. The pooled
    Kupiec test treats symbols as independent, which cross-sectional correlation violates (the
    test over-rejects); read it as descriptive.
    """
    rows = []
    for (method, alpha), g in table.groupby(["method", "alpha"], sort=False):
        n, x = int(g["n"].sum()), int(g["violations"].sum())
        counts = tuple(int(g[c].sum()) for c in ("n00", "n01", "n10", "n11"))

        def wmean(col):
            m = g[col].notna()
            return float(np.average(g.loc[m, col], weights=g.loc[m, "n"])) if m.any() else np.nan

        rows.append(_row_from_stats("POOLED", method, alpha, bool(g["is_hdi"].any()), n, x, counts,
                                    wmean("pinball"), wmean("fz0"), wmean("mean_var"), wmean("mean_es")))
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


DM_COLUMNS = ["symbol", "alpha", "loss", "method_a", "method_b", "n", "mean_diff", "dm_stat", "dm_p"]


def dm_table(returns_by_symbol: Mapping[str, pd.Series],
             forecasts: Mapping[tuple[str, str], pd.DataFrame], lags: int | None = None) -> pd.DataFrame:
    """Pairwise Diebold-Mariano on pinball loss, per (symbol, alpha), plus a ``POOLED`` view.

    ``POOLED`` applies the DM test to the cross-sectional mean (over symbols available that day) of
    the daily loss differences. Positive ``dm_stat``: ``method_a`` has the larger loss.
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
                        rows.append([s, a, "pinball", ma, mb, len(d), mean, stat, p])
                if diffs:
                    avg = pd.DataFrame(diffs).mean(axis=1).dropna().sort_index()
                    mean, stat, p = diebold_mariano(avg, pd.Series(0.0, index=avg.index), lags)
                    rows.append(["POOLED", a, "pinball", ma, mb, len(avg), mean, stat, p])
    return pd.DataFrame(rows, columns=DM_COLUMNS)
