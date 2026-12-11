"""Quantities derived from the saved forecasts and tables, for the figures and the report.

Pure functions on data frames. They use only the stored forecasts and the scoring functions of
``tailrisk.backtest``, so every number in the report can be traced to ``reports/backtest`` and
``reports/forecasts``.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from tailrisk import backtest as bt
from tailrisk import config

ALPHAS = tuple(config.ALPHAS)


# ---------------------------------------------------------------------------------------------
# Panels: one row per (symbol, date), one column per (method, alpha)
# ---------------------------------------------------------------------------------------------


def build_panel(returns: Mapping[str, pd.Series], forecasts: Mapping[tuple[str, str], pd.DataFrame],
                methods: Sequence[str], alphas: Sequence[float] = ALPHAS) -> dict[str, pd.DataFrame]:
    """Violation flags, pinball losses and VaR of every method, aligned on (symbol, date).

    Returns ``{"viol", "pin", "var"}``, each indexed by ``MultiIndex[(symbol, date)]`` with columns
    ``MultiIndex[(method, alpha)]``. Violations use ``backtest.violations`` and losses
    ``backtest.pinball_loss``, so the sums reproduce ``by_symbol.csv``.
    """
    symbols = list(dict.fromkeys(s for s, _ in forecasts))
    out = {"viol": [], "pin": [], "var": []}
    for s in symbols:
        cols = {k: {} for k in out}
        for m in methods:
            f = forecasts[(s, m)]
            for a in alphas:
                var = f[("var", a)]
                cols["viol"][(m, a)] = bt.violations(returns[s], var).astype("int8")
                cols["pin"][(m, a)] = bt.pinball_loss(returns[s], var, a).astype("float32")
                cols["var"][(m, a)] = var.astype("float32")
        for k in out:
            df = pd.DataFrame(cols[k])
            df.columns = pd.MultiIndex.from_tuples(df.columns, names=["method", "alpha"])
            out[k].append(pd.concat({s: df}, names=["symbol"]))
    return {k: pd.concat(v) for k, v in out.items()}


def dates_of(panel: pd.DataFrame) -> pd.DatetimeIndex:
    return panel.index.get_level_values("date")


# ---------------------------------------------------------------------------------------------
# Time structure
# ---------------------------------------------------------------------------------------------


def rate_ratio_by_year(viol: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Violation rate / alpha by calendar year (rows: methods, columns: years), pooled over symbols."""
    v = viol.xs(alpha, axis=1, level="alpha")
    rate = v.groupby(dates_of(v).year).mean().T
    return rate / alpha


def market_volatility(returns: Mapping[str, pd.Series], window: int = 60) -> pd.Series:
    """Cross-sectional mean of the trailing ``window``-day volatility, known at the close of t-1.

    Dated t, it uses returns up to t-1 only, so it is available when the day-t forecast is made.
    """
    # rolling on each symbol's own trading days (the DAX and US calendars differ), then averaged by date
    wide = pd.DataFrame({s: r.rolling(window).std().shift(1) for s, r in returns.items()})
    return wide.mean(axis=1, skipna=True)


def regime_labels(vol: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Terciles of ``vol`` over the dates of ``index``: 'calm', 'middle', 'turbulent'."""
    v = vol.reindex(index.unique()).dropna()
    q = v.quantile([1 / 3, 2 / 3]).to_numpy()
    lab = pd.Series(np.where(v <= q[0], "calm", np.where(v <= q[1], "middle", "turbulent")), index=v.index)
    return lab


def regime_table(panel: Mapping[str, pd.DataFrame], labels: pd.Series, methods: Sequence[str],
                 alphas: Sequence[float] = ALPHAS) -> pd.DataFrame:
    """Violation rate / alpha and pinball loss relative to historical simulation, by volatility regime."""
    dates = dates_of(panel["viol"])
    reg = labels.reindex(dates).to_numpy()
    rows = []
    for regime in ("calm", "middle", "turbulent"):
        mask = reg == regime
        pin = panel["pin"][mask].mean()
        rate = panel["viol"][mask].mean()
        for a in alphas:
            for m in methods:
                rows.append({"regime": regime, "alpha": a, "method": m, "rate": rate[(m, a)],
                             "rate_over_alpha": rate[(m, a)] / a, "pinball": pin[(m, a)],
                             "pinball_ratio": pin[(m, a)] / pin[("historical", a)], "n": int(mask.sum())})
    return pd.DataFrame(rows)


def period_pinball(panel: Mapping[str, pd.DataFrame], methods: Sequence[str], reference: str,
                   periods: Mapping[str, tuple[str, str]], alphas: Sequence[float] = ALPHAS) -> pd.DataFrame:
    """Mean pooled pinball of each method minus the reference method's, by sub-period (units of 1e-5)."""
    dates = dates_of(panel["pin"])
    rows = []
    for name, (a0, a1) in periods.items():
        mask = (dates >= a0) & (dates <= a1)
        mean = panel["pin"][mask].mean()
        for a in alphas:
            for m in methods:
                rows.append({"period": name, "alpha": a, "method": m,
                             "diff_1e5": 1e5 * (mean[(m, a)] - mean[(reference, a)])})
    return pd.DataFrame(rows)


def gap_lengths(viol: pd.DataFrame, method: str, alpha: float) -> np.ndarray:
    """Trading days between consecutive violations, within each symbol."""
    v = viol[(method, alpha)]
    gaps = []
    for _, s in v.groupby(level="symbol"):
        pos = np.flatnonzero(s.to_numpy())
        gaps.append(np.diff(pos))
    return np.concatenate(gaps)


def gap_curves(viol: pd.DataFrame, methods: Sequence[str], alpha: float, kmax: int) -> pd.DataFrame:
    """P(gap > k) for k = 0..kmax, one column per method."""
    k = np.arange(0, kmax + 1)
    out = {}
    for m in methods:
        g = gap_lengths(viol, m, alpha)
        out[m] = [(g > kk).mean() for kk in k]
    return pd.DataFrame(out, index=k)


def short_gap_share(viol: pd.DataFrame, methods: Sequence[str], alphas: Sequence[float] = ALPHAS,
                    days: int = 5) -> pd.DataFrame:
    """Share of violations followed by another within ``days`` trading days, against 1 - (1 - alpha)^days."""
    rows = []
    for a in alphas:
        for m in methods:
            g = gap_lengths(viol, m, a)
            rows.append({"alpha": a, "method": m, "share": float((g <= days).mean()), "iid": 1 - (1 - a) ** days,
                         "n_gaps": len(g)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# HDI against its control
# ---------------------------------------------------------------------------------------------


def hdi_gaps(var: pd.DataFrame, alphas: Sequence[float] = ALPHAS) -> pd.DataFrame:
    """VaR_hdi / VaR_quantile - 1 for (HDI KDE, KDE quantile) and (HDI empirical, historical)."""
    rows = []
    for a in alphas:
        for pair, (h, q) in {"KDE": ("hdi_kde", "kde_quantile"), "empirical": ("hdi_empirical", "historical")}.items():
            d = (var[(h, a)] / var[(q, a)] - 1.0).to_numpy()
            rows.append(pd.DataFrame({"alpha": a, "pair": pair, "rel_diff": d}))
    return pd.concat(rows, ignore_index=True)


def hdi_gap_summary(gaps: pd.DataFrame) -> pd.DataFrame:
    g = gaps.groupby(["pair", "alpha"])["rel_diff"]
    return pd.DataFrame({"median": g.median(), "p05": g.quantile(0.05), "p95": g.quantile(0.95),
                         "share_hdi_smaller": g.apply(lambda x: float((x < 0).mean())),
                         "mean_abs": g.apply(lambda x: float(np.abs(x).mean()))}).reset_index()


# ---------------------------------------------------------------------------------------------
# Tests across many comparisons
# ---------------------------------------------------------------------------------------------


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def pooled_dm_with_holm(dm: pd.DataFrame) -> pd.DataFrame:
    """Pooled DM rows with Holm-adjusted p-values over all pooled tests, for both variances."""
    d = dm[dm["symbol"] == "POOLED"].copy()
    d["dm_p_holm"] = holm(d["dm_p"].to_numpy())
    d["ewc_p_holm"] = holm(d["ewc_p"].to_numpy())
    return d


def dm_row(dm: pd.DataFrame, a: str, b: str, alpha: float, symbol: str = "POOLED") -> pd.Series:
    """DM row for methods a, b (any order), oriented so that ``mean_diff`` = loss(a) - loss(b)."""
    d = dm[(dm["symbol"] == symbol) & (dm["alpha"] == alpha)]
    r = d[(d["method_a"] == a) & (d["method_b"] == b)]
    if len(r):
        return r.iloc[0]
    r = d[(d["method_a"] == b) & (d["method_b"] == a)]
    if not len(r):
        raise KeyError((a, b, alpha, symbol))
    r = r.iloc[0].copy()
    for c in ("mean_diff", "dm_stat", "ewc_stat"):
        r[c] = -r[c]
    r["method_a"], r["method_b"] = a, b
    return r


# ---------------------------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------------------------


def seed_pooled(seed_table: pd.DataFrame) -> pd.DataFrame:
    """Pooled violation rate / alpha and pinball / historical pinball per method and alpha, all seeds."""
    t = seed_table.copy()
    t["w_pin"] = t["pinball"] * t["n"]
    g = t.groupby(["method", "alpha"]).agg(v=("violations", "sum"), n=("n", "sum"), wp=("w_pin", "sum")).reset_index()
    g["rate"] = g["v"] / g["n"]
    g["rate_over_alpha"] = g["rate"] / g["alpha"]
    g["pinball"] = g["wp"] / g["n"]
    ref = g[g["method"] == "historical"].set_index("alpha")["pinball"]
    g["pinball_ratio"] = g["pinball"] / g["alpha"].map(ref)
    return g.drop(columns=["v", "wp"])


# ---------------------------------------------------------------------------------------------
# More derived quantities
# ---------------------------------------------------------------------------------------------

ES_METHODS = ["historical", "gaussian", "student_t", "hdi_empirical", "hdi_kde", "kde_quantile"]


def fz0_panel(returns: Mapping[str, pd.Series], forecasts: Mapping[tuple[str, str], pd.DataFrame],
              methods: Sequence[str] = ES_METHODS, alphas: Sequence[float] = ALPHAS) -> pd.DataFrame:
    """Daily FZ0 loss (symbol, date) x (method, alpha) for the methods that report an ES."""
    parts = []
    for s in dict.fromkeys(s for s, _ in forecasts):
        cols = {}
        for m in methods:
            f = forecasts[(s, m)]
            for a in alphas:
                cols[(m, a)] = bt.fz0_loss(returns[s], f[("var", a)], f[("es", a)], a).astype("float32")
        df = pd.DataFrame(cols)
        df.columns = pd.MultiIndex.from_tuples(df.columns, names=["method", "alpha"])
        parts.append(pd.concat({s: df}, names=["symbol"]))
    return pd.concat(parts)


def pooled_dm(loss: pd.DataFrame, methods: Sequence[str], alphas: Sequence[float] = ALPHAS) -> pd.DataFrame:
    """Pooled Diebold-Mariano (Newey-West and EWC) from a (symbol, date) x (method, alpha) loss panel.

    Same construction as ``backtest.dm_table``: the test runs on the cross-sectional mean, over the
    symbols present that day, of the daily loss differences. ``mean_diff`` = loss(a) - loss(b).
    """
    rows = []
    for a in alphas:
        wide = {m: loss[(m, a)].unstack("symbol") for m in methods}
        for i, ma in enumerate(methods):
            for mb in methods[i + 1:]:
                avg = (wide[ma] - wide[mb]).mean(axis=1).dropna().sort_index().astype(float)
                zero = pd.Series(0.0, index=avg.index)
                mean, stat, p = bt.diebold_mariano(avg, zero)
                _, e_stat, e_p = bt.ewc_test(avg, zero)
                rows.append({"alpha": a, "method_a": ma, "method_b": mb, "n": len(avg), "mean_diff": mean,
                             "dm_stat": stat, "dm_p": p, "ewc_stat": e_stat, "ewc_p": e_p})
    out = pd.DataFrame(rows)
    out["dm_p_holm"] = holm(out["dm_p"].to_numpy())
    out["ewc_p_holm"] = holm(out["ewc_p"].to_numpy())
    return out


def yearly_pinball_wins(pin: pd.DataFrame, method: str, reference: str, alpha: float) -> tuple[int, int]:
    """Number of calendar years in which ``method`` has the lower pooled mean pinball than ``reference``."""
    g = pin[[(method, alpha), (reference, alpha)]].groupby(dates_of(pin).year).mean()
    g = g[g.index >= 1984]
    return int((g[(method, alpha)] < g[(reference, alpha)]).sum()), len(g)


def share_of_difference(pin: pd.DataFrame, method: str, reference: str, alpha: float,
                        start: str, end: str) -> float:
    """Share of the total mean pinball difference (method - reference) that comes from [start, end]."""
    d = (pin[(method, alpha)] - pin[(reference, alpha)]).astype(float)
    dates = dates_of(pin)
    inside = (dates >= start) & (dates <= end)
    return float(d[inside].sum() / d.sum())


def negative_var_counts(var: pd.DataFrame, methods: Sequence[str], alphas: Sequence[float] = ALPHAS) -> pd.DataFrame:
    """Days with a negative VaR at any alpha, and (day, alpha) entries, per method."""
    rows = []
    for m in methods:
        neg = pd.DataFrame({a: var[(m, a)] < 0 for a in alphas})
        rows.append({"method": m, "days": int(neg.any(axis=1).sum()), "entries": int(neg.to_numpy().sum())})
    return pd.DataFrame(rows).set_index("method")


def seed_sign_flips(seed_table: pd.DataFrame, reference: str = "historical") -> pd.DataFrame:
    """For each (symbol, alpha): in how many of the four CNN seeds the CNN has the lower pinball than reference."""
    t = seed_table.pivot_table(index=["symbol", "alpha"], columns="method", values="pinball")
    wins = sum((t[f"qcnn_s{k}"] < t[reference]).astype(int) for k in range(4))
    return wins.rename("seeds_better").reset_index()


# ---------------------------------------------------------------------------------------------
# Detached lower pieces of the KDE region (the HDI hypothesis)
# ---------------------------------------------------------------------------------------------


def detached_lower_flags(returns: pd.Series, alphas: Sequence[float] = ALPHAS, window: int = config.WINDOW,
                         batch: int = 64) -> pd.DataFrame:
    """For each forecast day: does the KDE region of mass ``1 - 2 alpha`` have a lower piece
    detached from the main body?

    The window is the ``window`` returns before the day, the density the Gaussian KDE of
    ``KDEHDI`` (Silverman bandwidth). The main body is the piece that holds the window median; the
    lowest piece is detached if the region leaves a gap between its first point and the median.
    Returns a boolean frame indexed by forecast date, one column per alpha.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    r = returns.to_numpy()
    wins = sliding_window_view(r, window)[: len(r) - window]
    return pd.DataFrame(detached_flags_of_windows(wins, alphas, batch), index=returns.index[window:])


def detached_flags_of_windows(wins: np.ndarray, alphas: Sequence[float] = ALPHAS, batch: int = 64) -> dict[float, np.ndarray]:
    """The detached-lower-piece flag of each row of ``wins`` (one window per row), per alpha."""
    from tailrisk.methods.hdi import KDEHDI, _levels, _mass_curve

    model = KDEHDI()
    out = {a: np.zeros(len(wins), dtype=bool) for a in alphas}
    for s in range(0, len(wins), batch):
        w = wins[s:s + batch]
        d = model._density(w)
        curve = _mass_curve(d["dx"], d["f"])
        med = np.median(w, axis=1)
        idx = np.arange(d["f"].shape[1])[None, :]
        i_med = np.floor((med - d["x0"]) / d["dx"]).astype(int)[:, None]
        for a in alphas:
            c = _levels(curve, 1.0 - 2.0 * a)[:, None]
            above = d["f"] >= c
            first = np.argmax(above, axis=1)[:, None]
            out[a][s:s + batch] = ((~above) & (idx > first) & (idx < i_med)).any(axis=1)
    return out


def detached_null(rng: np.random.Generator, n_windows: int = 3000, window: int = config.WINDOW,
                  alphas: Sequence[float] = ALPHAS) -> pd.DataFrame:
    """Share of i.i.d. unimodal windows that raise the flag: normal and Student-t laws (rows) x alpha."""
    laws = {"normal": lambda: rng.standard_normal((n_windows, window))}
    for nu in (5, 4, 3):
        laws[f"t{nu}"] = (lambda nu=nu: rng.standard_t(nu, (n_windows, window)))
    return pd.DataFrame({law: {a: float(v.mean()) for a, v in detached_flags_of_windows(draw(), alphas).items()}
                         for law, draw in laws.items()}).T


def flag_runs(flags: pd.Series) -> np.ndarray:
    """Lengths of the runs of consecutive True days, per symbol (``flags`` indexed by (symbol, date))."""
    out = []
    for _, g in flags.groupby(level="symbol"):
        a = np.r_[False, g.to_numpy(dtype=bool), False].astype(int)
        edges = np.flatnonzero(np.diff(a))
        out.extend((edges[1::2] - edges[0::2]).tolist())
    return np.asarray(out)


def run_structure(flags: pd.Series, long: int = 250) -> dict:
    runs = flag_runs(flags)
    return {"n_runs": int(len(runs)), "median_len": float(np.median(runs)), "share_short": float((runs <= 5).mean()),
            "n_long": int((runs > long).sum()), "share_days_long": float(runs[runs > long].sum() / runs.sum()),
            "n_days": int(runs.sum())}


def switch_jumps(var_a: pd.Series, var_b: pd.Series, flags: pd.Series) -> dict:
    """Day-to-day relative change of the HDI bound ``var_a`` on days when the flag switches, against the
    99th percentile of the daily change of the control ``var_b`` (same index (symbol, date))."""
    f = flags.reindex(var_a.index).astype(bool)
    prev_f = f.groupby(level="symbol").shift(1)
    switch = (f != prev_f) & prev_f.notna()
    jump = (var_a / var_a.groupby(level="symbol").shift(1) - 1).abs()[switch]
    ctrl = (var_b / var_b.groupby(level="symbol").shift(1) - 1).abs()
    return {"n": int(switch.sum()), "median": float(jump.median()), "p90": float(jump.quantile(0.9)),
            "control_p99": float(ctrl.quantile(0.99))}


def period_regime_split(pin: pd.DataFrame, regimes: pd.Series, method: str, ref: str, alpha: float,
                        period: tuple[str, str]) -> dict:
    """Share of the total pinball difference (method - ref, summed over symbol-days) that falls in each
    (inside / outside ``period``) x (calm, middle, turbulent) cell."""
    x = (pin[(method, alpha)] - pin[(ref, alpha)]).astype(float)
    dates = x.index.get_level_values("date")
    inside = (dates >= pd.Timestamp(period[0])) & (dates <= pd.Timestamp(period[1]))
    reg = regimes.reindex(dates).to_numpy()
    tot = x.sum()
    return {(where, g): float(x[(inside if where == "in" else ~inside) & (reg == g)].sum() / tot)
            for where in ("in", "out") for g in ("calm", "middle", "turbulent")}


def detached_split(panel: Mapping[str, pd.DataFrame], flags: pd.DataFrame, alphas: Sequence[float] = ALPHAS,
                   a_method: str = "hdi_kde", b_method: str = "kde_quantile") -> pd.DataFrame:
    """Violation rates and pinball loss of two methods on days with and without a detached lower piece.

    ``flags``: (symbol, date) x alpha booleans. ``pinball_diff_1e5`` is loss(a) - loss(b) in units of 1e-5.
    """
    rows = []
    for a in alphas:
        flag = flags[a].reindex(panel["viol"].index)
        for name, mask in (("detached", flag.to_numpy(dtype=bool)), ("none", ~flag.to_numpy(dtype=bool))):
            va, vb = panel["viol"][(a_method, a)][mask], panel["viol"][(b_method, a)][mask]
            pa, pb = panel["pin"][(a_method, a)][mask], panel["pin"][(b_method, a)][mask]
            ra, rb = panel["var"][(a_method, a)][mask], panel["var"][(b_method, a)][mask]
            rows.append({"alpha": a, "days": name, "n": int(mask.sum()), "share": float(mask.mean()),
                         "rate_a": float(va.mean()), "rate_b": float(vb.mean()),
                         "pinball_a": float(pa.mean()), "pinball_b": float(pb.mean()),
                         "pinball_diff_1e5": 1e5 * float(pa.mean() - pb.mean()),
                         "var_ratio": float((ra / rb).mean()),
                         "sym_share": float(pd.Series(mask, index=panel["viol"].index).groupby(level="symbol").mean().median())})
    return pd.DataFrame(rows)


def detached_contribution_test(panel: Mapping[str, pd.DataFrame], flags: pd.DataFrame, alpha: float,
                               a_method: str = "hdi_kde", b_method: str = "kde_quantile") -> dict:
    """DM test (Newey-West and EWC) on the part of the pinball difference that falls on flagged days.

    Per symbol-day the difference ``L_a - L_b`` is kept on days with a detached lower piece and set to
    zero elsewhere. The pooled series is its cross-sectional mean per date. Under the null that the HDI
    construction adds nothing on those days, its mean is zero; ``mean`` is the contribution to the
    overall mean difference.
    """
    flag = flags[alpha].reindex(panel["pin"].index).to_numpy(dtype=bool)
    d = (panel["pin"][(a_method, alpha)] - panel["pin"][(b_method, alpha)]).astype(float) * flag
    avg = d.unstack("symbol").mean(axis=1).dropna().sort_index()
    zero = pd.Series(0.0, index=avg.index)
    mean, stat, p = bt.diebold_mariano(avg, zero)
    _, e_stat, e_p = bt.ewc_test(avg, zero)
    return {"alpha": alpha, "mean": mean, "dm_stat": stat, "dm_p": p, "ewc_stat": e_stat, "ewc_p": e_p}
