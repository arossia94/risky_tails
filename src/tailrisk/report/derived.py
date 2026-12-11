"""Derived results shared by the report and the notebook (computed once, from the saved outputs)."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from tailrisk import backtest as bt
from tailrisk.engine import unflatten
from . import analysis as A
from .context import PERIODS, Context

ALPHAS = A.ALPHAS
CRISIS_BOUNDS = {"1987": ("1987-10-01", "1987-12-31")}


class Derived:
    """Lazy derived tables. ``ctx`` is a ``Context``; nothing here refits or reruns a backtest."""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.res = ctx.results
        self.methods = ctx.methods
        self.pooled = self.res.pooled.set_index(["method", "alpha"])
        self.by_symbol = self.res.by_symbol

    # ---- lookups ------------------------------------------------------------------------------
    def P(self, method: str, alpha: float, col: str):
        """Value of a pooled-table column."""
        return self.pooled.loc[(method, alpha), col]

    def dm(self, a: str, b: str, alpha: float, col: str, symbol: str = "POOLED"):
        return A.dm_row(self.res.dm, a, b, alpha, symbol)[col]

    # ---- tables ------------------------------------------------------------------------------
    @cached_property
    def pass_counts(self) -> pd.DataFrame:
        """Symbols (of 20) not rejected at 5% by Kupiec, by Christoffersen independence, and whose
        bootstrap interval contains alpha, per method and alpha."""
        b = self.by_symbol
        g = b.groupby(["method", "alpha"])
        return pd.DataFrame({"kupiec": g["kupiec_p"].apply(lambda s: int((s >= 0.05).sum())),
                             "ind": g["ind_p"].apply(lambda s: int((s >= 0.05).sum())),
                             "cc": g["cc_p"].apply(lambda s: int((s >= 0.05).sum())),
                             "boot": g["alpha_in_bb"].sum().astype(int),
                             "wilson": g["alpha_in_ci"].sum().astype(int),
                             "n": g.size()})

    @cached_property
    def pinball_rank(self) -> pd.DataFrame:
        """Mean rank (1 = lowest pinball) over symbols, and mean ratio to historical, per method and alpha."""
        rows = []
        for a in ALPHAS:
            pv = self.by_symbol[self.by_symbol["alpha"] == a].pivot(index="symbol", columns="method", values="pinball")
            pv = pv[self.methods]
            rank, ratio = pv.rank(axis=1), pv.div(pv["historical"], axis=0)
            for m in self.methods:
                rows.append({"method": m, "alpha": a, "mean_rank": rank[m].mean(), "mean_ratio": ratio[m].mean(),
                             "wins_vs_hist": int((pv[m] < pv["historical"]).sum())})
        return pd.DataFrame(rows).set_index(["method", "alpha"])

    @cached_property
    def pooled_dm_holm(self) -> pd.DataFrame:
        return A.pooled_dm_with_holm(self.res.dm)

    @cached_property
    def fz0_dm(self) -> pd.DataFrame:
        f = A.fz0_panel(self.ctx.returns, self.ctx.forecasts)
        return A.pooled_dm(f, A.ES_METHODS)

    @cached_property
    def regimes(self) -> pd.DataFrame:
        return A.regime_table(self.ctx.panel, self.ctx.regimes, self.methods)

    @cached_property
    def periods(self) -> pd.DataFrame:
        return A.period_pinball(self.ctx.panel, self.methods, "historical", PERIODS)

    @cached_property
    def gap_share(self) -> pd.DataFrame:
        return A.short_gap_share(self.ctx.panel["viol"], self.methods)

    @cached_property
    def gap_curves(self) -> dict[float, pd.DataFrame]:
        kmax = {0.01: 500, 0.025: 250, 0.05: 120}
        return {a: A.gap_curves(self.ctx.panel["viol"], self.methods, a, kmax[a]) for a in ALPHAS}

    @cached_property
    def year_ratios(self) -> dict[float, pd.DataFrame]:
        return {a: A.rate_ratio_by_year(self.ctx.panel["viol"], a) for a in ALPHAS}

    @cached_property
    def hdi_gaps(self) -> pd.DataFrame:
        return A.hdi_gaps(self.ctx.panel["var"])

    @cached_property
    def hdi_gap_summary(self) -> pd.DataFrame:
        return A.hdi_gap_summary(self.hdi_gaps).set_index(["pair", "alpha"])

    @cached_property
    def negative_var(self) -> pd.DataFrame:
        return A.negative_var_counts(self.ctx.panel["var"], self.methods)

    @cached_property
    def seed_pooled(self) -> pd.DataFrame:
        return A.seed_pooled(self.ctx.seed_table).set_index(["method", "alpha"])

    @cached_property
    def seed_flips(self) -> pd.DataFrame:
        return A.seed_sign_flips(self.ctx.seed_table)

    @cached_property
    def seed_pin(self) -> pd.DataFrame:
        """Pinball panel with the project run and the three extra seeds as ``qcnn_s0``..``qcnn_s3``."""
        from tailrisk import config
        root = Path(self.ctx.results.manifest and __file__).resolve().parents[3] / "reports"
        pin = self.ctx.panel["pin"]
        cols = {}
        for (m, a) in pin.columns:
            cols[(m, a)] = pin[(m, a)]
        for a in ALPHAS:
            cols[("qcnn_s0", a)] = pin[("qcnn", a)]
        parts = []
        for k in (1, 2, 3):
            seg = []
            for s in config.UNIVERSE:
                f = unflatten(pd.read_parquet(root / "seeds" / f"qcnn_seed+{k}" / "forecasts" / s / "qcnn.parquet"))
                seg.append(pd.concat({s: pd.DataFrame({(f"qcnn_s{k}", a): bt.pinball_loss(self.ctx.returns[s], f[("var", a)], a).astype("float32")
                                                      for a in ALPHAS})}, names=["symbol"]))
            parts.append(pd.concat(seg))
        out = pd.DataFrame(cols)
        for p in parts:
            out = out.join(p)
        out.columns = pd.MultiIndex.from_tuples(out.columns, names=["method", "alpha"])
        return out

    @cached_property
    def seed_dm(self) -> pd.DataFrame:
        """Pooled DM of every CNN seed against historical simulation and qcnn_w1000, Newey-West and EWC."""
        pin = self.seed_pin
        rows = []
        for k in range(4):
            q = f"qcnn_s{k}"
            for ref in ("historical", "kde_quantile", "qcnn_w1000"):
                for a in ALPHAS:
                    wide_q, wide_r = pin[(q, a)].unstack("symbol"), pin[(ref, a)].unstack("symbol")
                    avg = (wide_q - wide_r).mean(axis=1).dropna().astype(float)
                    zero = pd.Series(0.0, index=avg.index)
                    mean, stat, p = bt.diebold_mariano(avg, zero)
                    _, e_stat, e_p = bt.ewc_test(avg, zero)
                    rows.append({"seed": k, "ref": ref, "alpha": a, "mean_diff": mean, "dm_stat": stat, "dm_p": p,
                                 "ewc_stat": e_stat, "ewc_p": e_p})
        return pd.DataFrame(rows)

    # ---- convenience --------------------------------------------------------------------------
    def pass_total(self, method: str, col: str) -> int:
        return int(self.pass_counts.loc[method, col].sum())


def _flag_cache_key(returns) -> str:
    """Cache key of the flags: the returns themselves, the window and the code that computes the flag
    (the KDE-HDR method and the flag function), so a change to either invalidates the cache."""
    import hashlib
    import inspect

    from tailrisk import config
    from tailrisk.methods import hdi

    h = hashlib.sha256()
    for s in sorted(returns):
        h.update(s.encode())
        h.update(np.ascontiguousarray(returns[s].to_numpy(dtype="float64")).tobytes())
        h.update(str(returns[s].index[[0, -1]].tolist()).encode())
    h.update(str(config.WINDOW).encode())
    h.update(Path(hdi.__file__).read_bytes())
    h.update(inspect.getsource(A.detached_lower_flags).encode())
    h.update(inspect.getsource(A.detached_flags_of_windows).encode())
    return h.hexdigest()[:20]


def _detached_flags(self: Derived) -> pd.DataFrame:
    """Detached-lower-piece flags for every symbol-day, cached in reports/forecasts/_cache (gitignored)."""
    cache = Path(__file__).resolve().parents[3] / "reports" / "forecasts" / "_cache" / "detached_lower.parquet"
    key = _flag_cache_key(self.ctx.returns)
    if cache.exists():
        df = pd.read_parquet(cache)
        if df.attrs.get("key") == key or str(df.columns.name) == key:
            df.columns = [float(c) for c in df.columns]
            return df
    parts = []
    for s, r in self.ctx.returns.items():
        parts.append(pd.concat({s: A.detached_lower_flags(r)}, names=["symbol"]))
    df = pd.concat(parts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out.columns = [str(c) for c in out.columns]
    out.columns.name = key
    out.to_parquet(cache)
    return df


Derived.detached_flags = cached_property(_detached_flags)
Derived.detached_flags.__set_name__(Derived, "detached_flags")
Derived.detached_split = cached_property(
    lambda self: A.detached_split(self.ctx.panel, self.detached_flags))
Derived.detached_split.__set_name__(Derived, "detached_split")


Derived.detached_dm = cached_property(
    lambda self: pd.DataFrame([A.detached_contribution_test(self.ctx.panel, self.detached_flags, a)
                               for a in ALPHAS]).set_index("alpha"))
Derived.detached_dm.__set_name__(Derived, "detached_dm")
