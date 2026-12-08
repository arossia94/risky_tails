"""Sanity checks on the headline results: Kupiec pass counts, multiple testing, negative VaRs,
the qcnn pinball ranking and its DM significance, scale-free pinball, sub-period stability,
and a DM test on FZ0 (not in the project tables).

Run: .venv\\Scripts\\python reports/review_checks/check_results.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from _common import ALPHAS, BT, METHODS, SYMBOLS, my_returns, stored  # noqa: E402

pd.set_option("display.width", 200)
bs = pd.read_csv(BT / "by_symbol.csv")
po = pd.read_csv(BT / "pooled.csv")
dm = pd.read_csv(BT / "dm_pairwise.csv")


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


print("1. Kupiec / Christoffersen-ind / cc passes at the 5% level, out of 20 symbols")
t = bs.assign(kup=bs.kupiec_p > 0.05, ind=bs.ind_p > 0.05, cc=bs.cc_p > 0.05)
print(t.pivot_table(index="method", columns="alpha", values=["kup", "ind", "cc"], aggfunc="sum").to_string())
print(f"   Kupiec tests in by_symbol: {len(bs)}; rejections at 5%: {(bs.kupiec_p < 0.05).sum()}; "
      f"after Holm over all 420: {(holm(bs.kupiec_p) < 0.05).sum()}")
hk = bs[bs.method == "hdi_kde"]
print("   hdi_kde Kupiec p-values at 1%:", np.round(np.sort(hk[hk.alpha == 0.01].kupiec_p.to_numpy()), 3))
print("   hdi_kde rate/alpha at 1%: median", round(hk[hk.alpha == 0.01].rate_over_alpha.median(), 3),
      "min", round(hk[hk.alpha == 0.01].rate_over_alpha.min(), 3), "max", round(hk[hk.alpha == 0.01].rate_over_alpha.max(), 3))
# power: with n ~ 10,000 at 1%, what true rate passes half the time?
for n in (10814, 6000):
    for pr in (0.0110, 0.0120, 0.0130):
        x = np.arange(0, 600)
        from tailrisk.backtest import kupiec_pof
        acc = np.array([kupiec_pof(int(k), n, 0.01)[1] > 0.05 for k in x])
        print(f"   P(pass Kupiec at 1% | true rate {pr:.4f}, n={n}) = {stats.binom.pmf(x, n, pr)[acc].sum():.2f}")

print("\n2. Negative VaR (forecast quantile above zero), any method")
for m in METHODS:
    tot_days, tot_entries, per = 0, 0, {}
    for s in SYMBOLS:
        f = stored(s, m)
        v = f[[c for c in f.columns if c.startswith("var_")]]
        neg = (v < 0)
        nd = int(neg.any(axis=1).sum())
        if nd:
            per[s] = nd
        tot_days += nd
        tot_entries += int(neg.to_numpy().sum())
    print(f"   {m:14}: days {tot_days:3d}, (day, alpha) entries {tot_entries:3d}  {per}")
for m in ("qcnn", "qcnn_w1000"):
    lst = []
    for s in SYMBOLS:
        f = stored(s, m)
        neg = f[(f[[c for c in f.columns if c.startswith('var_')]] < 0).any(axis=1)]
        lst += [(s, str(d.date()), round(float(neg.loc[d, 'var_0.05']), 4)) for d in neg.index]
    print(f"   {m} negative days: {lst}")

print("\n3. Pooled pinball ranking and DM significance (POOLED rows of dm_pairwise.csv)")
print(po.pivot_table(index="method", columns="alpha", values="pinball").rank().astype(int).to_string())
P = dm[dm.symbol == "POOLED"].copy()
P["p_holm"] = holm(P.dm_p.to_numpy())
q = P[(P.method_a == "qcnn") | (P.method_b == "qcnn")].copy()
q["other"] = np.where(q.method_a == "qcnn", q.method_b, q.method_a)
q["qcnn_better"] = np.where(q.method_a == "qcnn", q.dm_stat < 0, q.dm_stat > 0)
q["z_qcnn_minus_other"] = np.where(q.method_a == "qcnn", q.dm_stat, -q.dm_stat)
print(q[["alpha", "other", "n", "z_qcnn_minus_other", "dm_p", "p_holm"]].round(4).to_string(index=False))
print(f"   pooled DM tests: {len(P)}; significant at 5%: {(P.dm_p < .05).sum()}; after Holm: {(P.p_holm < .05).sum()}")

print("\n4. Per-symbol DM: qcnn vs each method (count of symbols where qcnn is significantly better / worse at 5%)")
S = dm[dm.symbol != "POOLED"].copy()
S = S[(S.method_a == "qcnn") | (S.method_b == "qcnn")]
S["other"] = np.where(S.method_a == "qcnn", S.method_b, S.method_a)
S["z"] = np.where(S.method_a == "qcnn", S.dm_stat, -S.dm_stat)  # z>0: qcnn worse
print(S.assign(better=(S.z < 0) & (S.dm_p < .05), worse=(S.z > 0) & (S.dm_p < .05))
      .groupby(["alpha", "other"])[["better", "worse"]].sum().T.to_string())

print("\n5. Scale-free pinball: per-symbol pinball / historical pinball, averaged over symbols; and wins")
rel = bs.merge(bs[bs.method == "historical"][["symbol", "alpha", "pinball"]], on=["symbol", "alpha"],
               suffixes=("", "_h"))
rel["rel"] = rel.pinball / rel.pinball_h
print(rel.pivot_table(index="method", columns="alpha", values="rel", aggfunc="mean").round(4).to_string())
best = bs.loc[bs.groupby(["symbol", "alpha"]).pinball.idxmin()]
print("   symbols where each method has the lowest pinball:")
print(best.groupby(["alpha", "method"]).size().unstack(fill_value=0).to_string())

print("\n6. Sub-period stability of the qcnn pinball edge (pooled over symbols, loss difference x 1e5, "
      "negative = qcnn better)")
R = {s: my_returns(s) for s in SYMBOLS}


def pin(r, var, a):
    u = r + var
    return np.where(u < 0, (a - 1) * u, a * u)


periods = [("1984-1994", "1984", "1994"), ("1995-2006", "1995", "2006"), ("2007-2012", "2007", "2012"),
           ("2013-2019", "2013", "2019"), ("2020-2026", "2020", "2026")]
rows = []
for a in ALPHAS:
    for other in ("historical", "student_t", "hdi_kde", "qcnn_w1000"):
        d = []
        for s in SYMBOLS:
            fq, fo = stored(s, "qcnn"), stored(s, other)
            r = R[s].reindex(fq.index).to_numpy()
            d.append(pd.Series(pin(r, fq[f"var_{a:g}"].to_numpy(), a) - pin(r, fo[f"var_{a:g}"].to_numpy(), a),
                               index=fq.index))
        dd = pd.concat(d).sort_index()
        rows.append({"alpha": a, "vs": other, **{lab: round(1e5 * dd.loc[s0:s1].mean(), 2) for lab, s0, s1 in periods}})
print(pd.DataFrame(rows).to_string(index=False))

print("\n7. DM on FZ0 (not in the project tables): pooled cross-sectional mean of daily FZ0 differences")


def fz0(r, var, es, a):
    v, e = -var, -es
    with np.errstate(divide="ignore", invalid="ignore"):
        s_ = (r <= v) * (r - v) / (a * e) + v / e + np.log(-e) - 1
    return np.where(e < 0, s_, np.nan)


def dm_stat(d):
    d = d[~np.isnan(d)]
    n = len(d)
    L = int(np.floor(n ** (1 / 3)))
    u = d - d.mean()
    lrv = u @ u / n + 2 * sum((1 - k / (L + 1)) * (u[k:] @ u[:-k]) / n for k in range(1, L + 1))
    z = d.mean() / np.sqrt(lrv / n)
    return d.mean(), z, 2 * stats.norm.sf(abs(z))


es_methods = ["historical", "gaussian", "student_t", "hdi_empirical", "hdi_kde"]
nan_days = {}
for a in ALPHAS:
    L = {}
    for m in es_methods:
        parts = []
        for s in SYMBOLS:
            f = stored(s, m)
            r = R[s].reindex(f.index).to_numpy()
            x = fz0(r, f[f"var_{a:g}"].to_numpy(), f[f"es_{a:g}"].to_numpy(), a)
            nan_days[(m, a)] = nan_days.get((m, a), 0) + int(np.isnan(x).sum())
            parts.append(pd.Series(x, index=f.index, name=s))
        L[m] = pd.concat(parts, axis=1, sort=True)
    for i, ma in enumerate(es_methods):
        for mb in es_methods[i + 1:]:
            avg = (L[ma] - L[mb]).mean(axis=1).dropna().sort_index().to_numpy()
            md, z, p = dm_stat(avg)
            if p < 0.05:
                print(f"   alpha {a}: {ma} - {mb}: mean {md:+.5f}, z {z:+.2f}, p {p:.4f}")
print("   FZ0 NaN (ES <= 0) day counts:", {k: v for k, v in nan_days.items() if v})
