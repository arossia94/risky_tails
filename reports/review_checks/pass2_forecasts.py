"""Pass 2 (claims check), part B: the report's numbers that are computed from the stored forecasts.

Own loader (raw parquet, forward-filled rows dropped by the documented rule), own violations, pinball,
FZ0, Newey-West, EWC and Holm. Does not import tailrisk.report. Output: out/pass2_forecasts.txt.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from _common import BT, FC, OUT, RAW, SYMBOLS, START, END, WINDOW

ROOT = BT.parents[1]
ALPHAS = (0.01, 0.025, 0.05)
M8 = ["historical", "gaussian", "student_t", "hdi_empirical", "hdi_kde", "kde_quantile", "qcnn", "qcnn_w1000"]
ES = M8[:6]
out = open(OUT / "pass2_forecasts.txt", "w", encoding="utf8")


def p(*a):
    print(*a, file=out)
    print(*a, flush=True)


def load_returns(sym):
    df = pd.read_parquet(RAW / sym / f"{sym}.days.valid.parquet")
    df.index = pd.to_datetime(df["time"], unit="s").dt.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    stale = (df["volume"] == 0) & (df["close"] == df["close"].shift(1))
    c = df.loc[~stale, "close"].dropna()
    return np.log(c).diff().dropna().loc[START:END]


def nw_var(d, lags):
    u = d - d.mean()
    n = len(u)
    v = u @ u / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return v


def dm_nw(d):
    d = np.asarray(d, float)
    n = len(d)
    L = int(np.floor(n ** (1 / 3)))
    st = d.mean() / np.sqrt(nw_var(d, L) / n)
    return d.mean(), st, 2 * stats.norm.sf(abs(st))


def dm_ewc(d, B=16):
    d = np.asarray(d, float)
    n = len(d)
    t = np.arange(1, n + 1)
    lam = np.array([np.sqrt(2 / n) * np.sum(np.cos(np.pi * j * (t - 0.5) / n) * (d - d.mean())) for j in range(1, B + 1)])
    st = np.sqrt(n) * d.mean() / np.sqrt(np.mean(lam ** 2))
    return d.mean(), st, 2 * stats.t.sf(abs(st), B)


def holm(pv):
    pv = np.asarray(pv, float)
    order = np.argsort(pv)
    m, run, adj = len(pv), 0.0, np.empty(len(pv))
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * pv[i]))
        adj[i] = run
    return adj


R = {s: load_returns(s) for s in SYMBOLS}
pooled = pd.read_csv(BT / "pooled.csv").set_index(["method", "alpha"])
dmcsv = pd.read_csv(BT / "dm_pairwise.csv")

# ---- panels -------------------------------------------------------------------------------------
V, L, VAR, FZ = {}, {}, {}, {}
for s in SYMBOLS:
    r = R[s]
    for m in M8:
        f = pd.read_parquet(FC / s / f"{m}.parquet")
        assert f.index.equals(r.index[WINDOW:]), (s, m)
        y = r.loc[f.index].to_numpy()
        for a in ALPHAS:
            var = f[f"var_{a}"].to_numpy()
            q = -var
            V.setdefault((m, a), []).append(pd.Series((y < q).astype(np.int8), index=pd.MultiIndex.from_product([[s], f.index])))
            L.setdefault((m, a), []).append(pd.Series((a - (y < q)) * (y - q), index=pd.MultiIndex.from_product([[s], f.index])))
            VAR.setdefault((m, a), []).append(pd.Series(var, index=pd.MultiIndex.from_product([[s], f.index])))
            if m in ES:
                v, e = q, -f[f"es_{a}"].to_numpy()
                fz = (y <= v) * (y - v) / (a * e) + v / e + np.log(-e) - 1
                FZ.setdefault((m, a), []).append(pd.Series(fz, index=pd.MultiIndex.from_product([[s], f.index])))
V = pd.DataFrame({k: pd.concat(v) for k, v in V.items()})
L = pd.DataFrame({k: pd.concat(v) for k, v in L.items()})
VAR = pd.DataFrame({k: pd.concat(v) for k, v in VAR.items()})
FZ = pd.DataFrame({k: pd.concat(v) for k, v in FZ.items()})
for P_ in (V, L, VAR, FZ):
    P_.index.names = ["symbol", "date"]
dates = V.index.get_level_values("date")
p("== 0. rebuild of pooled.csv from forecasts")
bad = 0
for m in M8:
    for a in ALPHAS:
        bad += int(V[(m, a)].sum() != pooled.loc[(m, a), "violations"])
        bad += int(abs(L[(m, a)].mean() - pooled.loc[(m, a), "pinball"]) > 1e-12)
        if m in ES:
            bad += int(abs(FZ[(m, a)].mean() - pooled.loc[(m, a), "fz0"]) > 1e-9)
p("mismatches against pooled.csv (violations, pinball, fz0):", bad, " rows:", len(V))

# ---- regimes --------------------------------------------------------------------------------------
p("\n== 1. regimes (own implementation)")
vol = pd.DataFrame({s: R[s].rolling(60).std().shift(1) for s in SYMBOLS}).mean(axis=1)
ud = pd.DatetimeIndex(dates.unique())
vv = vol.reindex(ud).dropna()
q1, q2 = vv.quantile([1 / 3, 2 / 3])
lab = pd.Series(np.where(vv <= q1, "calm", np.where(vv <= q2, "middle", "turbulent")), index=vv.index)
reg = lab.reindex(dates).to_numpy()
p("symbol-days per regime:", {g: int((reg == g).sum()) for g in ("calm", "middle", "turbulent")},
  " unlabeled:", int(pd.isna(reg).sum()))
p("dates per regime:", lab.value_counts().to_dict())
for g in ("calm", "turbulent"):
    mk = reg == g
    row = []
    for m in M8:
        row.append(m + " " + " ".join(f"{V[(m,a)][mk].mean()/a:.2f}" for a in ALPHAS))
    p(g, "| ".join(row))
p("qcnn/historical pinball ratio by regime, and the share of the total (symbol-day) pinball difference:")
for a in ALPHAS:
    d = (L[("qcnn", a)] - L[("historical", a)]).to_numpy()
    tot = d.sum()
    parts = []
    for g in ("calm", "middle", "turbulent"):
        mk = reg == g
        parts.append(f"{g}: ratio {L[('qcnn',a)][mk].mean()/L[('historical',a)][mk].mean():.3f}, "
                     f"diff {1e5*d[mk].mean():+.2f}e-5, share of total {d[mk].sum()/tot:+.0%}")
    p(f"  alpha {a}:", "; ".join(parts))
for day in ("1987-10-19", "1987-10-20", "2008-09-29", "2008-10-15", "2020-03-09", "2020-03-12", "2020-03-16", "2026-07-14"):
    p("  regime of", day, lab.get(pd.Timestamp(day), "n/a"))

# ---- periods ----------------------------------------------------------------------------------------
p("\n== 2. sub-periods: mean pinball minus historical (1e-5)")
PER = {"1984-94": ("1984-01-01", "1994-12-31"), "1995-2006": ("1995-01-01", "2006-12-31"),
       "2007-12": ("2007-01-01", "2012-12-31"), "2013-19": ("2013-01-01", "2019-12-31"), "2020-26": ("2020-01-01", "2026-12-31")}
for a in ALPHAS:
    for m in ("qcnn", "qcnn_w1000", "kde_quantile"):
        cells = []
        for name, (a0, a1) in PER.items():
            mk = (dates >= a0) & (dates <= a1)
            cells.append(f"{name} {1e5*(L[(m,a)][mk].mean()-L[('historical',a)][mk].mean()):+.2f}")
        p(f"  {a} {m:12s}", " | ".join(cells))
    d = (L[("qcnn", a)] - L[("historical", a)])
    mk = (dates >= "2007-01-01") & (dates <= "2012-12-31")
    p(f"  share of qcnn's total advantage in 2007-12 at {a}: {d[mk].sum()/d.sum():.3f}; before 1984: {int((dates < '1984-01-01').sum())} rows")
    mk2 = (dates >= "2008-01-01") & (dates <= "2009-12-31")
    p(f"  share in 2008-09 alone: {d[mk2].sum()/d.sum():.3f}")

# ---- years -----------------------------------------------------------------------------------------
p("\n== 3. calendar years")
yr = dates.year
for a in (0.01, 0.05):
    ratio = V.xs(a, axis=1, level=1).groupby(yr).mean() / a
    h = ratio["historical"]
    h84 = h[h.index >= 1984]
    p(f"alpha {a}: historical ratio>1 in {int((h84>1).sum())} of {len(h84)} years, <0.5 in {int((h84<0.5).sum())}; "
      f"max {h.max():.2f} in {h.idxmax()}; 1983 ratio {h.get(1983, np.nan):.2f} on {int((yr==1983).sum())} rows")
    p("   all methods >1 in 1987/2008/2020:", {y: bool((ratio.loc[y] > 1).all()) for y in (1987, 2008, 2020)})
    for y in range(2003, 2007):
        p(f"   {y}: methods with ratio < 1: {int((ratio.loc[y] < 1).sum())} of 8  ({', '.join(f'{x:.2f}' for x in ratio.loc[y])})")
for a in ALPHAS:
    for (m, ref) in (("qcnn", "historical"), ("hdi_kde", "kde_quantile")):
        g = L[[(m, a), (ref, a)]].groupby(yr).mean()
        g = g[g.index >= 1984]
        p(f"  years {m} < {ref} at {a}: {int((g[(m,a)] < g[(ref,a)]).sum())} of {len(g)}")

# ---- gaps -------------------------------------------------------------------------------------------
p("\n== 4. share of violations followed by another within 5 days")
for a in ALPHAS:
    row = []
    for m in M8:
        gaps = np.concatenate([np.diff(np.flatnonzero(V[(m, a)].xs(s, level="symbol").to_numpy())) for s in SYMBOLS])
        row.append(f"{m} {100*(gaps<=5).mean():.1f}")
    p(f"  {a}: iid {100*(1-(1-a)**5):.1f} |", " | ".join(row))

# ---- IBM paths and the 2022 spike ------------------------------------------------------------------
p("\n== 5. IBM paths at 1%")
ZW = {"1987 crash": ("1987-08-15", "1988-02-29"), "2008 crisis": ("2008-08-01", "2009-06-30"),
      "2020 pandemic": ("2020-01-15", "2020-07-31"), "2022 rate shock": ("2022-01-01", "2022-12-31")}
ibm_var = VAR.xs("IBM", level="symbol").xs(0.01, axis=1, level=1)
ibm_r = R["IBM"]
for k, (w0, w1) in ZW.items():
    v = ibm_var.loc[w0:w1]
    loss = -ibm_r.reindex(v.index)
    p(f"  {k}: historical breached {int((loss > v['historical']).sum())} of {len(v)}; mean VaR "
      + ", ".join(f"{m} {100*v[m].mean():.1f}%" for m in ("historical", "qcnn", "qcnn_w1000")))
v22 = ibm_var.loc["2022-01-01":"2022-12-31"]
big = v22.index[v22["hdi_kde"] > 0.07]
pos = np.searchsorted(v22.index, big)
p(f"  2022: hdi_kde > 7% on {len(big)} days, {big[0].date()} to {big[-1].date()}, contiguous: {bool(np.all(np.diff(pos)==1))}, "
  f"trading days in span {pos[-1]-pos[0]+1}; mean hdi {100*v22.loc[big,'hdi_kde'].mean():.2f}% vs kde_q {100*v22.loc[big,'kde_quantile'].mean():.2f}%")
ri = ibm_r.index
for d in (big[0], big[-1] + pd.tseries.offsets.BDay(0)):
    i = ri.get_loc(d)
    p(f"   forecast {d.date()}: window r[{i-WINDOW}:{i}] = {ri[i-WINDOW].date()}..{ri[i-1].date()}; "
      f"entered: {ri[i-1].date()} r={ibm_r.iloc[i-1]:+.4f}; left: {ri[i-WINDOW-1].date()} r={ibm_r.iloc[i-WINDOW-1]:+.4f}")
i_end = ri.get_loc(big[-1]) + 1
p(f"   first day after spike {ri[i_end].date()}: entered {ri[i_end-1].date()} r={ibm_r.iloc[i_end-1]:+.4f}; "
  f"left {ri[i_end-WINDOW-1].date()} r={ibm_r.iloc[i_end-WINDOW-1]:+.4f}; hdi_kde VaR {100*ibm_var.loc[ri[i_end],'hdi_kde']:.2f}%")
w = ibm_r.iloc[ri.get_loc(big[0]) - WINDOW: ri.get_loc(big[0])]
p("   10 lowest returns in the first spike window:", ", ".join(f"{d.date()} {x:+.3f}" for d, x in w.nsmallest(10).items()))

# ---- HDI gap ----------------------------------------------------------------------------------------
p("\n== 6. HDI-VaR vs matching quantile VaR (relative gap)")
for a in ALPHAS:
    for h, q in (("hdi_kde", "kde_quantile"), ("hdi_empirical", "historical")):
        g = VAR[(h, a)] / VAR[(q, a)] - 1
        p(f"  {a} {h}/{q}: mean |gap| {100*g.abs().mean():.1f}%, share HDI smaller {100*(g<0).mean():.1f}%, median {100*g.median():+.2f}%")

# ---- negative VaR -----------------------------------------------------------------------------------
p("\n== 7. negative VaR days")
for m in M8:
    neg = pd.DataFrame({a: VAR[(m, a)] < 0 for a in ALPHAS})
    p(f"  {m}: days {int(neg.any(axis=1).sum())}, entries {int(neg.to_numpy().sum())}")

# ---- FZ0 DM -------------------------------------------------------------------------------------------
p("\n== 8. pooled FZ0 DM (own NW and EWC), Holm over 45")
rows = []
for a in ALPHAS:
    wide = {m: FZ[(m, a)].unstack("symbol") for m in ES}
    for i, ma in enumerate(ES):
        for mb in ES[i + 1:]:
            d = (wide[ma] - wide[mb]).mean(axis=1).dropna().sort_index().to_numpy()
            _, s1, p1 = dm_nw(d)
            _, s2, p2 = dm_ewc(d)
            rows.append((a, ma, mb, d.mean(), p1, p2))
fz = pd.DataFrame(rows, columns=["alpha", "a", "b", "mean", "nw_p", "ewc_p"])
fz["nw_h"], fz["ewc_h"] = holm(fz.nw_p), holm(fz.ewc_p)
p(f"  pairs {len(fz)}: NW<.05 {int((fz.nw_p<.05).sum())}, NW Holm {int((fz.nw_h<.05).sum())}, "
  f"EWC<.05 {int((fz.ewc_p<.05).sum())}, EWC Holm {int((fz.ewc_h<.05).sum())}")
p(fz[fz.ewc_p < .05].to_string())
g = fz[(fz.a == "gaussian") | (fz.b == "gaussian")]
p("  Gaussian pairs: EWC p range", round(g.ewc_p.min(), 3), "-", round(g.ewc_p.max(), 3))

# ---- check the reporter's NW/EWC on pinball reproduce dm_pairwise -------------------------------------
p("\n== 9. own pooled pinball DM vs dm_pairwise.csv (3 pairs)")
for (ma, mb) in (("historical", "qcnn"), ("hdi_kde", "kde_quantile"), ("qcnn", "qcnn_w1000")):
    for a in ALPHAS:
        d = (L[(ma, a)].unstack("symbol") - L[(mb, a)].unstack("symbol")).mean(axis=1).dropna().sort_index().to_numpy()
        _, _, p1 = dm_nw(d)
        _, _, p2 = dm_ewc(d)
        r = dmcsv[(dmcsv.symbol == "POOLED") & (dmcsv.alpha == a) & (dmcsv.method_a == ma) & (dmcsv.method_b == mb)].iloc[0]
        p(f"  {ma}-{mb} {a}: NW {p1:.4f} (csv {r.dm_p:.4f}), EWC {p2:.4f} (csv {r.ewc_p:.4f})")

# ---- seeds ---------------------------------------------------------------------------------------------
p("\n== 10. seeds")
SL = {0: L[[("qcnn", a) for a in ALPHAS]].copy()}
SV = {0: V[[("qcnn", a) for a in ALPHAS]].copy()}
for k in (1, 2, 3):
    lv, vv_ = {}, {}
    for a in ALPHAS:
        ls, vs = [], []
        for s in SYMBOLS:
            f = pd.read_parquet(ROOT / "reports" / "seeds" / f"qcnn_seed+{k}" / "forecasts" / s / "qcnn.parquet")
            y = R[s].loc[f.index].to_numpy()
            q = -f[f"var_{a}"].to_numpy()
            idx = pd.MultiIndex.from_product([[s], f.index])
            ls.append(pd.Series((a - (y < q)) * (y - q), index=idx))
            vs.append(pd.Series((y < q).astype(int), index=idx))
        lv[("qcnn", a)], vv_[("qcnn", a)] = pd.concat(ls), pd.concat(vs)
    SL[k], SV[k] = pd.DataFrame(lv), pd.DataFrame(vv_)
    SL[k].index.names = SV[k].index.names = ["symbol", "date"]
for k in range(4):
    p(f"  seed {k}: rates " + " ".join(f"{100*SV[k][('qcnn',a)].mean():.2f}%" for a in ALPHAS)
      + " | pinball ratio " + " ".join(f"{SL[k][('qcnn',a)].mean()/L[('historical',a)].mean():.3f}" for a in ALPHAS))
for a in ALPHAS:
    rr = [SV[k][("qcnn", a)].mean() for k in range(4)]
    p(f"  rate spread at {a}: {100*(max(rr)-min(rr)):.3f} points")
cells = []
for s in SYMBOLS:
    for a in ALPHAS:
        h = L[("historical", a)].xs(s, level="symbol").mean()
        cells.append(sum(SL[k][("qcnn", a)].xs(s, level="symbol").mean() < h for k in range(4)))
cells = np.array(cells)
p(f"  cells {len(cells)}: all 4 better {int((cells==4).sum())}, none {int((cells==0).sum())}, mixed {int(((cells>0)&(cells<4)).sum())}")
for ref in ("historical", "kde_quantile", "qcnn_w1000"):
    for a in ALPHAS:
        nwp, ewp = [], []
        for k in range(4):
            d = (SL[k][("qcnn", a)].unstack("symbol") - L[(ref, a)].unstack("symbol")).mean(axis=1).dropna().sort_index().to_numpy()
            nwp.append(dm_nw(d)[2])
            ewp.append(dm_ewc(d)[2])
        p(f"  vs {ref} {a}: NW {min(nwp):.3f}-{max(nwp):.3f}  EWC {min(ewp):.3f}-{max(ewp):.3f}")

# ---- extremes --------------------------------------------------------------------------------------------
p("\n== 11. the IBM 2026-07-14 and SAP.DE 2000-01-03 returns in the scores")
for s, day in (("IBM", "2026-07-14"), ("SAP.DE", "2000-01-03")):
    d = pd.Timestamp(day)
    p(f"  {s} {day}: r = {R[s].loc[d]:+.4f}; scored: {(s, d) in V.index}")
    if (s, d) in V.index:
        for a in ALPHAS:
            p(f"    {a}: violations " + " ".join(f"{m}={int(V.loc[(s,d),(m,a)])}" for m in M8)
              + f"; pinball hist {L.loc[(s,d),('historical',a)]:.4f}, qcnn {L.loc[(s,d),('qcnn',a)]:.4f}, "
              f"share of pooled sum of (qcnn-hist): {(L.loc[(s,d),('qcnn',a)]-L.loc[(s,d),('historical',a)])/(L[('qcnn',a)]-L[('historical',a)]).sum():+.3f}")
    i = R[s].index.get_loc(d)
    p(f"    returns around it: " + ", ".join(f"{x.date()} {y:+.4f}" for x, y in R[s].iloc[i-3:i+4].items()))
    p(f"    days whose 1000-day window contains it: {R[s].index[min(i+1, len(R[s])-1)].date()} to "
      f"{R[s].index[min(i+WINDOW, len(R[s])-1)].date()}; 2500-day window until {R[s].index[min(i+2500, len(R[s])-1)].date()}")
out.close()
