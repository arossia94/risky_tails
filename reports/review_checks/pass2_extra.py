"""Pass 2, part C: raw data around the two extreme returns, the 2022 IBM HDI episode, crash-onset regimes,
and the regime x period decomposition of qcnn's pinball edge. Output: out/pass2_extra.txt."""
from __future__ import annotations
import numpy as np, pandas as pd
from _common import RAW, FC, OUT, SYMBOLS, START, END, WINDOW
import sys
sys.path.insert(0, str(OUT.parents[2] / "src"))
from tailrisk.methods.hdi import kde_hdr  # the method's own region, only to describe the 2022 windows

out = open(OUT / "pass2_extra.txt", "w", encoding="utf8")
def p(*a):
    print(*a, file=out); print(*a, flush=True)

def raw(sym):
    df = pd.read_parquet(RAW / sym / f"{sym}.days.valid.parquet")
    df.index = pd.to_datetime(df["time"], unit="s").dt.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()

def rets(sym):
    df = raw(sym)
    stale = (df["volume"] == 0) & (df["close"] == df["close"].shift(1))
    return np.log(df.loc[~stale, "close"]).diff().dropna().loc[START:END]

p("== 1. raw rows around the extreme returns")
for s, d0, d1 in (("IBM", "2026-07-07", "2026-07-24"), ("SAP.DE", "1999-12-20", "2000-01-14")):
    # no price levels are written (the repository does not redistribute raw prices): only log returns,
    # the open-to-previous-close gap and volume relative to its median over the 60 days before d0
    full = raw(s)
    v = full["volume"]
    base = v.loc[:d0].tail(60).median()
    df = full.loc[d0:d1, ["open", "close", "volume"]].copy()
    df["logret"] = np.log(full["close"]).diff().loc[d0:d1]
    df["gap_open"] = np.log(full["open"] / full["close"].shift(1)).loc[d0:d1]
    df["vol_rel"] = df["volume"] / base
    p(s); p(df[["logret", "gap_open", "vol_rel"]].round(4).to_string())
    p(f"  volume after {d1} (60-day median) relative to before {d0}: {v.loc[d1:].head(60).median() / base:.2f}")

p("\n== 2. IBM 2022: hdi_kde vs kde_quantile 1% VaR around the episode, and the region pieces")
r = rets("IBM")
h = pd.read_parquet(FC / "IBM" / "hdi_kde.parquet")["var_0.01"]
k = pd.read_parquet(FC / "IBM" / "kde_quantile.parquet")["var_0.01"]
for d in ["2022-01-21", "2022-01-24", "2022-01-25", "2022-01-26", "2022-01-27", "2022-03-01", "2022-04-04", "2022-04-05", "2022-04-06", "2022-04-07", "2022-04-08"]:
    d = pd.Timestamp(d)
    i = r.index.get_loc(d)
    w = r.iloc[i - WINDOW:i].to_numpy()
    pieces, c = kde_hdr(w, 0.01)
    p(f"  {d.date()}: hdi_kde {100*h.loc[d]:.2f}%  kde_q {100*k.loc[d]:.2f}%  pieces {[(round(100*a,2), round(100*b,2)) for a,b in pieces[:3]]}")
big = h.loc["2022-01-01":"2022-12-31"]
big = big[big > 0.07].index
allspan = h.loc[big[0]:big[-1]]
p("  days in span not above 7%:", [(d.date(), round(100*v, 2)) for d, v in allspan.items() if v <= 0.07])

p("\n== 3. regime of crash onsets (own regime labels: terciles of trailing 60-day mean volatility over forecast dates)")
R = {s: rets(s) for s in SYMBOLS}
vol = pd.DataFrame({s: R[s].rolling(60).std().shift(1) for s in SYMBOLS}).mean(axis=1)
dates = pd.DatetimeIndex(sorted(set().union(*[set(R[s].index[WINDOW:]) for s in SYMBOLS])))
vv = vol.reindex(dates).dropna()
q1, q2 = vv.quantile([1/3, 2/3])
lab = pd.Series(np.where(vv <= q1, "calm", np.where(vv <= q2, "middle", "turbulent")), index=vv.index)
for d in ["1987-10-14", "1987-10-16", "1987-10-19", "1998-08-04", "1998-08-31", "2001-09-17", "2007-02-27", "2008-01-21",
          "2008-09-15", "2008-09-29", "2010-05-06", "2011-08-04", "2011-08-08", "2015-08-24", "2018-02-05", "2020-02-24",
          "2020-02-27", "2020-03-09", "2022-01-21"]:
    d = pd.Timestamp(d)
    p(f"  {d.date()}: {lab.get(d, 'n/a')}  (vol {vol.get(d, np.nan):.4f}; cuts {q1:.4f}, {q2:.4f})")
# largest cross-sectional mean losses: their regimes
L = pd.DataFrame({s: R[s] for s in SYMBOLS}).loc[dates].mean(axis=1)
worst = L.nsmallest(30)
p("  regimes of the 30 worst days of the equal-weighted universe:", lab.reindex(worst.index).value_counts().to_dict())

p("\n== 4. qcnn - historical pinball, by period x regime (sum in 1e-2 units, share of total)")
for a in (0.01, 0.05):
    rows = []
    for s in SYMBOLS:
        y = R[s].iloc[WINDOW:]
        for m in ("qcnn", "historical"):
            pass
        q = -pd.read_parquet(FC / s / "qcnn.parquet")[f"var_{a}"]
        hq = -pd.read_parquet(FC / s / "historical.parquet")[f"var_{a}"]
        lq = (a - (y < q)) * (y - q)
        lh = (a - (y < hq)) * (y - hq)
        rows.append(pd.DataFrame({"d": (lq - lh).to_numpy(), "date": y.index, "symbol": s}))
    D = pd.concat(rows)
    D["regime"] = lab.reindex(D["date"]).to_numpy()
    D["period"] = np.where((D.date >= "2007-01-01") & (D.date <= "2012-12-31"), "2007-12", "other")
    tot = D.d.sum()
    t = D.groupby(["period", "regime"]).d.sum().unstack() / tot
    p(f"  alpha {a}: total {tot:.4f}"); p((100 * t).round(0).to_string())
    sap = D[(D.symbol == "SAP.DE") & (D.period == "2007-12")].d.sum()
    p(f"  SAP.DE share of the 2007-12 sum: {sap / D[D.period=='2007-12'].d.sum():+.3f}")
    bys = D[D.period == "2007-12"].groupby("symbol").d.sum().sort_values()
    p("  2007-12 sum by symbol (most negative first):", ", ".join(f"{s} {v:+.4f}" for s, v in bys.head(6).items()))
out.close()
