"""Pass 2, part E: how robust are the pooled bootstrap exclusions of alpha (Table 2 stars, abstract)?

Own circular block bootstrap over dates (whole cross-sections resampled together), at the Politis-White
block of the table and at longer blocks; the docs show the automatic block under-covers (85-86%) when
regimes last more than a year. Output: out/pass2_bootstrap.txt."""
from __future__ import annotations
import numpy as np, pandas as pd
from _common import RAW, FC, OUT, BT, SYMBOLS, START, END, WINDOW

out = open(OUT / "pass2_bootstrap.txt", "w", encoding="utf8")
def p(*a):
    print(*a, file=out); print(*a, flush=True)

def rets(sym):
    df = pd.read_parquet(RAW / sym / f"{sym}.days.valid.parquet")
    df.index = pd.to_datetime(df["time"], unit="s").dt.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    stale = (df["volume"] == 0) & (df["close"] == df["close"].shift(1))
    return np.log(df.loc[~stale, "close"]).diff().dropna().loc[START:END]

def cbb(x, n, b, B=2000, seed=0):
    T = len(x); rng = np.random.default_rng(seed)
    cx = np.r_[0, np.r_[x, x[:b-1]].cumsum()]; cn = np.r_[0, np.r_[n, n[:b-1]].cumsum()]
    bx, bn = cx[b:b+T] - cx[:T], cn[b:b+T] - cn[:T]
    k = int(np.ceil(T / b)); st = rng.integers(0, T, size=(B, k))
    r = bx[st].sum(1) / bn[st].sum(1)
    return np.quantile(r, [0.025, 0.975])

pooled = pd.read_csv(BT / "pooled.csv").set_index(["method", "alpha"])
R = {s: rets(s) for s in SYMBOLS}
cells = [("gaussian", 0.01), ("hdi_empirical", 0.01), ("qcnn", 0.01), ("qcnn", 0.025), ("qcnn", 0.05),
         ("qcnn_w1000", 0.01), ("qcnn_w1000", 0.025), ("qcnn_w1000", 0.05), ("historical", 0.01), ("kde_quantile", 0.05)]
p("method alpha rate | table [lo,hi] block | own: block=table, 2x, 3x, 750 | widened-by-1.37 lower bound")
for m, a in cells:
    v = []
    for s in SYMBOLS:
        f = pd.read_parquet(FC / s / f"{m}.parquet")[f"var_{a}"]
        v.append((R[s].loc[f.index] < -f).astype(int).rename(s))
    V = pd.concat(v, axis=1).sort_index()
    x, n = V.sum(1).to_numpy(float), V.notna().sum(1).to_numpy(float)
    r = pooled.loc[(m, a)]
    b0 = int(r.bb_block)
    res = [cbb(x, n, b) for b in (b0, 2 * b0, 3 * b0, 750)]
    rate = x.sum() / n.sum()
    p(f"{m:13s} {a:<5} {100*rate:.2f} | [{100*r.rate_bb_low:.2f}, {100*r.rate_bb_high:.2f}] b={b0} | "
      + " ".join(f"[{100*lo:.2f}, {100*hi:.2f}]" for lo, hi in res)
      + f" | {100*(rate - 1.37*(rate - r.rate_bb_low)):.2f}")
out.close()
