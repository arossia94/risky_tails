"""Pass 2, part D: the reporter's new "detached lower piece" test.

1. Re-derive the flag on a random sample of symbol-days with an independent KDE/HDR on a fine grid,
   and compare with the cached flags (reports/forecasts/_cache/detached_lower.parquet).
2. Describe the flagged pieces: width and KDE mass of the detached lowest piece, and how many returns it holds.
3. Null rates of the same flag on i.i.d. Student-t windows (unimodal: no lower-tail mode by construction).
4. Day-to-day persistence of the flag and of the HDI-VaR jumps it produces.
Output: out/pass2_detached.txt."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy import stats
from _common import RAW, FC, OUT, SYMBOLS, START, END, WINDOW

ALPHAS = (0.01, 0.025, 0.05)
out = open(OUT / "pass2_detached.txt", "w", encoding="utf8")
def p(*a):
    print(*a, file=out); print(*a, flush=True)

def rets(sym):
    df = pd.read_parquet(RAW / sym / f"{sym}.days.valid.parquet")
    df.index = pd.to_datetime(df["time"], unit="s").dt.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    stale = (df["volume"] == 0) & (df["close"] == df["close"].shift(1))
    return np.log(df.loc[~stale, "close"]).diff().dropna().loc[START:END]

def silverman(x):
    s = x.std(ddof=1); iqr = np.subtract(*np.percentile(x, [75, 25]))
    return 0.9 * min(s, iqr / 1.349) * len(x) ** (-0.2)

def analyse(x, alphas=ALPHAS, G=8001):
    """Own exact-KDE HDR on a fine grid. Returns per alpha: flag, piece width, piece mass, points in piece."""
    h = silverman(x)
    g = np.linspace(x.min() - 6 * h, x.max() + 6 * h, G)
    dx = g[1] - g[0]
    f = np.zeros(G)
    for chunk in np.array_split(x, 10):
        f += np.exp(-0.5 * ((g[:, None] - chunk[None, :]) / h) ** 2).sum(axis=1)
    f /= len(x) * h * np.sqrt(2 * np.pi)
    order = np.sort(f)[::-1]
    cm = np.cumsum(order) * dx
    med = np.median(x)
    res = {}
    for a in alphas:
        c = order[np.searchsorted(cm, 1 - 2 * a)]
        above = f >= c
        first = np.argmax(above)
        imed = np.searchsorted(g, med)
        gap = (~above[first:imed]).any()
        # lowest piece
        end = first + np.argmax(~above[first:]) if (~above[first:]).any() else G
        lo, hi = g[first], g[end - 1]
        mass = float(np.sum(f[first:end]) * dx)
        npts = int(((x >= lo - 0.5 * h) & (x <= hi + 0.5 * h)).sum())
        res[a] = dict(flag=bool(gap), lo=lo, width=hi - lo, mass=mass, npts=npts, h=h)
    return res

flags = pd.read_parquet(OUT.parents[1] / "forecasts" / "_cache" / "detached_lower.parquet")
flags.columns = [float(c) for c in flags.columns]
R = {s: rets(s) for s in SYMBOLS}

p("== 1. cached flag vs own HDR on a random sample (stratified: 400 flagged at 1%, 400 not, 200 flagged at 2.5%)")
rng = np.random.default_rng(1)
f1 = flags[flags[0.01]].index; f0 = flags[~flags[0.01]].index; f2 = flags[flags[0.025]].index
sample = list(f1[rng.choice(len(f1), 400, replace=False)]) + list(f0[rng.choice(len(f0), 400, replace=False)]) \
    + list(f2[rng.choice(len(f2), 200, replace=False)])
agree = {a: 0 for a in ALPHAS}; rows = []
for (s, d) in sample:
    r = R[s]; i = r.index.get_loc(d)
    res = analyse(r.iloc[i - WINDOW:i].to_numpy())
    for a in ALPHAS:
        agree[a] += int(res[a]["flag"] == bool(flags.loc[(s, d), a]))
    rows.append(dict(symbol=s, date=d, **{f"{k}_{a}": v for a in ALPHAS for k, v in res[a].items()}))
S = pd.DataFrame(rows)
p("agreement with cache:", {a: f"{agree[a]}/{len(sample)}" for a in ALPHAS})

p("\n== 2. the detached lowest piece on flagged days (own HDR)")
for a in (0.01, 0.025):
    t = S[S[f"flag_{a}"]]
    t = t.drop_duplicates(["symbol", "date"])
    p(f"alpha {a}: n={len(t)}; piece width in bandwidths: median {np.median(t[f'width_{a}']/t[f'h_{a}']):.2f}, "
      f"share < 0.25 h: {np.mean(t[f'width_{a}'] < 0.25*t[f'h_{a}']):.2f}; piece mass: median {np.median(t[f'mass_{a}']):.5f}, "
      f"90th pct {np.quantile(t[f'mass_{a}'], .9):.5f}, share of 2*alpha below the piece+piece: n/a; "
      f"returns within the piece +-h/2: median {np.median(t[f'npts_{a}']):.0f}, share <= 2: {np.mean(t[f'npts_{a}'] <= 2):.2f}")

p("\n== 3. null: the same flag on i.i.d. unimodal windows (n = 1000), own HDR")
for name, gen in (("t3", lambda: stats.t.rvs(3, size=1000, random_state=rng)),
                  ("t4", lambda: stats.t.rvs(4, size=1000, random_state=rng)),
                  ("t5", lambda: stats.t.rvs(5, size=1000, random_state=rng)),
                  ("normal", lambda: rng.standard_normal(1000))):
    fl = np.array([[analyse(gen(), G=4001)[a]["flag"] for a in ALPHAS] for _ in range(300)])
    p(f"  {name}: share flagged at 1/2.5/5%: " + " / ".join(f"{100*v:.1f}%" for v in fl.mean(axis=0)) + "  (300 windows)")
p("  real data (cache), all symbols: " + " / ".join(f"{100*flags[a].mean():.1f}%" for a in ALPHAS))
for s in ("IBM", "KO", "QQQ", "DBK.DE"):
    p(f"  {s}: " + " / ".join(f"{100*flags.loc[s][a].mean():.1f}%" for a in ALPHAS))

p("\n== 4. persistence: how often the 1% flag switches day to day, and the size of the VaR jumps on switches")
sw, runs, jumps = 0, [], []
for s in SYMBOLS:
    fs = flags.loc[s][0.01].to_numpy()
    sw += int((fs[1:] != fs[:-1]).sum())
    v = pd.read_parquet(FC / s / "hdi_kde.parquet")["var_0.01"].to_numpy()
    ch = np.flatnonzero(fs[1:] != fs[:-1]) + 1
    jumps += list(np.abs(v[ch] / v[ch - 1] - 1))
    # run lengths
    edges = np.flatnonzero(np.diff(np.r_[0, fs.astype(int), 0]))
    runs += list(np.diff(edges)[::2])
p(f"  switches: {sw} over {len(flags)} symbol-days; flagged runs: {len(runs)}, median length {np.median(runs):.0f} days, "
  f"share of runs <= 5 days {np.mean(np.array(runs) <= 5):.2f}")
p(f"  |VaR_t / VaR_t-1 - 1| on switch days: median {100*np.median(jumps):.1f}%, 90th pct {100*np.quantile(jumps, .9):.1f}%")
allj = []
for s in SYMBOLS:
    v = pd.read_parquet(FC / s / "kde_quantile.parquet")["var_0.01"].to_numpy()
    allj += list(np.abs(v[1:] / v[:-1] - 1))
p(f"  for comparison, kde_quantile daily |change|: median {100*np.median(allj):.2f}%, 99th pct {100*np.quantile(allj, .99):.1f}%")
out.close()
