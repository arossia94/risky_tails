"""Alignment audit: does the forecast for day t use only r[:t], and is r_t scored against it?

Independent of the project's code paths where possible (own loader, own quantiles, own scoring).
Run: .venv\\Scripts\\python reports/review_checks/check_alignment.py
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from _common import ALPHAS, BT, METHODS, SYMBOLS, WINDOW, my_returns, stored  # noqa: E402

from tailrisk import run as trun  # noqa: E402
from tailrisk.engine import EngineConfig, RiskModel, forecast  # noqa: E402

t0 = time.time()
by_symbol = pd.read_csv(BT / "by_symbol.csv")

# A. loader equality -------------------------------------------------------------------------
print("A. own loader vs tailrisk.run.load_returns")
R = {}
for s in SYMBOLS:
    mine = my_returns(s)
    theirs = trun.load_returns([s])[s]
    assert mine.index.equals(theirs.index), s
    assert np.array_equal(mine.to_numpy(), theirs.to_numpy()), s
    R[s] = mine
print("   identical for all 20 symbols; n returns:", {s: len(r) for s, r in R.items()})

# B. index of every stored forecast ------------------------------------------------------------
print("B. stored forecast index == returns.index[1000:] for all 140 files")
for s in SYMBOLS:
    for m in METHODS:
        f = stored(s, m)
        assert f.index.equals(R[s].index[WINDOW:]), (s, m)
print("   ok")

# C. independent recomputation of historical and gaussian, aligned and shifted by one day ----------
print("C. recompute historical / gaussian VaR-ES from r[t-1000:t] (and from r[t-999:t+1] as a contrast)")
worst = {"historical": 0.0, "gaussian": 0.0}
worst_shift = {"historical": np.inf, "gaussian": np.inf}
for s in SYMBOLS:
    r = R[s].to_numpy()
    n = len(r)
    W = np.lib.stride_tricks.sliding_window_view(r, WINDOW)  # row i = r[i:i+W]
    aligned = W[: n - WINDOW]          # for day t = i + W: r[t-W:t]
    shifted = W[1: n - WINDOW + 1]     # r[t-W+1:t+1]  (includes r_t: lookahead)
    hs = stored(s, "historical")
    gs = stored(s, "gaussian")
    for a in ALPHAS:
        for win, store in ((aligned, True), (shifted, False)):
            q = np.quantile(win, a, axis=1)  # type 7
            es = np.array([w[w <= qq].mean() for w, qq in zip(win[:2000], q[:2000])])
            d_var = np.max(np.abs(-q - hs[f"var_{a:g}"].to_numpy()))
            d_es = np.max(np.abs(-es - hs[f"es_{a:g}"].to_numpy()[:2000]))
            mu, sd = win.mean(axis=1), win.std(axis=1, ddof=1)
            z = stats.norm.ppf(a)
            g_var = -(mu + sd * z)
            g_es = -(mu - sd * stats.norm.pdf(z) / a)
            d_g = max(np.max(np.abs(g_var - gs[f"var_{a:g}"].to_numpy())),
                      np.max(np.abs(g_es - gs[f"es_{a:g}"].to_numpy())))
            if store:
                worst["historical"] = max(worst["historical"], d_var, d_es)
                worst["gaussian"] = max(worst["gaussian"], d_g)
            else:
                worst_shift["historical"] = min(worst_shift["historical"], d_var)
                worst_shift["gaussian"] = min(worst_shift["gaussian"], d_g)
print("   max |stored - own| aligned:", worst)
print("   min over symbols of max |stored - own| if the window included r_t:", worst_shift)

# C2. Student-t: block structure and fit on r[t0-1000:t0] -------------------------------------------
print("C2. student_t: forecasts constant within 5-day blocks starting at the first forecast day")


def t_mle(x):
    def nll(th):
        mu, ls, nu = th
        return -stats.t.logpdf(x, nu, loc=mu, scale=np.exp(ls)).sum()
    med = np.median(x)
    th0 = [med, np.log(np.median(np.abs(x - med)) * 1.4826), 5.0]
    res = optimize.minimize(nll, th0, method="Nelder-Mead",
                            options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 20000, "maxfev": 40000})
    mu, ls, nu = res.x
    return mu, np.exp(ls), nu


for s in ["IBM", "DBK.DE"]:
    r = R[s].to_numpy()
    st = stored(s, "student_t")
    v = st["var_0.01"].to_numpy()
    blocks = np.arange(len(v)) // 5
    within = all(np.all(v[blocks == b] == v[blocks == b][0]) for b in range(0, blocks.max() + 1, 97))
    changes = np.flatnonzero(np.diff(v) != 0) + 1
    print(f"   {s}: constant within sampled blocks: {within}; all changes at multiples of 5: "
          f"{bool(np.all(changes % 5 == 0))}")
    for b in (0, 400, 1300):
        t = WINDOW + 5 * b
        mu, sc, nu = t_mle(r[t - WINDOW:t])
        own = -(mu + sc * stats.t.ppf(0.01, nu))
        mu2, sc2, nu2 = t_mle(r[t - WINDOW + 1:t + 1])
        own2 = -(mu2 + sc2 * stats.t.ppf(0.01, nu2))
        print(f"     block {b}: stored VaR1% {v[5 * b]:.7f}  own NM-MLE aligned {own:.7f} "
              f"(nu {nu:.3f})  with r_t {own2:.7f}")

# D. violations and pinball recomputed from stored forecasts, at lag 0 and +-1 ------------------------
print("D. violations / pinball recomputed vs by_symbol.csv (lag 0), and what lags -1/+1 would give")
mism = 0
lag_diff = []
for s in SYMBOLS:
    r = R[s]
    for m in METHODS:
        f = stored(s, m)
        for a in ALPHAS:
            var = f[f"var_{a:g}"]
            rr = r.reindex(var.index).to_numpy()
            v = rr < -var.to_numpy()
            u = rr + var.to_numpy()
            pin = np.mean(np.where(u < 0, (a - 1) * u, a * u))
            row = by_symbol[(by_symbol.symbol == s) & (by_symbol.method == m) & np.isclose(by_symbol.alpha, a)]
            assert len(row) == 1
            ok = int(v.sum()) == int(row.violations.iloc[0]) and np.isclose(pin, row.pinball.iloc[0], rtol=1e-12)
            mism += not ok
            # lagged: score r_t against VaR_{t-1} and VaR_{t+1}
            vm1 = (rr[1:] < -var.to_numpy()[:-1]).sum()
            vp1 = (rr[:-1] < -var.to_numpy()[1:]).sum()
            lag_diff.append((s, m, a, int(v.sum()), int(vm1), int(vp1)))
print(f"   rows mismatching by_symbol.csv: {mism} of {len(SYMBOLS) * len(METHODS) * 3}")
ld = pd.DataFrame(lag_diff, columns=["symbol", "method", "alpha", "lag0", "lag_minus1", "lag_plus1"])
print("   pooled violations at lag 0 / -1 / +1 (alpha 1%):")
print(ld[ld.alpha == 0.01].groupby("method")[["lag0", "lag_minus1", "lag_plus1"]].sum().to_string())


# E. spy model: what exactly does the engine hand to fit/predict (growing CNN window) ----------------
class Spy(RiskModel):
    name = "spy"
    measures = ("var",)
    refit_every = 250
    train_window = 2500
    lookback = 128

    def __init__(self, r):
        self.r = r
        self.log = []

    def fit(self, train, rng):
        end = self._locate(train)
        self.log.append(("fit", end, len(train)))
        return end

    def predict(self, params, recent, alphas):
        end = self._locate(recent)
        self.log.append(("predict", end, len(recent)))
        return {("var", a): 0.0 for a in alphas}

    def _locate(self, arr):
        # index one past the last element of arr within self.r, verified by content
        L = len(arr)
        for e in range(L, len(self.r) + 1):
            if self.r[e - 1] == arr[-1] and np.array_equal(self.r[e - L:e], arr):
                return e
        raise AssertionError("array not a contiguous slice")


print("E. spy model (train_window=2500, refit 250, lookback 128) on IBM")
r = R["IBM"].to_numpy()
spy = Spy(r)
cfg = EngineConfig(window=WINDOW, alphas=ALPHAS, seed=1)
forecast(spy, R["IBM"], cfg, "IBM")
fits = [(e, L) for k, e, L in spy.log if k == "fit"]
preds = [(e, L) for k, e, L in spy.log if k == "predict"]
days = np.arange(WINDOW, len(r))
assert [e for e, _ in preds] == list(days), "predict array must end at t-1 (exclusive end t)"
assert all(L == 128 for _, L in preds)
assert [e for e, _ in fits] == list(days[::250])
print("   fit lengths of the first 10 refits:", [L for _, L in fits[:10]], "... last:", fits[-1][1])
assert all(L == min(e, 2500) for e, L in fits)
print("   every fit array is r[max(0,t-2500):t]; every predict array is r[t-128:t]; refits at t=1000+250j")

# F. CNN: reproduce stored forecasts on a prefix, and a perturbation (no-lookahead) test --------------
print("F. qcnn / qcnn_w1000 re-run on KO prefix (1500 returns: refits with 1000 and 1250 days)")
from tailrisk.methods.qcnn import QuantileCNN, QuantileCNNW1000  # noqa: E402

ko = R["KO"]
cfg = EngineConfig(window=WINDOW, alphas=ALPHAS, seed=20261122)
for cls, name in ((QuantileCNN, "qcnn"), (QuantileCNNW1000, "qcnn_w1000")):
    t1 = time.time()
    out = forecast(cls(), ko.iloc[:1500], cfg, "KO")
    st = stored("KO", name).iloc[:500]
    same = all(np.array_equal(out[("var", a)].to_numpy(), st[f"var_{a:g}"].to_numpy()) for a in ALPHAS)
    print(f"   {name}: 500 rows bit-identical to stored: {same}  ({time.time() - t1:.0f}s)")
    if name == "qcnn":
        q_pref = out
    else:
        w_pref = out
same_first = np.array_equal(q_pref.to_numpy()[:250], w_pref.to_numpy()[:250])
diff_second = not np.array_equal(q_pref.to_numpy()[250:], w_pref.to_numpy()[250:])
print(f"   qcnn == qcnn_w1000 on the first block: {same_first}; differ on the second: {diff_second}")

print("   perturbation: r[1100] += 0.2 (KO prefix of 1250 returns)")
ko_p = ko.iloc[:1250].copy()
ko_p.iloc[1100] += 0.2
out_p = forecast(QuantileCNN(), ko_p, cfg, "KO")
a = out_p.to_numpy()
b = q_pref.to_numpy()[:250]
first_diff = np.flatnonzero(np.any(a != b, axis=1))
print(f"   first forecast row that changes: {first_diff[0]} -> day index {WINDOW + first_diff[0]} "
      f"(perturbed return index 1100; must be 1101)")
print(f"done in {time.time() - t0:.0f}s")
