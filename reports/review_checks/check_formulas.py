"""Independent recomputation of the formulas: VaR/ES closed forms, the t scale convention, the
historical quantile, the HDI region, Kupiec, Christoffersen, Wilson, FZ0, DM and the Poisson-binomial.

Run: .venv\\Scripts\\python reports/review_checks/check_formulas.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

sys.path.insert(0, str(Path(__file__).parent))
from _common import BT, my_returns, stored  # noqa: E402

from tailrisk import backtest as bt  # noqa: E402
from tailrisk.methods.hdi import KDEHDI, EmpiricalHDI, sample_hdi  # noqa: E402
from tailrisk.methods.parametric import Gaussian, StudentT  # noqa: E402

rng = np.random.default_rng(0)
print("1. Gaussian VaR/ES vs numerical integration")
mu, sig = 0.0004, 0.017
for a in (0.01, 0.025, 0.05):
    out = Gaussian().predict((mu, sig), None, (a,))
    q = stats.norm.ppf(a, mu, sig)
    es = integrate.quad(lambda x: x * stats.norm.pdf(x, mu, sig), -np.inf, q)[0] / a
    print(f"   a={a}: VaR {out[('var', a)]:.10f} vs {-q:.10f}; ES {out[('es', a)]:.10f} vs {-es:.10f}")

print("2. Student-t VaR/ES vs numerical integration, and scale vs std")
for nu in (2.05, 3.0, 5.0, 30.0):
    mu, s = 0.0003, 0.012
    for a in (0.01, 0.05):
        out = StudentT().predict((mu, s, nu), None, (a,))
        q = stats.t.ppf(a, nu, mu, s)
        es = integrate.quad(lambda x: x * stats.t.pdf(x, nu, mu, s), -np.inf, q, limit=200)[0] / a
        print(f"   nu={nu:5.2f} a={a}: VaR rel err {abs(out[('var', a)] + q) / abs(q):.1e}; "
              f"ES rel err {abs(out[('es', a)] + es) / abs(es):.1e}")
x = stats.t.rvs(4, size=200_000, random_state=1) * 0.01
m, sc, nu = StudentT().fit(x, rng)
print(f"   fit on t4 * 0.01: scale {sc:.5f} (true 0.01), nu {nu:.3f}; implied std {sc * np.sqrt(nu / (nu - 2)):.5f}"
      f" vs sample std {x.std():.5f}")

print("3. historical quantile = type 7 (position (n-1) alpha)")
w = np.sort(rng.standard_normal(1000))
for a in (0.01, 0.025, 0.05):
    h = (1000 - 1) * a
    lo = int(np.floor(h))
    q7 = w[lo] + (h - lo) * (w[lo + 1] - w[lo])
    print(f"   a={a}: position {h:.3f} -> between order stats {lo + 1} and {lo + 2} (1-based); "
          f"matches np.quantile: {np.isclose(q7, np.quantile(w, a))}")

print("4. Empirical HDI: brute force shortest interval vs sample_hdi (plain, single alpha)")
bad = 0
for _ in range(300):
    s = np.sort(rng.standard_t(3, 1000))
    for a in (0.01, 0.025, 0.05):
        k = int(np.ceil((1 - 2 * a) * 1000 - 1e-9))
        widths = [s[i + k - 1] - s[i] for i in range(1000 - k + 1)]
        i0 = int(np.argmin(widths))
        bad += i0 != sample_hdi(s[None, :], [a], nested=False)[a][0]
print(f"   mismatches: {bad} / 900; k = {[int(np.ceil((1 - 2 * a) * 1000 - 1e-9)) for a in (0.01, 0.025, 0.05)]}")

print("5. KDE HDR: mass of region and density equality at the ends, against an exact ungridded KDE")
xw = rng.standard_t(4, 1000) * 0.01
kde = KDEHDI()
d = kde._density(xw[None, :])
h = d["h"][0]
f_exact = lambda y: stats.norm.pdf((y - xw[:, None]) / h).mean(axis=0) / h  # noqa: E731
F_exact = lambda y: stats.norm.cdf((y - xw[:, None]) / h).mean(axis=0)  # noqa: E731
for a in (0.01, 0.025, 0.05):
    pieces, c = kde.region(xw, a)
    mass = sum(F_exact(np.array([hi]))[0] - F_exact(np.array([lo]))[0] for lo, hi in pieces)
    ends = [f_exact(np.array([e]))[0] / c - 1 for p in pieces for e in p]
    pred = kde.predict(kde.fit(xw, rng), xw, (a,))
    print(f"   a={a}: pieces {len(pieces)}, exact mass {mass:.6f} (target {1 - 2 * a}), "
          f"max |f(end)/c - 1| {max(map(abs, ends)):.1e}, var == -lowest end: "
          f"{np.isclose(pred[('var', a)], -pieces[0][0], rtol=1e-9)}, level {pred[('level', a)]:.5f} "
          f"== F(bound) {F_exact(np.array([pieces[0][0]]))[0]:.5f}")
# Independent HDR by brute force on a fine grid with the exact KDE
grid = np.linspace(xw.min() - 6 * h, xw.max() + 6 * h, 60001)
fg = f_exact(grid)
order = np.argsort(-fg)
cm = np.cumsum(fg[order]) * (grid[1] - grid[0])
for a in (0.01, 0.025, 0.05):
    j = np.searchsorted(cm, 1 - 2 * a)
    cthr = fg[order][j]
    low = grid[np.argmax(fg >= cthr)]
    pred = kde.predict(kde.fit(xw, rng), xw, (a,))
    print(f"   brute-force bound a={a}: {low:.6f} vs model {-pred[('var', a)]:.6f}")

print("6. Coverage tests on a stored row (IBM historical 1%) recomputed from scratch")
r = my_returns("IBM")
f = stored("IBM", "historical")
I = (r.reindex(f.index).to_numpy() < -f["var_0.01"].to_numpy()).astype(int)
n, x = len(I), int(I.sum())
p_hat = x / n
lr_uc = -2 * (x * np.log(0.01) + (n - x) * np.log(0.99) - x * np.log(p_hat) - (n - x) * np.log(1 - p_hat))
a_, b_ = I[:-1], I[1:]
n00, n01, n10, n11 = [int(((a_ == i) & (b_ == j)).sum()) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
p01, p11, p = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / (n00 + n01 + n10 + n11)
l0 = (n00 + n10) * np.log(1 - p) + (n01 + n11) * np.log(p)
l1 = n00 * np.log(1 - p01) + n01 * np.log(p01) + n10 * np.log(1 - p11) + n11 * np.log(p11)
lr_ind = -2 * (l0 - l1)
row = pd.read_csv(BT / "by_symbol.csv").query("symbol == 'IBM' and method == 'historical' and alpha == 0.01").iloc[0]
print(f"   kupiec {lr_uc:.6f} vs table {row.kupiec_lr:.6f}; ind {lr_ind:.6f} vs {row.ind_lr:.6f}; "
      f"cc p {stats.chi2.sf(lr_uc + lr_ind, 2):.3e} vs {row.cc_p:.3e}")
z = stats.norm.ppf(0.975)
wl = (p_hat + z * z / (2 * n) - z * np.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n))) / (1 + z * z / n)
print(f"   wilson low {wl:.6f} vs {row.rate_ci_low:.6f}")

print("7. FZ0 vs Patton-Ziegel-Chen (2019) eq.: L = -1/(a e) 1{y<=v}(v-y) + v/e + log(-e) - 1")
y = r.reindex(f.index).to_numpy()
v, e = -f["var_0.01"].to_numpy(), -f["es_0.01"].to_numpy()
fz = -1 / (0.01 * e) * (y <= v) * (v - y) + v / e + np.log(-e) - 1
print(f"   mean {fz.mean():.10f} vs table {row.fz0:.10f}")
# consistency: the true (VaR, ES) of a known law minimises expected FZ0
ys = stats.t.rvs(4, size=400_000, random_state=3) * 0.01
qv = stats.t.ppf(0.025, 4) * 0.01
ev = stats.t.expect(lambda u: u, args=(4,), scale=0.01, ub=qv) / 0.025


def efz(th):
    vv, ee = th
    if ee >= 0 or ee > vv:
        return 1e9
    return np.mean((ys <= vv) * (ys - vv) / (0.025 * ee) + vv / ee + np.log(-ee) - 1)


res = optimize.minimize(efz, [qv * 0.8, ev * 0.8], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-10})
print(f"   argmin of sample FZ0 on t4 draws: v {res.x[0]:.5f} (true {qv:.5f}), e {res.x[1]:.5f} (true {ev:.5f})")

print("8. DM on IBM historical vs gaussian 1% pinball, own Newey-West")
g = stored("IBM", "gaussian")


def pin(var, a):
    u = y + var
    return np.where(u < 0, (a - 1) * u, a * u)


dd = pin(f["var_0.01"].to_numpy(), 0.01) - pin(g["var_0.01"].to_numpy(), 0.01)
nn = len(dd)
L = int(np.floor(nn ** (1 / 3)))
uu = dd - dd.mean()
gam = [uu[k:] @ uu[:nn - k] / nn for k in range(L + 1)]
lrv = gam[0] + 2 * sum((1 - k / (L + 1)) * gam[k] for k in range(1, L + 1))
stat = dd.mean() / np.sqrt(lrv / nn)
dm = pd.read_csv(BT / "dm_pairwise.csv").query("symbol=='IBM' and alpha==0.01 and method_a=='gaussian' "
                                               "and method_b=='historical'").iloc[0]
print(f"   own stat (hist - gauss) {stat:.6f}; table (gauss - hist) {dm.dm_stat:.6f}; lags {L}")

print("9. Poisson-binomial pmf vs characteristic-function DFT, and p-value vs binomtest at constant p")
p = rng.uniform(0, 0.04, 3000)
pmf = bt.poisson_binomial_pmf(p)
kk = np.arange(len(p) + 1)
omega = 2 * np.pi * kk / (len(p) + 1)
phi = np.prod(1 - p[None, :] + p[None, :] * np.exp(1j * omega[:, None]), axis=1)
pmf2 = np.real(np.fft.fft(phi)) / (len(p) + 1)
print(f"   max |DP - DFT| = {np.max(np.abs(pmf - pmf2)):.1e}, sum {pmf.sum():.15f}")
for xx in (30, 50, 70):
    pc = np.full(5000, 0.01)
    mine = bt.poisson_binomial_two_sided_p(bt.poisson_binomial_pmf(pc), xx)
    print(f"   x={xx}, n=5000, p=1%: pb two-sided {mine:.6f} vs binomtest {stats.binomtest(xx, 5000, 0.01).pvalue:.6f}")
