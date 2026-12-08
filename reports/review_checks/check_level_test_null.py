"""How good is the "exact" Poisson-binomial level test when p_t is data-driven (depends on past violations)?

Self-referential null: tomorrow's return is drawn from the model's own predictive distribution, so
P(I_t = 1 | F_{t-1}) = level_t holds EXACTLY, while level_t depends on the past window, which contains
the past violations. This is the martingale null the docs describe; the Poisson-binomial p-value treats
the realised level_t as fixed numbers.

- EmpiricalHDI: predictive = empirical law of the window, r_t = a uniformly drawn window point. Then
  P(r_t < bound) = (# window points < bound) / n = level_t exactly (ties included).
- KDEHDI: predictive = the Gaussian KDE of the window, r_t = window point + h * N(0, 1). Then
  P(r_t < bound) = KDE CDF at the bound = level_t (up to the grid error of the bound, not of the level).

For each replication: T forecast days, the project's level_coverage_test, and as a control the same
test on I*_t ~ Bernoulli(level_t) drawn independently given the realised path (where the PB law is exact).

Run: .venv\\Scripts\\python reports/review_checks/check_level_test_null.py
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ALPHAS = (0.01, 0.025, 0.05)


def one_rep(args):
    kind, seed, T, n = args
    from tailrisk.backtest import level_coverage_test
    from tailrisk.methods.hdi import KDEHDI, sample_hdi

    rng = np.random.default_rng(seed)
    win = list(rng.standard_t(3, n) * 0.01)  # oldest first
    s = np.sort(np.array(win))
    I = np.zeros((T, 3), dtype=int)
    Ictrl = np.zeros((T, 3), dtype=int)
    P = np.zeros((T, 3))
    kde = KDEHDI()
    for t in range(T):
        if kind == "emp":
            starts = sample_hdi(s[None, :], ALPHAS, nested=True)
            lows = np.array([s[starts[a][0]] for a in ALPHAS])
            p = np.array([(s < lo).sum() / n for lo in lows])
            r = win[rng.integers(n)]
        else:
            arr = np.array(win)
            pred = kde.predict(kde.fit(arr, rng), arr, ALPHAS)
            lows = np.array([-pred[("var", a)] for a in ALPHAS])
            p = np.array([pred[("level", a)] for a in ALPHAS])
            h = kde._density(arr[None, :])["h"][0]
            r = win[rng.integers(n)] + h * rng.standard_normal()
        I[t] = r < lows
        P[t] = p
        Ictrl[t] = rng.random(3) < p
        old = win.pop(0)
        win.append(r)
        if kind == "emp":
            s = np.delete(s, np.searchsorted(s, old))
            s = np.insert(s, np.searchsorted(s, r), r)
    out = []
    for j in range(3):
        a = level_coverage_test(I[:, j], P[:, j])
        c = level_coverage_test(Ictrl[:, j], P[:, j])
        out.append((a["level_p"], a["level_z"], c["level_p"], c["level_z"], P[:, j].mean(), P[:, j].std(),
                    I[:, j].mean()))
    return out


def summarize(kind, res):
    res = np.array(res)  # reps x 3 x 7
    print(f"  {kind}: {res.shape[0]} replications")
    print("   alpha | mean level | sd of level_t | rate | reject@5% self-ref | reject@5% control | "
          "reject@1% self-ref | control | sd(z) self-ref | sd(z) control | KS p (self-ref p-values ~ U?)")
    from scipy import stats
    for j, a in enumerate(ALPHAS):
        p_s, z_s, p_c, z_c, lm, ls, rate = (res[:, j, k] for k in range(7))
        print(f"   {a:5} | {lm.mean():.4f} | {ls.mean():.4f} | {rate.mean():.4f} | {np.mean(p_s < 0.05):.3f} | "
              f"{np.mean(p_c < 0.05):.3f} | {np.mean(p_s < 0.01):.3f} | {np.mean(p_c < 0.01):.3f} | "
              f"{z_s.std():.3f} | {z_c.std():.3f} | {stats.kstest(p_s, 'uniform').pvalue:.3f}")


if __name__ == "__main__":
    t0 = time.time()
    reps_emp, T_emp = int(sys.argv[1]) if len(sys.argv) > 1 else 300, 9000
    reps_kde, T_kde = int(sys.argv[2]) if len(sys.argv) > 2 else 60, 4000
    with ProcessPoolExecutor(6) as pool:
        emp = list(pool.map(one_rep, [("emp", 1000 + i, T_emp, 1000) for i in range(reps_emp)]))
        print(f"EmpiricalHDI self-referential null, T={T_emp}, n=1000 ({time.time() - t0:.0f}s)")
        summarize("emp", emp)
        kde = list(pool.map(one_rep, [("kde", 5000 + i, T_kde, 1000) for i in range(reps_kde)]))
        print(f"KDEHDI self-referential null, T={T_kde}, n=1000 ({time.time() - t0:.0f}s)")
        summarize("kde", kde)
