"""Isolate why EmpiricalHDI's true violation chance exceeds its reported level on i.i.d. data
(docs/methods/hdi_bound.md section 7, "not isolated"), and why KDEHDI's is below.

For i.i.d. windows of n = 1000 from a known law F:
  level  = i / n              (points strictly below the bound s_i; 0-based start i)
  true   = F(s_i)             (the actual chance that the next draw violates)
Decomposition:  true - level = [E F(s_i) - E (i+1)/(n+1)]   selection effect of the argmin
                             + [E (i+1)/(n+1) - E i/n]       order-statistic offset (~ (1-p)/(n+1))
For a start index i fixed in advance, E F(s_(i)) = (i+1)/(n+1) exactly (0-based), so the first bracket
is zero for any data-independent rule; it is non-zero only because i is chosen from the same data.

Run: .venv\\Scripts\\python reports/review_checks/check_hdi_bias.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from tailrisk.methods.hdi import KDEHDI, sample_hdi

ALPHAS = (0.01, 0.025, 0.05)
n, reps = 1000, 6000
rng = np.random.default_rng(7)

for name, law in (("normal", stats.norm()), ("t3", stats.t(3))):
    X = law.rvs(size=(reps, n), random_state=rng)
    s = np.sort(X, axis=1)
    rows = np.arange(reps)
    nested = sample_hdi(s, ALPHAS, nested=True)
    print(f"\n{name}: {reps} i.i.d. windows of n={n}; values in percentage points")
    print("  alpha | rule            | level  | true   | E(i+1)/(n+1) | selection | offset | sd(i)")
    for a in ALPHAS:
        rules = {
            "nested (model)": nested[a],
            "plain ceil": sample_hdi(s, [a], nested=False)[a],
        }
        # arviz count floor(mn)+1: one more point -> shortest interval of k+1 points
        k = int(np.ceil((1 - 2 * a) * n - 1e-9))
        widths = s[:, k:] - s[:, : n - k]
        rules["plain arviz k+1"] = np.argmin(widths, axis=1)
        rules["fixed i = a n"] = np.full(reps, int(round(a * n)))
        for rname, i in rules.items():
            low = s[rows, i]
            level = i / n
            true = law.cdf(low)
            os_ = (i + 1) / (n + 1)
            print(f"  {a:5} | {rname:15} | {100 * level.mean():.3f} | {100 * true.mean():.3f} | "
                  f"{100 * os_.mean():.3f}        | {100 * (true.mean() - os_.mean()):+.3f}    | "
                  f"{100 * (os_.mean() - level.mean()):+.3f} | {i.std():.2f}")
        q7 = np.quantile(s, a, axis=1)
        print(f"  {a:5} | historical (t7) |   -    | {100 * law.cdf(q7).mean():.3f} |")

    # KDE: the level is the KDE CDF at the bound; the truth is F(bound)
    m = KDEHDI()
    sub = X[:1500]
    out = m.forecast_windows(sub, ALPHAS)
    for a in ALPHAS:
        low = -out[("var", a)]
        print(f"  {a:5} | KDEHDI          | {100 * out[('level', a)].mean():.3f} | {100 * law.cdf(low).mean():.3f} | "
              f"(1500 windows)")
    # KDE plain alpha-quantile (no HDR), to separate smoothing from the HDR construction
    h = m._density(sub)["h"]
    lo, hi = np.full(len(sub), -50.0), np.full(len(sub), 50.0)
    for a in ALPHAS:
        lo[:], hi[:] = -50.0, 50.0
        for _ in range(70):
            mid = (lo + hi) / 2
            cdf = stats.norm.cdf((mid[:, None] - sub) / h[:, None]).mean(axis=1)
            lo, hi = np.where(cdf < a, mid, lo), np.where(cdf < a, hi, mid)
        print(f"  {a:5} | KDE a-quantile  |  {100 * a:.3f} | {100 * law.cdf(lo).mean():.3f} | (same windows)")
