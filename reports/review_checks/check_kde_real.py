"""Is hdi_kde's good coverage due to the HDR (asymmetry / lower-tail modes) or just to KDE smoothing?

On the real data, compute the plain alpha-quantile of the SAME Gaussian KDE (same Silverman bandwidth,
same window), with no highest-density construction, and compare its violation rate and Kupiec result
with hdi_kde and historical simulation.

Run: .venv\\Scripts\\python reports/review_checks/check_kde_real.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).parent))
from _common import ALPHAS, OUT, SYMBOLS, WINDOW, my_returns, stored  # noqa: E402

from tailrisk.backtest import kupiec_pof  # noqa: E402
from tailrisk.methods.hdi import bandwidth  # noqa: E402


def kde_quantiles(windows, alphas, start):
    h = bandwidth(windows, "silverman")
    out = {}
    for a, q0 in zip(alphas, start):
        q = q0.copy()
        for _ in range(8):  # Newton on F_kde(q) = a
            z = (q[:, None] - windows) / h[:, None]
            F = ndtr(z).mean(axis=1)
            f = (np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)).mean(axis=1) / h
            q = q - (F - a) / f
        z = (q[:, None] - windows) / h[:, None]
        bad = ~(np.abs(ndtr(z).mean(axis=1) - a) < 1e-10)
        if bad.any():  # bisection fallback for rows where Newton did not converge
            wb, hb = windows[bad], h[bad]
            lo, hi = wb.min(axis=1) - 10 * hb, wb.max(axis=1) + 10 * hb
            for _ in range(100):
                mid = (lo + hi) / 2
                Fm = ndtr((mid[:, None] - wb) / hb[:, None]).mean(axis=1)
                lo, hi = np.where(Fm < a, mid, lo), np.where(Fm < a, hi, mid)
            q[bad] = (lo + hi) / 2
        out[a] = q
    return out


rows = []
for s in SYMBOLS:
    r = my_returns(s).to_numpy()
    n = len(r)
    W = np.lib.stride_tricks.sliding_window_view(r[:-1], WINDOW)
    hist = stored(s, "historical")
    kde = stored(s, "hdi_kde")
    rt = r[WINDOW:]
    qk = {a: np.empty(len(W)) for a in ALPHAS}
    for c in range(0, len(W), 400):
        blk = W[c:c + 400]
        start = [-hist[f"var_{a:g}"].to_numpy()[c:c + 400] for a in ALPHAS]
        res = kde_quantiles(blk, ALPHAS, start)
        for a in ALPHAS:
            qk[a][c:c + 400] = res[a]
    for a in ALPHAS:
        v_q = int((rt < qk[a]).sum())
        v_h = int((rt < -kde[f"var_{a:g}"].to_numpy()).sum())
        v_s = int((rt < -hist[f"var_{a:g}"].to_numpy()).sum())
        rows.append({"symbol": s, "alpha": a, "n": len(rt), "kde_quantile": v_q, "hdi_kde": v_h, "historical": v_s,
                     "p_kde_quantile": kupiec_pof(v_q, len(rt), a)[1], "p_hdi_kde": kupiec_pof(v_h, len(rt), a)[1],
                     "p_historical": kupiec_pof(v_s, len(rt), a)[1],
                     "mean_var_kq": float(-qk[a].mean()), "mean_var_hk": float(kde[f"var_{a:g}"].mean()),
                     "share_hdi_below_kq": float(np.mean(-kde[f"var_{a:g}"].to_numpy() < qk[a] - 1e-12)),
                     "share_hdi_above_kq": float(np.mean(-kde[f"var_{a:g}"].to_numpy() > qk[a] + 1e-12))})
    print(s, "done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "kde_quantile_vs_hdi.csv", index=False)
print("\nPooled violation rates (%) and Kupiec passes at 5% (of 20 symbols):")
for a in ALPHAS:
    g = df[df.alpha == a]
    N = g.n.sum()
    print(f"  alpha {a}: KDE quantile {100 * g.kde_quantile.sum() / N:.3f} (pass {int((g.p_kde_quantile > .05).sum())}), "
          f"hdi_kde {100 * g.hdi_kde.sum() / N:.3f} (pass {int((g.p_hdi_kde > .05).sum())}), "
          f"historical {100 * g.historical.sum() / N:.3f} (pass {int((g.p_historical > .05).sum())}); "
          f"mean VaR KDE-q {g.mean_var_kq.mean():.5f} vs hdi_kde {g.mean_var_hk.mean():.5f}; "
          f"share of days HDI bound below / above KDE quantile {g.share_hdi_below_kq.mean():.3f} / "
          f"{g.share_hdi_above_kq.mean():.3f}")
