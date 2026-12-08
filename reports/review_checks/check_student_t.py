"""Student-t fits: res.success, nu at its lower bound 2.05, and what the bound does to VaR / ES.

Refits StudentT on exactly the windows the engine used (refit every 5 days from t = 1000), calling the
same optimizer as the method, and records the optimizer result. For windows with nu at the bound, it
refits with a wider bound (nu_min = 1.05) to see how much VaR and ES depend on the bound.

Run: .venv\\Scripts\\python reports/review_checks/check_student_t.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _common import OUT, SYMBOLS, WINDOW, my_returns, stored  # noqa: E402


def fit_detail(x, nu_min):
    from scipy import optimize

    from tailrisk.methods.parametric import _nll
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    scale0 = mad if mad > 0 else max(float(np.std(x)), 1e-8)
    y = (x - med) / scale0
    res = optimize.minimize(_nll, np.array([0.0, 0.0, 5.0]), args=(y,), jac=True, method="L-BFGS-B",
                            bounds=[(None, None), (None, None), (nu_min, 100.0)])
    mu_y, ls_y, nu = res.x
    return (med + scale0 * mu_y, scale0 * float(np.exp(ls_y)), float(nu)), res


def per_symbol(s):
    from tailrisk.methods.parametric import StudentT
    r = my_returns(s).to_numpy()
    st = stored(s, "student_t")
    m = StudentT()
    out = []
    for j, t in enumerate(range(WINDOW, len(r), 5)):
        x = r[t - WINDOW:t]
        params, res = fit_detail(x, 2.05)
        assert params == m.fit(x, None), "detail fit must equal the method's fit"
        pred = m.predict(params, None, (0.01, 0.025, 0.05))
        assert pred[("var", 0.01)] == st["var_0.01"].iloc[5 * j]
        row = {"symbol": s, "t": t, "date": str(st.index[5 * j].date()), "success": bool(res.success),
               "message": str(res.message), "nit": int(res.nit), "nu": params[2],
               "gnorm": float(np.max(np.abs(res.jac))) if res.jac is not None else np.nan,
               "var01": pred[("var", 0.01)], "es01": pred[("es", 0.01)], "es05": pred[("es", 0.05)],
               "var05": pred[("var", 0.05)], "days": min(5, len(r) - t)}
        if params[2] <= 2.05 + 1e-9:
            p2, res2 = fit_detail(x, 1.05)
            pr2 = m.predict(p2, None, (0.01, 0.05)) if p2[2] > 1.0 else {}
            row.update({"nu_wide": p2[2], "var01_wide": pr2.get(("var", 0.01), np.nan),
                        "es01_wide": pr2.get(("es", 0.01), np.nan), "es05_wide": pr2.get(("es", 0.05), np.nan),
                        "dnll": float(res.fun - res2.fun) * WINDOW})
        out.append(row)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = [r for rs in pool.map(per_symbol, SYMBOLS) for r in rs]
    df = pd.DataFrame(rows)
    df[df.nu <= 2.05 + 1e-9].to_csv(OUT / "student_t_fits.csv", index=False)  # only the fits at the bound
    print(f"fits: {len(df)}; success False: {int((~df.success).sum())}")
    print("messages of unsuccessful fits:", df.loc[~df.success, "message"].value_counts().to_dict())
    if (~df.success).any():
        print("unsuccessful fits by symbol:", df.loc[~df.success, "symbol"].value_counts().to_dict())
        print("max |grad| among unsuccessful:", df.loc[~df.success, "gnorm"].describe().to_dict())
    print("max |grad| among successful (standardized units):", df.loc[df.success, "gnorm"].max())
    b = df[df.nu <= 2.05 + 1e-9]
    print(f"\nnu at lower bound 2.05: {len(b)} fits ({100 * len(b) / len(df):.2f}%), covering {int(b.days.sum())} "
          f"forecast days; by symbol: {b.symbol.value_counts().to_dict()}")
    print("  date ranges:", {s: (g.date.min(), g.date.max()) for s, g in b.groupby("symbol")})
    print(f"  with nu_min = 1.05: nu median {b.nu_wide.median():.3f} (min {b.nu_wide.min():.3f}); "
          f"loglik gain median {b.dnll.median():.2f} (max {b.dnll.max():.2f})")
    print(f"  VaR1% ratio wide/bound: median {np.nanmedian(b.var01_wide / b.var01):.3f}, "
          f"range {np.nanmin(b.var01_wide / b.var01):.3f}-{np.nanmax(b.var01_wide / b.var01):.3f}")
    print(f"  ES1% ratio wide/bound: median {np.nanmedian(b.es01_wide / b.es01):.3f}, "
          f"range {np.nanmin(b.es01_wide / b.es01):.3f}-{np.nanmax(b.es01_wide / b.es01):.3f}")
    print(f"  ES5% ratio wide/bound: median {np.nanmedian(b.es05_wide / b.es05):.3f}")
    print(f"  ES1%/VaR1% at the bound: median {np.median(b.es01 / b.var01):.3f} vs all fits "
          f"{np.median(df.es01 / df.var01):.3f}")
