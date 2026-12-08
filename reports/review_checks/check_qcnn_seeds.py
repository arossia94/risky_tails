"""Seed sensitivity of qcnn: re-run the full period for three symbols with two other engine seeds and
compare violation rates and pinball loss with the stored (project-seed) run and with historical simulation.

Run: .venv\\Scripts\\python reports/review_checks/check_qcnn_seeds.py   (about 15-25 min with 6 workers)
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _common import ALPHAS, OUT, WINDOW, my_returns, stored  # noqa: E402

SEEDS = (20261122 + 1, 20261122 + 2)
SYMS = ("KO", "IBM", "QQQ")


def task(args):
    s, seed = args
    from tailrisk.engine import EngineConfig, forecast
    from tailrisk.methods.qcnn import QuantileCNN
    r = my_returns(s)
    out = forecast(QuantileCNN(), r, EngineConfig(window=WINDOW, alphas=ALPHAS, seed=seed), s)
    return s, seed, out


def score(r, var, a):
    u = r + var
    return float(np.mean(np.where(u < 0, (a - 1) * u, a * u))), float(np.mean(r < -var))


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        res = list(pool.map(task, [(s, sd) for s in SYMS for sd in SEEDS]))
    rows = []
    for s in SYMS:
        r = my_returns(s)
        frames = {"stored seed": stored(s, "qcnn")}
        frames.update({f"seed+{sd - 20261122}": out.droplevel(0, axis=1).rename(columns=lambda a: f"var_{a:g}")
                       for s2, sd, out in res if s2 == s})
        frames["historical"] = stored(s, "historical")
        rr = r.reindex(frames["historical"].index).to_numpy()
        for name, f in frames.items():
            for a in ALPHAS:
                p, v = score(rr, f[f"var_{a:g}"].to_numpy(), a)
                rows.append({"symbol": s, "run": name, "alpha": a, "pinball_x1e4": round(1e4 * p, 4),
                             "rate_pct": round(100 * v, 3)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "qcnn_seeds.csv", index=False)
    print(df.pivot_table(index=["symbol", "run"], columns="alpha", values=["rate_pct", "pinball_x1e4"]).to_string())
