"""Impact of the nu >= 2.05 bound on the Student-t backtest rows (reads out/student_t_fits.csv).

Run after check_student_t.py: .venv\\Scripts\\python reports/review_checks/check_student_t_impact.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _common import OUT, my_returns, stored  # noqa: E402

df = pd.read_csv(OUT / "student_t_fits.csv")
b = df[df.nu <= 2.05 + 1e-9]
viol_b = viol_w = 0
fz_b, fz_w = [], []
days = 0
for s, g in b.groupby("symbol"):
    r = my_returns(s)
    st = stored(s, "student_t")
    for _, row in g.iterrows():
        j = (row.t - 1000)
        rr = r.reindex(st.index).to_numpy()[j:j + row.days]
        days += len(rr)
        viol_b += int((rr < -row.var01).sum())
        viol_w += int((rr < -row.var01_wide).sum())
        for var, es, acc in ((row.var01, row.es01, fz_b), (row.var01_wide, row.es01_wide, fz_w)):
            v, e = -var, -es
            acc += list((rr <= v) * (rr - v) / (0.01 * e) + v / e + np.log(-e) - 1)
tot = pd.read_csv(Path(OUT).parents[1] / "backtest" / "pooled.csv").query("method == 'student_t' and alpha == 0.01")
print(f"days with nu at the bound: {days}; 1% violations with bound {viol_b}, with nu_min=1.05 {viol_w} "
      f"(pooled student_t 1% violations: {int(tot.violations.iloc[0])} of {int(tot.n.iloc[0])})")
print(f"mean FZ0 at 1% on those days: bound {np.mean(fz_b):.4f}, wide {np.mean(fz_w):.4f}; "
      f"effect on pooled mean FZ0: {(np.sum(fz_w) - np.sum(fz_b)) / tot.n.iloc[0]:+.5f} "
      f"(pooled student_t fz0 {tot.fz0.iloc[0]:.4f})")
