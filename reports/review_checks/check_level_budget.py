"""How much of the pooled implied-level rejection would occur on i.i.d. data anyway?

Uses the i.i.d. gaps (true chance - reported level, percentage points) measured in out/check_hdi_bias.txt
(normal and t3, n = 1000) and the pooled rows of reports/backtest/pooled.csv.

Run: .venv\\Scripts\\python reports/review_checks/check_level_budget.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from _common import BT

# gaps from check_hdi_bias.py (true - level, in percentage points), (normal, t3)
GAP = {("hdi_empirical", 0.01): (1.225 - 1.006, 1.195 - 1.000),
       ("hdi_empirical", 0.025): (2.796 - 2.514, 2.753 - 2.503),
       ("hdi_empirical", 0.05): (5.341 - 4.984, 5.311 - 5.012),
       ("hdi_kde", 0.01): (0.902 - 1.006, 0.958 - 0.876),
       ("hdi_kde", 0.025): (2.289 - 2.509, 2.475 - 2.452),
       ("hdi_kde", 0.05): (4.649 - 4.993, 4.887 - 4.979)}
po = pd.read_csv(BT / "pooled.csv")
print("method        alpha  observed excess  z_obs | i.i.d.-built-in excess (normal..t3)  z_iid")
for (m, a), (gn, gt) in GAP.items():
    row = po[(po.method == m) & np.isclose(po.alpha, a)].iloc[0]
    exc = row.violations - row.level_expected_viol
    sd = np.sqrt(row.level_var)
    e_n, e_t = gn / 100 * row.n, gt / 100 * row.n
    print(f"{m:13} {a:5}  {exc:8.0f}        {row.level_z:5.1f} | {e_n:6.0f} .. {e_t:6.0f}"
          f"                      {e_n / sd:5.1f} .. {e_t / sd:4.1f}")
