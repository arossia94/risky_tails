"""Zero-volume (exchange-holiday, forward-filled) rows in the raw data, and their effect on the scored days.

Run: .venv\\Scripts\\python reports/review_checks/check_data_holidays.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _common import END, METHODS, RAW, START, SYMBOLS, WINDOW, my_returns, stored  # noqa: E402

rows = []
for s in SYMBOLS:
    df = pd.read_parquet(RAW / s / f"{s}.days.valid.parquet")
    df.index = pd.to_datetime(df["time"], unit="s").dt.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index().loc[START:END]
    vol0 = df.index[df.volume == 0]
    r = my_returns(s)
    fdays = r.index[WINDOW:]
    v0f = fdays.isin(vol0)
    md = [(d.month, d.day) for d in vol0]
    rows.append({"symbol": s, "vol0_rows": len(vol0), "vol0_and_ret0": int((r.reindex(vol0) == 0).sum()),
                 "forecast_days": len(fdays), "vol0_forecast_days": int(v0f.sum()),
                 "share_pct": round(100 * v0f.mean(), 2),
                 "dec24_26_31": sum(m == 12 and d in (24, 25, 26, 31) for m, d in md),
                 "may1": sum(m == 5 and d == 1 for m, d in md)})
    if v0f.any():
        for m in ("historical", "hdi_kde", "qcnn"):
            f = stored(s, m)
            rr = r.reindex(f.index).to_numpy()
            for a in (0.01, 0.05):
                v = rr < -f[f"var_{a:g}"].to_numpy()
                rows[-1][f"{m}_{a:g}_rate_all"] = round(100 * v.mean(), 3)
                rows[-1][f"{m}_{a:g}_rate_excl"] = round(100 * v[~v0f].mean(), 3)
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(out[["symbol", "vol0_rows", "vol0_and_ret0", "forecast_days", "vol0_forecast_days", "share_pct",
           "dec24_26_31", "may1"]].to_string(index=False))
de = out[out.vol0_forecast_days > 0]
print("\nviolation rates (%) on all forecast days vs excluding zero-volume days (symbols with any):")
print(de[["symbol"] + [c for c in de.columns if "_rate_" in c]].to_string(index=False))
