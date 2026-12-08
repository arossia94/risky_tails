"""Shared helpers for the reviewer's independent checks.

Loads returns WITHOUT going through tailrisk.data (read the raw parquet directly), and loads the stored
forecasts from reports/forecasts. Used only by the scripts in this folder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "troveledger" / "Stock"
FC = ROOT / "reports" / "forecasts"
BT = ROOT / "reports" / "backtest"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

START, END = pd.Timestamp("1980-01-01"), pd.Timestamp("2026-11-13")
WINDOW = 1000
ALPHAS = (0.01, 0.025, 0.05)
METHODS = ["historical", "gaussian", "student_t", "hdi_empirical", "hdi_kde", "qcnn", "qcnn_w1000"]
SYMBOLS = ["IBM", "TXN", "GE", "BA", "CAT", "JNJ", "MRK", "KO", "PG", "MO", "MCD", "DIS", "AXP", "HAL",
           "QQQ", "SIE.DE", "ALV.DE", "DBK.DE", "BAS.DE", "SAP.DE"]


def my_returns(symbol: str) -> pd.Series:
    """Independent loader: raw parquet -> close -> log returns on the symbol's own trading days."""
    df = pd.read_parquet(RAW / symbol / f"{symbol}.days.valid.parquet")
    idx = pd.to_datetime(df["time"], unit="s").dt.normalize()
    close = pd.Series(df["close"].to_numpy(), index=idx.to_numpy())
    close = close[~close.index.duplicated(keep="last")].sort_index().dropna()
    r = np.log(close).diff().dropna()
    return r.loc[START:END]


def stored(symbol: str, method: str) -> pd.DataFrame:
    """Stored forecast frame, flat columns like 'var_0.01'."""
    return pd.read_parquet(FC / symbol / f"{method}.parquet")
