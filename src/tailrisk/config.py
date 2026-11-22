"""Experiment configuration shared by every forecaster and the backtest.

Universe and period signed off by the author on 2026-11-22.
"""

from __future__ import annotations

import pandas as pd

# 14 US large caps with clean history since 1980, spread across sectors.
US_CORE = ["IBM", "TXN", "GE", "BA", "CAT", "JNJ", "MRK", "KO", "PG", "MO", "MCD", "DIS", "AXP", "HAL"]
# Nasdaq-100 ETF: the only index-like daily series in TroveLedger (from 1999-03).
INDEX_PROXY = ["QQQ"]
# German large caps (from late 1996): a non-US tail regime.
DE_CORE = ["SIE.DE", "ALV.DE", "DBK.DE", "BAS.DE", "SAP.DE"]

UNIVERSE = US_CORE + INDEX_PROXY + DE_CORE

START = pd.Timestamp("1980-01-01")  # first return date used (each series starts at max(START, its own start))
END = pd.Timestamp("2026-11-13")    # last date covered by every symbol in the universe

ALPHAS = (0.01, 0.025, 0.05)  # lower-tail VaR/ES levels; 0.025 is the Basel III ES level
WINDOW = 1000                 # rolling estimation window in trading days (~4 years)
SEED = 20261122               # global seed for anything stochastic
