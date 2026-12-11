"""Everything the report and the notebook read, loaded once."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from tailrisk import config, data
from . import analysis as A
from . import loaders as L

CASE_SYMBOL = "IBM"  # symbol for single-symbol figures (full 1980-2026 history)
PERIODS = {"1984-94": ("1984-01-01", "1994-12-31"), "1995-2006": ("1995-01-01", "2006-12-31"),
           "2007-12": ("2007-01-01", "2012-12-31"), "2013-19": ("2013-01-01", "2019-12-31"),
           "2020-26": ("2020-01-01", "2026-12-31")}


@dataclass
class Context:
    results: L.Results
    returns: dict[str, pd.Series]
    prices: dict[str, pd.Series]
    forecasts: dict[tuple[str, str], pd.DataFrame]
    seed_table: pd.DataFrame
    seed_dm: pd.DataFrame
    methods: list[str] = field(default_factory=list)

    @cached_property
    def panel(self) -> dict[str, pd.DataFrame]:
        return A.build_panel(self.returns, self.forecasts, self.methods)

    @cached_property
    def market_vol(self) -> pd.Series:
        return A.market_volatility(self.returns)

    @cached_property
    def regimes(self) -> pd.Series:
        return A.regime_labels(self.market_vol, A.dates_of(self.panel["viol"]))

    @cached_property
    def stale_rows(self) -> pd.Series:
        """Forward-filled source rows dropped per symbol (needs the raw data)."""
        out = {}
        for s in self.returns:
            raw = data.load_ohlcv(s, drop_stale=False)
            stale = data.stale_rows(raw)
            out[s] = int(stale.loc[config.START:config.END].sum())
        return pd.Series(out)

    def ibm_window(self, end: str = "2009-08-22", n: int = config.WINDOW) -> np.ndarray:
        r = self.returns[CASE_SYMBOL]
        i = r.index.get_indexer([pd.Timestamp(end)], method="bfill")[0]
        return r.to_numpy()[i - n:i]

    def case_var(self, alpha: float) -> pd.DataFrame:
        """VaR of every method at one alpha for the case symbol (dates x methods)."""
        return pd.DataFrame({m: self.forecasts[(CASE_SYMBOL, m)][("var", alpha)] for m in self.methods})


def load_context(with_forecasts: bool = True) -> Context:
    res = L.load_results()
    methods = list(res.manifest["methods"])
    return Context(
        results=res, returns=L.load_returns(), prices=L.load_prices(),
        forecasts=L.load_forecasts(methods=methods) if with_forecasts else {},
        seed_table=L.load_seed_table(), seed_dm=L.load_seed_dm(), methods=methods)
