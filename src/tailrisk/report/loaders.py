"""Read the saved outputs (tables, forecasts, prices) that the figures and the report are built from.

Nothing here runs a backtest. The forecasts (``reports/forecasts``) and the raw prices (``data/raw``) are
data-derived and not committed: regenerate them with ``tailrisk.run`` and ``tailrisk.data``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from tailrisk import config, data, run
from tailrisk.engine import unflatten

REPORTS = data.REPORTS_DIR
BACKTEST = REPORTS / "backtest"
SEEDS = REPORTS / "seeds"
FIGURES = REPORTS / "figures"


@dataclass
class Results:
    """The saved backtest tables and the manifest of the run that produced them."""

    by_symbol: pd.DataFrame
    pooled: pd.DataFrame
    dm: pd.DataFrame
    manifest: dict
    coverage: pd.DataFrame


def load_results(reports_dir: Path = REPORTS) -> Results:
    bt = reports_dir / "backtest"
    cov = pd.read_csv(reports_dir / "data_coverage.csv")
    return Results(
        by_symbol=pd.read_csv(bt / "by_symbol.csv"),
        pooled=pd.read_csv(bt / "pooled.csv"),
        dm=pd.read_csv(bt / "dm_pairwise.csv"),
        manifest=json.loads((bt / "manifest.json").read_text(encoding="utf8")),
        coverage=cov[cov["symbol"].isin(config.UNIVERSE)].set_index("symbol").loc[list(config.UNIVERSE)],
    )


def load_returns(symbols=None) -> dict[str, pd.Series]:
    """Daily log returns used by the backtest (forward-filled source rows dropped)."""
    return run.load_returns(list(symbols or config.UNIVERSE))


def load_prices(symbols=None) -> dict[str, pd.Series]:
    """Adjusted closes on the dates used for the returns (``config.START`` to ``config.END``)."""
    out = {}
    for s in symbols or config.UNIVERSE:
        p = data.load_prices([s])[s].dropna()
        out[s] = p.loc[config.START:config.END]
    return out


def load_forecasts(symbols=None, methods=None, reports_dir: Path = REPORTS) -> dict[tuple[str, str], pd.DataFrame]:
    """Forecast frames keyed by (symbol, method), columns ``MultiIndex[(measure, alpha)]``."""
    methods = methods or list(json.loads((reports_dir / "backtest" / "manifest.json").read_text("utf8"))["methods"])
    return {(s, m): unflatten(pd.read_parquet(reports_dir / "forecasts" / s / f"{m}.parquet"))
            for s in (symbols or config.UNIVERSE) for m in methods}


def load_seed_table(reports_dir: Path = REPORTS) -> pd.DataFrame:
    """By-symbol table of the main run and the three extra CNN seeds (``reports/seeds``)."""
    return pd.read_csv(reports_dir / "seeds" / "by_symbol_all_seeds.csv")


def load_seed_dm(reports_dir: Path = REPORTS) -> pd.DataFrame:
    return pd.read_csv(reports_dir / "seeds" / "dm_all_seeds.csv")
