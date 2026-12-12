"""Daily price data from the TroveLedger dataset on Hugging Face.

Source: https://huggingface.co/datasets/Traders-Lab/TroveLedger (CC BY-NC-SA 4.0),
aggregated from Yahoo Finance via yfinance. Prices are adjusted for splits and
dividends (total-return closes). The dataset is updated almost daily, so every
download is pinned to a fixed commit (``REVISION``) to keep results reproducible.

Usage::

    python -m tailrisk.data download --universe           # the project's 20 symbols (config.UNIVERSE)
    python -m tailrisk.data download --index SPX          # constituents of an index list
    python -m tailrisk.data download --symbols AAPL QQQ   # explicit symbols
    python -m tailrisk.data inspect                       # coverage table of local files
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ID = "Traders-Lab/TroveLedger"
REVISION = "43318d304e0bced69607e194bf7b3ecf529626f9"  # 2026-11-19 snapshot

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "troveledger"
REPORTS_DIR = ROOT / "reports"

INDEX_LISTS = ("ASX200", "BEL20", "DAX", "FTSE", "HSI", "NIFTY", "OMX", "SMI", "SPX", "STOXX50", "TSX")
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def _file_stem(symbol: str) -> str:
    """TroveLedger prefixes symbols whose base name is a Windows device name with '_'."""
    return "_" + symbol if symbol.split(".")[0].upper() in _WINDOWS_RESERVED else symbol


def _daily_path(symbol: str) -> str:
    stem = _file_stem(symbol)
    return f"Stock/{stem}/{stem}.days.valid.parquet"


def index_symbols(index: str) -> list[str]:
    """Tickers listed in ``Symbols/<index>.txt`` (current constituents, not point-in-time)."""
    from huggingface_hub import hf_hub_download

    if index not in INDEX_LISTS:
        raise ValueError(f"unknown index {index!r}; choose from {INDEX_LISTS}")
    path = hf_hub_download(REPO_ID, f"Symbols/{index}.txt", repo_type="dataset",
                           revision=REVISION, local_dir=RAW_DIR)
    symbols = []
    for line in Path(path).read_text(encoding="utf8").splitlines():
        token = line.split("#", 1)[0].strip()
        if token:
            symbols.append(token)
    return symbols


def available_symbols() -> list[str]:
    """All symbols that have a daily file at the pinned revision."""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(REPO_ID, repo_type="dataset", revision=REVISION)
    suffix = ".days.valid.parquet"
    return sorted(f.split("/")[1].lstrip("_") for f in files if f.endswith(suffix))


def download(symbols: list[str]) -> list[str]:
    """Download daily parquet files for ``symbols``; returns those not present in the dataset."""
    from huggingface_hub import snapshot_download

    have = set(available_symbols())
    missing = [s for s in symbols if s not in have]
    wanted = [s for s in symbols if s in have]
    if wanted:
        snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, local_dir=RAW_DIR,
                          allow_patterns=[_daily_path(s) for s in wanted] + ["LICENSE.md"])
    return missing


def local_symbols() -> list[str]:
    return sorted(p.name.lstrip("_") for p in (RAW_DIR / "Stock").glob("*") if p.is_dir()
                  and any(p.glob("*.days.valid.parquet")))


def stale_rows(df: pd.DataFrame) -> pd.Series:
    """Rows the source forward-filled: zero volume and a close equal to the previous row's close.

    The DAX names carry such rows on Frankfurt exchange holidays (Dec 24-26 and 31, Jan 1, May 1,
    Oct 3, Easter). The US names have a few in their pre-1980 history and at most one within the
    study period (IBM, MO and AXP). They are not trading days, and a return of exactly 0 on them
    would count as a day without a violation.
    """
    return (df["volume"] == 0) & (df["close"] == df["close"].shift(1))


def load_ohlcv(symbol: str, drop_stale: bool = True) -> pd.DataFrame:
    """Daily OHLCV for one symbol, indexed by trading date (tz-naive).

    ``drop_stale`` (default) removes the forward-filled rows found by ``stale_rows``; the return
    across a dropped day is then the move from the last real close, as for any non-trading day.
    """
    path = RAW_DIR / _daily_path(symbol)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m tailrisk.data download --symbols {symbol}`")
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df["time"], unit="s").dt.normalize().rename("date")
    df = df.drop(columns=["symbol", "time"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[~stale_rows(df)] if drop_stale else df


def load_prices(symbols: list[str] | None = None, field: str = "close") -> pd.DataFrame:
    """Wide frame of one price field: dates x symbols. NaN where a symbol did not trade."""
    symbols = symbols or local_symbols()
    return pd.DataFrame({s: load_ohlcv(s)[field] for s in symbols}).sort_index()


def log_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Daily log returns, computed per symbol on its own trading days (no forward fill)."""
    if isinstance(prices, pd.Series):
        p = prices.dropna()
        return np.log(p).diff().dropna()
    return pd.DataFrame({c: log_returns(prices[c]) for c in prices.columns})


def coverage(symbols: list[str] | None = None) -> pd.DataFrame:
    """One row per symbol with history length and basic data-quality flags."""
    rows = []
    for s in symbols or local_symbols():
        raw = load_ohlcv(s, drop_stale=False)
        df = raw[~stale_rows(raw)]
        close = df["close"]
        r = log_returns(close)
        gaps = close.index.to_series().diff().dt.days
        rows.append({
            "symbol": s,
            "first": close.index.min().date(),
            "last": close.index.max().date(),
            "n_days": len(close),
            "n_stale_dropped": int(stale_rows(raw).sum()),
            "years": round((close.index.max() - close.index.min()).days / 365.25, 1),
            "n_nonpositive": int((close <= 0).sum()),
            "n_gaps_gt_7d": int((gaps > 7).sum()),
            "zero_return_share": round(float((r == 0).mean()), 4),
            "n_abs_logret_gt_0.4": int((r.abs() > 0.4).sum()),
            "min_logret": round(float(r.min()), 4),
            "max_logret": round(float(r.max()), 4),
            "ann_vol": round(float(r.std() * np.sqrt(252)), 4),
        })
    return pd.DataFrame(rows).set_index("symbol").sort_values("first")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tailrisk.data", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    dl = sub.add_parser("download", help="download daily files")
    group = dl.add_mutually_exclusive_group(required=True)
    group.add_argument("--universe", action="store_true", help="the project's symbols (config.UNIVERSE)")
    group.add_argument("--index", choices=INDEX_LISTS, nargs="+")
    group.add_argument("--symbols", nargs="+")
    ins = sub.add_parser("inspect", help="write a coverage table of local files")
    ins.add_argument("--out", type=Path, default=REPORTS_DIR / "data_coverage.csv")
    args = parser.parse_args(argv)

    if args.cmd == "download":
        if args.universe:
            from .config import UNIVERSE
            symbols = list(UNIVERSE)
        else:
            symbols = args.symbols or [s for idx in args.index for s in index_symbols(idx)]
        missing = download(symbols)
        print(f"downloaded {len(symbols) - len(missing)} symbols to {RAW_DIR}")
        if missing:
            print(f"not in dataset ({len(missing)}): {' '.join(missing)}")
    else:
        table = coverage()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out)
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(table.describe(include="all").T[["count", "mean", "min", "max"]].to_string())
        print(f"\n{len(table)} symbols; full table in {args.out}")


if __name__ == "__main__":
    main()
