"""CLI: data -> engine -> forecasts -> backtest tables.

    python -m tailrisk.run [--methods historical gaussian ...] [--symbols IBM QQQ ...] [--n-jobs 6]
    python -m tailrisk.run --tables-only

Writes ``reports/forecasts/<symbol>/<method>.parquet`` (via the engine) and
``reports/backtest/{by_symbol,pooled,dm_pairwise}.csv`` plus ``manifest.json``. ``--tables-only``
recomputes the tables from the forecasts of the last run, without refitting (after a change to the
backtest code).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import pandas as pd

from . import backtest, config, data, methods
from .engine import EngineConfig, RiskModel, run_many, unflatten


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=data.ROOT, capture_output=True, text=True, timeout=20)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _hyperparameters(model: RiskModel) -> dict:
    """Public instance attributes (the __init__ hyperparameters) plus the schedule attributes."""
    hp = {k: v for k, v in vars(model).items() if not k.startswith("_")}
    for k in ("measures", "refit_every", "train_window", "lookback"):
        hp[k] = getattr(model, k)
    return json.loads(json.dumps(hp, default=str))


def load_returns(symbols: list[str], start=None, end=None) -> dict[str, pd.Series]:
    start = pd.Timestamp(start) if start is not None else config.START
    end = pd.Timestamp(end) if end is not None else config.END
    return {s: data.log_returns(data.load_prices([s])[s]).loc[start:end] for s in symbols}


def instantiate(names: list[str], strict: bool = False) -> dict[str, RiskModel]:
    """Instantiate registered methods.

    With ``strict`` (methods the user named explicitly), any failure to import or construct raises.
    Otherwise (the default list, ``methods.available()``) a failing method is skipped with a warning.
    """
    models: dict[str, RiskModel] = {}
    for name in names:
        try:
            models[name] = methods.get(name)()
        except Exception as exc:  # ImportError, AttributeError, KeyError, or a failing constructor
            if strict:
                raise RuntimeError(f"cannot instantiate method {name!r}: {type(exc).__name__}: {exc}") from exc
            warnings.warn(f"skipping method {name!r}: {type(exc).__name__}: {exc}", stacklevel=2)
    return models


def run(models: Mapping[str, RiskModel], symbols: list[str], reports_dir: Path | None = None,
        window: int = config.WINDOW, alphas=config.ALPHAS, seed: int = config.SEED,
        start=None, end=None, hdi_methods=None, refit_every: int | None = None,
        use_fast_path: bool = True, n_jobs: int = 1) -> dict[str, pd.DataFrame]:
    """Run ``models`` on ``symbols`` and write forecasts, tables and the manifest.

    ``n_jobs > 1`` computes the (symbol, method) forecasts in that many worker processes
    (``engine.run_many``). The forecasts are identical to a serial run; only the timings change:
    the manifest then records the total wall time, not a time per (symbol, method).
    """
    # Git state of the code that produces this run, read before any output is written (the outputs
    # themselves would otherwise make the tree look dirty).
    git_commit, git_dirty = _git("rev-parse", "HEAD"), bool(_git("status", "--porcelain"))
    reports_dir = Path(reports_dir) if reports_dir is not None else data.REPORTS_DIR
    bt_dir = reports_dir / "backtest"
    bt_dir.mkdir(parents=True, exist_ok=True)
    cfg = EngineConfig(window=window, alphas=tuple(alphas), seed=seed, refit_every=refit_every,
                       use_fast_path=use_fast_path)
    returns = load_returns(symbols, start, end)
    if hdi_methods is None:
        hdi_methods = [n for n in models if n.startswith("hdi")]

    forecasts: dict[tuple[str, str], pd.DataFrame] = {}
    timings: dict[str, float] = {}
    t_start = time.perf_counter()
    if n_jobs > 1:
        forecasts.update(run_many(dict(models), {s: returns[s] for s in symbols}, cfg,
                                  out_dir=reports_dir / "forecasts", n_jobs=n_jobs))
    else:
        for symbol in symbols:
            for name, model in models.items():
                t0 = time.perf_counter()
                forecasts.update(run_many({name: model}, {symbol: returns[symbol]}, cfg,
                                          out_dir=reports_dir / "forecasts"))
                timings[f"{symbol}/{name}"] = round(time.perf_counter() - t0, 3)
    wall = round(time.perf_counter() - t_start, 3)

    tables = _write_tables(returns, forecasts, hdi_methods, bt_dir)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "data": {"repo": data.REPO_ID, "revision": data.REVISION,
                 "first_return_date": str(min(r.index.min() for r in returns.values()).date()),
                 "last_return_date": str(max(r.index.max() for r in returns.values()).date())},
        "config": {"window": window, "alphas": list(alphas), "seed": seed, "refit_every": refit_every,
                   "use_fast_path": use_fast_path, "start": str(start or config.START.date()),
                   "end": str(end or config.END.date()), "n_jobs": n_jobs},
        "symbols": list(symbols),
        "hdi_methods": list(hdi_methods),
        "methods": {n: {"class": type(m).__name__, "hyperparameters": _hyperparameters(m)}
                    for n, m in models.items()},
        "timings_seconds": timings,
        "total_seconds": wall,
        "tables": {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "git_commit": git_commit, "git_dirty": git_dirty},
    }
    (bt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return {**tables, "manifest": manifest}


def _write_tables(returns, forecasts, hdi_methods, bt_dir: Path) -> dict[str, pd.DataFrame]:
    by_symbol = backtest.backtest_table(returns, forecasts, hdi_methods)
    pooled = backtest.pooled_table(by_symbol, forecasts, returns)
    dm = backtest.dm_table(returns, forecasts)
    by_symbol.to_csv(bt_dir / "by_symbol.csv", index=False)
    pooled.to_csv(bt_dir / "pooled.csv", index=False)
    dm.to_csv(bt_dir / "dm_pairwise.csv", index=False)
    return {"by_symbol": by_symbol, "pooled": pooled, "dm": dm}


def rebuild_tables(reports_dir: Path | None = None) -> dict:
    """Recompute the backtest tables from the forecasts of the last run, without refitting.

    Symbols, methods, HDI methods and dates come from ``backtest/manifest.json``. The manifest keeps
    the commit of the forecast run and gets a ``tables`` entry with the commit of the backtest code.
    Its dirty flag ignores ``backtest/`` itself: those files are this function's outputs, so they
    differ from the last commit whenever the tables change.
    """
    reports_dir = Path(reports_dir) if reports_dir is not None else data.REPORTS_DIR
    bt_dir = reports_dir / "backtest"
    status = ["status", "--porcelain", "--untracked-files=all"]
    try:
        status += ["--", ".", f":(exclude){bt_dir.resolve().relative_to(data.ROOT).as_posix()}"]
    except ValueError:  # reports outside the repository
        pass
    git_commit, git_dirty = _git("rev-parse", "HEAD"), bool(_git(*status))
    manifest = json.loads((bt_dir / "manifest.json").read_text(encoding="utf8"))
    symbols, names = manifest["symbols"], list(manifest["methods"])
    returns = load_returns(symbols, manifest["config"]["start"], manifest["config"]["end"])
    forecasts = {(s, m): unflatten(pd.read_parquet(reports_dir / "forecasts" / s / f"{m}.parquet"))
                 for s in symbols for m in names}
    tables = _write_tables(returns, forecasts, manifest["hdi_methods"], bt_dir)
    manifest["tables"] = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "git_commit": git_commit, "git_dirty": git_dirty}
    (bt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return {**tables, "manifest": manifest}


def main(argv: list[str] | None = None, models: Mapping[str, RiskModel] | None = None) -> dict:
    p = argparse.ArgumentParser(prog="python -m tailrisk.run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=None, help="default: methods.available()")
    p.add_argument("--symbols", nargs="+", default=list(config.UNIVERSE))
    p.add_argument("--reports-dir", type=Path, default=data.REPORTS_DIR)
    p.add_argument("--window", type=int, default=config.WINDOW)
    p.add_argument("--start", default=None, help="first return date (default config.START)")
    p.add_argument("--end", default=None, help="last return date (default config.END)")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="worker processes for the forecasts (default 1; results are identical)")
    p.add_argument("--tables-only", action="store_true",
                   help="recompute the tables from the last run's forecasts (other options ignored)")
    args = p.parse_args(argv)
    if args.tables_only:
        return rebuild_tables(args.reports_dir)
    if models is None:
        names = args.methods if args.methods is not None else methods.available()
        models = instantiate(names, strict=args.methods is not None)
    if not models:
        raise SystemExit("no methods to run")
    return run(models, args.symbols, args.reports_dir, window=args.window, start=args.start, end=args.end,
               n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
