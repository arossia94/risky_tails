"""Write the golden reference forecasts to ``tests/golden/`` (run once, before any optimization).

    .venv\\Scripts\\python benchmarks/make_golden.py [--methods ...]

Every registered method runs through the engine on a fixed configuration:

- symbols: QQQ (the shortest series, 6964 returns from 1999), KO (a full-length series, 11814
  returns from 1980) and PG (the heaviest tails in the universe: excess kurtosis 64);
- ``config.ALPHAS``, ``config.WINDOW``, ``config.SEED``, each model's default refit schedule;
- deterministic methods on the full period (``config.START`` to ``config.END``);
- both CNN variants on the first ``CNN_N_RETURNS`` = 2751 returns of each symbol only (full
  periods take about 8 min per symbol for ``qcnn``). That gives 1751 forecasts and 8 refits per
  symbol, at t = 1000, 1250, ..., 2750: ``qcnn`` trains on 1000, 1250, ..., 2500 and then 2500
  rolling returns, so the reduced run covers the growing and the rolling phase, and
  ``qcnn_w1000`` differs from it from the second refit on.

Output: ``tests/golden/<symbol>/<method>.parquet`` (engine ``flatten`` layout, as ``run_many``)
and ``tests/golden/manifest.json`` with the configuration, library versions and git commit.
``tests/test_golden.py`` reads the manifest and recomputes.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "tests" / "golden"

SYMBOLS = ["QQQ", "KO", "PG"]  # short, long, heavy-tailed
CNN_METHODS = ("qcnn", "qcnn_w1000")
CNN_N_RETURNS = 2751


def n_returns(method: str) -> int | None:
    """Number of leading returns per symbol used for ``method`` (None = the full period)."""
    return CNN_N_RETURNS if method in CNN_METHODS else None


def main(argv=None) -> None:
    from tailrisk import config, methods, run
    from tailrisk.engine import EngineConfig, flatten, forecast

    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=list(methods.REGISTRY))
    args = p.parse_args(argv)

    returns = run.load_returns(SYMBOLS)
    cfg = EngineConfig(window=config.WINDOW, alphas=tuple(config.ALPHAS), seed=config.SEED)
    manifest_path = GOLDEN_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"methods": {}}
    for name in args.methods:
        n = n_returns(name)
        for sym in SYMBOLS:
            r = returns[sym] if n is None else returns[sym].iloc[:n]
            t0 = time.perf_counter()
            out = forecast(methods.get(name)(), r, cfg, symbol=sym)
            print(f"{sym:4s} {name:14s} {time.perf_counter() - t0:8.2f} s", flush=True)
            path = GOLDEN_DIR / sym / f"{name}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            flatten(out).to_parquet(path)
        manifest["methods"][name] = {"n_returns": n}
    try:
        import torch
        torch_version = torch.__version__
    except ImportError:
        torch_version = None
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    manifest.update({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "symbols": SYMBOLS,
        "window": config.WINDOW, "alphas": list(config.ALPHAS), "seed": config.SEED,
        "start": str(config.START.date()), "end": str(config.END.date()),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                     "pandas": pd.__version__, "torch": torch_version},
        "machine": f"{platform.platform()} / {platform.processor()}",
    })
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
