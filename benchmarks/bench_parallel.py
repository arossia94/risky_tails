"""Wall time of ``engine.run_many`` on the golden configuration, serial vs worker processes.

    .venv\\Scripts\\python benchmarks/bench_parallel.py --n-jobs 1 6 [--methods ...]

Methods are grouped by the length of series they use in the golden configuration (full period for
the deterministic methods, the reduced prefix for the CNNs), and each group is one ``run_many``
call, as a full run would make. Every output file is compared with ``tests/golden/`` bit for bit, so
this doubles as a determinism check of the worker processes.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
MANIFEST = json.loads((GOLDEN / "manifest.json").read_text(encoding="utf8"))


def main(argv=None) -> None:
    from tailrisk import methods, run
    from tailrisk.engine import EngineConfig, run_many

    p = argparse.ArgumentParser()
    p.add_argument("--n-jobs", type=int, nargs="+", default=[1, 6])
    p.add_argument("--methods", nargs="+", default=list(MANIFEST["methods"]))
    args = p.parse_args(argv)

    symbols = MANIFEST["symbols"]
    returns = run.load_returns(symbols)
    cfg = EngineConfig(window=MANIFEST["window"], alphas=tuple(MANIFEST["alphas"]), seed=MANIFEST["seed"])
    groups: dict[int | None, list[str]] = {}
    for name in args.methods:
        groups.setdefault(MANIFEST["methods"][name]["n_returns"], []).append(name)

    for n_jobs in args.n_jobs:
        with tempfile.TemporaryDirectory() as tmp:
            total = 0.0
            for n, names in groups.items():
                series = {s: (returns[s] if n is None else returns[s].iloc[:n]) for s in symbols}
                models = {m: methods.get(m)() for m in names}
                t0 = time.perf_counter()
                run_many(models, series, cfg, out_dir=tmp, n_jobs=n_jobs)
                dt = time.perf_counter() - t0
                total += dt
                print(f"n_jobs={n_jobs:2d}  {len(names) * len(symbols):2d} tasks  {', '.join(names):60s} {dt:8.2f} s",
                      flush=True)
            same = all(pd.read_parquet(Path(tmp) / s / f"{m}.parquet").equals(pd.read_parquet(GOLDEN / s / f"{m}.parquet"))
                       for m in args.methods for s in symbols)
            print(f"n_jobs={n_jobs:2d}  total {total:8.2f} s   identical to golden: {same}", flush=True)


if __name__ == "__main__":
    main()
