"""Script to measure the time gain in running ``engine.run_many`` 
on the golden configuration with a different number of parallel workers, from
1 (serial) to 6 (maximum number of cores of the development laptop)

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
    args = p.parse_args(argv) #reading and parsing settings.

    symbols = MANIFEST["symbols"] #reading which assets to use
    returns = run.load_returns(symbols) #loading assets data
    cfg = EngineConfig(window=MANIFEST["window"], alphas=tuple(MANIFEST["alphas"]), seed=MANIFEST["seed"]) #setting up
    groups: dict[int | None, list[str]] = {} #dictionary that groups the methods by the amount of data used by each
    for name in args.methods: # key = None means using all the data. If not, it's an integer N for methods that use the first N days of data.
        groups.setdefault(MANIFEST["methods"][name]["n_returns"], []).append(name) # in practice, only the CNNs use N and not the full series.
    #example groups = {None: ["historical", "gaussian", ..., "kde_quantile"], 2751: ["qcnn", "qcnn_w1000"]}

    for n_jobs in args.n_jobs: #loops over number of parallel jobs.
        with tempfile.TemporaryDirectory() as tmp: 
            total = 0.0
            for n, names in groups.items():
                series = {s: (returns[s] if n is None else returns[s].iloc[:n]) for s in symbols} #selects the data for each method
                models = {m: methods.get(m)() for m in names} #methods
                t0 = time.perf_counter()
                run_many(models, series, cfg, out_dir=tmp, n_jobs=n_jobs) #run all methods
                dt = time.perf_counter() - t0
                total += dt
                print(f"n_jobs={n_jobs:2d}  {len(names) * len(symbols):2d} tasks  {', '.join(names):60s} {dt:8.2f} s",
                      flush=True)
            same = all(pd.read_parquet(Path(tmp) / s / f"{m}.parquet").equals(pd.read_parquet(GOLDEN / s / f"{m}.parquet"))
                       for m in args.methods for s in symbols)
            print(f"n_jobs={n_jobs:2d}  total {total:8.2f} s   identical to golden: {same}", flush=True)


if __name__ == "__main__":
    main()
