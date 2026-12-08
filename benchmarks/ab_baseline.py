"""Interleaved A/B timing: the method modules at a baseline commit against the working tree.
This is a code to measure performance gains between versions of the method.

    .venv\\Scripts\\python benchmarks/ab_baseline.py --rev ae9bfdf --methods student_t hdi_kde --repeat 5
    .venv\\Scripts\\python benchmarks/ab_baseline.py --methods qcnn qcnn_w1000 --symbols KO --repeat 3

Timings drift on a laptop, so comparing a number measured at different times is misleading.
This script loads each method's module as it was at
``--rev`` (``git show``; possible because a method module depends only on ``tailrisk.engine.base``)
next to the current one, and alternates them run by run (ABBA order), so both see the same
machine state. It also checks that both versions give bit-identical forecasts. Golden
configuration (``tests/golden/manifest.json``).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "tests" / "golden" / "manifest.json").read_text(encoding="utf8")) #default config from golden tests


def class_at(rev: str, method: str, tmp: Path):
    """The method's class as it was at ``rev``, loaded from a temporary copy of its module."""
    from tailrisk import methods

    module, cls = methods.REGISTRY[method].split(":")
    relpath = "src/" + module.replace(".", "/") + ".py"
    src = subprocess.run(["git", "show", f"{rev}:{relpath}"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    name = f"_baseline_{module.rsplit('.', 1)[-1]}"
    path = tmp / f"{name}.py"
    path.write_text(src, encoding="utf8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, cls)


def main(argv=None) -> None:
    from tailrisk import methods, run
    from tailrisk.engine import EngineConfig, forecast

    p = argparse.ArgumentParser()
    p.add_argument("--rev", default=MANIFEST["git_commit"])
    p.add_argument("--methods", nargs="+", default=list(MANIFEST["methods"]))
    p.add_argument("--symbols", nargs="+", default=MANIFEST["symbols"])
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args(argv) #reads and parse arguments

    returns = run.load_returns(args.symbols) #loads the returns data
    cfg = EngineConfig(window=MANIFEST["window"], alphas=tuple(MANIFEST["alphas"]), seed=MANIFEST["seed"])
    print(f"baseline {args.rev[:7]} vs working tree, {args.repeat} interleaved runs each")
    print(f"{'method':14s} {'symbol':6s} {'base med':>9s} {'base range':>15s} {'new med':>9s} {'new range':>15s} "
          f"{'speedup':>8s}  identical")
    with tempfile.TemporaryDirectory() as tmp:
        for method in args.methods:
            # Same method, two code versions: "base" as at --rev, "new" as in the working tree.
            # Both forecast the same series, so their outputs must be bit-identical.
            versions = {"base": class_at(args.rev, method, Path(tmp)), "new": methods.get(method)}
            n = MANIFEST["methods"][method]["n_returns"] #sets up the method to use and loop over them
            for sym in args.symbols: #loop over the assets to study
                series = returns[sym] if n is None else returns[sym].iloc[:n] #loads the data for the asset
                times = {"base": [], "new": []}
                outs = {}
                for i in range(args.repeat): #repetitions
                    for v in (("base", "new") if i % 2 == 0 else ("new", "base")):
                        t0 = time.perf_counter()
                        outs[v] = forecast(versions[v](), series, cfg, symbol=sym) #saves the base and new output
                        times[v].append(time.perf_counter() - t0)
                same = np.array_equal(outs["base"].to_numpy(), outs["new"].to_numpy())
                b, w = times["base"], times["new"] #compares the times that each version took.
                print(f"{method:14s} {sym:6s} {statistics.median(b):9.3f} {min(b):7.3f}-{max(b):<7.3f} "
                      f"{statistics.median(w):9.3f} {min(w):7.3f}-{max(w):<7.3f} "
                      f"{statistics.median(b) / statistics.median(w):7.2f}x  {same}", flush=True)


if __name__ == "__main__":
    main()
