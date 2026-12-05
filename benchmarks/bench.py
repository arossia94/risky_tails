"""Time every method on the golden configuration (``tests/golden/manifest.json``).

    .venv\\Scripts\\python benchmarks/bench.py [--methods ...] [--symbols ...] [--repeat 5]
    .venv\\Scripts\\python benchmarks/bench.py --methods student_t --symbols KO --profile 25

For each (method, symbol) it reports the median wall time of ``engine.forecast`` over
``--repeat`` runs, split into time spent inside the model's ``fit``, ``predict`` and
``forecast_windows`` (method compute) and the rest (engine overhead: slicing, rng creation,
filling the output arrays, building the frame). ``--profile N`` runs cProfile once instead and
prints the N most expensive functions by cumulative and by own time.

Each run builds a fresh model instance, so nothing is cached between repeats. Nothing is
written; this script only measures.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "tests" / "golden" / "manifest.json").read_text(encoding="utf8"))


def _instrument(model, clock: dict):
    """Wrap the model's fit/predict/forecast_windows to accumulate their wall time in ``clock``."""
    for name in ("fit", "predict", "forecast_windows"):
        inner = getattr(model, name)

        def timed(*args, _inner=inner, _name=name, **kwargs):
            t0 = time.perf_counter()
            try:
                return _inner(*args, **kwargs)
            finally:
                clock[_name] += time.perf_counter() - t0

        setattr(model, name, timed)
    return model


def run_once(method: str, series, cfg, symbol: str) -> dict:
    from tailrisk import methods
    from tailrisk.engine import forecast

    clock = {"fit": 0.0, "predict": 0.0, "forecast_windows": 0.0}
    model = _instrument(methods.get(method)(), clock)
    t0 = time.perf_counter()
    forecast(model, series, cfg, symbol=symbol)
    clock["total"] = time.perf_counter() - t0
    clock["engine"] = clock["total"] - clock["fit"] - clock["predict"] - clock["forecast_windows"]
    return clock


def main(argv=None) -> None:
    from tailrisk import run
    from tailrisk.engine import EngineConfig

    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=list(MANIFEST["methods"]))
    p.add_argument("--symbols", nargs="+", default=MANIFEST["symbols"])
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--profile", type=int, default=0, help="cProfile once and print the top N functions")
    args = p.parse_args(argv)

    returns = run.load_returns(args.symbols)
    cfg = EngineConfig(window=MANIFEST["window"], alphas=tuple(MANIFEST["alphas"]), seed=MANIFEST["seed"])
    print(f"{'method':14s} {'symbol':6s} {'rows':>6s} {'median s':>9s} {'min s':>8s} {'max s':>8s} "
          f"{'fit':>8s} {'predict':>8s} {'fwin':>8s} {'engine':>8s}")
    for method in args.methods:
        n = MANIFEST["methods"][method]["n_returns"]
        for sym in args.symbols:
            series = returns[sym] if n is None else returns[sym].iloc[:n]
            if args.profile:
                prof = cProfile.Profile()
                prof.enable()
                run_once(method, series, cfg, sym)
                prof.disable()
                st = pstats.Stats(prof)
                print(f"\n=== {method} / {sym}: cumulative ===")
                st.sort_stats("cumulative").print_stats(args.profile)
                print(f"=== {method} / {sym}: own time ===")
                st.sort_stats("tottime").print_stats(args.profile)
                continue
            runs = [run_once(method, series, cfg, sym) for _ in range(args.repeat)]
            med = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
            totals = [r["total"] for r in runs]
            print(f"{method:14s} {sym:6s} {len(series) - cfg.window:6d} {med['total']:9.3f} {min(totals):8.3f} "
                  f"{max(totals):8.3f} {med['fit']:8.3f} {med['predict']:8.3f} {med['forecast_windows']:8.3f} "
                  f"{med['engine']:8.3f}", flush=True)


if __name__ == "__main__":
    main()
