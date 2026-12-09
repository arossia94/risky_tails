"""Coverage of the Wilson interval and the circular block bootstrap when violations are dependent.

Used in docs/methods/backtesting.md ("Intervals for the violation rate when violations are dependent").

    .venv\\Scripts\\python docs/methods/sims/bootstrap_coverage.py --reps 600 --durations 500 150
    .venv\\Scripts\\python docs/methods/sims/bootstrap_coverage.py --reps 600 --durations 100 30

Model. A two-state Markov volatility regime (sigma 1 in the calm state, 2.5 in the turbulent one, with
mean durations given by ``--durations``) is shared by all symbols. Daily shocks are standard normal with
a one-factor correlation ``rho`` across symbols. The forecast is the constant alpha-quantile of the
stationary return distribution, so P(violation) = alpha exactly on every day and for every symbol, but
violations cluster in the turbulent regime and coincide across symbols. For each replication the 95%
intervals for the violation rate are computed, and coverage is the share of replications whose interval
contains alpha.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy import optimize, stats

from tailrisk.backtest import block_bootstrap_rate_interval, wilson_interval

ALPHA = 0.05
SIGMA = np.array([1.0, 2.5])
T_LEN = 10_000


def constant_var(alpha: float, stationary: np.ndarray) -> float:
    """The alpha-quantile of the stationary mixture of the two regime normals, as a positive loss."""
    return -optimize.brentq(lambda q: stationary @ stats.norm.cdf(q / SIGMA) - alpha, -20.0, 0.0)


def simulate(rng, p_leave, stationary, n_sym, rho, var) -> np.ndarray:
    """T x n_sym matrix of 0/1 violations."""
    state = np.empty(T_LEN, dtype=int)
    s = rng.choice(2, p=stationary)
    for t, u in enumerate(rng.random(T_LEN)):
        state[t] = s
        if u < p_leave[s]:
            s = 1 - s
    common = rng.standard_normal(T_LEN)[:, None]
    eps = np.sqrt(rho) * common + np.sqrt(1.0 - rho) * rng.standard_normal((T_LEN, n_sym))
    return (SIGMA[state][:, None] * eps < -var).astype(float)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=600)
    p.add_argument("--durations", type=float, nargs=2, default=[500.0, 150.0],
                   help="mean duration in days of the calm and the turbulent regime")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)

    p_leave = 1.0 / np.asarray(args.durations)
    stationary = (1.0 / p_leave) / (1.0 / p_leave).sum()
    var = constant_var(ALPHA, stationary)
    rng = np.random.default_rng(args.seed)
    print(f"alpha {ALPHA}, sigma {SIGMA.tolist()}, mean durations {args.durations}, T = {T_LEN}, "
          f"{args.reps} replications (Monte Carlo s.e. of a 95% coverage: "
          f"{100 * np.sqrt(0.95 * 0.05 / args.reps):.1f} points)\n")
    print("| setting | interval | coverage | mean half-width (pts) | block length |")
    print("|---|---|---|---|---|")
    for n_sym, rho in [(1, 0.0), (20, 0.4)]:
        names = ["Wilson", "bootstrap, block 1", "bootstrap, block 20", "bootstrap, automatic block"]
        hits = dict.fromkeys(names, 0)
        widths = {k: [] for k in names}
        blocks = []
        t0 = time.perf_counter()
        for i in range(args.reps):
            ind = simulate(rng, p_leave, stationary, n_sym, rho, var)
            x, n = ind.sum(axis=1), np.full(T_LEN, float(n_sym))
            res = {"Wilson": wilson_interval(int(x.sum()), int(n.sum()))}
            for name, b in zip(names[1:], (1, 20, None)):
                lo, hi, used = block_bootstrap_rate_interval(x, n, block=b, n_boot=1000, seed=i)
                res[name] = (lo, hi)
                if b is None:
                    blocks.append(used)
            for k, (lo, hi) in res.items():
                hits[k] += lo <= ALPHA <= hi
                widths[k].append(hi - lo)
        setting = "1 symbol" if n_sym == 1 else f"{n_sym} symbols, rho {rho}"
        for k in names:
            blk = (f"median {np.median(blocks):.0f} ({min(blocks)}-{max(blocks)})"
                   if k.endswith("automatic block") else "")
            print(f"| {setting} | {k} | {100 * hits[k] / args.reps:.1f}% | {50 * np.mean(widths[k]):.3f} | {blk} |")
        print(f"<!-- {setting}: {time.perf_counter() - t0:.0f} s -->")


if __name__ == "__main__":
    main()
