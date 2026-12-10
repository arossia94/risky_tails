"""Size and power of equal-loss tests when loss differences depend on long-lasting regimes.

Used in docs/methods/backtesting.md ("Diebold-Mariano when losses depend on long-lasting regimes").

    .venv\\Scripts\\python docs/methods/sims/dm_size.py --reps 400

Model. ``d_t = mu_{s_t} + sigma_{s_t} eps_t``: a two-state Markov regime s_t (calm / turbulent, sigma 1
and 2.5), standardised Student-t(5) noise, and regime means with ``pi_0 mu_0 + pi_1 mu_1 = 0``. So
``E[d_t] = 0`` exactly (the null is true), but method A is better in calm periods and worse in turbulent
ones, which makes d persistent. The three settings are calibrated to the autocorrelation of this
project's pooled pinball-loss differences (first autocorrelation 0.06-0.28, sum of the first 250
autocorrelations 3.5-17; the script prints the same summaries for the simulated series).

Tests at nominal 5%: Newey-West with floor(n^(1/3)) lags (the current ``dm_p``) and with 250 lags; the
circular block bootstrap with the Politis-White block length (reject when 0 is outside the 95% interval
of the mean); and the equal-weighted cosine test with B terms (``ewc_p`` uses B = 16).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from tailrisk import backtest as bt

T_LEN = 11_000
SIGMA = np.array([1.0, 2.5])
SETTINGS = [((100.0, 30.0), 0.8), ((500.0, 150.0), 1.0), ((250.0, 80.0), 1.5)]
TERMS = (8, 12, 16, 24, 32)


def simulate(rng, durations, mu_turbulent, shift=0.0) -> np.ndarray:
    p_leave = 1.0 / np.asarray(durations)
    pi = (1.0 / p_leave) / (1.0 / p_leave).sum()
    state = np.empty(T_LEN, dtype=int)
    s = rng.choice(2, p=pi)
    for t, u in enumerate(rng.random(T_LEN)):
        state[t] = s
        if u < p_leave[s]:
            s = 1 - s
    mu = np.array([-pi[1] * mu_turbulent / pi[0], mu_turbulent])
    eps = rng.standard_t(5, T_LEN) / np.sqrt(5.0 / 3.0)
    return mu[state] + SIGMA[state] * eps + shift


def acf_summary(d: np.ndarray) -> tuple[float, float]:
    u = d - d.mean()
    c0 = u @ u / len(u)
    r = np.array([u[: len(u) - k] @ u[k:] / len(u) / c0 for k in range(1, 251)])
    return float(r[0]), float(r.sum())


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=400)
    p.add_argument("--seed", type=int, default=11)
    args = p.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    print(f"T = {T_LEN}, {args.reps} replications (Monte Carlo s.e. of a 5% size: "
          f"{100 * np.sqrt(0.05 * 0.95 / args.reps):.1f} points)\n")

    names = ["NW, 22 lags", "NW, 250 lags", "bootstrap, PW block"] + [f"EWC, B = {b}" for b in TERMS]
    print("Size (rejection rate of a true null at nominal 5%):\n")
    print("| durations (calm, turbulent) | rho_1 | sum of 250 rho | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 3) + "|")
    for durations, mu in SETTINGS:
        rej = dict.fromkeys(names, 0)
        acfs = []
        for i in range(args.reps):
            d = simulate(rng, durations, mu)
            if i < 20:
                acfs.append(acf_summary(d))
            s, zero = pd.Series(d), pd.Series(np.zeros(T_LEN))
            ps = {"NW, 22 lags": bt.diebold_mariano(s, zero)[2], "NW, 250 lags": bt.diebold_mariano(s, zero, 250)[2]}
            lo, hi, _ = bt.block_bootstrap_rate_interval(d, np.ones(T_LEN), n_boot=999, seed=i)
            ps["bootstrap, PW block"] = 0.0 if not lo <= 0.0 <= hi else 1.0
            for b in TERMS:
                ps[f"EWC, B = {b}"] = bt.ewc_test(s, zero, n_terms=b)[2]
            for k, v in ps.items():
                rej[k] += v < 0.05
        r1, r250 = np.mean(acfs, axis=0)
        print(f"| {durations[0]:.0f}, {durations[1]:.0f} | {r1:.2f} | {r250:.1f} | "
              + " | ".join(f"{100 * rej[k] / args.reps:.1f}%" for k in names) + " |", flush=True)

    print("\nPower of EWC (durations 500, 150; d shifted by a constant delta):\n")
    print("| delta | " + " | ".join(f"B = {b}" for b in TERMS) + " |")
    print("|---" * (len(TERMS) + 1) + "|")
    for delta in (0.05, 0.10, 0.15):
        rej = dict.fromkeys(TERMS, 0)
        for _ in range(args.reps):
            s = pd.Series(simulate(rng, (500.0, 150.0), 1.0, delta))
            zero = pd.Series(np.zeros(T_LEN))
            for b in TERMS:
                rej[b] += bt.ewc_test(s, zero, n_terms=b)[2] < 0.05
        print(f"| {delta:.2f} | " + " | ".join(f"{100 * rej[b] / args.reps:.0f}%" for b in TERMS) + " |", flush=True)


if __name__ == "__main__":
    main()
