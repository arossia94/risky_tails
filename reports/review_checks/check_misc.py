"""Smaller checks: Gaussian fast path bit-identity, torch deterministic flag left on, the cost of
EmpiricalHDI nesting on real data, the range of the stored levels, and extreme returns in the data.

Run: .venv\\Scripts\\python reports/review_checks/check_misc.py
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _common import ALPHAS, SYMBOLS, WINDOW, my_returns, stored  # noqa: E402

from tailrisk.engine import EngineConfig, forecast  # noqa: E402
from tailrisk.methods.hdi import sample_hdi  # noqa: E402
from tailrisk.methods.parametric import Gaussian  # noqa: E402

R = {s: my_returns(s) for s in SYMBOLS}

print("1. Gaussian: fast path vs loop on real data (spec: identical)")
cfg = EngineConfig(window=WINDOW, alphas=ALPHAS, seed=1)
for s in ("KO", "QQQ", "DBK.DE"):
    fast = forecast(Gaussian(), R[s], cfg, s)
    slow = forecast(Gaussian(), R[s], dataclasses.replace(cfg, use_fast_path=False), s)
    a, b = fast.to_numpy(), slow.to_numpy()
    neq = int((a != b).sum())
    print(f"   {s}: entries not bit-equal {neq} of {a.size}; max rel diff {np.max(np.abs(a - b) / np.abs(b)):.1e}")

print("2. torch.use_deterministic_algorithms after a QuantileCNN fit")
import torch  # noqa: E402

from tailrisk.methods.qcnn import QuantileCNN  # noqa: E402
print("   before:", torch.are_deterministic_algorithms_enabled())
QuantileCNN(max_epochs=1).fit(R["KO"].to_numpy()[:1000], np.random.default_rng(0))
print("   after fit (never restored):", torch.are_deterministic_algorithms_enabled())

print("3. EmpiricalHDI nesting on real data: bound at each alpha computed with all alphas vs alone")
tot = {a: 0 for a in ALPHAS}
dv = {a: 0 for a in ALPHAS}
N = 0
for s in SYMBOLS:
    r = R[s].to_numpy()
    W = np.sort(np.lib.stride_tricks.sliding_window_view(r[:-1], WINDOW), axis=1)
    rows = np.arange(len(W))
    nested = sample_hdi(W, ALPHAS, nested=True)
    st = stored(s, "hdi_empirical")
    rt = r[WINDOW:]
    N += len(W)
    for a in ALPHAS:
        alone = sample_hdi(W, [a], nested=False)[a]
        lo_n, lo_a = W[rows, nested[a]], W[rows, alone]
        assert np.array_equal(-lo_n, st[f"var_{a:g}"].to_numpy())
        tot[a] += int((lo_n != lo_a).sum())
        dv[a] += int((rt < lo_n).sum() - (rt < lo_a).sum())
print(f"   days {N}; days where the nested bound differs from the alone bound: {tot}; "
      f"violation count difference (nested - alone): {dv}")

print("4. Stored levels within [0, 2 alpha]?")
for m in ("hdi_empirical", "hdi_kde"):
    for a in ALPHAS:
        lv = np.concatenate([stored(s, m)[f"level_{a:g}"].to_numpy() for s in SYMBOLS])
        print(f"   {m} a={a}: min {lv.min():.6f}, max {lv.max():.6f} (2a = {2 * a}), "
              f"share > 2a: {np.mean(lv > 2 * a):.2e}, share == 0: {np.mean(lv == 0):.2e}")

print("5. Extreme daily log returns in the data (|r| > 0.25)")
for s in SYMBOLS:
    big = R[s][R[s].abs() > 0.25]
    if len(big):
        print(f"   {s}: {[(str(d.date()), round(float(v), 3)) for d, v in big.items()]}")
print("   zero-return share by symbol (first 1000 / all):",
      {s: (round(float((R[s].iloc[:1000] == 0).mean()), 3), round(float((R[s] == 0).mean()), 3)) for s in SYMBOLS})
