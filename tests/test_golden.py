"""Regression test: every method reproduces its golden forecasts (``tests/golden/``).

The golden files were written by ``benchmarks/make_golden.py`` before any performance work; the
configuration (symbols, window, alphas, seed, and the reduced length for the CNNs) is read from
``tests/golden/manifest.json``. Performance changes must keep these tests green
(``docs/performance.md``).

- Deterministic methods: full period on all golden symbols, compared bit for bit (``RTOL``
  lists any method allowed a documented floating-point reordering; none so far).
- CNNs: the golden files cover the first ``n_returns`` (2751) returns of each symbol. By default
  only a prefix is recomputed (KO, first 1251 returns: two refits, so ``qcnn`` and
  ``qcnn_w1000`` already differ), which must equal the first rows of the golden file: the
  forecasts before day t depend only on returns before t. Set ``TAILRISK_GOLDEN_FULL=1`` to
  recompute the full golden configuration (about 8 minutes on one core). Bit-identical, CPU.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tailrisk.engine import EngineConfig, forecast, unflatten

GOLDEN = Path(__file__).resolve().parent / "golden"
MANIFEST = json.loads((GOLDEN / "manifest.json").read_text(encoding="utf8"))
FULL = os.environ.get("TAILRISK_GOLDEN_FULL", "") not in ("", "0")
CNN_PREFIX = {"symbol": "KO", "n_returns": 1251}

# Allowed relative difference per method (0: bit-identical). Any entry needs a log entry in
# docs/performance.md explaining why the reordering is mathematically equivalent.
RTOL: dict[str, float] = {}


@pytest.fixture(scope="module")
def returns():
    from tailrisk import run

    try:
        return run.load_returns(MANIFEST["symbols"])
    except (FileNotFoundError, OSError, KeyError) as exc:
        pytest.skip(f"data not downloaded: {exc}")


def _cases():
    for method, spec in MANIFEST["methods"].items():
        for symbol in MANIFEST["symbols"]:
            n = spec["n_returns"]
            if n is not None and not FULL:
                if symbol != CNN_PREFIX["symbol"]:
                    continue
                n = CNN_PREFIX["n_returns"]
            yield pytest.param(method, symbol, n, id=f"{method}-{symbol}-{n or 'full'}")


@pytest.mark.parametrize("method,symbol,n", list(_cases()))
def test_matches_golden(method, symbol, n, returns):
    from tailrisk import methods

    if method not in methods.available():
        pytest.skip(f"{method} cannot be imported")
    cfg = EngineConfig(window=MANIFEST["window"], alphas=tuple(MANIFEST["alphas"]), seed=MANIFEST["seed"])
    r = returns[symbol] if n is None else returns[symbol].iloc[:n]
    got = forecast(methods.get(method)(), r, cfg, symbol=symbol)
    want = unflatten(pd.read_parquet(GOLDEN / symbol / f"{method}.parquet")).iloc[: len(got)]
    assert len(want) == len(got), "golden file shorter than the recomputed run"
    assert got.index.equals(want.index) and got.columns.equals(want.columns)
    rtol = RTOL.get(method, 0.0)
    if rtol == 0.0:
        bad = got.to_numpy() != want.to_numpy()
        assert not bad.any(), f"{bad.sum()} values differ from golden (max abs diff " \
                              f"{np.max(np.abs(got.to_numpy() - want.to_numpy())):.3g})"
    else:
        np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=rtol, atol=0.0)


def test_run_many_in_worker_processes_matches_golden(returns, tmp_path):
    """``run_many(n_jobs=2)`` computes in worker processes and must write the golden bits. By
    default on the fast deterministic methods; with ``TAILRISK_GOLDEN_FULL=1`` on every golden
    method and symbol (the CNNs on their reduced configuration)."""
    from tailrisk import methods
    from tailrisk.engine import run_many

    names = [m for m in MANIFEST["methods"] if m in methods.available()]
    if not FULL:
        names = [m for m in names if m in ("historical", "gaussian", "hdi_empirical")]
    cfg = EngineConfig(window=MANIFEST["window"], alphas=tuple(MANIFEST["alphas"]), seed=MANIFEST["seed"])
    by_length: dict[int | None, list[str]] = {}
    for name in names:
        by_length.setdefault(MANIFEST["methods"][name]["n_returns"], []).append(name)
    for n, group in by_length.items():
        series = {s: (returns[s] if n is None else returns[s].iloc[:n]) for s in MANIFEST["symbols"]}
        run_many({m: methods.get(m)() for m in group}, series, cfg, out_dir=tmp_path, n_jobs=2)
    for name in names:
        for symbol in MANIFEST["symbols"]:
            got = pd.read_parquet(tmp_path / symbol / f"{name}.parquet")
            want = pd.read_parquet(GOLDEN / symbol / f"{name}.parquet")
            pd.testing.assert_frame_equal(got, want, check_exact=True)
