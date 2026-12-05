"""The common engine: rolling out-of-sample forecasting for any RiskModel."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .base import Key, RiskModel


@dataclass(frozen=True)
class EngineConfig:
    window: int
    alphas: tuple[float, ...]
    seed: int
    refit_every: int | None = None  # None: use the model's own default
    use_fast_path: bool = True


def _rng(seed: int, symbol: str, refit_index: int) -> np.random.Generator:
    """Independent, reproducible stream per (seed, symbol, refit)."""
    return np.random.default_rng([seed, zlib.crc32(symbol.encode()), refit_index])


def forecast(model: RiskModel, returns: pd.Series, cfg: EngineConfig, symbol: str = "") -> pd.DataFrame:
    """Rolling one-day-ahead forecasts.

    The row for date ``returns.index[i]`` (i >= window) is produced from ``returns[:i]`` only:
    the model receives slices that end strictly before day i. Output columns are
    MultiIndex ``(measure, alpha)``; index is ``returns.index[cfg.window:]``.

    ``train_window`` is a maximum. Beyond the engine window, early fits use all the history there
    is (at least ``cfg.window`` returns), which grows to ``train_window`` and then rolls, so every
    method forecasts the same dates.
    """
    if not returns.index.is_monotonic_increasing or returns.isna().any():
        raise ValueError("returns must be sorted and NaN-free")
    r = returns.to_numpy(dtype=np.float64)
    n, w = len(r), cfg.window
    if n <= w:
        raise ValueError(f"need more than window={w} returns, got {n}")
    alphas = tuple(cfg.alphas)
    keys: list[Key] = sorted((m, a) for m in model.measures for a in alphas)
    refit_every = cfg.refit_every or model.refit_every
    train_len = model.train_window or w
    lookback = model.lookback or w
    if lookback > w:
        raise ValueError("lookback must not exceed the engine window")

    days = np.arange(w, n)
    out: dict[Key, np.ndarray]

    fast = None
    if cfg.use_fast_path and refit_every == 1 and train_len == w and lookback == w:
        windows = np.lib.stride_tricks.sliding_window_view(r[:-1], w)  # row i = r[i : i + w]
        fast = model.forecast_windows(windows, alphas)
    if fast is not None:
        out = {k: np.asarray(fast[k], dtype=np.float64) for k in keys}
    else:
        out = {k: np.empty(len(days)) for k in keys}
        params = None
        for j, t in enumerate(days):
            if j % refit_every == 0:
                params = model.fit(r[max(0, t - train_len):t], _rng(cfg.seed, symbol, j // refit_every))
            pred = model.predict(params, r[t - lookback:t], alphas)
            for k in keys:
                out[k][j] = pred[k]

    cols = pd.MultiIndex.from_tuples(keys, names=["measure", "alpha"])
    return pd.DataFrame({k: out[k] for k in keys}, index=returns.index[w:], columns=cols)


def flatten(frame: pd.DataFrame) -> pd.DataFrame:
    """MultiIndex columns -> 'var_0.01' style, for parquet/CSV."""
    out = frame.copy()
    out.columns = [f"{m}_{a:g}" for m, a in frame.columns]
    return out


def unflatten(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.columns = pd.MultiIndex.from_tuples(
        [(c.split("_", 1)[0], float(c.split("_", 1)[1])) for c in frame.columns], names=["measure", "alpha"])
    return out


def run_many(models: dict[str, RiskModel], returns: dict[str, pd.Series], cfg: EngineConfig,
             out_dir=None) -> dict[tuple[str, str], pd.DataFrame]:
    """Run every model on every symbol; optionally write ``out_dir/<symbol>/<model>.parquet``."""
    from pathlib import Path

    results = {}
    for symbol, series in returns.items():
        for name, model in models.items():
            frame = forecast(model, series, cfg, symbol=symbol)
            results[(symbol, name)] = frame
            if out_dir is not None:
                path = Path(out_dir) / symbol / f"{name}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                flatten(frame).to_parquet(path)
    return results


def check_fast_path(model: RiskModel, returns: pd.Series, cfg: EngineConfig, rtol: float = 0.0) -> None:
    """Assert the vectorized path equals the loop path (call in tests of models that define one)."""
    import dataclasses

    fast = forecast(model, returns, cfg)
    slow = forecast(model, returns, dataclasses.replace(cfg, use_fast_path=False))
    np.testing.assert_allclose(fast.to_numpy(), slow.to_numpy(), rtol=rtol, atol=0.0)
