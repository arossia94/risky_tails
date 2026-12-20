"""What the explorer page shows, computed with the project's own methods.

The user picks a symbol, a window length and the window's last day. The forecast day is the next
trading day. Nothing is re-implemented here:

- :meth:`Explorer.day` calls each method's ``fit`` and ``predict`` on the chosen window and adds the
  next-day return distribution behind the forecast;
- :meth:`Explorer.path` runs ``engine.forecast`` over the days that follow, so the window rolls
  forward one day at a time, as in the backtest, with the chosen length.

The CNNs take too long to train on request. Their numbers are the saved backtest forecasts
(``reports/forecasts/``), from their own training history and not from the chosen window, and they
exist only for the backtest's days. They predict quantiles, so there is no distribution to show.

Positions: ``end`` is the index of the forecast day in the symbol's return series, so the window is
``r[end - window:end]``. ``end == len(r)`` is the day after the last return in the data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

from .. import config, data, methods, plots, run
from ..engine import EngineConfig, forecast, unflatten
from ..methods import hdi

LIVE = ("historical", "gaussian", "student_t", "hdi_empirical", "hdi_kde", "kde_quantile")
SAVED = ("qcnn", "qcnn_w1000")
MIN_WINDOW, MAX_WINDOW, MAX_DAYS = 100, 2500, 1000
GRID_POINTS = 1201  # points of the density curves sent to the page

# The report's method colours (plots.METHOD_COLORS), stepped for a dark background: the dark column
# of the same reference palette.
DARK_COLORS = dict(zip(plots.METHODS, ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23",
                                       "#9887ef", "#eb6263"]))


def _floats(x) -> list[float | None]:
    """JSON-ready floats, with ``None`` for missing values."""
    return [float(v) if np.isfinite(v) else None for v in np.asarray(x, dtype=np.float64)]


def _by_alpha(pred, measure: str) -> dict[str, float] | None:
    out = {str(a): float(pred[(measure, a)]) for a in config.ALPHAS if (measure, a) in pred}
    return out or None


class Explorer:
    def __init__(self, forecasts_dir: Path | None = None):
        self.forecasts_dir = Path(forecasts_dir) if forecasts_dir else data.REPORTS_DIR / "forecasts"
        local = data.local_symbols()
        self.symbols = [s for s in config.UNIVERSE if s in local] + [s for s in local if s not in config.UNIVERSE]
        self._returns: dict[str, pd.Series] = {}
        self._saved: dict[tuple[str, str], pd.DataFrame | None] = {}

    # ------------------------------------------------------------------ inputs
    def returns(self, symbol: str) -> pd.Series:
        if symbol not in self.symbols:  # also keeps request text out of file paths
            raise ValueError(f"unknown symbol {symbol!r}")
        if symbol not in self._returns:
            self._returns[symbol] = run.load_returns([symbol])[symbol]
        return self._returns[symbol]

    def saved(self, symbol: str, method: str) -> pd.DataFrame | None:
        """The backtest's forecasts of ``method``, or None if that run is not on this machine."""
        key = (symbol, method)
        if key not in self._saved:
            path = self.forecasts_dir / symbol / f"{method}.parquet"
            self._saved[key] = unflatten(pd.read_parquet(path)) if path.exists() else None
        return self._saved[key]

    def _window(self, symbol: str, end: int, window: int) -> tuple[pd.Series, np.ndarray]:
        r = self.returns(symbol)
        if not MIN_WINDOW <= window <= MAX_WINDOW:
            raise ValueError(f"window must be between {MIN_WINDOW} and {MAX_WINDOW} days")
        if not window <= end <= len(r):
            raise ValueError(f"end must be between window={window} and {len(r)}")
        return r, r.to_numpy(dtype=np.float64)[end - window:end]

    # ------------------------------------------------------------------ outputs
    def meta(self) -> dict:
        return {
            "symbols": self.symbols,
            "alphas": list(config.ALPHAS),
            "default_window": config.WINDOW,
            "min_window": MIN_WINDOW, "max_window": MAX_WINDOW,
            "methods": [{"name": m, "label": plots.METHOD_LABELS[m], "short": plots.METHOD_SHORT[m],
                         "color": plots.METHOD_COLORS[m], "dark": DARK_COLORS[m],
                         "line": plots.METHOD_LINESTYLES[m], "live": m in LIVE} for m in LIVE + SAVED],
        }

    def series(self, symbol: str) -> dict:
        r = self.returns(symbol)
        return {"symbol": symbol, "dates": [d.strftime("%Y-%m-%d") for d in r.index], "returns": _floats(r)}

    def day(self, symbol: str, end: int, window: int) -> dict:
        """Forecast of every method for the day after the window, with its return distribution."""
        r, train = self._window(symbol, end, window)
        alphas = tuple(config.ALPHAS)
        out: dict[str, dict] = {}
        for name in LIVE:
            model = methods.get(name)()
            params = model.fit(train, np.random.default_rng(config.SEED))  # these methods draw nothing
            pred = model.predict(params, train, alphas)
            out[name] = {k: _by_alpha(pred, k) for k in ("var", "es", "level")}
            if name == "gaussian":
                out[name]["params"] = {"mu": params[0], "sigma": params[1]}
            elif name == "student_t":
                out[name]["params"] = dict(zip(("mu", "s", "nu"), params))

        # HDI regions: the sample interval, and the (possibly several) pieces of the KDE region.
        s = np.sort(train)[None, :]
        starts = hdi.sample_hdi(s, alphas)
        out["hdi_empirical"]["region"] = {
            str(a): [[float(s[0, i[0]]), float(s[0, i[0] + hdi.hdi_count(window, 1 - 2 * a) - 1])]]
            for a, i in starts.items()}
        regions = {a: hdi.kde_hdr(train, a) for a in alphas}
        out["hdi_kde"]["region"] = {str(a): [list(p) for p in pieces] for a, (pieces, _) in regions.items()}
        out["hdi_kde"]["threshold"] = {str(a): c for a, (_, c) in regions.items()}

        actual = float(r.iloc[end]) if end < len(r) else 0.0
        x, curves = self._curves(train, out, actual)
        for name in SAVED:
            frame = self.saved(symbol, name)
            if frame is None:
                out[name] = {"missing": "No saved backtest forecasts on this machine."}
            elif end == len(r):
                out[name] = {"missing": "No saved forecast for the day after the data ends."}
            elif r.index[end] not in frame.index:
                out[name] = {"missing": f"The backtest starts on {frame.index[0]:%Y-%m-%d}."}
            else:
                out[name] = {"var": _by_alpha(frame.loc[r.index[end]], "var"), "es": None, "level": None}
        return {"symbol": symbol, "end": end, "window": window, "x": _floats(x), "curves": curves, "methods": out}

    @staticmethod
    def _curves(train: np.ndarray, out: dict[str, dict], actual: float) -> tuple[np.ndarray, dict]:
        """Density and CDF of the smooth distributions on one grid that covers the window, every ES and the
        actual return."""
        h = hdi.bandwidth(train[None, :])
        x0, dx, f = hdi.kde_grid(train[None, :], h, 2048, 6.0)  # the defaults of hdi_kde
        worst = max(v for m in LIVE for v in out[m]["es"].values())
        pad = 6 * h[0]
        low = min(train.min() - pad, -1.2 * worst, actual - pad)
        high = max(train.max() + pad, 1.2 * worst, actual + pad)
        x = np.linspace(low, high, GRID_POINTS)
        mu, sigma = out["gaussian"]["params"].values()
        t_mu, t_s, nu = out["student_t"]["params"].values()
        kde = {"pdf": _floats(np.interp(x, x0[0] + dx[0] * np.arange(f.shape[1]), f[0], left=0.0, right=0.0)),
               "cdf": _floats(ndtr((x[:, None] - train) / h[0]).mean(axis=1))}
        for name in ("hdi_kde", "kde_quantile"):
            out[name]["params"] = {"h": float(h[0])}
        return x, {
            "gaussian": {"pdf": _floats(stats.norm.pdf(x, mu, sigma)), "cdf": _floats(stats.norm.cdf(x, mu, sigma))},
            "student_t": {"pdf": _floats(stats.t.pdf(x, nu, t_mu, t_s)), "cdf": _floats(stats.t.cdf(x, nu, t_mu, t_s))},
            "hdi_kde": kde, "kde_quantile": kde,
        }

    def path(self, symbol: str, end: int, window: int, days: int) -> dict:
        """VaR of every method for each of the ``days`` days from ``end`` on, the window rolling along.

        The engine applies each method's own refit schedule, counted from ``end``: Student-t refits
        every 5 days, the others daily.
        """
        r, _ = self._window(symbol, end, window)
        if not 1 <= days <= MAX_DAYS:
            raise ValueError(f"days must be between 1 and {MAX_DAYS}")
        part = r.iloc[end - window:end + days]
        ahead = part.index[window:]
        out: dict[str, dict] = {}
        if len(ahead):
            cfg = EngineConfig(window=window, alphas=tuple(config.ALPHAS), seed=config.SEED)
            frames = {m: forecast(methods.get(m)(), part, cfg, symbol=symbol) for m in LIVE}
            frames |= {m: f.reindex(ahead) for m in SAVED if (f := self.saved(symbol, m)) is not None}
            out = {m: {str(a): _floats(f[("var", a)]) for a in config.ALPHAS} for m, f in frames.items()}
        return {"symbol": symbol, "end": end, "window": window, "days": len(ahead), "var": out}
