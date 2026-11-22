"""Historical simulation: empirical VaR and ES of the rolling window."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from tailrisk.engine.base import Key, RiskModel


def _var_es_sorted(s: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """VaR and ES from sorted windows ``s`` of shape (n, w) (ascending along axis 1).

    The same code serves the 1-row loop path and the many-row fast path, so they agree to the bit.
    """
    q = np.quantile(s, alpha, axis=1, method="linear")
    mask = s <= q[:, None]  # never empty: the minimum is <= q
    es = (s * mask).sum(axis=1) / mask.sum(axis=1)
    return -q, -es


class HistoricalSimulation(RiskModel):
    """Historical simulation (non-parametric).

    Assumes returns in the next day are drawn from the empirical distribution of the last
    ``window`` returns (i.i.d., no model).

    - VaR_alpha = -q_alpha, with q_alpha the empirical quantile, numpy ``method="linear"``
      (Hyndman-Fan type 7: interpolation between order statistics at position (n-1)*alpha).
    - ES_alpha = -mean(window returns <= q_alpha). With linear interpolation the minimum is always
      <= q_alpha, so the set is never empty and ES >= VaR.
    """

    name = "historical"
    measures = ("var", "es")
    refit_every = 1  # fit only sorts the window; refitting daily is free

    def fit(self, train: np.ndarray, rng: np.random.Generator) -> Any:
        return np.sort(np.asarray(train, dtype=np.float64))[None, :]

    def predict(self, params: Any, recent: np.ndarray, alphas: Sequence[float]) -> dict[Key, float]:
        out: dict[Key, float] = {}
        for a in alphas:
            v, e = _var_es_sorted(params, a)
            out[("var", a)] = float(v[0])
            out[("es", a)] = float(e[0])
        return out

    def forecast_windows(self, windows: np.ndarray, alphas: Sequence[float]) -> dict[Key, np.ndarray]:
        s = np.sort(windows, axis=1)
        out: dict[Key, np.ndarray] = {}
        for a in alphas:
            out[("var", a)], out[("es", a)] = _var_es_sorted(s, a)
        return out
