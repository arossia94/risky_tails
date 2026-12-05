"""The interface every risk method implements. See docs/engine_spec.md for the full contract.

A method is a *pure model*: it never sees a full return series, only the arrays the engine
hands it. That makes lookahead impossible by construction, and leaves rolling, refitting,
seeding, alignment and I/O to one shared place (``tailrisk.engine.core``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np

# "level": the model's own predictive probability P(r < -VaR_alpha), for methods whose VaR is not the
# alpha-quantile by construction (the HDI-VaR). Unitless, in [0, 1].
MEASURES = ("var", "es", "level")

Key = tuple[str, float]  # (measure, alpha)


class RiskModel(ABC):
    """One-day-ahead lower-tail risk model.

    Sign convention: VaR and ES are POSITIVE losses in log-return units.
    A violation on day t is ``r_t < -VaR_t``.

    Class attributes a method may override:

    - ``name``: registry name.
    - ``measures``: subset of MEASURES; "var" is mandatory.
    - ``refit_every``: default refit period in days (1 = refit daily).
    - ``train_window``: maximum length of the array passed to ``fit``; None means the engine window.
      If it exceeds the engine window, early fits get all the history there is (never less than
      the engine window), growing to ``train_window`` and then rolling.
    - ``lookback``: length of the array passed to ``predict``; None means the engine window.
    """

    name: str = "base"
    measures: tuple[str, ...] = ("var",)
    refit_every: int = 1
    train_window: int | None = None
    lookback: int | None = None

    @abstractmethod
    def fit(self, train: np.ndarray, rng: np.random.Generator) -> Any:
        """Estimate parameters from ``train`` (oldest first; all strictly before the refit date).

        Must use only ``rng`` for randomness. Returns an opaque params object for ``predict``.
        """

    @abstractmethod
    def predict(self, params: Any, recent: np.ndarray, alphas: Sequence[float]) -> dict[Key, float]:
        """Forecast for the next day from fitted ``params`` and the most recent returns.

        ``recent`` holds the last ``lookback`` returns before the forecast date, oldest first.
        Returns one float per (measure, alpha) for every measure in ``self.measures``.
        """

    def forecast_windows(self, windows: np.ndarray, alphas: Sequence[float]) -> dict[Key, np.ndarray] | None:
        """Optional vectorized fast path for models that refit daily.

        ``windows`` has shape (n_days, window): row i is the window before forecast day i.
        Return arrays of length n_days that are identical to looping ``fit`` + ``predict``,
        or None (the default) to let the engine loop. The engine tests the equivalence.
        """
        return None


def validate_output(out, returns, window: int, measures: Sequence[str], alphas: Sequence[float]) -> None:
    """Assert that an engine output frame follows the contract (used in every method's tests)."""
    expected_index = returns.index[window:]
    assert out.index.equals(expected_index), "index must be returns.index[window:]"
    assert list(out.columns.names) == ["measure", "alpha"], "columns must be MultiIndex (measure, alpha)"
    want = {(m, a) for m in measures for a in alphas}
    assert set(out.columns) == want, f"columns {set(out.columns)} != {want}"
    assert np.isfinite(out.to_numpy()).all(), "forecasts must be finite"
    ordered = sorted(alphas)
    for lo, hi in zip(ordered, ordered[1:]):
        assert (out[("var", lo)] >= out[("var", hi)] - 1e-12).all(), "VaR must be non-increasing in alpha"
    if "es" in measures:
        for a in alphas:
            assert (out[("es", a)] >= out[("var", a)] - 1e-12).all(), "ES must be >= VaR"
    if "level" in measures:
        for a in alphas:
            assert ((out[("level", a)] >= 0) & (out[("level", a)] <= 1)).all(), "level must be in [0, 1]"
