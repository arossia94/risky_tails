import numpy as np
import pandas as pd
import pytest

from tailrisk.engine import EngineConfig, RiskModel, check_fast_path, flatten, forecast, unflatten, validate_output


class EmpiricalQuantile(RiskModel):
    """Test double: historical VaR plus a noise term that exercises the rng plumbing."""

    name = "test_quantile"
    measures = ("var", "es")

    def __init__(self, noise: float = 0.0, fast: bool = True):
        self.noise, self.fast = noise, fast

    def fit(self, train, rng):
        return {"sorted": np.sort(train), "eps": self.noise * rng.random()}

    def predict(self, params, recent, alphas):
        s, out = params["sorted"], {}
        for a in alphas:
            q = np.quantile(s, a)
            out[("var", a)] = -q + params["eps"]
            out[("es", a)] = -s[s <= q].mean() + params["eps"]
        return out

    def forecast_windows(self, windows, alphas):
        if not self.fast or self.noise:
            return None
        out = {}
        for a in alphas:
            q = np.quantile(windows, a, axis=1)
            mask = windows <= q[:, None]
            out[("var", a)] = -q
            out[("es", a)] = -(windows * mask).sum(axis=1) / mask.sum(axis=1)
        return out


@pytest.fixture
def returns():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2000-01-03", periods=400)
    return pd.Series(rng.standard_t(4, size=400) * 0.01, index=idx)


CFG = EngineConfig(window=100, alphas=(0.01, 0.05), seed=1)


def test_contract(returns):
    out = forecast(EmpiricalQuantile(), returns, CFG)
    validate_output(out, returns, CFG.window, ("var", "es"), CFG.alphas)


def test_no_lookahead(returns):
    base = forecast(EmpiricalQuantile(fast=False), returns, CFG)
    t = 250
    bumped = returns.copy()
    bumped.iloc[t:] += 1.0
    other = forecast(EmpiricalQuantile(fast=False), bumped, CFG)
    # rows for days <= t only use returns before t
    k = t - CFG.window
    pd.testing.assert_frame_equal(base.iloc[: k + 1], other.iloc[: k + 1])
    assert not base.iloc[k + 1:].equals(other.iloc[k + 1:])


def test_fast_path_matches_loop(returns):
    check_fast_path(EmpiricalQuantile(), returns, CFG, rtol=1e-15)


def test_refit_schedule_and_determinism(returns):
    cfg = EngineConfig(window=100, alphas=(0.05,), seed=7, refit_every=10)
    a = forecast(EmpiricalQuantile(noise=1e-3), returns, cfg, symbol="X")
    b = forecast(EmpiricalQuantile(noise=1e-3), returns, cfg, symbol="X")
    pd.testing.assert_frame_equal(a, b)
    # params (the fitted sorted window) are reused within each block of 10 days
    var = a[("var", 0.05)].to_numpy()
    assert np.all(var[1:10] == var[0])
    c = forecast(EmpiricalQuantile(noise=1e-3), returns, cfg, symbol="Y")
    assert not a.equals(c), "different symbols get different random streams"


def test_flatten_roundtrip(returns):
    out = forecast(EmpiricalQuantile(), returns, CFG)
    pd.testing.assert_frame_equal(unflatten(flatten(out)), out)
