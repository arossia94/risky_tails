import numpy as np
import pandas as pd
import pytest

from tailrisk.engine import EngineConfig, check_fast_path, forecast, validate_output
from tailrisk.methods.historical import HistoricalSimulation

CFG = EngineConfig(window=200, alphas=(0.01, 0.025, 0.05), seed=3)


@pytest.fixture
def returns():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2000-01-03", periods=600)
    return pd.Series(rng.standard_t(4, size=600) * 0.01, index=idx)


def test_contract(returns):
    out = forecast(HistoricalSimulation(), returns, CFG)
    validate_output(out, returns, CFG.window, ("var", "es"), CFG.alphas)


def test_determinism(returns):
    a = forecast(HistoricalSimulation(), returns, CFG)
    b = forecast(HistoricalSimulation(), returns, CFG)
    pd.testing.assert_frame_equal(a, b)


def test_fast_path(returns):
    check_fast_path(HistoricalSimulation(), returns, CFG, rtol=1e-15)


def test_hand_computation():
    # window of 20 values: -10, -9, ..., 9 (percent-ish units); alpha = 0.1
    w = np.arange(-10, 10, dtype=float)
    rng = np.random.default_rng(0)
    w = rng.permutation(w)
    m = HistoricalSimulation()
    out = m.predict(m.fit(w, rng), w, (0.1,))
    # linear quantile at position (20-1)*0.1 = 1.9 -> between -9 and -8: -9 + 0.9 = -8.1
    assert out[("var", 0.1)] == pytest.approx(8.1)
    # values <= -8.1 are -10 and -9 -> mean -9.5
    assert out[("es", 0.1)] == pytest.approx(9.5)


def test_real_symbol():
    from tailrisk import config, data
    try:
        r = data.log_returns(data.load_prices(["KO"])["KO"]).loc[config.START:config.END]
    except Exception:
        pytest.skip("data not downloaded")
    r = r.iloc[:1500]
    cfg = EngineConfig(window=config.WINDOW, alphas=config.ALPHAS, seed=config.SEED)
    validate_output(forecast(HistoricalSimulation(), r, cfg, "KO"), r, cfg.window, ("var", "es"), cfg.alphas)
