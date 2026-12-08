import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tailrisk.engine import EngineConfig, check_fast_path, forecast, validate_output
from tailrisk.methods.parametric import Gaussian, StudentT

CFG = EngineConfig(window=200, alphas=(0.01, 0.025, 0.05), seed=3)
CFG_T = EngineConfig(window=200, alphas=(0.01, 0.025, 0.05), seed=3, refit_every=20)


@pytest.fixture
def returns():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2000-01-03", periods=500)
    return pd.Series(rng.standard_t(4, size=500) * 0.01, index=idx)


@pytest.mark.parametrize("model,cfg", [(Gaussian(), CFG), (StudentT(), CFG_T)])
def test_contract_and_determinism(model, cfg, returns):
    a = forecast(model, returns, cfg)
    validate_output(a, returns, cfg.window, ("var", "es"), cfg.alphas)
    pd.testing.assert_frame_equal(a, forecast(model, returns, cfg))


def test_gaussian_fast_path(returns):
    check_fast_path(Gaussian(), returns, CFG, rtol=0.0)  # bit-identical, as the spec requires


def test_gaussian_known_answer():
    x = np.random.default_rng(1).standard_normal(200_000)
    m = Gaussian()
    out = m.predict(m.fit(x, np.random.default_rng(0)), x, (0.05,))
    assert out[("var", 0.05)] == pytest.approx(1.645, abs=0.02)
    assert out[("es", 0.05)] == pytest.approx(2.063, abs=0.02)


def test_t_formulas_vs_numerical_integration():
    mu, s, nu = 0.001, 0.02, 5.0
    out = StudentT().predict((mu, s, nu), None, (0.05,))
    q = mu + s * stats.t.ppf(0.05, nu)
    assert out[("var", 0.05)] == pytest.approx(-q)
    d = stats.t(nu, loc=mu, scale=s)
    es_num = d.expect(lambda x: x, ub=q) / 0.05
    assert out[("es", 0.05)] == pytest.approx(-es_num, rel=1e-6)


def test_t_large_nu_approaches_gaussian():
    x = np.random.default_rng(2).standard_normal(5000) * 0.01
    rng = np.random.default_rng(0)
    t, g = StudentT(), Gaussian()
    pt = t.predict(t.fit(x, rng), x, (0.01, 0.05))
    pg = g.predict(g.fit(x, rng), x, (0.01, 0.05))
    for k in pg:
        assert pt[k] == pytest.approx(pg[k], rel=0.05)


def test_t_recovers_nu():
    x = stats.t.rvs(4, size=20_000, random_state=5) * 0.01
    mu, s, nu = StudentT().fit(x, np.random.default_rng(0))
    assert nu == pytest.approx(4, rel=0.15)
    assert s == pytest.approx(0.01, rel=0.05)
    assert abs(mu) < 5e-4


def test_t_fit_independent_of_history():
    x = stats.t.rvs(5, size=1000, random_state=6) * 0.01
    m = StudentT()
    first = m.fit(x, np.random.default_rng(0))
    m.fit(x[::-1] * 3, np.random.default_rng(1))  # a "previous fit" must not matter
    assert m.fit(x, np.random.default_rng(99)) == first


def test_real_symbol():
    from tailrisk import config, data
    try:
        r = data.log_returns(data.load_prices(["KO"])["KO"]).loc[config.START:config.END]
    except Exception:
        pytest.skip("data not downloaded")
    r = r.iloc[:1300]
    for model, re in [(Gaussian(), 1), (StudentT(), 20)]:
        cfg = EngineConfig(window=config.WINDOW, alphas=config.ALPHAS, seed=config.SEED, refit_every=re)
        validate_output(forecast(model, r, cfg, "KO"), r, cfg.window, ("var", "es"), cfg.alphas)
