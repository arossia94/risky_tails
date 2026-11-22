import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from tailrisk.engine import EngineConfig, forecast, validate_output  # noqa: E402
from tailrisk.methods.qcnn import QuantileCNN, _QCNNNet, pinball_loss  # noqa: E402

ALPHAS = (0.01, 0.025, 0.05)
# Small network and short training so the suite stays fast (receptive field 8, lookback 16).
SMALL = dict(lookback=16, n_layers=3, channels=4, batch_size=32, max_epochs=5, patience=3)


@pytest.fixture
def returns():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2000-01-03", periods=300)
    return pd.Series(rng.standard_t(4, size=300) * 0.01, index=idx)


def test_contract_and_determinism(returns):
    cfg = EngineConfig(window=150, alphas=ALPHAS, seed=11, refit_every=50)
    a = forecast(QuantileCNN(**SMALL), returns, cfg, symbol="X")
    validate_output(a, returns, cfg.window, ("var",), cfg.alphas)
    b = forecast(QuantileCNN(**SMALL), returns, cfg, symbol="X")
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    c = forecast(QuantileCNN(**SMALL), returns, cfg, symbol="Y")
    assert not a.equals(c), "different symbols get different random streams"


def test_default_refit_and_train_window(returns):
    m = QuantileCNN(**SMALL, train_window=120, refit_every=40)
    out = forecast(m, returns, EngineConfig(window=150, alphas=ALPHAS, seed=1))
    validate_output(out, returns, 150, ("var",), ALPHAS)
    v = out[("var", 0.05)].to_numpy()
    assert QuantileCNN.refit_every == 250
    assert len(np.unique(v[:40])) > 1, "forecasts move with the lookback between refits"


def test_real_symbol():
    from tailrisk import config, data
    try:
        r = data.log_returns(data.load_prices(["KO"])["KO"]).loc[config.START:config.END]
    except Exception:
        pytest.skip("data not downloaded")
    r = r.iloc[: config.WINDOW + 120]
    cfg = EngineConfig(window=config.WINDOW, alphas=config.ALPHAS, seed=config.SEED, refit_every=60)
    out = forecast(QuantileCNN(**SMALL), r, cfg, "KO")
    validate_output(out, r, cfg.window, ("var",), cfg.alphas)


def test_iid_normal_var_known_answer():
    x = np.random.default_rng(3).standard_normal(3000)
    # Bias initialization off: the network has to learn the quantile through the pinball loss.
    m = QuantileCNN(alphas=(0.05,), lookback=16, n_layers=3, channels=4, max_epochs=40, patience=40,
                    init_quantile_bias=False)
    p = m.fit(x, np.random.default_rng(0))
    recent = np.random.default_rng(4).standard_normal((50, 16))
    v = np.mean([m.predict(p, w, (0.05,))[("var", 0.05)] for w in recent])
    assert v == pytest.approx(1.645, abs=0.25)


def test_no_quantile_crossing():
    m = QuantileCNN(alphas=(0.01, 0.02, 0.025, 0.05, 0.1), **SMALL)
    x = np.random.default_rng(5).standard_t(3, size=400) * 0.02
    p = m.fit(x, np.random.default_rng(0))
    rng = np.random.default_rng(6)
    for scale in (0.01, 0.1, 10.0):  # including inputs ~500 sd outside the training range
        for _ in range(20):
            q = m.quantiles(p, rng.standard_normal(16) * scale)
            assert np.all(np.diff(q) >= 0)  # never crosses
            if scale < 1:
                assert np.all(np.diff(q) > 0)  # strictly ordered in range (softplus can underflow far out)
    # The untrained network with random weights is monotone too (by construction).
    net = _QCNNNet(3, 4, 2, 4)
    out = net(torch.randn(8, 32) * 100)
    assert torch.all(out[:, 1:] >= out[:, :-1])


def test_no_leakage_params_do_not_alias_train():
    x = np.random.default_rng(7).standard_normal(200) * 0.01
    m = QuantileCNN(**SMALL)
    p = m.fit(x, np.random.default_rng(0))
    state = {k: v.clone() for k, v in p["net"].state_dict().items()}
    mu, sd = p["mu"], p["sd"]
    recent = x[-16:].copy()
    before = m.predict(p, recent, ALPHAS)
    x[:] = 123.0  # mutate the caller's array after fit
    assert p["mu"] == mu and p["sd"] == sd
    for k, v in p["net"].state_dict().items():
        assert torch.equal(v, state[k])
    assert m.predict(p, recent, ALPHAS) == before


def test_fit_is_pure_function_of_inputs():
    x = np.random.default_rng(8).standard_normal(200) * 0.01
    m = QuantileCNN(**SMALL)
    a = m.predict(m.fit(x, np.random.default_rng(1)), x[-16:], ALPHAS)
    m.fit(x[::-1] * 5, np.random.default_rng(2))  # an unrelated fit in between
    b = m.predict(m.fit(x, np.random.default_rng(1)), x[-16:], ALPHAS)
    assert a == b


def test_predict_raises_for_untrained_alpha():
    x = np.random.default_rng(9).standard_normal(200)
    m = QuantileCNN(alphas=(0.01, 0.05), **SMALL)
    p = m.fit(x, np.random.default_rng(0))
    m.predict(p, x[-16:], (0.05, 0.01))
    with pytest.raises(ValueError, match="not trained"):
        m.predict(p, x[-16:], (0.025,))


def test_causal_receptive_field():
    torch.manual_seed(0)
    net = _QCNNNet(3, 4, 2, 2)
    assert net.receptive_field == 8
    x = torch.randn(1, 32)
    y = net(x)[0, :, -1]
    x2 = x.clone()
    x2[0, :-8] += 5.0  # outside the receptive field of the last output
    assert torch.equal(net(x2)[0, :, -1], y)
    x3 = x.clone()
    x3[0, -8:] += 5.0  # inside it (fixed seed, so not every ReLU is dead)
    assert not torch.equal(net(x3)[0, :, -1], y)
    x4 = x.clone()
    x4[0, 10] += 5.0  # a future input never changes an earlier output
    assert torch.equal(net(x4)[0, :, :10], net(x)[0, :, :10])


def test_pinball_loss_minimized_at_sample_quantile():
    y = torch.tensor(np.random.default_rng(10).standard_normal(4001))
    tau = torch.tensor([0.05], dtype=torch.float64)
    grid = np.linspace(-2.5, -1.0, 301)
    losses = [float(pinball_loss(torch.full((len(y), 1), g, dtype=torch.float64), y, tau)) for g in grid]
    best = grid[int(np.argmin(losses))]
    assert best == pytest.approx(np.quantile(y.numpy(), 0.05), abs=0.01)


def test_thread_setting_restored_and_validation():
    n = torch.get_num_threads()
    m = QuantileCNN(**SMALL)
    m.fit(np.random.default_rng(0).standard_normal(200), np.random.default_rng(0))
    assert torch.get_num_threads() == n
    with pytest.raises(ValueError):
        QuantileCNN(lookback=32)  # shorter than the paper network's receptive field (64)
    with pytest.raises(ValueError):
        QuantileCNN(alphas=(0.05, 0.05))
    with pytest.raises(ValueError):
        m.fit(np.zeros(20), np.random.default_rng(0))
