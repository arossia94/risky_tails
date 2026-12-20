"""The explorer shows the methods' own numbers: checked against the engine, the saved backtest and
the distributions it draws."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

from tailrisk import config, data, methods
from tailrisk.engine import EngineConfig, flatten, forecast
from tailrisk.explorer.core import LIVE, SAVED, Explorer
from tailrisk.explorer.server import make_server

N = 700


@pytest.fixture()
def explorer(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    r = pd.Series(0.01 * rng.standard_t(4, N), index=pd.bdate_range("2001-01-01", periods=N))
    monkeypatch.setattr(data, "local_symbols", lambda: ["KO"])
    ex = Explorer(tmp_path)
    ex._returns["KO"] = r
    return ex


@pytest.mark.parametrize("window", [100, 333])
def test_day_and_path_are_the_engine_forecasts(explorer, window):
    r, end = explorer.returns("KO"), 500
    day, path = explorer.day("KO", end, window), explorer.path("KO", end, window, 20)
    cfg = EngineConfig(window=window, alphas=config.ALPHAS, seed=config.SEED)
    for m in LIVE:
        want = forecast(methods.get(m)(), r.iloc[end - window:end + 20], cfg)
        for a in config.ALPHAS:
            assert path["var"][m][str(a)] == want[("var", a)].tolist()
            for measure in methods.get(m).measures:
                assert day["methods"][m][measure][str(a)] == want[(measure, a)].iloc[0]


def test_distributions_agree_with_the_forecasts(explorer):
    day = explorer.day("KO", 500, 333)
    x = np.array(day["x"])
    for m, c in day["curves"].items():
        pdf, cdf = np.array(c["pdf"]), np.array(c["cdf"])
        assert np.trapezoid(pdf, x) == pytest.approx(1.0, abs=5e-3)
        for a in config.ALPHAS:
            mass = np.interp(-day["methods"][m]["var"][str(a)], x, cdf)
            want = day["methods"][m]["level"][str(a)] if m == "hdi_kde" else a
            assert mass == pytest.approx(want, abs=1e-4)
    for m in ("hdi_empirical", "hdi_kde"):  # the VaR is the lower end of the region
        for a in config.ALPHAS:
            assert day["methods"][m]["region"][str(a)][0][0] == pytest.approx(-day["methods"][m]["var"][str(a)])


def test_day_after_the_data_and_bad_input(explorer):
    assert explorer.path("KO", N, 250, 20)["days"] == 0
    assert set(explorer.day("KO", N, 250)["methods"]) == set(LIVE + SAVED)
    for args in [("KO", 99, 100), ("KO", N + 1, 100), ("KO", 500, 50), ("../x", 500, 100)]:
        with pytest.raises(ValueError):
            explorer.day(*args)


def test_cnn_numbers_come_from_the_saved_forecasts(explorer):
    r = explorer.returns("KO")
    cols = pd.MultiIndex.from_tuples([("var", a) for a in config.ALPHAS], names=["measure", "alpha"])
    saved = pd.DataFrame(np.random.default_rng(0).random((N - 400, 3)), index=r.index[400:], columns=cols)
    (explorer.forecasts_dir / "KO").mkdir()
    flatten(saved).to_parquet(explorer.forecasts_dir / "KO" / "qcnn.parquet")
    assert explorer.day("KO", 500, 100)["methods"]["qcnn"]["var"]["0.05"] == saved[("var", 0.05)].iloc[100]
    assert "missing" in explorer.day("KO", 399, 100)["methods"]["qcnn"]
    assert "missing" in explorer.day("KO", 500, 100)["methods"]["qcnn_w1000"]
    got = explorer.path("KO", 395, 100, 10)["var"]["qcnn"]["0.01"]
    assert got[:5] == [None] * 5 and got[5:] == saved[("var", 0.01)].iloc[:5].tolist()


def test_server(explorer):
    server = make_server(explorer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(base + path, timeout=30) as res:
            return res.read()

    try:
        assert b"<!doctype html>" in get("/")[:20].lower()
        assert json.loads(get("/api/meta"))["symbols"] == ["KO"]
        assert len(json.loads(get("/api/series?symbol=KO"))["returns"]) == N
        assert json.loads(get("/api/day?symbol=KO&end=500&window=250")) == explorer.day("KO", 500, 250)
        for bad, code in [("/api/day?symbol=KO", 400), ("/api/day?symbol=KO&end=1&window=250", 400), ("/nope", 404)]:
            with pytest.raises(urllib.error.HTTPError) as err:
                get(bad)
            assert err.value.code == code
        with pytest.raises(OSError):  # a second explorer on the same port must not start silently
            make_server(explorer, server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()


def test_matches_the_saved_backtest():
    """With the backtest's window, the methods that refit daily give its saved forecasts bit for bit."""
    ex = Explorer()
    if "KO" not in ex.symbols or ex.saved("KO", "hdi_kde") is None:
        pytest.skip("needs the KO data and the saved forecasts")
    for end in (1000, 1978, 7248, 11000):
        got = ex.day("KO", end, config.WINDOW)["methods"]
        for m in set(LIVE) - {"student_t"}:  # its saved fits are up to 4 days old
            row = ex.saved("KO", m).iloc[end - config.WINDOW]
            assert all(got[m]["var"][str(a)] == row[("var", a)] for a in config.ALPHAS), (m, end)
