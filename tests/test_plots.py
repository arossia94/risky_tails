"""Every figure function of ``tailrisk.plots`` runs on small synthetic inputs and returns a Figure."""

from __future__ import annotations

import itertools

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from tailrisk import plots

ALPHAS = (0.01, 0.025, 0.05)
SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(7)


@pytest.fixture(scope="module")
def returns(rng) -> dict[str, pd.Series]:
    out = {}
    for k, s in enumerate(SYMBOLS):
        idx = pd.bdate_range("1987-06-01", periods=1800 - 100 * k)
        vol = 0.01 * (1 + 0.8 * np.sin(np.arange(len(idx)) / 120) ** 2)
        out[s] = pd.Series(vol * rng.standard_t(4, len(idx)) / np.sqrt(2), index=idx, name=s)
    return out


def _is_figure(fig) -> None:
    assert isinstance(fig, Figure)
    assert len(fig.axes) >= 1
    fig.canvas.draw()  # draws without error (labels, legends, colour bars)


def test_method_palette_is_one_colour_per_method():
    assert len(set(plots.METHOD_COLORS.values())) == len(plots.METHODS)
    for table in (plots.METHOD_LABELS, plots.METHOD_SHORT, plots.METHOD_MARKERS, plots.METHOD_LINESTYLES):
        assert set(table) == set(plots.METHODS)


def test_universe_timeline(returns):
    _is_figure(plots.universe_timeline(returns, window=300))


def test_price_and_returns(returns):
    r = returns["AAA"]
    prices = 100 * np.exp(r.cumsum())
    _is_figure(plots.price_and_returns(prices, r, "AAA"))


def test_return_distribution_and_volatility(returns):
    _is_figure(plots.return_distribution(returns["AAA"], "AAA"))
    _is_figure(plots.volatility_clustering(returns["AAA"], "AAA", nlags=20))


def test_universe_moments(returns):
    _is_figure(plots.universe_moments(returns))


def test_hdi_cases_without_and_with_window(rng):
    _is_figure(plots.hdi_cases())
    window = 0.01 * rng.standard_t(3, 1000)
    _is_figure(plots.hdi_cases(alpha=0.025, window=window, window_label=" (synthetic)"))


def test_var_paths(returns, rng):
    r = returns["AAA"]
    var = pd.DataFrame({m: 0.02 + 0.005 * rng.random(len(r)) for m in plots.METHODS}, index=r.index)
    windows = {"first": (str(r.index[100].date()), str(r.index[300].date())),
               "second": (str(r.index[400].date()), str(r.index[700].date()))}
    _is_figure(plots.var_paths(r, var, "AAA", 0.01, windows=windows))


def _by_symbol(rng) -> pd.DataFrame:
    rows = []
    for s, m, a in itertools.product(SYMBOLS, plots.METHODS, ALPHAS):
        rate = a * rng.uniform(0.8, 1.8)
        rows.append({"symbol": s, "method": m, "alpha": a, "rate": rate, "kupiec_p": rng.uniform(0, 0.2),
                     "ind_p": rng.uniform(0, 0.2), "pinball": 1e-3 * a * (1 + 0.1 * rng.random()) * (1.1 if m == "qcnn_w1000" else 1.0)})
    return pd.DataFrame(rows)


def _pooled(rng) -> pd.DataFrame:
    rows = []
    for m, a in itertools.product(plots.METHODS, ALPHAS):
        rate = a * rng.uniform(0.9, 1.6)
        hdi = m.startswith("hdi")
        rows.append({"method": m, "alpha": a, "rate": rate, "rate_ci_low": rate - 0.1 * a, "rate_ci_high": rate + 0.1 * a,
                     "rate_bb_low": rate - 0.4 * a, "rate_bb_high": rate + 0.4 * a,
                     "level_mean": a * 0.98 if hdi else np.nan})
    return pd.DataFrame(rows)


def test_violation_rates_with_and_without_symbols(rng):
    pooled = _pooled(rng)
    _is_figure(plots.violation_rates(pooled, _by_symbol(rng)))
    _is_figure(plots.violation_rates(pooled))


def test_pvalue_heatmaps(rng):
    by_symbol = _by_symbol(rng)
    _is_figure(plots.pvalue_heatmap(by_symbol, "kupiec_p", "Kupiec test"))
    _is_figure(plots.pvalue_heatmap(by_symbol, "ind_p", "Christoffersen independence test"))


def test_pinball_ranks(rng):
    _is_figure(plots.pinball_ranks(_by_symbol(rng)))


def test_dm_matrix(rng):
    rows = []
    for a, (ma, mb) in itertools.product(ALPHAS, itertools.combinations(plots.METHODS, 2)):
        rows.append({"symbol": "POOLED", "alpha": a, "loss": "pinball", "method_a": ma, "method_b": mb,
                     "mean_diff": 1e-5 * rng.normal(), "dm_p": rng.uniform(0, 0.2), "ewc_p": rng.uniform(0, 1)})
    dm = pd.DataFrame(rows)
    _is_figure(plots.dm_matrix(dm, {a: 1e-3 * a for a in ALPHAS}))


def test_violation_gaps():
    k = np.arange(120)
    curves = {a: pd.DataFrame({m: (1 - a) ** (k * (0.7 + 0.05 * i)) for i, m in enumerate(plots.METHODS)}) for a in ALPHAS}
    _is_figure(plots.violation_gaps(curves))


def test_rate_by_year(rng):
    years = np.arange(1990, 2010)
    ratio = {a: pd.DataFrame(rng.uniform(0.2, 4, (len(plots.METHODS), len(years))), index=plots.METHODS, columns=years)
             for a in (0.01, 0.05)}
    _is_figure(plots.rate_by_year(ratio))


def test_regime_performance(rng):
    rows = [{"alpha": a, "method": m, "regime": g, "rate_over_alpha": rng.uniform(0.3, 3), "pinball_ratio": rng.uniform(0.9, 1.1)}
            for a, m, g in itertools.product(ALPHAS, plots.METHODS, ("calm", "middle", "turbulent"))]
    _is_figure(plots.regime_performance(pd.DataFrame(rows)))


def test_hdi_vs_quantile(rng):
    rows = [{"alpha": a, "pair": p, "rel_diff": float(x)} for a in ALPHAS for p in ("KDE", "empirical")
            for x in rng.normal(0, 0.08, 400)]
    _is_figure(plots.hdi_vs_quantile(pd.DataFrame(rows)))


def test_seed_spread(rng):
    names = plots.METHODS + [f"qcnn_s{j}" for j in range(4)]
    rows = [{"method": m, "alpha": a, "rate_over_alpha": rng.uniform(0.8, 1.8), "pinball_ratio": rng.uniform(0.95, 1.1)}
            for m in names for a in ALPHAS]
    _is_figure(plots.seed_spread(pd.DataFrame(rows)))


def test_styled_figures_do_not_touch_global_state(returns):
    import matplotlib as mpl

    before = dict(mpl.rcParams)
    plots.universe_moments(returns)
    assert dict(mpl.rcParams) == before
