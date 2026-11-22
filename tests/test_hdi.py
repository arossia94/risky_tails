"""Tests for tailrisk.methods.hdi: contract checks, known answers, the KDE numerics."""

import dataclasses

import arviz as az
import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats
from scipy.special import ndtr

from tailrisk.engine import EngineConfig, check_fast_path, forecast, validate_output
from tailrisk.methods.hdi import (EmpiricalHDI, KDEHDI, bandwidth, hdi_count, kde_grid, kde_hdr)

ALPHAS = (0.01, 0.025, 0.05)
CFG = EngineConfig(window=300, alphas=ALPHAS, seed=3)
MODELS = [EmpiricalHDI, KDEHDI]


@pytest.fixture(scope="module")
def returns():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2001-01-01", periods=700)
    return pd.Series(rng.standard_t(4, size=700) * 0.012, index=idx)


def _exact_hdi(dist, mass):
    """Exact HDI of a unimodal continuous law: the ends have equal density and hold ``mass``."""

    def gap(p):  # density difference between the two ends when the lower end is at q_p
        return dist.pdf(dist.ppf(p)) - dist.pdf(dist.ppf(p + mass))

    p = optimize.brentq(gap, 1e-12, 1 - mass - 1e-12, xtol=1e-14)
    return dist.ppf(p), dist.ppf(p + mass), p


# ---------------------------------------------------------------- contract checks


def _validate(model, out, returns, window, alphas):
    """The full contract for KDEHDI. EmpiricalHDI is not nested in alpha (see
    ``test_empirical_monotonicity_fails_on_real_data``), so for it every check except the
    ordering across alphas is run, alpha by alpha, and the ordering is tested separately."""
    if isinstance(model, EmpiricalHDI):
        for a in alphas:
            validate_output(out.loc[:, [(m, a) for m in model.measures]], returns, window, model.measures, (a,))
    else:
        validate_output(out, returns, window, model.measures, alphas)


@pytest.mark.parametrize("cls", MODELS)
def test_contract_synthetic(cls, returns):
    model = cls()
    out = forecast(model, returns, CFG)
    _validate(model, out, returns, CFG.window, ALPHAS)


@pytest.mark.parametrize("cls", MODELS)
def test_determinism(cls, returns):
    cfg = dataclasses.replace(CFG, use_fast_path=False)
    pd.testing.assert_frame_equal(forecast(cls(), returns, cfg, "X"), forecast(cls(), returns, cfg, "X"))


@pytest.mark.parametrize("cls", MODELS)
def test_fast_path_matches_loop(cls, returns):
    check_fast_path(cls(), returns, CFG)  # bit-identical


def test_kde_batch_size_does_not_change_results(returns):
    w = np.lib.stride_tricks.sliding_window_view(returns.to_numpy()[:-1], 300)
    a, b = KDEHDI(batch=7).forecast_windows(w, ALPHAS), KDEHDI(batch=1000).forecast_windows(w, ALPHAS)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


@pytest.fixture(scope="module")
def real_returns():
    try:
        from tailrisk import config, data

        r = data.log_returns(data.load_prices(["MO"])["MO"]).loc[config.START:config.END]
    except (FileNotFoundError, OSError):
        pytest.skip("data not downloaded")
    return r.dropna()


@pytest.fixture(scope="module")
def real_forecasts(real_returns):
    """Full period for MO (1980-2026, 10814 forecasts): the symbol with the most EmpiricalHDI
    ordering breaks in the study (279 days), so the strongest check of KDEHDI's ordering."""
    from tailrisk import config

    cfg = EngineConfig(window=config.WINDOW, alphas=config.ALPHAS, seed=config.SEED)
    return {cls: forecast(cls(), real_returns, cfg, symbol="MO") for cls in MODELS}


@pytest.mark.parametrize("cls", MODELS)
def test_contract_real_symbol(cls, real_returns, real_forecasts):
    from tailrisk import config

    _validate(cls(), real_forecasts[cls], real_returns, config.WINDOW, config.ALPHAS)


def test_empirical_monotonicity_fails_on_real_data(real_returns, real_forecasts):
    """Reported, not clipped: on MO the sample-HDI bound breaks the VaR ordering on a few
    percent of days, so the full ``validate_output`` fails for EmpiricalHDI."""
    from tailrisk import config

    out = real_forecasts[EmpiricalHDI]
    with pytest.raises(AssertionError, match="non-increasing"):
        validate_output(out, real_returns, config.WINDOW, EmpiricalHDI.measures, config.ALPHAS)
    v = out["var"]
    a1, a2, a3 = config.ALPHAS
    broken = ((v[a1] < v[a2]) | (v[a2] < v[a3])).mean()
    assert 0 < broken < 0.05


# ---------------------------------------------------------------- EmpiricalHDI vs arviz


def test_hdi_count():
    assert [hdi_count(1000, 1 - a) for a in ALPHAS] == [990, 975, 950]
    assert hdi_count(1001, 0.95) == 951
    assert hdi_count(10, 0.0) == 1 and hdi_count(10, 1.0) == 10


@pytest.mark.parametrize("n", [999, 1000, 1001, 250])
@pytest.mark.parametrize("alpha", ALPHAS + (0.2,))
def test_empirical_matches_arviz(n, alpha):
    """Same interval as ``arviz.hdi(method="nearest")`` holding the same number of points.

    arviz holds ``floor(prob * n) + 1`` points; asking it for ``prob = (k - 0.5) / n`` makes
    that ``k = ceil((1 - alpha) n)``, our count. Where ``(1 - alpha) n`` is not an integer the
    two counts already agree at ``prob = 1 - alpha``.
    """
    x = np.random.default_rng(n).standard_t(3, size=n)
    k = hdi_count(n, 1 - alpha)
    ours = -EmpiricalHDI().forecast_windows(x[None, :], [alpha])[("var", alpha)][0]
    assert ours == az.hdi(x, prob=(k - 0.5) / n)[0]
    if not float(n * (1 - alpha)).is_integer():
        assert ours == az.hdi(x, prob=1 - alpha)[0]


def test_empirical_es_is_mean_below_bound():
    x = np.random.default_rng(1).standard_t(4, size=500)
    out = EmpiricalHDI().forecast_windows(x[None, :], [0.05])
    low = -out[("var", 0.05)][0]
    assert out[("es", 0.05)][0] == pytest.approx(-x[x <= low].mean(), rel=1e-14)


def test_empirical_hdi_is_not_nested():
    """The sample HDI is not monotone in the mass: a documented property, not clipped.

    Points 0, 0.05 | 1, 1.1, 1.2. Two points (alpha = 0.6): [0, 0.05], bound 0. Three points
    (alpha = 0.4): [1, 1.2], bound 1. So VaR(0.4) = -1 < VaR(0.6) = 0.
    """
    x = np.array([[0.0, 0.05, 1.0, 1.1, 1.2]])
    out = EmpiricalHDI().forecast_windows(x, [0.4, 0.6])
    assert out[("var", 0.6)][0] == 0.0 and out[("var", 0.4)][0] == -1.0


# ---------------------------------------------------------------- known answers


@pytest.fixture(scope="module")
def normal_sample():
    return np.random.default_rng(7).normal(size=20000)


@pytest.mark.parametrize("cls", MODELS)
def test_normal_95_bound_is_the_2_5_percent_quantile(cls, normal_sample):
    """Symmetric unimodal: the 95% HDI is [q_0.025, q_0.975], so the bound is -1.96, not -1.645."""
    model = cls()
    out = model.forecast_windows(normal_sample[None, :], [0.05])
    assert out[("var", 0.05)][0] == pytest.approx(1.96, abs=0.06)
    assert abs(out[("var", 0.05)][0] - 1.645) > 0.25
    # ES at the bound: E[Z | Z < -1.96] = -phi(1.96) / 0.025 = -2.338
    assert out[("es", 0.05)][0] == pytest.approx(stats.norm.pdf(1.96) / 0.025, abs=0.08)


@pytest.mark.parametrize("shape", [5.0, -5.0])
def test_exact_hdi_of_skew_normal_direction(shape):
    """Derived direction, checked on the exact law. The HDI's ends have equal density. With
    the long tail on the right (shape > 0) the left end sits on the steep side, so less mass
    is cut on the left: p = F(bound) < alpha / 2 and the bound is BELOW q_{alpha/2}. With the
    long tail on the left (shape < 0, as equity returns) p > alpha / 2: the bound is ABOVE
    q_{alpha/2}, and the violation rate of a correct model lies in (alpha/2, alpha)."""
    dist = stats.skewnorm(shape)
    for alpha in ALPHAS:
        low, _, p = _exact_hdi(dist, 1 - alpha)
        if shape > 0:
            assert p < alpha / 2 and low < dist.ppf(alpha / 2)
        else:
            assert alpha / 2 < p < alpha and low > dist.ppf(alpha / 2)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("shape", [5.0, -5.0])
def test_skew_normal_estimates(cls, shape):
    """Both estimators recover the exact skew-normal HDI bound, on the side derived above."""
    dist = stats.skewnorm(shape)
    x = dist.rvs(size=40000, random_state=np.random.default_rng(11))
    alpha = 0.05
    low, _, _ = _exact_hdi(dist, 1 - alpha)
    q = dist.ppf(alpha / 2)
    est = -cls().forecast_windows(x[None, :], [alpha])[("var", alpha)][0]
    assert est == pytest.approx(low, abs=0.04)
    assert (est < q) if shape > 0 else (est > q)


@pytest.fixture(scope="module")
def bimodal():
    """96% N(0, 1) and a small, narrow left mode: 4% N(-5, 0.3)."""
    rng = np.random.default_rng(3)
    n = 20000
    left = rng.random(n) < 0.04
    return np.where(left, rng.normal(-5.0, 0.3, n), rng.normal(0.0, 1.0, n))


def _mixture_hdr(alpha):
    """Exact HDR of the bimodal fixture's law, by a fine grid (independent of the module)."""
    x = np.linspace(-9, 6, 300001)
    f = 0.04 * stats.norm.pdf(x, -5, 0.3) + 0.96 * stats.norm.pdf(x, 0, 1)
    order = np.argsort(-f)
    mass = np.cumsum(f[order]) * (x[1] - x[0])
    c = f[order][np.searchsorted(mass, 1 - alpha)]
    inside = f >= c
    starts = np.flatnonzero(inside & ~np.r_[False, inside[:-1]])
    return x[starts], c


def test_bimodal_kde_region_has_the_left_mode(bimodal):
    """The left mode (4% < alpha = 5%, but dense) lies above the level: the 95% region is two
    pieces and the bound is the left edge of the left piece, near the exact -5 - 1.3 * 0.3.
    The sample HDI, one interval by construction, drops the mode instead."""
    pieces, c = kde_hdr(bimodal, 0.05)
    assert len(pieces) == 2
    (l1, h1), (l2, h2) = pieces
    assert l1 < -5 < h1 < -3 < l2 < 0 < h2
    exact_starts, _ = _mixture_hdr(0.05)
    assert len(exact_starts) == 2
    out = KDEHDI().forecast_windows(bimodal[None, :], [0.05])
    assert -out[("var", 0.05)][0] == pytest.approx(l1)
    assert l1 == pytest.approx(exact_starts[0], abs=0.08)
    # the empirical HDI is one interval and skips the mode
    emp = -EmpiricalHDI().forecast_windows(np.sort(bimodal)[None, :], [0.05])[("var", 0.05)][0]
    assert -3 < emp < -1.5


def test_bimodal_mode_below_level_is_excluded(bimodal):
    """At alpha = 1% the left mode is still in the region; at alpha = 20% the level rises above it
    and the bound jumps to the main mode: the reaction is all-or-nothing at the level c."""
    assert len(kde_hdr(bimodal, 0.01)[0]) == 2
    pieces, _ = kde_hdr(bimodal, 0.2)
    assert len(pieces) == 1 and pieces[0][0] > -2


# ---------------------------------------------------------------- KDE numerics


@pytest.fixture(scope="module")
def t_window():
    return np.random.default_rng(5).standard_t(3, size=1000) * 0.015


def test_bandwidth_rules(t_window):
    x = t_window
    n = x.size
    sd = x.std(ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25])) / 1.349
    assert bandwidth(x[None])[0] == pytest.approx(0.9 * min(sd, iqr) * n ** -0.2, rel=1e-12)
    assert bandwidth(x[None], "scott")[0] == pytest.approx(1.06 * sd * n ** -0.2, rel=1e-12)
    assert bandwidth(x[None], 0.003)[0] == 0.003
    # fat tails: the robust rule is clearly narrower than the sd-based ones (incl. scipy's)
    assert bandwidth(x[None])[0] < 0.8 * stats.gaussian_kde(x, "silverman").factor * sd
    with pytest.raises(ValueError):
        bandwidth(x[None], "isj")
    with pytest.raises(ValueError):
        bandwidth(np.zeros((1, 10)))


def test_grid_density_matches_exact_kde(t_window):
    x = t_window
    h = bandwidth(x[None])
    x0, dx, f = kde_grid(x[None], h, 2048, 6.0)
    grid = x0[0] + dx[0] * np.arange(2048)
    exact = stats.gaussian_kde(x, bw_method=h[0] / x.std(ddof=1))(grid)
    assert np.max(np.abs(f[0] - exact)) < 1e-3 * exact.max()
    assert np.trapezoid(f[0], grid) == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize("alpha", ALPHAS)
def test_region_mass_and_level(t_window, alpha):
    """The region holds 1 - alpha under the exact KDE, and the exact density at its edges is c."""
    x = t_window
    h = bandwidth(x[None])[0]
    pieces, c = kde_hdr(x, alpha)

    def cdf(t):
        return ndtr((t - x) / h).mean()

    def pdf(t):
        return stats.norm.pdf((t - x) / h).mean() / h

    assert sum(cdf(b) - cdf(a) for a, b in pieces) == pytest.approx(1 - alpha, abs=2e-5)
    for a, b in pieces:
        assert pdf(a) == pytest.approx(c, rel=2e-3) and pdf(b) == pytest.approx(c, rel=2e-3)


def test_kde_es_matches_numerical_integral(t_window):
    x = t_window
    alpha = 0.025
    out = KDEHDI().forecast_windows(x[None, :], [alpha])
    low, es = -out[("var", alpha)][0], out[("es", alpha)][0]
    kde = stats.gaussian_kde(x, bw_method=bandwidth(x[None])[0] / x.std(ddof=1))
    t = np.linspace(x.min() - 0.05, low, 40001)  # step ~ h / 100
    w = kde(t)
    assert es == pytest.approx(-np.trapezoid(t * w, t) / np.trapezoid(w, t), rel=1e-5)
    assert es > -low


def test_grid_convergence():
    """Bound error against a 32768-point reference, in bandwidths, over 40 fat-tailed windows.

    The median error falls at second order in the grid step (about 4x per doubling). The
    maximum is not smooth: where a small tail piece barely clears the level c, the bound moves
    by ``dc / f'(bound)`` (large when f' is small) and can jump by a whole gap when the piece
    appears or vanishes. At the default 2048 points the worst case is a few percent of h.
    """
    w = np.random.default_rng(5).standard_t(3, size=(40, 1000)) * 0.015
    h = bandwidth(w)
    ref = KDEHDI(grid_size=32768).forecast_windows(w, ALPHAS)
    med, worst = [], []
    for g in (512, 1024, 2048):
        out = KDEHDI(grid_size=g).forecast_windows(w, ALPHAS)
        e = np.stack([np.abs(out[("var", a)] - ref[("var", a)]) / h for a in ALPHAS])
        med.append(np.median(e))
        worst.append(e.max())
    assert med[0] / med[1] > 3 and med[1] / med[2] > 3
    assert med[-1] < 1e-3
    assert worst[-1] < 0.05


def test_pad_does_not_matter(t_window):
    """Kernel mass beyond 6 bandwidths is negligible (fine grid, so the step is not the issue)."""
    x = t_window[None, :]
    h = bandwidth(x)[0]
    a = KDEHDI(grid_size=32768, pad=6).forecast_windows(x, ALPHAS)
    b = KDEHDI(grid_size=32768, pad=9).forecast_windows(x, ALPHAS)
    for k in a:
        assert a[k][0] == pytest.approx(b[k][0], abs=1e-4 * h)


def test_kde_bound_is_monotone_by_construction():
    """Level sets are nested, so the lowest point of the region can only fall as the mass grows,
    even where pieces appear or merge. Checked on a fine alpha grid on multimodal windows."""
    rng = np.random.default_rng(9)
    alphas = tuple(np.linspace(0.002, 0.3, 150))
    w = np.stack([np.r_[rng.standard_t(3, 970), rng.normal(-6, 0.2, 30)] for _ in range(5)]
                 + [rng.standard_t(3, 1000) for _ in range(5)])
    out = KDEHDI().forecast_windows(w, alphas)
    v = np.stack([out[("var", a)] for a in alphas])
    assert (np.diff(v, axis=0) <= 0).all()


def test_constructor_validation():
    with pytest.raises(ValueError):
        KDEHDI(bandwidth="isj")
    with pytest.raises(ValueError):
        KDEHDI(grid_size=8)
    with pytest.raises(ValueError):
        KDEHDI(pad=1)
