"""Tests for tailrisk.methods.hdi: contract checks, known answers, the KDE numerics, and the
KDE-quantile control.

The HDI-VaR at level alpha is minus the lower end of the HDR with mass 1 - 2 alpha.
"""

import dataclasses

import arviz as az
import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats
from scipy.special import ndtr

from tailrisk.engine import EngineConfig, check_fast_path, forecast, validate_output
from tailrisk.methods.hdi import (KDEHDI, EmpiricalHDI, KDEQuantile, bandwidth, hdi_count, kde_grid,
                                  kde_hdr, kde_quantile, sample_hdi)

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


def _one(model, x, alphas):
    """Forecast for a single window ``x`` (1-D), as floats."""
    out = model.forecast_windows(np.asarray(x)[None, :], alphas)
    return {k: float(v[0]) for k, v in out.items()}


# ---------------------------------------------------------------- contract checks


@pytest.mark.parametrize("cls", MODELS)
def test_contract_synthetic(cls, returns):
    model = cls()
    assert model.measures == ("var", "es", "level")
    out = forecast(model, returns, CFG)
    validate_output(out, returns, CFG.window, model.measures, ALPHAS)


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


@pytest.mark.parametrize("cls", MODELS)
def test_level_is_in_zero_two_alpha(cls, returns):
    """The region excludes mass 2 alpha in total, so the mass below its lower end is at most 2 alpha
    (KDE: up to the ~1e-6 grid error, since the level is the exact KDE CDF)."""
    out = forecast(cls(), returns, CFG)
    for a in ALPHAS:
        lv = out[("level", a)]
        assert (lv >= 0).all() and (lv <= 2 * a + 1e-5).all()


@pytest.mark.parametrize("cls", MODELS)
def test_alpha_must_be_below_one_half(cls):
    with pytest.raises(ValueError):
        cls().forecast_windows(np.random.default_rng(0).normal(size=(1, 100)), [0.5])


@pytest.fixture(scope="module")
def real_returns():
    try:
        from tailrisk import config, data

        r = data.log_returns(data.load_prices(["TXN"])["TXN"]).loc[config.START:config.END]
    except (FileNotFoundError, OSError):
        pytest.skip("data not downloaded")
    return r.dropna()


@pytest.fixture(scope="module")
def real_forecasts(real_returns):
    """Full period for TXN (1980-2026, 10814 forecasts): the plain sample HDI reverses on 50 of
    its days, the most in the universe."""
    from tailrisk import config

    cfg = EngineConfig(window=config.WINDOW, alphas=config.ALPHAS, seed=config.SEED)
    return {cls: forecast(cls(), real_returns, cfg, symbol="TXN") for cls in MODELS}


@pytest.mark.parametrize("cls", MODELS)
def test_contract_real_symbol(cls, real_returns, real_forecasts):
    from tailrisk import config

    validate_output(real_forecasts[cls], real_returns, config.WINDOW, cls.measures, config.ALPHAS)


# ---------------------------------------------------------------- EmpiricalHDI: arviz, nesting


def test_hdi_count():
    assert [hdi_count(1000, 1 - 2 * a) for a in ALPHAS] == [980, 950, 900]
    assert hdi_count(1001, 0.95) == 951
    assert hdi_count(10, 0.0) == 1 and hdi_count(10, 1.0) == 10


@pytest.mark.parametrize("n", [999, 1000, 1001, 250])
@pytest.mark.parametrize("alpha", ALPHAS + (0.2,))
def test_empirical_matches_arviz(n, alpha):
    """With one alpha requested, the interval is the plain shortest one: the same as
    ``arviz.hdi(method="nearest")`` holding the same number of points.

    arviz holds ``floor(prob * n) + 1`` points; asking it for ``prob = (k - 0.5) / n`` makes
    that ``k = ceil((1 - 2 alpha) n)``, our count. Where ``(1 - 2 alpha) n`` is not an integer
    the two counts already agree at ``prob = 1 - 2 alpha``.
    """
    x = np.random.default_rng(n).standard_t(3, size=n)
    k = hdi_count(n, 1 - 2 * alpha)
    ours = -_one(EmpiricalHDI(), x, [alpha])[("var", alpha)]
    assert ours == az.hdi(x, prob=(k - 0.5) / n)[0]
    if not float(n * (1 - 2 * alpha)).is_integer():
        assert ours == az.hdi(x, prob=1 - 2 * alpha)[0]


def test_empirical_es_and_level():
    x = np.random.default_rng(1).standard_t(4, size=500)
    out = _one(EmpiricalHDI(), x, [0.05])
    low = -out[("var", 0.05)]
    assert out[("es", 0.05)] == pytest.approx(-x[x <= low].mean(), rel=1e-14)
    assert out[("level", 0.05)] == np.mean(x < low)


@pytest.fixture(scope="module")
def t3_sorted():
    return np.sort(np.random.default_rng(21).standard_t(3, size=(4000, 1000)), axis=1)


def test_nested_intervals_are_nested_and_monotone(t3_sorted):
    s = t3_sorted
    n = s.shape[1]
    starts = sample_hdi(s, ALPHAS, nested=True)
    ks = {a: hdi_count(n, 1 - 2 * a) for a in ALPHAS}
    for big, small in zip(ALPHAS, ALPHAS[1:]):  # alpha ascending = mass descending
        i_big, i_small = starts[big], starts[small]
        assert (i_small >= i_big).all()
        assert (i_small + ks[small] <= i_big + ks[big]).all()
    out = EmpiricalHDI().forecast_windows(s, ALPHAS)
    for lo, hi in zip(ALPHAS, ALPHAS[1:]):
        assert (out[("var", lo)] >= out[("var", hi)]).all()


def test_largest_mass_interval_is_the_unconstrained_one(t3_sorted):
    nested = sample_hdi(t3_sorted, ALPHAS, nested=True)
    plain = sample_hdi(t3_sorted, ALPHAS, nested=False)
    np.testing.assert_array_equal(nested[min(ALPHAS)], plain[min(ALPHAS)])


def test_nested_and_plain_agree_in_most_windows(t3_sorted):
    """On i.i.d. t3 windows of 1000 points the nested and plain lower ends agree in about 99.7%
    of windows (all three alphas)."""
    rows = np.arange(len(t3_sorted))
    nested = sample_hdi(t3_sorted, ALPHAS, nested=True)
    plain = sample_hdi(t3_sorted, ALPHAS, nested=False)
    agree = np.all([t3_sorted[rows, nested[a]] == t3_sorted[rows, plain[a]] for a in ALPHAS], axis=0)
    assert agree.mean() > 0.99


def test_hand_built_reversal_is_fixed_by_nesting():
    """Points 0, 1/16 | 1, 9/8, 5/4 (binary-exact, so the width tie below is exact). Plain:
    2 points (alpha = 0.3, mass 0.4) give [0, 1/16], bound 0; 3 points (alpha = 0.2, mass 0.6)
    give [1, 5/4], bound 1. So VaR(0.2) = -1 < VaR(0.3) = 0: a reversal. Nested: the 2-point
    interval is searched inside [1, 5/4]; [1, 9/8] and [9/8, 5/4] tie and the leftmost wins,
    so VaR(0.2) = VaR(0.3) = -1."""
    s = np.array([[0.0, 0.0625, 1.0, 1.125, 1.25]])
    plain = sample_hdi(s, [0.2, 0.3], nested=False)
    assert s[0, plain[0.3][0]] == 0.0 and s[0, plain[0.2][0]] == 1.0
    out = _one(EmpiricalHDI(), s[0], [0.2, 0.3])
    assert out[("var", 0.2)] == -1.0 and out[("var", 0.3)] == -1.0


def test_plain_estimator_reverses_on_real_data_and_nested_does_not(real_returns, real_forecasts):
    from tailrisk import config

    a1, a2, a3 = config.ALPHAS
    w = np.sort(np.lib.stride_tricks.sliding_window_view(real_returns.to_numpy()[:-1], config.WINDOW), axis=1)
    rows = np.arange(len(w))
    plain = {a: w[rows, i] for a, i in sample_hdi(w, config.ALPHAS, nested=False).items()}
    assert ((plain[a1] > plain[a2]) | (plain[a2] > plain[a3])).any()
    v = real_forecasts[EmpiricalHDI]["var"]
    assert ((v[a1] >= v[a2]) & (v[a2] >= v[a3])).all()


# ---------------------------------------------------------------- known answers


@pytest.fixture(scope="module")
def normal_sample():
    return np.random.default_rng(7).normal(size=20000)


@pytest.mark.parametrize("cls", MODELS)
def test_normal_5pct_hdi_var_is_the_5pct_quantile(cls, normal_sample):
    """Symmetric unimodal: the 90% HDI is [q_0.05, q_0.95], so the 5% HDI-VaR is 1.645 (the VaR),
    and the level is about alpha. The sample HDI's split of the excluded points between the two
    tails converges only at rate n^(-1/3) (its width is flat near the optimum), so its level is
    noisier than a quantile's: sd about 0.004 at n = 20000, against 0.0015 for the KDE."""
    out = _one(cls(), normal_sample, [0.05])
    tol = 0.015 if cls is EmpiricalHDI else 0.005
    assert out[("var", 0.05)] == pytest.approx(1.645, abs=0.06)
    assert out[("level", 0.05)] == pytest.approx(0.05, abs=tol)
    # ES at the bound: E[Z | Z < -1.645] = -phi(1.645) / 0.05 = -2.063
    assert out[("es", 0.05)] == pytest.approx(stats.norm.pdf(1.645) / 0.05, abs=0.06)


@pytest.mark.parametrize("shape", [5.0, -5.0])
def test_exact_hdi_of_skew_normal_direction(shape):
    """Derived direction, checked on the exact law. The HDI's ends have equal density. With the
    long tail on the right (shape > 0) the left end sits on the steep side, so less mass is cut
    on the left: p = F(bound) < alpha and the bound is BELOW q_alpha (HDI-VaR > VaR). With the
    long tail on the left (shape < 0, as equity returns) alpha < p < 2 alpha: the bound is ABOVE
    q_alpha (HDI-VaR < VaR)."""
    dist = stats.skewnorm(shape)
    for alpha in ALPHAS:
        low, _, p = _exact_hdi(dist, 1 - 2 * alpha)
        assert 0 <= p <= 2 * alpha
        if shape > 0:
            assert p < alpha and low < dist.ppf(alpha)
        else:
            assert alpha < p < 2 * alpha and low > dist.ppf(alpha)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("shape", [5.0, -5.0])
def test_skew_normal_estimates(cls, shape):
    """Both estimators recover the exact skew-normal HDI bound and its level, on the side derived
    above."""
    dist = stats.skewnorm(shape)
    x = dist.rvs(size=40000, random_state=np.random.default_rng(11))
    alpha = 0.05
    low, _, p = _exact_hdi(dist, 1 - 2 * alpha)
    out = _one(cls(), x, [alpha])
    est, level = -out[("var", alpha)], out[("level", alpha)]
    assert est == pytest.approx(low, abs=0.04)
    assert level == pytest.approx(p, abs=0.012 if cls is EmpiricalHDI else 0.006)
    assert 0 <= level <= 2 * alpha
    if shape > 0:
        assert est < dist.ppf(alpha) and level < alpha
    else:
        assert est > dist.ppf(alpha) and level > alpha


@pytest.fixture(scope="module")
def bimodal():
    """96% N(0, 1) and a small, narrow left mode: 4% N(-5, 0.3)."""
    rng = np.random.default_rng(3)
    n = 20000
    left = rng.random(n) < 0.04
    return np.where(left, rng.normal(-5.0, 0.3, n), rng.normal(0.0, 1.0, n))


def _mixture_hdr_starts(mass):
    """Left ends of the exact HDR pieces of the bimodal fixture's law (fine grid, independent)."""
    x = np.linspace(-9, 6, 300001)
    f = 0.04 * stats.norm.pdf(x, -5, 0.3) + 0.96 * stats.norm.pdf(x, 0, 1)
    order = np.argsort(-f)
    c = f[order][np.searchsorted(np.cumsum(f[order]) * (x[1] - x[0]), mass)]
    inside = f >= c
    return x[np.flatnonzero(inside & ~np.r_[False, inside[:-1]])]


def test_bimodal_kde_region_has_the_left_mode(bimodal):
    """alpha = 2.5% (mass 95%): the left mode (4%) lies above the level, so the region is two
    pieces and the bound is the left edge of the left piece, near the exact -5 - 0.9 * 0.3. The
    sample HDI, one interval by construction, drops the mode instead."""
    pieces, c = kde_hdr(bimodal, 0.025)
    assert len(pieces) == 2
    (l1, h1), (l2, h2) = pieces
    assert l1 < -5 < h1 < -3 < l2 < 0 < h2
    exact = _mixture_hdr_starts(0.95)
    assert len(exact) == 2
    out = _one(KDEHDI(), bimodal, [0.025])
    assert -out[("var", 0.025)] == pytest.approx(l1)
    assert l1 == pytest.approx(exact[0], abs=0.08)
    assert out[("level", 0.025)] < 0.025  # most of the mode is above the bound
    emp = -_one(EmpiricalHDI(), np.sort(bimodal), [0.025])[("var", 0.025)]
    assert -3 < emp < -1.5


def test_bimodal_mode_below_level_is_excluded(bimodal):
    """At alpha = 0.5% (mass 99%) the left mode is in the region; at alpha = 10% (mass 80%) the
    level rises above it and the bound jumps to the main mode: all or nothing at the level c."""
    assert len(kde_hdr(bimodal, 0.005)[0]) == 2
    pieces, _ = kde_hdr(bimodal, 0.1)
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
    """The region holds 1 - 2 alpha under the exact KDE, the exact density at its edges is c, and
    the reported level is the exact KDE CDF at the bound."""
    x = t_window
    h = bandwidth(x[None])[0]
    pieces, c = kde_hdr(x, alpha)

    def cdf(t):
        return ndtr((t - x) / h).mean()

    def pdf(t):
        return stats.norm.pdf((t - x) / h).mean() / h

    assert sum(cdf(b) - cdf(a) for a, b in pieces) == pytest.approx(1 - 2 * alpha, abs=2e-5)
    for a, b in pieces:
        assert pdf(a) == pytest.approx(c, rel=2e-3) and pdf(b) == pytest.approx(c, rel=2e-3)
    out = _one(KDEHDI(), x, [alpha])
    assert out[("level", alpha)] == pytest.approx(cdf(pieces[0][0]), rel=1e-12)


def test_kde_es_matches_numerical_integral(t_window):
    x = t_window
    alpha = 0.025
    out = _one(KDEHDI(), x, [alpha])
    low, es = -out[("var", alpha)], out[("es", alpha)]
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


# ---------------------------------------------------------------- KDEQuantile (the control)


def _mixture_cdf(x, h, q):
    """Exact CDF of the Gaussian KDE of each row of ``x`` at ``q`` (rows,)."""
    return ndtr((q[:, None] - x) / h[:, None]).mean(axis=1)


def test_kde_quantile_contract(returns):
    model = KDEQuantile()
    assert model.name == "kde_quantile" and model.measures == ("var", "es") and model.refit_every == 1
    out = forecast(model, returns, CFG)
    validate_output(out, returns, CFG.window, model.measures, ALPHAS)


def test_kde_quantile_determinism(returns):
    cfg = dataclasses.replace(CFG, use_fast_path=False)
    pd.testing.assert_frame_equal(forecast(KDEQuantile(), returns, cfg, "X"),
                                  forecast(KDEQuantile(), returns, cfg, "X"))


def test_kde_quantile_fast_path_matches_loop(returns):
    check_fast_path(KDEQuantile(), returns, CFG)  # bit-identical


def test_kde_quantile_batch_size_does_not_change_results(returns):
    w = np.lib.stride_tricks.sliding_window_view(returns.to_numpy()[:-1], 300)
    a = KDEQuantile(batch=7).forecast_windows(w, ALPHAS)
    b = KDEQuantile(batch=1000).forecast_windows(w, ALPHAS)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_kde_quantile_contract_real_symbol(real_returns):
    from tailrisk import config

    cfg = EngineConfig(window=config.WINDOW, alphas=config.ALPHAS, seed=config.SEED)
    out = forecast(KDEQuantile(), real_returns, cfg, symbol="TXN")
    validate_output(out, real_returns, config.WINDOW, KDEQuantile.measures, config.ALPHAS)


@pytest.mark.parametrize("alpha", ALPHAS + (0.2, 0.4999))
def test_kde_quantile_one_point_is_a_normal(alpha):
    """One point: the KDE is N(x, h^2), so the quantile is x + h Phi^-1(alpha) and the ES is
    -(x - h phi(z) / alpha) with z = Phi^-1(alpha)."""
    x, h = 0.3, 0.7
    out = _one(KDEQuantile(bandwidth=h), [x], [alpha])
    z = stats.norm.ppf(alpha)
    assert -out[("var", alpha)] == pytest.approx(x + h * z, abs=1e-10)
    assert out[("es", alpha)] == pytest.approx(-(x - h * stats.norm.pdf(z) / alpha), abs=1e-9)


@pytest.mark.parametrize("bw", ["silverman", "scott", 0.004])
@pytest.mark.parametrize("alpha", ALPHAS)
def test_kde_quantile_two_points_brute_force(bw, alpha):
    """Two points: an equal mixture of two normals. Compare with a bracketing root (brentq at
    machine precision) of its CDF."""
    x = np.array([-0.02, 0.01])
    h = bandwidth(x[None], bw)[0]

    def cdf(q):
        return 0.5 * (stats.norm.cdf((q - x[0]) / h) + stats.norm.cdf((q - x[1]) / h)) - alpha

    ref = optimize.brentq(cdf, -1.0, 1.0, xtol=1e-17, rtol=1e-15)
    dens = 0.5 * (stats.norm.pdf((ref - x[0]) / h) + stats.norm.pdf((ref - x[1]) / h)) / h
    # The solver stops at |F(q) - alpha| <= 1e-12, which is |q - ref| <= 1e-12 / f(ref).
    q = -_one(KDEQuantile(bandwidth=bw), x, [alpha])[("var", alpha)]
    assert q == pytest.approx(ref, abs=1e-12 / dens + 1e-16)


def test_kde_quantile_cdf_equals_alpha():
    """The exact mixture CDF at the reported quantile is alpha to 1e-10, on fat-tailed windows,
    windows with a detached left cluster, and windows with many repeated zeros."""
    rng = np.random.default_rng(31)
    t3 = rng.standard_t(3, size=(200, 1000)) * 0.015
    bumpy = np.concatenate([rng.standard_t(3, size=(50, 970)) * 0.01,
                            rng.normal(-0.08, 0.002, size=(50, 30))], axis=1)
    zeros = np.where(rng.random((50, 1000)) < 0.3, 0.0, rng.standard_t(4, size=(50, 1000)) * 0.01)
    alphas = ALPHAS + (0.001, 0.2)
    for w in (t3, bumpy, zeros):
        h = bandwidth(w)
        out = KDEQuantile().forecast_windows(w, alphas)
        for a in alphas:
            assert np.abs(_mixture_cdf(w, h, -out[("var", a)]) - a).max() < 1e-10


def test_kde_quantile_monotone_in_alpha():
    rng = np.random.default_rng(32)
    w = np.concatenate([rng.standard_t(3, size=(30, 1000)),
                        np.stack([np.r_[rng.standard_t(3, 970), rng.normal(-6, 0.2, 30)] for _ in range(10)])])
    alphas = tuple(np.linspace(0.002, 0.3, 60))
    out = KDEQuantile().forecast_windows(w, alphas)
    for m in ("var", "es"):
        v = np.stack([out[(m, a)] for a in alphas])
        assert (np.diff(v, axis=0) < 0).all()
    assert all((out[("es", a)] > out[("var", a)]).all() for a in alphas)


def test_kde_quantile_es_matches_numerical_integral(t_window):
    x = t_window
    alpha = 0.025
    out = _one(KDEQuantile(), x, [alpha])
    low, es = -out[("var", alpha)], out[("es", alpha)]
    kde = stats.gaussian_kde(x, bw_method=bandwidth(x[None])[0] / x.std(ddof=1))
    t = np.linspace(x.min() - 0.05, low, 40001)
    w = kde(t)
    assert es == pytest.approx(-np.trapezoid(t * w, t) / np.trapezoid(w, t), rel=1e-5)


def test_kde_quantile_equals_hdi_kde_on_symmetric_data():
    """A window and its mirror image give an exactly symmetric KDE. For a symmetric unimodal
    density the HDR of mass 1 - 2 alpha is [q_alpha, q_{1-alpha}], so hdi_kde and the control
    agree up to hdi_kde's grid error (a few 1e-6 bandwidths at 2048 points)."""
    z = np.random.default_rng(33).normal(size=(20, 500)) * 0.01
    w = np.concatenate([z, -z], axis=1)
    h = bandwidth(w)
    hdi = KDEHDI().forecast_windows(w, ALPHAS)
    ctl = KDEQuantile().forecast_windows(w, ALPHAS)
    for a in ALPHAS:
        np.testing.assert_allclose(hdi[("var", a)], ctl[("var", a)], rtol=0, atol=1e-4 * h.min())
        np.testing.assert_allclose(hdi[("level", a)], a, rtol=0, atol=1e-5)


def test_kde_quantile_differs_from_hdi_kde_when_skewed():
    """On a left-skewed law the HDR lower end sits above the alpha-quantile (section 3 of the
    explainer), so the control reports the larger VaR."""
    x = stats.skewnorm(-5).rvs(size=(1, 20000), random_state=np.random.default_rng(34))
    hdi = _one(KDEHDI(), x[0], [0.05])
    ctl = _one(KDEQuantile(), x[0], [0.05])
    assert ctl[("var", 0.05)] > hdi[("var", 0.05)] + 0.1


def test_kde_quantile_constructor_and_alpha_validation():
    with pytest.raises(ValueError):
        KDEQuantile(bandwidth="isj")
    with pytest.raises(ValueError):
        KDEQuantile().forecast_windows(np.random.default_rng(0).normal(size=(1, 100)), [0.5])
    assert kde_quantile(np.zeros((1, 1)), np.ones(1), 0.5)[0] == pytest.approx(0.0, abs=1e-12)
