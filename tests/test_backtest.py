import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tailrisk import backtest as bt


def _idx(n):
    return pd.bdate_range("2000-01-03", periods=n)


# ---- violations ----------------------------------------------------------------------------

def test_violations_strict_and_aligned():
    idx = _idx(4)
    r = pd.Series([-0.02, -0.01, 0.0, -0.03], index=idx)
    var = pd.Series([0.01, 0.01, 0.01, 0.05], index=idx[:4])
    v = bt.violations(r, var)
    assert list(v) == [1, 0, 0, 0]  # r == -VaR is not a violation
    # frame index shorter than returns: aligned on the forecast index
    v2 = bt.violations(r, var.iloc[2:])
    assert list(v2.index) == list(idx[2:])


# ---- Kupiec --------------------------------------------------------------------------------

def test_kupiec_hand_values():
    lr, p = bt.kupiec_pof(2, 10, 0.1)
    assert lr == pytest.approx(0.8880601517376441)
    assert p == pytest.approx(0.3460035302561749)


def test_kupiec_edge_cases():
    lr0, p0 = bt.kupiec_pof(0, 100, 0.05)
    assert lr0 == pytest.approx(-2 * 100 * np.log(0.95))
    lr1, p1 = bt.kupiec_pof(50, 50, 0.05)
    assert lr1 == pytest.approx(-2 * 50 * np.log(0.05))
    assert np.isfinite([lr0, p0, lr1, p1]).all() and p1 < 1e-30
    lr, p = bt.kupiec_pof(5, 100, 0.05)  # exactly on target
    assert lr == pytest.approx(0.0, abs=1e-12) and p == pytest.approx(1.0)


def test_kupiec_size_under_null():
    rng = np.random.default_rng(123)
    alpha, n, reps = 0.05, 1000, 2000
    x = rng.binomial(n, alpha, size=reps)
    rej = np.mean([bt.kupiec_pof(int(k), n, alpha)[1] < 0.05 for k in x])
    # Binomial draws are discrete, so the exact size is a bit off 5%; accept a wide band.
    assert 0.03 < rej < 0.08


def test_kupiec_size_under_null_iid_sequences():
    rng = np.random.default_rng(7)
    alpha, n, reps = 0.05, 500, 1000
    rej_uc = rej_ind = 0
    for _ in range(reps):
        v = (rng.random(n) < alpha).astype(int)
        rej_uc += bt.kupiec_pof(int(v.sum()), n, alpha)[1] < 0.05
        rej_ind += bt.christoffersen_ind(v)[1] < 0.05
    assert 0.03 < rej_uc / reps < 0.08
    assert 0.02 < rej_ind / reps < 0.09


# ---- Christoffersen ------------------------------------------------------------------------

SEQ = [0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0]


def test_transition_counts():
    assert bt.transition_counts(SEQ) == (5, 2, 2, 2)


def test_christoffersen_hand_values():
    lr, p = bt.christoffersen_ind(SEQ)
    assert lr == pytest.approx(0.499647341157476)
    assert p == pytest.approx(0.47965511840891584)
    cc, pcc = bt.christoffersen_cc(SEQ, 0.1)
    assert cc == pytest.approx(5.329756296559554)
    assert pcc == pytest.approx(0.06960783485094453)


def test_christoffersen_detects_clustering():
    v = np.zeros(1000, dtype=int)
    v[::50] = 1
    v[1::50] = 1  # pairs of consecutive violations
    lr, p = bt.christoffersen_ind(v)
    assert p < 0.001
    # the same number of violations, spread out: no rejection
    w = np.zeros(1000, dtype=int)
    w[::25] = 1
    assert bt.christoffersen_ind(w)[1] > 0.05


@pytest.mark.parametrize("v", [[0] * 50, [1] * 50, [0, 1] * 25, [1, 0] * 25, [0, 0, 1], [1], [0]])
def test_christoffersen_edge_cases_finite(v):
    lr, p = bt.christoffersen_ind(v)
    assert np.isfinite(lr) or len(v) < 2
    cc, pcc = bt.christoffersen_cc(v, 0.05)
    assert np.isfinite(cc) and np.isfinite(pcc)


def test_christoffersen_constant_series_is_zero():
    assert bt.christoffersen_ind([0] * 30) == (0.0, 1.0)
    assert bt.christoffersen_ind([1] * 30) == (0.0, 1.0)


# ---- Wilson --------------------------------------------------------------------------------

def test_wilson():
    lo, hi = bt.wilson_interval(0, 100)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(3.841459 / 103.841459, rel=1e-5)
    lo, hi = bt.wilson_interval(100, 100)
    assert hi == pytest.approx(1.0) and lo == pytest.approx(1 - 3.841459 / 103.841459, rel=1e-5)
    lo, hi = bt.wilson_interval(50, 100)
    assert lo < 0.5 < hi and lo == pytest.approx(0.4038, abs=1e-3)


# ---- Block bootstrap -----------------------------------------------------------------------

def _markov_01(n, p_stay1, rate, seed):
    """0/1 chain with stationary P(1) = rate; p_stay1 = P(1 | 1) sets the clustering."""
    rng = np.random.default_rng(seed)
    p01 = rate * (1 - p_stay1) / (1 - rate)
    v = np.empty(n, dtype=int)
    s = 0
    for t, u in enumerate(rng.random(n)):
        s = int(u < (p_stay1 if s else p01))
        v[t] = s
    return v


def test_block_length_small_for_iid_and_larger_for_clustered():
    rng = np.random.default_rng(0)
    iid = (rng.random(5000) < 0.05).astype(float)
    clustered = _markov_01(5000, 0.6, 0.05, 1).astype(float)
    b_iid, b_cl = bt.optimal_block_length(iid), bt.optimal_block_length(clustered)
    assert 1.0 <= b_iid < 5.0
    assert b_cl > 2 * b_iid
    assert bt.optimal_block_length(np.zeros(100)) == 1.0  # constant series
    assert bt.optimal_block_length(np.r_[np.zeros(50), np.ones(50)]) <= np.ceil(min(3 * 10, 100 / 3))  # cap


def test_block_bootstrap_iid_matches_wilson_and_is_deterministic():
    rng = np.random.default_rng(2)
    v = (rng.random(20000) < 0.05).astype(float)
    lo, hi, b = bt.block_bootstrap_rate_interval(v, np.ones_like(v), block=1, n_boot=4000, seed=3)
    wlo, whi = bt.wilson_interval(int(v.sum()), len(v))
    assert b == 1 and lo < v.mean() < hi
    assert (hi - lo) == pytest.approx(whi - wlo, rel=0.1)
    assert bt.block_bootstrap_rate_interval(v, np.ones_like(v), seed=3) ==         bt.block_bootstrap_rate_interval(v, np.ones_like(v), seed=3)


def test_block_bootstrap_widens_with_clustering():
    v = _markov_01(20000, 0.6, 0.05, 4).astype(float)
    ones = np.ones_like(v)
    w1 = np.subtract(*bt.block_bootstrap_rate_interval(v, ones, block=1, seed=0)[1::-1])
    lo, hi, b = bt.block_bootstrap_rate_interval(v, ones, seed=0)
    assert b > 1 and (hi - lo) > 1.3 * w1
    # P(1|1) = 0.6 inflates the variance of the mean by (1 + rho) / (1 - rho), rho = (0.6 - p01) / 1
    p01 = 0.05 * 0.4 / 0.95
    rho = 0.6 - p01
    assert (hi - lo) / w1 == pytest.approx(np.sqrt((1 + rho) / (1 - rho)), rel=0.25)


def test_block_bootstrap_pooled_rate_and_ratio():
    """Pooled form: x[t] violations among n[t] symbols; whole-date resampling is a ratio estimator."""
    rng = np.random.default_rng(5)
    n = rng.integers(1, 4, size=3000).astype(float)
    x = rng.binomial(n.astype(int), 0.05).astype(float)
    lo, hi, _ = bt.block_bootstrap_rate_interval(x, n, seed=1)
    assert lo < x.sum() / n.sum() < hi and 0 < lo and hi < 0.1
    # perfectly correlated symbols (all violate together) give a wider interval than independent ones
    common = (rng.random(3000) < 0.05).astype(float)
    lo_c, hi_c, _ = bt.block_bootstrap_rate_interval(3 * common, np.full(3000, 3.0), block=1, seed=1)
    ind = rng.binomial(3, 0.05, size=3000).astype(float)
    lo_i, hi_i, _ = bt.block_bootstrap_rate_interval(ind, np.full(3000, 3.0), block=1, seed=1)
    assert (hi_c - lo_c) > 1.4 * (hi_i - lo_i)  # ratio sqrt(3) in theory


# ---- Pinball and FZ0 -----------------------------------------------------------------------

def test_pinball_known_value():
    idx = _idx(2)
    r = pd.Series([-0.03, 0.01], index=idx)
    var = pd.Series([0.02, 0.02], index=idx)  # q = -0.02
    loss = bt.pinball_loss(r, var, 0.05)
    # day 1: u = -0.01 < 0 -> (0.05 - 1)(-0.01) = 0.0095 ; day 2: u = 0.03 -> 0.05 * 0.03
    assert loss.iloc[0] == pytest.approx(0.0095) and loss.iloc[1] == pytest.approx(0.0015)


def test_pinball_minimised_at_true_quantile():
    rng = np.random.default_rng(0)
    n, alpha = 200_000, 0.05
    r = pd.Series(rng.standard_t(5, n) * 0.01, index=_idx(n))
    qtrue = stats.t.ppf(alpha, 5) * 0.01
    grid = qtrue * np.array([0.5, 0.8, 0.95, 1.0, 1.05, 1.25, 1.6])
    means = [bt.pinball_loss(r, pd.Series(-q, index=r.index), alpha).mean() for q in grid]
    assert int(np.argmin(means)) == 3


def test_fz0_minimised_at_true_var_es():
    rng = np.random.default_rng(1)
    n, alpha = 200_000, 0.05
    y = rng.standard_normal(n) * 0.01
    r = pd.Series(y, index=_idx(n))
    z = stats.norm.ppf(alpha)
    var0 = -z * 0.01
    es0 = stats.norm.pdf(z) / alpha * 0.01

    def score(a, b):
        return bt.fz0_loss(r, pd.Series(a * var0, index=r.index), pd.Series(b * es0, index=r.index), alpha).mean()

    best = score(1, 1)
    for a, b in [(0.8, 1), (1.2, 1), (1, 0.8), (1, 1.25), (0.8, 0.8), (1.2, 1.2)]:
        assert score(a, b) > best


def test_fz0_undefined_for_nonpositive_es():
    idx = _idx(2)
    r = pd.Series([-0.01, 0.01], index=idx)
    out = bt.fz0_loss(r, pd.Series([0.01, 0.01], index=idx), pd.Series([0.0, 0.02], index=idx), 0.05)
    assert np.isnan(out.iloc[0]) and np.isfinite(out.iloc[1])


# ---- Diebold-Mariano -----------------------------------------------------------------------

def test_dm_detects_worse_forecaster_and_sign():
    rng = np.random.default_rng(3)
    n, alpha = 5000, 0.05
    r = pd.Series(rng.standard_normal(n) * 0.01, index=_idx(n))
    good = pd.Series(-stats.norm.ppf(alpha) * 0.01, index=r.index)
    bad = good * 0.5
    la, lb = bt.pinball_loss(r, bad, alpha), bt.pinball_loss(r, good, alpha)
    mean, stat, p = bt.diebold_mariano(la, lb)
    assert mean > 0 and stat > 3 and p < 0.001
    assert bt.diebold_mariano(lb, la)[1] == pytest.approx(-stat)


def test_dm_null_and_degenerate():
    rng = np.random.default_rng(4)
    ps = []
    for _ in range(300):
        d = pd.Series(rng.standard_normal(500))
        ps.append(bt.diebold_mariano(d, pd.Series(np.zeros(500)))[2])
    assert 0.02 < np.mean(np.array(ps) < 0.05) < 0.10
    same = pd.Series(np.arange(10.0))
    assert bt.diebold_mariano(same, same) == (0.0, 0.0, 1.0)


def test_dm_hac_matches_hand_computation():
    d = np.array([1.0, -1.0, 2.0, 0.0, -2.0, 1.0])
    s = pd.Series(d)
    n, lags = len(d), 1
    u = d - d.mean()
    lrv = u @ u / n + 2 * (1 - 1 / 2) * (u[1:] @ u[:-1]) / n
    stat = d.mean() / np.sqrt(lrv / n)
    assert bt.diebold_mariano(s, pd.Series(np.zeros(n)), lags=lags)[1] == pytest.approx(stat)


def test_ewc_matches_hand_computation():
    rng = np.random.default_rng(8)
    d = rng.standard_normal(40)
    n, big_b = len(d), 4
    lam = [np.sqrt(2 / n) * sum(np.cos(np.pi * j * (t + 0.5) / n) * (d[t] - d.mean()) for t in range(n))
           for j in range(1, big_b + 1)]
    stat = np.sqrt(n) * d.mean() / np.sqrt(np.mean(np.square(lam)))
    mean, e_stat, e_p = bt.ewc_test(pd.Series(d), pd.Series(np.zeros(n)), n_terms=big_b)
    assert mean == pytest.approx(d.mean()) and e_stat == pytest.approx(stat)
    assert e_p == pytest.approx(2 * stats.t.sf(abs(stat), big_b))


def test_ewc_exact_size_for_iid_gaussian():
    """For i.i.d. normal d the cosine projections are i.i.d. N(0, sigma^2), independent of the mean:
    the statistic is exactly t with B degrees of freedom."""
    rng = np.random.default_rng(9)
    zeros = pd.Series(np.zeros(200))
    rej = np.mean([bt.ewc_test(pd.Series(rng.standard_normal(200)), zeros)[2] < 0.05 for _ in range(2000)])
    assert 0.035 < rej < 0.065


def test_ewc_holds_size_under_persistence_where_newey_west_does_not():
    rng = np.random.default_rng(10)
    n, phi = 3000, 0.98
    zeros = pd.Series(np.zeros(n))
    rej_nw, rej_ewc = 0, 0
    for _ in range(200):
        e = rng.standard_normal(n)
        d = np.empty(n)
        d[0] = e[0] / np.sqrt(1 - phi ** 2)
        for t in range(1, n):
            d[t] = phi * d[t - 1] + e[t]
        rej_nw += bt.diebold_mariano(pd.Series(d), zeros)[2] < 0.05
        rej_ewc += bt.ewc_test(pd.Series(d), zeros)[2] < 0.05
    assert rej_nw / 200 > 0.15 and rej_ewc / 200 < 0.12


def test_ewc_sign_and_degenerate():
    rng = np.random.default_rng(3)
    n, alpha = 5000, 0.05
    r = pd.Series(rng.standard_normal(n) * 0.01, index=_idx(n))
    good = pd.Series(-stats.norm.ppf(alpha) * 0.01, index=r.index)
    la, lb = bt.pinball_loss(r, good * 0.5, alpha), bt.pinball_loss(r, good, alpha)
    mean, stat, p = bt.ewc_test(la, lb)
    assert mean > 0 and stat > 3 and p < 0.01
    assert bt.ewc_test(lb, la)[1] == pytest.approx(-stat)
    same = pd.Series(np.arange(100.0))
    assert bt.ewc_test(same, same) == (0.0, 0.0, 1.0)
    assert np.isnan(bt.ewc_test(same[:10], same[:10] * 0)[2])  # fewer than 2 B days


# ---- Tables --------------------------------------------------------------------------------

def _forecasts(n=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = _idx(n)
    r = pd.Series(rng.standard_normal(n) * 0.01, index=idx)
    out = {}
    for name, scale in [("a", 1.0), ("b", 0.6)]:
        cols = {}
        for al in (0.01, 0.05):
            v = -stats.norm.ppf(al) * 0.01 * scale
            cols[("var", al)] = np.full(n, v)
            cols[("es", al)] = np.full(n, v * 1.2)
        fc = pd.DataFrame(cols, index=idx)
        fc.columns = pd.MultiIndex.from_tuples(fc.columns, names=["measure", "alpha"])
        out[name] = fc
    return r, out


def test_tables_shape_columns_and_pooling():
    r1, f1 = _forecasts(seed=1)
    r2, f2 = _forecasts(seed=2)
    rets = {"S1": r1, "S2": r2}
    fcs = {("S1", m): f1[m] for m in f1} | {("S2", m): f2[m] for m in f2}
    t = bt.backtest_table(rets, fcs, hdi_methods=["b"])
    assert list(t.columns) == bt.TABLE_COLUMNS
    assert len(t) == 2 * 2 * 2
    assert t.loc[t.method == "b", "is_hdi"].all() and not t.loc[t.method == "a", "is_hdi"].any()
    assert t["fz0"].notna().all() and t["pinball"].notna().all()
    row = t[(t.symbol == "S1") & (t.method == "a") & (t.alpha == 0.05)].iloc[0]
    v = bt.violations(r1, f1["a"][("var", 0.05)])
    assert row["violations"] == v.sum() and row["n"] == len(v)
    assert row["rate_ci_low"] <= row["rate"] <= row["rate_ci_high"]
    assert row["rate_bb_low"] <= row["rate"] <= row["rate_bb_high"] and row["bb_block"] >= 1
    pooled = bt.pooled_table(t)
    assert len(pooled) == 4 and (pooled["symbol"] == "POOLED").all()
    assert pooled["rate_bb_low"].isna().all() and (pooled["bb_block"] == 0).all()
    pooled_bb = bt.pooled_table(t, fcs, rets)
    assert pooled_bb.drop(columns=["rate_bb_low", "rate_bb_high", "alpha_in_bb", "bb_block"]).equals(
        pooled.drop(columns=["rate_bb_low", "rate_bb_high", "alpha_in_bb", "bb_block"]))
    assert (pooled_bb["rate_bb_low"] <= pooled_bb["rate"]).all() and (pooled_bb["rate"] <= pooled_bb["rate_bb_high"]).all()
    prow = pooled[(pooled.method == "a") & (pooled.alpha == 0.05)].iloc[0]
    sub = t[(t.method == "a") & (t.alpha == 0.05)]
    assert prow["n"] == sub["n"].sum() and prow["violations"] == sub["violations"].sum()
    dm = bt.dm_table(rets, fcs)
    assert list(dm.columns) == bt.DM_COLUMNS
    assert set(dm.symbol) == {"S1", "S2", "POOLED"} and len(dm) == 2 * 3 * 1
    assert dm["ewc_p"].between(0, 1).all() and (np.sign(dm["ewc_stat"]) == np.sign(dm["dm_stat"])).all()


def test_no_es_gives_nan_fz0():
    r, f = _forecasts()
    fc = f["a"][["var"]]
    t = bt.backtest_table({"S": r}, {("S", "m"): fc})
    assert t["fz0"].isna().all() and t["pinball"].notna().all()


# ---- Implied-level coverage (Poisson-binomial) ----------------------------------------------

def _level_frame(n, seed, levels=(0.01, 0.05), h0=True):
    """Frame with known time-varying levels. Returns come from the level model if h0."""
    rng = np.random.default_rng(seed)
    idx = _idx(n)
    cols, r = {}, pd.Series(np.zeros(n), index=idx)
    base = 1.0 + 0.0 * np.arange(n)
    for al in levels:
        p = al * (0.2 + 1.8 * rng.random(n))  # in [0.2 al, 2 al]
        cols[("level", al)] = p
        cols[("var", al)] = base
        cols[("es", al)] = base * 1.2
    fc = pd.DataFrame(cols, index=idx)
    fc.columns = pd.MultiIndex.from_tuples(fc.columns, names=["measure", "alpha"])
    return fc, rng


def test_poisson_binomial_pmf_matches_brute_force():
    p = np.array([0.1, 0.5, 0.3, 0.9, 0.02])
    import itertools
    ref = np.zeros(len(p) + 1)
    for bits in itertools.product([0, 1], repeat=len(p)):
        b = np.array(bits)
        ref[b.sum()] += np.prod(np.where(b == 1, p, 1 - p))
    assert bt.poisson_binomial_pmf(p) == pytest.approx(ref, abs=1e-15)
    # truncation does not change the retained entries
    assert bt.poisson_binomial_pmf(p, 2) == pytest.approx(ref[:3], abs=1e-15)
    # reduces to the binomial for constant p
    assert bt.poisson_binomial_pmf(np.full(50, 0.07)) == pytest.approx(stats.binom.pmf(np.arange(51), 50, 0.07), abs=1e-14)


def test_two_sided_p_matches_binomtest_and_simulation():
    n, p0 = 80, 0.06
    pmf = bt.poisson_binomial_pmf(np.full(n, p0))
    for x in (0, 2, 5, 9, 15):
        assert bt.poisson_binomial_two_sided_p(pmf, x) == pytest.approx(
            stats.binomtest(x, n, p0).pvalue, rel=1e-6)
    # genuinely heterogeneous case: compare with a Monte Carlo estimate of P(f(K) <= f(x))
    rng = np.random.default_rng(3)
    p = rng.uniform(0.0, 0.2, 60)
    pmf = bt.poisson_binomial_pmf(p)
    sims = (rng.random((200_000, 60)) < p).sum(axis=1)
    for x in (1, 5, 8, 14):
        mc = (pmf[sims] <= pmf[x] * (1 + 1e-7)).mean()
        assert bt.poisson_binomial_two_sided_p(pmf, x) == pytest.approx(mc, abs=0.004)


def test_two_sided_p_edge_and_extreme():
    assert bt.level_coverage_test(np.zeros(10, int), np.zeros(10))["level_p"] == pytest.approx(1.0)
    assert np.isnan(bt.level_coverage_test(np.zeros(10, int), np.zeros(10))["level_z"])
    out = bt.level_coverage_test(np.ones(200, int), np.full(200, 0.01))
    assert 0.0 <= out["level_p"] < 1e-100 and np.isfinite(out["level_z"])


def test_level_test_size_under_h0():
    n, reps = 2000, 400
    rng = np.random.default_rng(11)
    p = 0.05 * (0.2 + 1.8 * rng.random(n))
    rej = []
    for _ in range(reps):
        v = (rng.random(n) < p).astype(int)
        rej.append(bt.level_coverage_test(v, p)["level_p"] < 0.05)
    rate = np.mean(rej)
    # exact test on a discrete law is conservative; mean 100 so close to 5% from below
    assert 0.02 <= rate <= 0.08
    # and power: realised rate 1.5x the implied one is rejected almost always
    v = (rng.random((50, n)) < 1.5 * p).astype(int)
    assert np.mean([bt.level_coverage_test(x, p)["level_p"] < 0.05 for x in v]) > 0.95


def test_level_columns_in_table_and_ignored_by_losses():
    fc, rng = _level_frame(3000, 5)
    r = pd.Series(np.zeros(3000), index=fc.index)
    # returns violate with prob level_t (var = 1, so set r = -2 on violation days, else 0)
    for al in (0.01, 0.05):
        pass
    viol = {al: rng.random(3000) < fc[("level", al)].to_numpy() for al in (0.01, 0.05)}
    # one return series cannot violate at both alphas with different draws; use alpha 0.05 draws and
    # give the 0.01 VaR a different value so its violations are a subset
    fc[("var", 0.01)] = 3.0
    r[:] = np.where(viol[0.05], -2.0, 0.0)
    t = bt.backtest_table({"S": r}, {("S", "m"): fc})
    row = t[t.alpha == 0.05].iloc[0]
    assert row["level_mean"] == pytest.approx(fc[("level", 0.05)].mean())
    assert row["level_expected_viol"] == pytest.approx(fc[("level", 0.05)].sum())
    assert row["violations"] == viol[0.05].sum()
    z = (row["violations"] - row["level_expected_viol"]) / np.sqrt(row["level_var"])
    assert row["level_z"] == pytest.approx(z) and 0 <= row["level_p"] <= 1
    # level columns never enter the losses / DM
    base = fc.drop(columns="level", level=0)
    t0 = bt.backtest_table({"S": r}, {("S", "m"): base})
    cols = [c for c in bt.TABLE_COLUMNS if c not in bt.LEVEL_COLUMNS]
    pd.testing.assert_frame_equal(t[cols], t0[cols])
    fc2 = fc.copy()
    fc2[[c for c in fc2.columns if c[0] == "level"]] = 0.123
    t2 = bt.backtest_table({"S": r}, {("S", "m"): fc2})
    pd.testing.assert_frame_equal(t[["pinball", "fz0", "kupiec_p"]], t2[["pinball", "fz0", "kupiec_p"]])
    d1 = bt.dm_table({"S": r}, {("S", "m"): fc, ("S", "k"): base})
    d2 = bt.dm_table({"S": r}, {("S", "m"): base, ("S", "k"): base})
    pd.testing.assert_frame_equal(d1, d2)
    pooled = bt.pooled_table(t, {("S", "m"): fc})
    assert pooled.loc[pooled.alpha == 0.05, "level_p"].iloc[0] == pytest.approx(row["level_p"])


def test_level_columns_nan_without_level():
    r, f = _forecasts()
    t = bt.backtest_table({"S": r}, {("S", "m"): f["a"]})
    assert t[bt.LEVEL_COLUMNS].isna().all().all()
    assert bt.pooled_table(t)[bt.LEVEL_COLUMNS].isna().all().all()


def test_level_test_speed_10000_days():
    import time
    p = 0.1 * np.random.default_rng(0).random(10_000)
    v = (np.random.default_rng(1).random(10_000) < p).astype(int)
    t0 = time.perf_counter()
    bt.level_coverage_test(v, p)
    assert time.perf_counter() - t0 < 5.0
