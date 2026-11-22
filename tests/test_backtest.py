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
    pooled = bt.pooled_table(t)
    assert len(pooled) == 4 and (pooled["symbol"] == "POOLED").all()
    prow = pooled[(pooled.method == "a") & (pooled.alpha == 0.05)].iloc[0]
    sub = t[(t.method == "a") & (t.alpha == 0.05)]
    assert prow["n"] == sub["n"].sum() and prow["violations"] == sub["violations"].sum()
    dm = bt.dm_table(rets, fcs)
    assert list(dm.columns) == bt.DM_COLUMNS
    assert set(dm.symbol) == {"S1", "S2", "POOLED"} and len(dm) == 2 * 3 * 1


def test_no_es_gives_nan_fz0():
    r, f = _forecasts()
    fc = f["a"][["var"]]
    t = bt.backtest_table({"S": r}, {("S", "m"): fc})
    assert t["fz0"].isna().all() and t["pinball"].notna().all()
