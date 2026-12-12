"""Numbers quoted in the prose of the report and the notebook, and the claims the prose makes.

``compute_facts`` collects every number that is not read straight from a table cell. ``check_claims``
turns the qualitative statements of the text ("X is the lowest", "no method passes ...") into
assertions on the same data, so a rerun with different results fails loudly instead of printing a
sentence that is no longer true.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from tailrisk import config
from . import analysis as A
from .derived import Derived

ALPHAS = config.ALPHAS


def compute_facts(D: Derived) -> SimpleNamespace:
    ctx, res = D.ctx, D.res
    F = SimpleNamespace()
    ret = ctx.returns
    F.n_symbols = len(ret)
    F.n_us = sum(1 for s in ret if "." not in s and s != "QQQ")
    F.n_dax = sum(1 for s in ret if s.endswith(".DE"))
    F.n_pooled = int(D.pooled["n"].iloc[0])
    F.n_dates = int(res.dm[(res.dm["symbol"] == "POOLED")]["n"].iloc[0])
    F.first_forecast = min(r.index[config.WINDOW] for r in ret.values()).date()
    F.last_date = max(r.index[-1] for r in ret.values()).date()
    F.first_return = min(r.index[0] for r in ret.values()).date()
    stale = ctx.stale_rows
    dax = [s for s in ret if s.endswith(".DE")]
    F.dax_dropped_min, F.dax_dropped_max = int(stale[dax].min()), int(stale[dax].max())
    F.other_dropped = {s: int(v) for s, v in stale.items() if s not in dax and v > 0}
    kurt = pd.Series({s: stats.kurtosis(r.to_numpy()) for s, r in ret.items()})
    skew = pd.Series({s: stats.skew(r.to_numpy()) for s, r in ret.items()})
    F.kurt_min, F.kurt_max, F.kurt_median = kurt.min(), kurt.max(), kurt.median()
    F.kurt_max_symbol, F.kurt_min_symbol = kurt.idxmax(), kurt.idxmin()
    F.n_neg_skew = int((skew < -0.1).sum())
    F.skew_min, F.skew_min_symbol = skew.min(), skew.idxmin()
    F.n_skew_pos = int((skew > 0.05).sum())
    x = ret["IBM"].to_numpy()
    nu, _, _ = stats.t.fit(x)
    F.ibm_nu = nu
    a = A._acf(np.abs(x), 60) if hasattr(A, "_acf") else None
    from tailrisk.plots import _acf
    F.ibm_acf_abs_1, F.ibm_acf_abs_60 = _acf(np.abs(x), 60)[[0, 59]]
    F.ibm_acf_r_maxabs = float(np.abs(_acf(x, 60)).max())
    F.ibm_acf_band = 1.96 / np.sqrt(len(x))
    F.ibm_nobs = len(x)
    F.ibm_min = float(x.min())
    F.ibm_min_date = ret["IBM"].idxmin().date()
    F.ibm_1987 = float(ret["IBM"].loc["1987-10-19"])
    F.ibm_second_min_date = ret["IBM"].drop(ret["IBM"].idxmin()).idxmin().date()
    F.sap_min, F.sap_min_date = float(ret["SAP.DE"].min()), ret["SAP.DE"].idxmin().date()
    F.last_first_forecast = max(r.index[config.WINDOW] for r in ret.values()).date()
    # share of symbols in which |r| autocorrelation at lag 1 is positive and significant
    F.n_abs_acf_sig = int(sum(1 for r in ret.values() if _acf(np.abs(r.to_numpy()), 1)[0] > 1.96 / np.sqrt(len(r))))

    # coverage and independence
    pc = D.pass_counts
    F.n_rows_tests = int(pc["n"].sum())
    F.ind_pass_total = int(pc["ind"].sum())
    F.ind_pass_by_method = pc.groupby("method")["ind"].sum().to_dict()
    F.cc_pass_total = int(pc["cc"].sum())
    F.boot_excludes = {(m, a_): D.P(m, a_, "alpha_in_bb") is False or not bool(D.P(m, a_, "alpha_in_bb"))
                       for m in D.methods for a_ in ALPHAS}
    F.n_bb_excl = {m: sum(F.boot_excludes[(m, a_)] for a_ in ALPHAS) for m in D.methods}
    # point estimates against bootstrap intervals, as sentences generated from pooled.csv
    F.above_exceptions = [(m, a_) for m in D.methods for a_ in ALPHAS if not D.P(m, a_, "rate") > a_]
    F.excl_below = [(m, a_) for (m, a_), e in F.boot_excludes.items() if e and not D.P(m, a_, "rate_bb_low") > a_]
    F.except_text = _join([f"{_NAME[m]} at {_LEVEL[a_]}" for m, a_ in F.above_exceptions])
    F.excl_text = _exclusion_text(F.boot_excludes, D.methods)
    F.never_excluded = [m for m in D.methods if F.n_bb_excl[m] == 0]
    F.never_excluded_text = _join([_NAME[m].replace("the ", "", 1) if m != "student_t" else "Student-t"
                                   for m in F.never_excluded])
    F.bb_block_min = int(res.pooled["bb_block"].min())
    F.bb_block_max = int(res.pooled["bb_block"].max())
    F.wilson_halfwidth_hist_1 = 100 * (D.P("historical", 0.01, "rate_ci_high") - D.P("historical", 0.01, "rate_ci_low")) / 2
    F.boot_halfwidth_hist_1 = 100 * (D.P("historical", 0.01, "rate_bb_high") - D.P("historical", 0.01, "rate_bb_low")) / 2

    # time structure
    yr = D.year_ratios
    F.hist_worst_year = {a_: int(yr[a_].loc["historical"].idxmax()) for a_ in ALPHAS}
    F.hist_worst_year_ratio = {a_: float(yr[a_].loc["historical"].max()) for a_ in ALPHAS}
    full = {a_: yr[a_].loc[:, yr[a_].columns >= 1984] for a_ in ALPHAS}
    F.years_above = {a_: int((full[a_].loc["historical"] > 1).sum()) for a_ in ALPHAS}
    F.n_years = int(full[0.01].shape[1])
    F.years_calm_below = {a_: int((full[a_].loc["historical"] < 0.5).sum()) for a_ in ALPHAS}
    reg = D.regimes.set_index(["method", "alpha", "regime"])
    F.reg = reg
    F.regime_n = {r: int(reg.xs(r, level="regime")["n"].iloc[0]) for r in ("calm", "middle", "turbulent")}

    # CNN decomposition
    pin = ctx.panel["pin"]
    F.qcnn_share_0712 = {a_: A.share_of_difference(pin, "qcnn", "historical", a_, "2007-01-01", "2012-12-31") for a_ in ALPHAS}
    F.qcnn_years_better = {a_: A.yearly_pinball_wins(pin, "qcnn", "historical", a_) for a_ in ALPHAS}
    F.w1000_years_better_than_qcnn = {a_: A.yearly_pinball_wins(pin, "qcnn_w1000", "qcnn", a_) for a_ in ALPHAS}
    F.hdikde_years_better_than_kq = {a_: A.yearly_pinball_wins(pin, "hdi_kde", "kde_quantile", a_) for a_ in ALPHAS}
    F.neg_var = D.negative_var
    sf = D.seed_flips
    F.seed_cells = len(sf)
    F.seed_all_better = int((sf["seeds_better"] == 4).sum())
    F.seed_none_better = int((sf["seeds_better"] == 0).sum())
    F.seed_mixed = F.seed_cells - F.seed_all_better - F.seed_none_better
    F.seed_pool_ratio_min = float(min(D.seed_pooled.loc[(f"qcnn_s{k}", a_), "pinball_ratio"] for k in range(4) for a_ in ALPHAS))
    F.seed_pool_ratio_max = float(max(D.seed_pooled.loc[(f"qcnn_s{k}", a_), "pinball_ratio"] for k in range(4) for a_ in ALPHAS))
    F.seed_rate_range = {a_: (float(min(D.seed_pooled.loc[(f"qcnn_s{k}", a_), "rate"] for k in range(4))),
                              float(max(D.seed_pooled.loc[(f"qcnn_s{k}", a_), "rate"] for k in range(4)))) for a_ in ALPHAS}
    # per seed: number of (symbol, level) cells where the CNN has lower mean pinball than historical simulation
    st = ctx.seed_table.pivot_table(index=["symbol", "alpha"], columns="method", values="pinball")
    F.seed_cell_wins = [int((st[f"qcnn_s{k}"] < st["historical"]).sum()) for k in range(4)]
    sd = D.seed_dm
    F.seed_nw_hist = (float(sd.query("ref == 'historical'")["dm_p"].min()), float(sd.query("ref == 'historical'")["dm_p"].max()))
    F.seed_ewc_min = float(sd.query("ref != 'qcnn_w1000'")["ewc_p"].min())
    F.seed_nw_w1000_max = float(sd.query("ref == 'qcnn_w1000'")["dm_p"].max())
    F.seed_ewc_w1000 = (float(sd.query("ref == 'qcnn_w1000'")["ewc_p"].min()), float(sd.query("ref == 'qcnn_w1000'")["ewc_p"].max()))

    # HDI against its control
    F.hdi_gap = D.hdi_gap_summary
    bs = res.by_symbol
    pv = bs.pivot_table(index=["symbol", "alpha"], columns="method", values="pinball")
    F.hdikde_wins_kq = {a_: int((pv["hdi_kde"].xs(a_, level="alpha") < pv["kde_quantile"].xs(a_, level="alpha")).sum()) for a_ in ALPHAS}
    F.kq_wins_hist = {a_: int((pv["kde_quantile"].xs(a_, level="alpha") < pv["historical"].xs(a_, level="alpha")).sum()) for a_ in ALPHAS}
    F.qcnn_wins_hist = {a_: int((pv["qcnn"].xs(a_, level="alpha") < pv["historical"].xs(a_, level="alpha")).sum()) for a_ in ALPHAS}
    F.symbol_dm = _symbol_dm_counts(D)

    # the 2022 episode of the case symbol (HDI KDE far above its control)
    v = ctx.case_var(0.01).loc["2022-01-01":"2022-12-31"]
    big = v["hdi_kde"][v["hdi_kde"] > 0.07]
    flags = D.detached_flags.loc["IBM"][0.01].reindex(big.index)
    F.spike = SimpleNamespace(start=big.index[0].date(), end=big.index[-1].date(), n=len(big),
                              hdi=float(big.mean()), control=float(v["kde_quantile"].loc[big.index].mean()),
                              flagged=float(flags.mean()))

    F.hist_calm = (min(reg.loc[("historical", a_, "calm"), "rate_over_alpha"] for a_ in ALPHAS),
                   max(reg.loc[("historical", a_, "calm"), "rate_over_alpha"] for a_ in ALPHAS))
    F.hist_turb = (min(reg.loc[("historical", a_, "turbulent"), "rate_over_alpha"] for a_ in ALPHAS),
                   max(reg.loc[("historical", a_, "turbulent"), "rate_over_alpha"] for a_ in ALPHAS))
    from tailrisk.plots import ZOOM_WINDOWS
    cv = ctx.case_var(0.01)
    F.paths_hist, F.paths_2008 = {}, {}
    for name, (w0, w1) in ZOOM_WINDOWS.items():
        v = cv.loc[w0:w1]
        loss = -ctx.returns["IBM"].reindex(v.index)
        F.paths_hist[name] = (int((loss > v["historical"]).sum()), len(v))
    F.paths_2008 = cv.loc[ZOOM_WINDOWS["2008 crisis"][0]:ZOOM_WINDOWS["2008 crisis"][1]].mean().to_dict()
    F.fz0_order = {a_: ", ".join(_label(m) for m in sorted(A.ES_METHODS, key=lambda m: D.P(m, a_, "fz0"))) for a_ in ALPHAS}

    # FZ0 tests (pooled, six ES methods)
    fz = D.fz0_dm
    F.fz0_counts = {"pairs": len(fz), "nw": int((fz["dm_p"] < 0.05).sum()), "nw_holm": int((fz["dm_p_holm"] < 0.05).sum()),
                    "ewc": int((fz["ewc_p"] < 0.05).sum()), "ewc_holm": int((fz["ewc_p_holm"] < 0.05).sum())}
    F.fz0_dm = fz
    # detached lower pieces
    F.detached = D.detached_split
    F.detached_dm = D.detached_dm
    F.detached_share = {a_: float(D.detached_flags[a_].mean()) for a_ in ALPHAS}

    # calendar
    # Kupiec power at the mean per-symbol sample size: exact binomial, the backtest's own LR test at 5%
    F.kupiec_n = int(round(res.by_symbol[(res.by_symbol["method"] == "historical") & (res.by_symbol["alpha"] == 0.01)]["n"].mean()))
    F.kupiec_pass_12 = 1 - kupiec_power(F.kupiec_n, 0.01, 1.2)
    F.kupiec_pass_12_check = _kupiec_pass_vectorised(F.kupiec_n, 0.01, 1.2)
    F.kupiec_power_13_exact = kupiec_power(F.kupiec_n, 0.01, 1.3)
    F.kupiec_power_085_exact = kupiec_power(F.kupiec_n, 0.01, 0.85)
    F.manifest_run = res.manifest["created_utc"][:10]
    F.manifest_tables = res.manifest["tables"]["created_utc"][:10]
    F.run_commit = res.manifest["git_commit"][:7]
    F.tables_commit = res.manifest["tables"]["git_commit"][:7]
    F.run_minutes = res.manifest["total_seconds"] / 60
    F.n_jobs = res.manifest["config"]["n_jobs"]
    _more_facts(D, F)
    return F


def _more_facts(D: Derived, F: SimpleNamespace) -> None:
    """Facts added after the second review: episode, flag null and runs, regimes, data points."""
    from numpy.lib.stride_tricks import sliding_window_view  # noqa: F401  (kept for clarity of the windows below)
    from scipy.stats import norm

    from tailrisk.methods.hdi import bandwidth, kde_hdr

    ctx, res = D.ctx, D.ctx.results
    P = D.P

    # ---- the 2022 IBM episode: what switches the lower piece on and off
    r = ctx.returns["IBM"]
    rr, idx = r.to_numpy(), r.index
    v = ctx.case_var(0.01).loc["2022-01-01":"2022-12-31"]
    big = v["hdi_kde"][v["hdi_kde"] > 0.07]
    span = v.loc[big.index[0]:big.index[-1]].index
    flags = D.detached_flags.loc["IBM"][0.01]

    def window(day):
        i = idx.get_loc(day)
        return rr[i - config.WINDOW:i]

    widths, masses = [], []
    for day in big.index:
        w = window(day)
        pieces, _ = kde_hdr(w, 0.01)
        lo, hi = pieces[0]
        h = float(bandwidth(w)[0])
        widths.append(100 * (hi - lo))
        masses.append(float(np.mean(norm.cdf((hi - w) / h) - norm.cdf((lo - w) / h))))
    i0, i1 = idx.get_loc(big.index[0]), idx.get_loc(big.index[-1])
    w0 = window(big.index[0])
    pieces0, _ = kde_hdr(w0, 0.01)
    h0 = float(bandwidth(w0)[0])
    bump = w0[(w0 >= pieces0[0][0] - 3 * h0) & (w0 <= pieces0[0][1] + 3 * h0)]
    worst_dates = {idx[np.argmin(window(d)) + idx.get_loc(d) - config.WINDOW].date() for d in span}
    F.episode = SimpleNamespace(
        start=big.index[0].date(), end=big.index[-1].date(), n_big=len(big), n_span=len(span),
        n_flagged=int(flags.reindex(span).sum()), off_days=[d.date() for d in span if d not in big.index],
        width_min=float(min(widths)), width_max=float(max(widths)), mass_max=float(max(masses)),
        var_before=float(v["hdi_kde"].iloc[v.index.get_loc(big.index[0]) - 1]), var_on=float(v["hdi_kde"].loc[big.index[0]]),
        control=float(v["kde_quantile"].loc[big.index[0]]),
        dropped_on=(idx[i0 - config.WINDOW - 1].date(), float(rr[i0 - config.WINDOW - 1])),
        added_on=(idx[i0 - 1].date(), float(rr[i0 - 1])),
        dropped_off=(idx[i1 + 1 - config.WINDOW - 1].date(), float(rr[i1 + 1 - config.WINDOW - 1])),
        bump_n=int(len(bump)), bump_lo=float(bump.min()), bump_hi=float(bump.max()),
        worst_date=worst_dates.pop() if len(worst_dates) == 1 else None, worst_ret=float(w0.min()))

    # ---- the flag on i.i.d. unimodal windows, and its structure in the data
    rng = np.random.default_rng(config.SEED)
    F.flag_null = A.detached_null(rng)
    F.flag_null_n = 3000
    F.flag_real = D.detached_flags.mean()  # share of flagged symbol-days per alpha
    sym = D.detached_flags.groupby(level="symbol").mean()
    t3 = F.flag_null.loc["t3"]
    F.flag_top = {a_: (sym[a_].idxmax(), float(sym[a_].max())) for a_ in ALPHAS}
    F.flag_above_t3 = {a_: int((sym[a_] > t3[a_]).sum()) for a_ in ALPHAS}
    F.flag_runs = {a_: A.run_structure(D.detached_flags[a_]) for a_ in ALPHAS}
    pv = ctx.panel["var"]
    F.flag_jump = A.switch_jumps(pv[("hdi_kde", 0.01)], pv[("kde_quantile", 0.01)], D.detached_flags[0.01])
    ratio = {(sy, a_): sym.loc[sy, a_] / t3[a_] for sy in sym.index for a_ in ALPHAS}
    F.flag_best = max(ratio, key=ratio.get)  # (symbol, alpha) with the largest share relative to the t3 null
    F.flag_best_share = float(sym.loc[F.flag_best[0], F.flag_best[1]])
    F.flag_best_null = float(t3[F.flag_best[1]])

    # ---- empirical HDI: how much of its excess over its level is the estimator's own finite-sample bias
    from .quoted import quoted
    gaps = quoted()["hdi_iid_gap"]
    F.hdi_excess = {a_: P("hdi_empirical", a_, "rate") - P("hdi_empirical", a_, "level_mean") for a_ in ALPHAS}
    shares = [gaps[(law, a_)] / F.hdi_excess[a_] for law in ("normal", "t3") for a_ in ALPHAS]
    F.hdi_bias_share = (min(shares), max(shares))

    # ---- the CNN's edge: sign by period, and the period x regime split
    pp = D.periods.set_index(["method", "alpha", "period"])["diff_1e5"]
    periods = list(dict.fromkeys(D.periods["period"]))
    F.qcnn_period = {a_: {per: float(pp[("qcnn", a_, per)]) for per in periods} for a_ in ALPHAS}
    F.qcnn_other_negative = [(a_, per) for a_ in ALPHAS for per in periods
                             if per != "2007-12" and F.qcnn_period[a_][per] < 0]
    F.qcnn_other_neg_text = _join([
        f"{per} at " + _join([_LEVEL[a_] for a_, p2 in F.qcnn_other_negative if p2 == per])
        for per in dict.fromkeys(p2 for _, p2 in F.qcnn_other_negative)])
    F.qcnn_other_neg_min = min((F.qcnn_period[a_][per] for a_, per in F.qcnn_other_negative), default=0.0)
    F.qcnn_0712_range = (min(F.qcnn_period[a_]["2007-12"] for a_ in ALPHAS), max(F.qcnn_period[a_]["2007-12"] for a_ in ALPHAS))
    F.qcnn_split = {a_: A.period_regime_split(ctx.panel["pin"], ctx.regimes, "qcnn", "historical", a_,
                                              ("2007-01-01", "2012-12-31")) for a_ in ALPHAS}
    F.qcnn_calm_share = {a_: sum(v for (w, g), v in F.qcnn_split[a_].items() if g == "calm") for a_ in ALPHAS}

    # ---- regimes at the worst days
    ew = pd.DataFrame(ctx.returns).mean(axis=1)
    worst = ew.nsmallest(30).index
    lab = ctx.regimes.reindex(worst)
    F.worst30 = {"turbulent": int((lab == "turbulent").sum()), "n": len(worst)}

    # ---- clustering: qcnn violates more than historical simulation but clusters less
    gs = D.gap_share.set_index(["method", "alpha"])["share"]
    F.gap_qcnn_1, F.gap_hist_1 = float(gs[("qcnn", 0.01)]), float(gs[("historical", 0.01)])

    # ---- seeds: spread of the pooled rate at each level
    F.seed_rate_spread = {a_: 100 * (F.seed_rate_range[a_][1] - F.seed_rate_range[a_][0]) for a_ in ALPHAS}

    # ---- Figure 11 weights dates, Table 5 symbol-days
    dmp = res.dm[(res.dm["symbol"] == "POOLED") & (res.dm["loss"] == "pinball") & (res.dm["alpha"] == 0.01)]
    row = dmp[(dmp["method_a"] == "historical") & (dmp["method_b"] == "qcnn")].iloc[0]  # alphabetical order
    F.fig11_qcnn_hist_1 = -100 * float(row["mean_diff"]) / P("historical", 0.01, "pinball")
    F.tab5_qcnn_hist_1 = 100 * (P("qcnn", 0.01, "pinball") / P("historical", 0.01, "pinball") - 1)

    # ---- per-symbol bootstrap blocks
    bs = res.by_symbol
    F.bb_sym_min, F.bb_sym_max = int(bs["bb_block"].min()), int(bs["bb_block"].max())
    q = bs[(bs["method"] == "qcnn") & (bs["bb_block"] < 20)]
    F.qcnn_short_blocks = {"n": len(q), "excl": int((~q["alpha_in_bb"].astype(bool)).sum()), "max": int(q["bb_block"].max())}
    F.n_ewc_reject_pooled = int((D.pooled_dm_holm["ewc_p"] < 0.05).sum())
    F.n_pooled_tests = len(D.pooled_dm_holm)
    F.qcnn_pinball_change = [100 * (P("qcnn", a_, "pinball") / P("historical", a_, "pinball") - 1) for a_ in ALPHAS]

    # ---- skewness is driven by single days
    pg = ctx.returns[F.skew_min_symbol]
    F.skew_without_worst = float(stats.skew(pg.drop(pg.idxmin()).to_numpy()))
    F.skew_worst_date = pg.idxmin().date()

    # ---- IBM 2026-07-14 and SAP.DE 2000-01-03
    F.ibm_simple = float(np.exp(F.ibm_min) - 1)
    from tailrisk import data
    raw = data.load_ohlcv("SAP.DE", drop_stale=False)
    vol = raw["volume"]
    i = raw.index.get_loc(pd.Timestamp(F.sap_min_date))
    med = vol.iloc[i - 60:i].replace(0, np.nan).median()
    rel = (vol.iloc[i:i + 5] / med)
    F.sap_vol = (float(rel.min()), float(rel.max()))
    sap = ctx.returns["SAP.DE"]
    F.sap_qcnn_until = sap.index[min(sap.index.get_loc(pd.Timestamp(F.sap_min_date)) + 2500, len(sap) - 1)].date()
    F.sap_week = float(sap.loc[F.sap_min_date:].iloc[:5].min())

    # ---- Kupiec power at the mean sample size, for the three rates used in the text
    F.kupiec_power_13 = F.kupiec_power_13_exact
    F.kupiec_power_085 = F.kupiec_power_085_exact


_NAME = {"historical": "historical simulation", "gaussian": "the Gaussian", "student_t": "the Student-t",
         "hdi_empirical": "the empirical HDI", "hdi_kde": "the HDI KDE", "kde_quantile": "the KDE quantile",
         "qcnn": "`qcnn`", "qcnn_w1000": "`qcnn_w1000`"}
_LEVEL = {0.01: "1%", 0.025: "2.5%", 0.05: "5%"}


def _join(items: list[str]) -> str:
    items = list(items)
    return "nobody" if not items else items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _exclusion_text(excl: dict, methods: list[str]) -> str:
    """'for both QCNNs at every level and for the Gaussian and the empirical HDI at 1%', from the flags."""
    groups: dict[tuple, list[str]] = {}
    for m in methods:
        lv = tuple(a_ for a_ in ALPHAS if excl[(m, a_)])
        if lv:
            groups.setdefault(lv, []).append(m)
    parts = []
    for lv, ms in sorted(groups.items(), key=lambda kv: -len(kv[0])):
        who = "both QCNNs" if set(ms) == {"qcnn", "qcnn_w1000"} else _join([_NAME[m] for m in ms])
        where = "every level" if len(lv) == len(ALPHAS) else _join([_LEVEL[a_] for a_ in lv])
        parts.append(f"{who} at {where}")
    return parts[0] + "".join(" and for " + q for q in parts[1:]) if parts else "no method"


def kupiec_power(n: int, alpha: float, ratio: float, level: float = 0.05) -> float:
    """P(Kupiec rejects at ``level``) when the true violation probability is ``ratio * alpha``: exact binomial."""
    from tailrisk.backtest import kupiec_pof

    x = np.arange(n + 1)
    reject = np.array([kupiec_pof(int(k), n, alpha)[1] < level for k in x])
    return float(stats.binom.pmf(x, n, ratio * alpha)[reject].sum())


def _kupiec_pass_vectorised(n: int, alpha: float, ratio: float) -> float:
    """Independent re-implementation (chi-square critical value), to cross-check ``kupiec_power``."""
    from scipy.special import xlogy

    x = np.arange(n + 1, dtype=float)
    lr = -2 * (xlogy(x, alpha) + xlogy(n - x, 1 - alpha) - xlogy(x, x / n) - xlogy(n - x, 1 - x / n))
    return float(stats.binom.pmf(x, n, ratio * alpha)[lr <= stats.chi2.isf(0.05, 1)].sum())


def _label(m: str) -> str:
    from .tables import _mlabel
    return _mlabel(m)


def _symbol_dm_counts(D: Derived) -> dict:
    """Per-symbol DM tests of qcnn against historical: symbols where it is significantly better/worse."""
    d = D.res.dm
    out = {}
    for a_ in ALPHAS:
        s = d[(d["symbol"] != "POOLED") & (d["alpha"] == a_)]
        rows = s[((s["method_a"] == "historical") & (s["method_b"] == "qcnn")) |
                 ((s["method_a"] == "qcnn") & (s["method_b"] == "historical"))].copy()
        sign = np.where(rows["method_a"] == "qcnn", -rows["dm_stat"], rows["dm_stat"])  # + : qcnn better
        out[a_] = {"better_nw": int(((rows["dm_p"] < 0.05) & (sign > 0)).sum()),
                   "worse_nw": int(((rows["dm_p"] < 0.05) & (sign < 0)).sum()),
                   "better_ewc": int(((rows["ewc_p"] < 0.05) & (sign > 0)).sum()),
                   "worse_ewc": int(((rows["ewc_p"] < 0.05) & (sign < 0)).sum())}
    return out


def check_claims(D: Derived, F: SimpleNamespace) -> list[str]:
    from .quoted import quoted

    Q = quoted()
    """Qualitative statements of the text, checked against the data. Returns the failed ones."""
    P, failed = D.P, []

    def check(cond, text):
        if not bool(cond):
            failed.append(text)

    pr = D.pinball_rank
    non_cnn = [m for m in D.methods if not m.startswith("qcnn")]
    # data
    check(F.n_skew_pos == 2 and all(s.endswith(".DE") for s in D.ctx.returns
                                    if stats.skew(D.ctx.returns[s].to_numpy()) > 0.05), "the two right-skewed symbols are DAX names")
    check(F.n_abs_acf_sig == F.n_symbols, "|r| has a significant lag-1 autocorrelation for every symbol")
    check(F.ibm_acf_r_maxabs < 0.05 < F.ibm_acf_abs_60, "IBM: returns uncorrelated, |r| correlated up to lag 60")
    # coverage
    for a_ in ALPHAS:
        check(all(P(m, a_, "rate") > a_ for m in D.methods if not (m == "gaussian" and a_ == 0.05)),
              f"all pooled rates exceed alpha at {a_}, the Gaussian at 5% excepted")
        check(P("qcnn_w1000", a_, "rate") == max(P(m, a_, "rate") for m in D.methods),
              f"qcnn_w1000 has the highest pooled rate at {a_}")
        check(P("qcnn", a_, "rate") > max(P(m, a_, "rate") for m in non_cnn if m != "gaussian") or a_ != 0.01,
              f"qcnn violates more than every classical, HDI and kernel method except the Gaussian at {a_}")
        check(abs(P("hdi_kde", a_, "rate") - P("kde_quantile", a_, "rate")) < 0.0015,
              f"hdi_kde and kde_quantile have pooled rates within 0.15 points at {a_}")
        check(P("hdi_empirical", a_, "rate") > P("historical", a_, "rate"), f"hdi_empirical violates more than historical at {a_}")
        check(P("hdi_empirical", a_, "rate") > P("hdi_empirical", a_, "level_mean") and
              P("hdi_kde", a_, "rate") > P("hdi_kde", a_, "level_mean"), f"HDI rates exceed their mean implied levels at {a_}")
        check(P("kde_quantile", a_, "rate") == min(P(m, a_, "rate") for m in D.methods if P(m, a_, "rate") > a_) or
              P("hdi_kde", a_, "rate") == min(P(m, a_, "rate") for m in D.methods if P(m, a_, "rate") > a_),
              f"a kernel method has the pooled rate closest above alpha at {a_}")
    check(P("gaussian", 0.01, "rate_over_alpha") > 1.7 and P("gaussian", 0.05, "rate_over_alpha") < 0.9,
          "Gaussian over-violates at 1% and under-violates at 5%")
    check(all(D.pass_counts.loc[("qcnn_w1000", a_), "kupiec"] == 0 for a_ in ALPHAS), "qcnn_w1000 fails Kupiec on all symbols at every alpha")
    check(all(D.pass_counts.loc[("hdi_kde", a_), "boot"] == F.n_symbols for a_ in ALPHAS), "alpha in the bootstrap interval for hdi_kde on all symbols")
    check(F.n_bb_excl["qcnn"] == 3 and F.n_bb_excl["qcnn_w1000"] == 3, "bootstrap intervals exclude alpha for both QCNNs at all levels")
    check(F.n_bb_excl["gaussian"] == 1 and F.boot_excludes[("gaussian", 0.01)] and F.n_bb_excl["hdi_empirical"] == 1
          and F.boot_excludes[("hdi_empirical", 0.01)], "bootstrap excludes alpha for Gaussian and empirical HDI at 1% only")
    check(all(F.n_bb_excl[m] == 0 for m in ("historical", "student_t", "hdi_kde", "kde_quantile")),
          "pooled bootstrap intervals contain alpha for historical, student_t, hdi_kde, kde_quantile")
    check(F.wilson_halfwidth_hist_1 * 5 < F.boot_halfwidth_hist_1, "bootstrap interval at least five times wider than Wilson")
    # point estimates against bootstrap intervals (the abstract and the coverage section state both)
    check(F.above_exceptions == [("gaussian", 0.05)], "point estimates exceed alpha for every method and level except the Gaussian at 5%")
    check(not F.excl_below, "every bootstrap interval that excludes alpha lies above it")
    check({k for k, e in F.boot_excludes.items() if e} ==
          {("qcnn", a_) for a_ in ALPHAS} | {("qcnn_w1000", a_) for a_ in ALPHAS} | {("gaussian", 0.01), ("hdi_empirical", 0.01)},
          "bootstrap excludes alpha only for both QCNNs at every level and for the Gaussian and the empirical HDI at 1%")
    check(abs(F.kupiec_pass_12 - F.kupiec_pass_12_check) < 1e-9, "Kupiec pass probability: two implementations agree")
    check(0.3 < F.kupiec_pass_12 < 0.8, "a rate 20% above alpha passes Kupiec at 1% in a large share of samples (weak evidence)")
    check(abs(F.kupiec_power_13_exact - Q["kupiec_power_doc"]["1.3%"]) < 0.05
          and abs(F.kupiec_power_085_exact - Q["kupiec_power_doc"]["0.85%"]) < 0.05,
          "exact Kupiec power at the mean sample size is within 5 points of the explainer's table (about 9,000 days)")
    # --- second review
    for a_ in ALPHAS:
        v0712 = F.qcnn_period[a_]["2007-12"]
        others = [F.qcnn_period[a_][k] for k in F.qcnn_period[a_] if k != "2007-12"]
        check(v0712 < 0 and min(others) > 0.1 * v0712, f"qcnn: pinball difference clearly negative only in 2007-12 at {a_}")
    check(len(F.qcnn_other_negative) <= 3 and all(F.qcnn_period[a_][per] > -2.0 for a_, per in F.qcnn_other_negative),
          "qcnn outside 2007-12: small, mostly positive")
    check(0 < F.worst30["turbulent"] < F.worst30["n"], "some of the 30 worst market days are not in the turbulent tercile, most are")
    check(F.worst30["turbulent"] > F.worst30["n"] / 2, "most of the 30 worst market days are in the turbulent tercile")
    e = F.episode
    check(e.n_big == 48 and e.n_span == 50 and e.n_flagged == 50 and len(e.off_days) == 2, "2022 episode: 48 of 50 days above 7%, flag on all 50")
    check(e.width_max < 0.25 and e.mass_max < 0.001, "2022 episode: the lower piece is a sliver of almost no mass")
    check(e.dropped_on[1] < 0 < e.added_on[1] and e.dropped_off[1] < 0 and e.var_on > 1.3 * e.var_before and e.worst_date is not None,
          "2022 episode: the sliver switches on when a loss leaves the window; the worst loss of the window stays in")
    check(F.gap_qcnn_1 < F.gap_hist_1 and P("qcnn", 0.01, "rate") > P("historical", 0.01, "rate"),
          "qcnn violates more often than historical simulation but has fewer short gaps")
    for a_ in (0.025, 0.05):
        top2 = sorted(D.methods, key=lambda m: -P(m, a_, "rate"))[:2]
        check(set(top2) == {"qcnn", "qcnn_w1000"}, f"the two QCNNs have the highest pooled rates at {a_}")
    check(sorted(D.methods, key=lambda m: -P(m, 0.01, "rate"))[:2] == ["qcnn_w1000", "gaussian"], "qcnn_w1000 then the Gaussian have the highest rates at 1%")
    for a_ in ALPHAS:
        closest = sorted(D.methods, key=lambda m: abs(P(m, a_, "rate") / a_ - 1))[:2]
        check(set(closest) == {"hdi_kde", "kde_quantile"}, f"the two kernel methods are closest to nominal at {a_}")
    pooled_dm = D.ctx.results.dm
    pdm = pooled_dm[(pooled_dm["symbol"] == "POOLED") & (pooled_dm["loss"] == "pinball")]
    cnn = pdm[pdm["method_a"].isin(["qcnn", "qcnn_w1000"]) | pdm["method_b"].isin(["qcnn", "qcnn_w1000"])]
    check(len(cnn) == 39 and (cnn["ewc_p"] > 0.05).all(), "no pooled pinball comparison involving a QCNN is significant under EWC (13 pairs x 3 levels)")
    check(F.n_ewc_reject_pooled <= 0.05 * F.n_pooled_tests, "EWC rejects no more pooled tests than chance would (low power)")
    nl = F.flag_null
    check(nl.loc["t4", 0.01] <= F.flag_real[0.01] <= nl.loc["t3", 0.01] and nl.loc["t4", 0.025] <= F.flag_real[0.025] <= nl.loc["t3", 0.025]
          and abs(F.flag_real[0.05] - nl.loc["t3", 0.05]) < 0.005, "the flag's share in the data is that of i.i.d. t(3-4) windows (1%, 2.5%), close to t(3) at 5%")
    check(nl.loc["normal", 0.01] < 0.01, "the flag almost never fires on normal windows")
    check(F.flag_best == ("IBM", 0.05) and F.flag_top[0.05][0] == "IBM", "IBM at 5% is the clearest per-symbol excess of the flag over the t(3) null")
    check(F.flag_runs[0.01]["n_runs"] < F.flag_runs[0.01]["n_days"] / 20 and F.flag_runs[0.01]["share_days_long"] > 0.5,
          "flagged days form few, long runs")
    check(F.flag_jump["median"] > F.flag_jump["control_p99"], "the HDI bound jumps more when the flag switches than the control ever does")
    check(0.4 < F.hdi_bias_share[0] and F.hdi_bias_share[1] < 0.7, "the empirical HDI's finite-sample bias is about half of its excess over its level")
    for a_ in ALPHAS:
        sp = F.qcnn_split[a_]
        check(sp[("in", "turbulent")] > 0.5 and sp[("out", "turbulent")] < 0 and F.qcnn_calm_share[a_] >= 0.5,
              f"qcnn's edge: calm days carry at least half, turbulent days of 2007-12 gain, turbulent days elsewhere lose, at {a_}")
    check(F.fig11_qcnn_hist_1 < 0 and F.tab5_qcnn_hist_1 < F.fig11_qcnn_hist_1 - 0.3, "Figure 11 (date-weighted) and Table 5 (symbol-day-weighted) differ for qcnn at 1%")
    check(F.qcnn_short_blocks["n"] > 0 and F.qcnn_short_blocks["excl"] >= F.qcnn_short_blocks["n"] - 1, "qcnn rows with tiny bootstrap blocks mostly exclude alpha")
    check(F.skew_without_worst > F.skew_min / 2, "skewness of the most skewed symbol rests on one day")
    check(-0.3 < F.ibm_simple < -0.2, "IBM's worst return is about -25% in simple terms")
    check(F.sap_vol[0] > 3, "SAP.DE volume after 2000-01-03 is several times its median")
    # independence
    check(F.ind_pass_total <= 0.03 * F.n_rows_tests, "Christoffersen independence rejected in at least 97% of cells")
    check(F.ind_pass_by_method["qcnn"] >= max(v for m, v in F.ind_pass_by_method.items() if m != "qcnn"), "most independence passes belong to qcnn")
    check(all(r["share"] > r["iid"] for _, r in D.gap_share.iterrows()), "every method has more short gaps than independent days")
    gs = D.gap_share.set_index(["method", "alpha"])["share"]
    check(all(gs[("qcnn", a_)] == min(gs[(m, a_)] for m in D.methods) and gs[("qcnn_w1000", a_)] == max(gs[(m, a_)] for m in D.methods)
              for a_ in ALPHAS), "qcnn has the fewest and qcnn_w1000 the most short gaps at every level")
    # scoring
    for a_ in ALPHAS:
        check(P("qcnn", a_, "pinball") == min(P(m, a_, "pinball") for m in D.methods), f"qcnn lowest pooled pinball at {a_}")
        check(P("qcnn_w1000", a_, "pinball") == max(P(m, a_, "pinball") for m in D.methods), f"qcnn_w1000 highest pooled pinball at {a_}")
        check(F.qcnn_share_0712[a_] > 1.0, f"qcnn's pinball advantage comes from 2007-12 at {a_}")
        check(P("kde_quantile", a_, "pinball") < P("hdi_kde", a_, "pinball"), f"kde_quantile lower pinball than hdi_kde at {a_}")
        check(D.dm("hdi_kde", "kde_quantile", a_, "ewc_p") > 0.05 and D.dm("hdi_kde", "kde_quantile", a_, "dm_p") < 0.05,
              f"hdi_kde vs kde_quantile: NW significant, EWC not, at {a_}")
        check(D.dm("qcnn", "qcnn_w1000", a_, "dm_p") < 0.01 and D.dm("qcnn", "qcnn_w1000", a_, "ewc_p") > 0.05,
              f"qcnn vs qcnn_w1000: NW p < 0.01, EWC p > 0.05 at {a_}")
        check(all(D.dm("qcnn", m, a_, "ewc_p") > 0.05 for m in D.methods if m != "qcnn"), f"EWC finds no qcnn difference at {a_}")
        check(all(abs(P(m, a_, "pinball") / P("historical", a_, "pinball") - 1) < 0.01 for m in non_cnn if m != "gaussian" or a_ != 0.01)
              or a_ == 0.01, f"1000-day methods within 1% of historical pinball at {a_}")
        check(max(P(m, a_, "fz0") for m in D.methods if m in ("historical", "gaussian", "student_t", "hdi_empirical", "hdi_kde", "kde_quantile"))
              == P("gaussian", a_, "fz0"), f"Gaussian has the worst FZ0 at {a_}")
    check(P("kde_quantile", 0.01, "pinball") == min(P(m, 0.01, "pinball") for m in non_cnn)
          and P("kde_quantile", 0.05, "pinball") == min(P(m, 0.05, "pinball") for m in non_cnn)
          and abs(P("kde_quantile", 0.025, "pinball") / min(P(m, 0.025, "pinball") for m in non_cnn) - 1) < 0.001,
          "kde_quantile has the lowest pooled pinball of the 1000-day methods at 1% and 5%, level at 2.5%")
    check(D.pooled_dm_holm["ewc_p_holm"].min() > 0.05, "no pooled DM test survives Holm under EWC")
    check(D.pooled_dm_holm["dm_p_holm"].min() < 0.05, "some pooled DM tests survive Holm under NW")
    check((D.pooled_dm_holm["ewc_p"] < 0.05).sum() <= 1, "at most one pooled DM test is significant under EWC")
    check(all(F.symbol_dm[a_]["better_ewc"] == 0 and F.symbol_dm[a_]["worse_ewc"] == 0 for a_ in ALPHAS), "no per-symbol qcnn vs historical test is significant under EWC")
    # time structure
    check(all(F.reg.loc[(m, a_, "turbulent"), "rate_over_alpha"] > F.reg.loc[(m, a_, "calm"), "rate_over_alpha"]
              for m in D.methods for a_ in ALPHAS), "every method violates more in turbulent than in calm days")
    check(all(F.reg.loc[("qcnn_w1000", a_, "turbulent"), "rate_over_alpha"] == max(F.reg.loc[(m, a_, "turbulent"), "rate_over_alpha"] for m in D.methods)
              for a_ in ALPHAS), "qcnn_w1000 is worst in turbulent days at every level")
    check(all(F.reg.loc[("qcnn", a_, "calm"), "pinball_ratio"] < F.reg.loc[("qcnn", a_, "turbulent"), "pinball_ratio"] for a_ in ALPHAS),
          "qcnn's pinball gain over historical is larger in calm than in turbulent days")
    check(F.hist_calm[1] < 0.7 and F.hist_turb[0] > 1.5, "historical: below 0.7 alpha in calm and above 1.5 alpha in turbulent days")
    check(all(D.year_ratios[0.01].loc[m, y] > 1 for m in D.methods for y in (1987, 2008, 2020)), "all methods above 1 in 1987, 2008 and 2020 at 1%")
    # HDI
    check(all(abs(P("hdi_empirical", a_, "level_mean") / a_ - 1) < 0.05 and abs(P("hdi_kde", a_, "level_mean") / a_ - 1) < 0.06 for a_ in ALPHAS),
          "mean implied levels within 6% of alpha")
    gap = F.hdi_gap
    check(gap.loc[("KDE", 0.025), "share_hdi_smaller"] > 0.5 and gap.loc[("KDE", 0.05), "share_hdi_smaller"] > 0.5 and gap.loc[("KDE", 0.01), "share_hdi_smaller"] < 0.5,
          "HDI KDE VaR smaller than the quantile VaR on most days at 2.5% and 5%, on fewer than half at 1%")
    check(all(F.hdikde_wins_kq[a_] < 10 for a_ in ALPHAS), "hdi_kde beats kde_quantile on fewer than half of the symbols")
    check(F.spike.flagged == 1.0 and F.spike.hdi > 1.3 * F.spike.control, "2022 IBM episode: bound far above the control, all days flagged")
    d1 = F.detached.query("alpha == 0.01 and days == 'detached'").iloc[0]
    check(d1["rate_a"] < d1["rate_b"] and abs(d1["rate_a"] - 0.01) < abs(d1["rate_b"] - 0.01) and d1["pinball_diff_1e5"] > 0 and d1["var_ratio"] > 1,
          "detached days at 1%: HDI KDE more conservative, better rate, worse pinball")
    check(F.detached_dm.loc[0.01, "dm_p"] < 0.05 and F.detached_dm.loc[0.025, "dm_p"] < 0.05
          and F.detached_dm.loc[0.01, "ewc_p"] > 0.05 and F.detached_dm.loc[0.025, "ewc_p"] > 0.05, "detached-day contribution: NW significant, EWC not, at 1% and 2.5%")
    check(F.detached_share[0.01] > 10 * F.detached_share[0.05], "detached pieces much more common at 1% than at 5%")
    # CNN
    check(F.seed_pool_ratio_max < 1.0, "every QCNN seed has lower pooled pinball than historical")
    check(F.seed_mixed > 0 and F.seed_all_better > 0, "some cells flip sign across seeds")
    check(D.seed_dm.query("ref != 'qcnn_w1000'")["ewc_p"].min() > 0.05, "no seed is significant under EWC against historical or kde_quantile")
    check(all(F.seed_rate_range[a_][0] > a_ for a_ in ALPHAS), "every QCNN seed has a pooled rate above nominal at every level")
    check(F.seed_nw_hist[0] < 0.05 < F.seed_nw_hist[1], "NW significance against historical depends on the seed")
    check(F.seed_nw_w1000_max < 0.01, "every seed beats qcnn_w1000 under NW at every level")
    check(F.seed_ewc_w1000[0] > 0.05, "no seed beats qcnn_w1000 significantly under EWC")
    check(len(F.seed_cell_wins) == 4 and F.seed_all_better <= min(F.seed_cell_wins) and max(F.seed_cell_wins) <= F.seed_cells - F.seed_none_better,
          "per-seed cell wins consistent with the all/none counts")
    check(F.neg_var.loc["qcnn", "days"] > 0 and F.neg_var.drop(["qcnn", "qcnn_w1000"])["days"].sum() == 0, "only the CNNs forecast negative VaRs")
    check(F.paths_2008["qcnn"] == max(F.paths_2008.values()) and F.paths_2008["qcnn_w1000"] == min(F.paths_2008.values()),
          "2008 window: qcnn has the highest and qcnn_w1000 the lowest mean VaR")
    return failed
