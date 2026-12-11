"""Pass 2 (claims check), part A: every number of the report that comes straight from reports/backtest/*.csv.

Independent of tailrisk.report: reads the CSVs with pandas and recomputes counts, ratios, Holm and the
Kupiec power with its own code. Output: out/pass2_tables.txt.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

from _common import BT, OUT

ALPHAS = (0.01, 0.025, 0.05)
M8 = ["historical", "gaussian", "student_t", "hdi_empirical", "hdi_kde", "kde_quantile", "qcnn", "qcnn_w1000"]

out = open(OUT / "pass2_tables.txt", "w", encoding="utf8")


def p(*a):
    print(*a, file=out)
    print(*a)


pooled = pd.read_csv(BT / "pooled.csv").set_index(["method", "alpha"])
bs = pd.read_csv(BT / "by_symbol.csv")
dm = pd.read_csv(BT / "dm_pairwise.csv")
man = json.loads((BT / "manifest.json").read_text())


def holm(pv):
    pv = np.asarray(pv, float)
    order = np.argsort(pv)
    m = len(pv)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * pv[i]))
        adj[i] = run
    return adj


p("== 0. manifest")
p("run commit", man["git_commit"][:7], man["created_utc"], "dirty", man["git_dirty"])
p("tables", man.get("tables", {}).get("git_commit", "")[:7], man.get("tables", {}).get("created_utc"))
p("total minutes", man.get("total_seconds", np.nan) / 60, "n_jobs", man["config"]["n_jobs"])
p("methods", list(man["methods"]))

p("\n== 1. Table 2 / abstract: pooled rates, bootstrap intervals, stars")
for m in M8:
    row = []
    for a in ALPHAS:
        r = pooled.loc[(m, a)]
        star = "*" if not r["alpha_in_bb"] else ""
        # independent check of the star: does [low, high] contain alpha?
        mine = not (r["rate_bb_low"] <= a <= r["rate_bb_high"])
        assert mine == (star == "*"), (m, a)
        row.append(f"{100*r['rate']:.2f} [{100*r['rate_bb_low']:.2f}, {100*r['rate_bb_high']:.2f}]{star}")
    p(f"{m:14s}", " | ".join(row))
p("point estimate <= alpha:", [(m, a) for m in M8 for a in ALPHAS if not pooled.loc[(m, a), "rate"] > a])
p("bootstrap excludes alpha:", [(m, a) for m in M8 for a in ALPHAS if not pooled.loc[(m, a), "alpha_in_bb"]])
p("bootstrap low > alpha for every exclusion:",
  all(pooled.loc[(m, a), "rate_bb_low"] > a for m in M8 for a in ALPHAS if not pooled.loc[(m, a), "alpha_in_bb"]))
p("pooled bb_block range", int(pooled["bb_block"].min()), int(pooled["bb_block"].max()))
p("per-symbol bb_block range", int(bs["bb_block"].min()), int(bs["bb_block"].max()),
  "median", float(bs["bb_block"].median()))
h = pooled.loc[("historical", 0.01)]
p("hist 1%% half-widths: Wilson %.3f, bootstrap %.3f points" % (50 * (h.rate_ci_high - h.rate_ci_low),
                                                                 50 * (h.rate_bb_high - h.rate_bb_low)))
p("Gaussian rate/alpha 1%%: %.3f, 5%%: %.3f" % (pooled.loc[("gaussian", 0.01), "rate_over_alpha"],
                                              pooled.loc[("gaussian", 0.05), "rate_over_alpha"]))
p("n pooled", sorted(set(pooled["n"])))

p("\n== 2. Table 3: per-symbol pass counts (Kupiec p>=.05 / ind p>=.05 / alpha in bootstrap)")
p("NaN counts: kupiec_p", int(bs["kupiec_p"].isna().sum()), "ind_p", int(bs["ind_p"].isna().sum()),
  "alpha_in_bb", int(bs["alpha_in_bb"].isna().sum()))
for m in M8:
    cells = []
    for a in ALPHAS:
        s = bs[(bs.method == m) & (bs.alpha == a)]
        assert len(s) == 20
        cells.append(f"{int((s.kupiec_p >= .05).sum())} / {int((s.ind_p >= .05).sum())} / "
                     f"{int(s.alpha_in_bb.astype(bool).sum())}")
    p(f"{m:14s}", " | ".join(cells))
ind_pass = bs[bs.method.isin(M8)]
ind_ok = ind_pass[ind_pass.ind_p >= .05]
p("independence: cells", len(ind_pass), "pass", len(ind_ok), "reject", len(ind_pass) - len(ind_ok))
p("passes by method", ind_ok.groupby("method").size().to_dict())

p("\n== 3. Table 5: pooled pinball, % vs historical, mean rank, wins vs historical")
for m in M8:
    vals, ranks, wins = [], [], []
    for a in ALPHAS:
        pv = bs[bs.alpha == a].pivot(index="symbol", columns="method", values="pinball")[M8]
        rk = pv.rank(axis=1)
        vals.append(f"{1e4*pooled.loc[(m,a),'pinball']:.2f} ({100*(pooled.loc[(m,a),'pinball']/pooled.loc[('historical',a),'pinball']-1):+.1f}%)")
        ranks.append(f"{rk[m].mean():.1f}")
        wins.append(int((pv[m] < pv["historical"]).sum()))
    p(f"{m:14s}", " | ".join(vals), "| ranks", " ".join(ranks), "| wins vs hist", wins)
for a in ALPHAS:
    non = [m for m in M8 if not m.startswith("qcnn")]
    best = min(non, key=lambda m: pooled.loc[(m, a), "pinball"])
    p(f"alpha {a}: lowest pooled pinball among 1000-day methods: {best}; "
      f"kde_q {1e4*pooled.loc[('kde_quantile',a),'pinball']:.4f} gauss {1e4*pooled.loc[('gaussian',a),'pinball']:.4f}")
    p("   HDI KDE / KDE quantile pinball - 1 = %.2f%%" % (100 * (pooled.loc[("hdi_kde", a), "pinball"] / pooled.loc[("kde_quantile", a), "pinball"] - 1)))
    p("   HDI KDE beats KDE quantile on", int((bs[(bs.alpha == a)].pivot(index="symbol", columns="method", values="pinball").eval("hdi_kde < kde_quantile")).sum()), "symbols")

p("\n== 4. Tables 6-7: pooled DM, Holm over 84 tests (own Holm)")
pdm = dm[dm.symbol == "POOLED"].copy()
p("pooled rows", len(pdm), "pairs per alpha", pdm.groupby("alpha").size().to_dict())
pdm["nw_holm"] = holm(pdm.dm_p)
pdm["ewc_holm"] = holm(pdm.ewc_p)
for a in ALPHAS:
    s = pdm[pdm.alpha == a]
    p(f"alpha {a}: NW<.05 {int((s.dm_p<.05).sum())}, NW Holm {int((s.nw_holm<.05).sum())}, "
      f"EWC<.05 {int((s.ewc_p<.05).sum())}, EWC Holm {int((s.ewc_holm<.05).sum())}")
p("totals: NW", int((pdm.dm_p < .05).sum()), "NW Holm", int((pdm.nw_holm < .05).sum()),
  "EWC", int((pdm.ewc_p < .05).sum()), "EWC Holm", int((pdm.ewc_holm < .05).sum()))
p("smallest EWC p:")
p(pdm.sort_values("ewc_p")[["alpha", "method_a", "method_b", "mean_diff", "dm_p", "ewc_p", "ewc_holm"]].head(6).to_string())
p("min EWC Holm p:", pdm.ewc_holm.min())
# Holm per alpha (28 tests) as an alternative family
for a in ALPHAS:
    s = pdm[pdm.alpha == a]
    p(f"  Holm within alpha {a} (28 tests): EWC survivors {int((holm(s.ewc_p) < .05).sum())}, NW survivors {int((holm(s.dm_p) < .05).sum())}")


def dmrow(a_, b_, a):
    s = pdm[pdm.alpha == a]
    r = s[(s.method_a == a_) & (s.method_b == b_)]
    sign = 1
    if not len(r):
        r = s[(s.method_a == b_) & (s.method_b == a_)]
        sign = -1
    r = r.iloc[0]
    return sign * r.mean_diff, r.dm_p, r.ewc_p


p("Table 7 (sign + : first method lower loss):")
for a_, b_ in [("qcnn", "historical"), ("qcnn", "kde_quantile"), ("qcnn", "qcnn_w1000"), ("hdi_kde", "kde_quantile"),
               ("kde_quantile", "historical"), ("hdi_empirical", "historical"), ("student_t", "historical"),
               ("qcnn_w1000", "historical"), ("qcnn_w1000", "kde_quantile")]:
    cells = []
    for a in ALPHAS:
        md, p1, p2 = dmrow(a_, b_, a)
        cells.append(f"{'+' if md < 0 else '-'} {p1:.3f} / {p2:.3f}")
    p(f"  {a_} vs {b_}:", " | ".join(cells))
p("any qcnn pair with EWC p<.05:", int(((pdm.method_a.str.startswith("qcnn") | pdm.method_b.str.startswith("qcnn")) & (pdm.ewc_p < .05)).sum()))

p("\n   pooled DM mean_diff (date-weighted) vs difference of pooled means (symbol-day weighted), qcnn - historical:")
for a in ALPHAS:
    md, _, _ = dmrow("qcnn", "historical", a)
    p(f"   alpha {a}: DM mean_diff {md*1e5:+.3f}e-5, pooled-table diff {(pooled.loc[('qcnn',a),'pinball']-pooled.loc[('historical',a),'pinball'])*1e5:+.3f}e-5")

p("\n== 5. per-symbol DM qcnn vs historical (+ = qcnn better)")
for a in ALPHAS:
    s = dm[(dm.symbol != "POOLED") & (dm.alpha == a)]
    r = s[((s.method_a == "historical") & (s.method_b == "qcnn")) | ((s.method_a == "qcnn") & (s.method_b == "historical"))]
    sign = np.where(r.method_a == "qcnn", -r.dm_stat, r.dm_stat)
    p(f"alpha {a}: NW better {int(((r.dm_p<.05)&(sign>0)).sum())} worse {int(((r.dm_p<.05)&(sign<0)).sum())}; "
      f"EWC better {int(((r.ewc_p<.05)&(sign>0)).sum())} worse {int(((r.ewc_p<.05)&(sign<0)).sum())}")
s = dm[dm.symbol != "POOLED"]
p("per-symbol DM rows:", len(s), " NW p<.05:", int((s.dm_p < .05).sum()), " EWC p<.05:", int((s.ewc_p < .05).sum()))

p("\n== 6. Table 8 FZ0 and ordering")
es = ["historical", "gaussian", "student_t", "hdi_empirical", "hdi_kde", "kde_quantile"]
for a in ALPHAS:
    p(f"alpha {a}:", ", ".join(f"{m} {pooled.loc[(m,a),'fz0']:.4f}" for m in sorted(es, key=lambda m: pooled.loc[(m, a), 'fz0'])))
p("qcnn fz0 NaN:", bool(np.isnan(pooled.loc[("qcnn", 0.05), "fz0"])))

p("\n== 7. Table 10 HDI level columns")
for m in ("hdi_empirical", "hdi_kde"):
    for a in ALPHAS:
        r = pooled.loc[(m, a)]
        z_mine = (r.violations - r.level_expected_viol) / np.sqrt(r.level_var)
        p(f"{m:14s} {a}: level {100*r.level_mean:.2f}% rate {100*r.rate:.2f}% exp {r.level_expected_viol:,.0f} "
          f"viol {int(r.violations):,} z {r.level_z:.2f} (mine {z_mine:.2f}) level_p {r.level_p:.2e}")

p("\n== 8. Kupiec power / pass probabilities, exact binomial, own LR")
n = int(round(bs[(bs.method == "historical") & (bs.alpha == 0.01)]["n"].mean()))


def lr_uc(x, n, a):
    from scipy.special import xlogy
    x = np.asarray(x, float)
    return -2 * (xlogy(x, a) + xlogy(n - x, 1 - a) - xlogy(x, x / n) - xlogy(n - x, 1 - x / n))


for nn in (9000, n):
    x = np.arange(nn + 1)
    rej = lr_uc(x, nn, 0.01) > stats.chi2.isf(0.05, 1)
    for ratio in (0.75, 0.85, 1.2, 1.3, 1.5):
        pw = stats.binom.pmf(x, nn, ratio * 0.01)[rej].sum()
        p(f"n={nn}: true rate {ratio:.2f} alpha: power {pw:.3f}, pass {1-pw:.3f}")

p("\n== 9. scored days per symbol")
p(bs[(bs.method == "historical") & (bs.alpha == 0.01)].set_index("symbol")["n"].to_dict())
out.close()
