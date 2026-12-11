"""Markdown tables for the report and the notebook, generated from the saved outputs.

Every number comes from ``reports/backtest/*.csv``, the stored forecasts or ``docs/performance.md``;
nothing is typed by hand. Tables are pipe tables, so the same text renders on GitHub, in the notebook
and (through pandoc) in LaTeX.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from tailrisk import config
from tailrisk.plots import METHOD_LABELS, METHODS
from .derived import Derived

ALPHAS = config.ALPHAS
ALPHA_LABELS = {0.01: "1%", 0.025: "2.5%", 0.05: "5%"}


# ---- number formats --------------------------------------------------------------------------


def pct(x: float, d: int = 2) -> str:
    return "-" if pd.isna(x) else f"{100 * x:.{d}f}%"


def num(x: float, d: int = 2) -> str:
    if pd.isna(x):
        return "-"
    out = f"{x:.{d}f}"
    return out[1:] if out.startswith("-") and float(out) == 0 else out


def pval(p: float) -> str:
    if pd.isna(p):
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def sci(x: float, d: int = 2) -> str:
    return "-" if pd.isna(x) else f"{x:.{d}e}"


def md_table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str | None = None,
             caption: str | None = None, label: str | None = None) -> str:
    """Pipe table; ``align`` is a string of l/r/c per column (default: first column left, others right).

    Column widths in the separator row follow the longest cell, which keeps pandoc from breaking the
    table into fixed-width paragraphs unless a source line exceeds its column limit.
    """
    n = len(header)
    align = align or "l" + "r" * (n - 1)
    sep = {"l": ":---", "r": "---:", "c": ":---:"}
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(sep[a] for a in align) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    out = "\n".join(lines)
    if caption:
        out += f"\n\nTable: {caption}" + (f" {{#{label}}}" if label else "")
    return out


def _mlabel(m: str) -> str:
    return METHOD_LABELS[m].replace(" (control)", "").replace(" (up to 2500 d)", " (2500 d)").replace(" (1000 d)", " (1000 d)")


# ---- data ---------------------------------------------------------------------------------------


def universe_table(D: Derived) -> str:
    ctx = D.ctx
    rows = []
    for s, r in ctx.returns.items():
        x = r.to_numpy()
        region = "DAX" if s.endswith(".DE") else ("index ETF" if s == "QQQ" else "US")
        rows.append([s, region, str(r.index[0].date()), str(r.index[config.WINDOW].date()),
                     f"{len(r) - config.WINDOW:,}", pct(x.std(ddof=1) * np.sqrt(252), 1),
                     num(stats.skew(x)), num(stats.kurtosis(x), 1), pct(x.min(), 1),
                     str(int(ctx.stale_rows[s]))])
    return md_table(["Symbol", "Group", "First return", "First forecast", "Scored days", "Ann. vol", "Skew",
                     "Ex. kurt.", "Min", "Rows dropped"], rows, "llllrrrrrr")


# ---- coverage -----------------------------------------------------------------------------------


def pooled_rates_table(D: Derived) -> str:
    rows = []
    for m in D.methods:
        row = [_mlabel(m)]
        for a in ALPHAS:
            p = D.pooled.loc[(m, a)]
            star = "" if p["alpha_in_bb"] else " \\*"
            row.append(f"{100 * p['rate']:.2f} [{100 * p['rate_bb_low']:.2f}, {100 * p['rate_bb_high']:.2f}]{star}")
        rows.append(row)
    return md_table(["Method"] + [f"$\\alpha$ = {ALPHA_LABELS[a]}" for a in ALPHAS], rows, "lrrr")


def hdi_level_table(D: Derived) -> str:
    rows = []
    for m in ("hdi_empirical", "hdi_kde"):
        for a in ALPHAS:
            p = D.pooled.loc[(m, a)]
            rows.append([_mlabel(m), ALPHA_LABELS[a], f"{100 * p['level_mean']:.2f}%", f"{100 * p['rate']:.2f}%",
                         f"{p['level_expected_viol']:,.0f}", f"{int(p['violations']):,}",
                         num(p["level_z"], 1)])
    return md_table(["Method", "$\\alpha$", "Mean implied level", "Violation rate", "Expected violations",
                     "Violations", "$z$"], rows, "llrrrrr")


def pass_table(D: Derived) -> str:
    rows = []
    for m in D.methods:
        row = [_mlabel(m)]
        for a in ALPHAS:
            c = D.pass_counts.loc[(m, a)]
            row.append(f"{c['kupiec']} / {c['ind']} / {c['boot']}")
        rows.append(row)
    return md_table(["Method"] + [f"$\\alpha$ = {ALPHA_LABELS[a]}" for a in ALPHAS], rows, "lrrr")


def gap_table(D: Derived) -> str:
    g = D.gap_share.set_index(["method", "alpha"])
    rows = []
    for m in D.methods:
        rows.append([_mlabel(m)] + [pct(g.loc[(m, a), "share"], 1) for a in ALPHAS])
    rows.append(["Independent days"] + [pct(g.loc[(D.methods[0], a), "iid"], 1) for a in ALPHAS])
    return md_table(["Method"] + [f"$\\alpha$ = {ALPHA_LABELS[a]}" for a in ALPHAS], rows, "lrrr")


# ---- scoring ------------------------------------------------------------------------------------


def pinball_table(D: Derived) -> str:
    rows = []
    for m in D.methods:
        row = [_mlabel(m)]
        for a in ALPHAS:
            r = D.pinball_rank.loc[(m, a)]
            row.append(f"{1e4 * D.P(m, a, 'pinball'):.2f} ({100 * (D.P(m, a, 'pinball') / D.P('historical', a, 'pinball') - 1):+.1f}%)")
        for a in ALPHAS:
            row.append(f"{D.pinball_rank.loc[(m, a), 'mean_rank']:.1f}")
        rows.append(row)
    return md_table(["Method"] + [f"$\\alpha$ = {ALPHA_LABELS[a]}" for a in ALPHAS] +
                    [f"rank {ALPHA_LABELS[a]}" for a in ALPHAS], rows, "lrrrrrr")


def fz0_table(D: Derived) -> str:
    rows = []
    for m in D.methods:
        if np.isnan(D.P(m, 0.05, "fz0")):
            continue
        rows.append([_mlabel(m)] + [f"{D.P(m, a, 'fz0'):.4f}" for a in ALPHAS])
    return md_table(["Method"] + [f"$\\alpha$ = {ALPHA_LABELS[a]}" for a in ALPHAS], rows, "lrrr")


def dm_key_table(D: Derived, pairs: Sequence[tuple[str, str]]) -> str:
    """Pooled DM for chosen pairs: p-values of the Newey-West and the EWC test, per alpha."""
    rows = []
    for a_, b_ in pairs:
        row = [f"{_mlabel(a_)} vs {_mlabel(b_)}"]
        for a in ALPHAS:
            r = D.pooled_dm_holm
            r = A_row(D, a_, b_, a)
            sign = "+" if r["mean_diff"] < 0 else "-"  # + : first method has the lower loss
            row.append(f"{sign} {pval(r['dm_p'])} / {pval(r['ewc_p'])}")
        rows.append(row)
    return md_table(["Pair"] + [f"$\\alpha$ = {ALPHA_LABELS[a]}" for a in ALPHAS], rows, "lrrr")


def A_row(D: Derived, a_: str, b_: str, alpha: float) -> pd.Series:
    from .analysis import dm_row
    return dm_row(D.pooled_dm_holm, a_, b_, alpha)


def dm_counts_table(D: Derived) -> str:
    d = D.pooled_dm_holm
    rows = []
    for a in ALPHAS:
        s = d[d["alpha"] == a]
        rows.append([ALPHA_LABELS[a], str(len(s)), str(int((s["dm_p"] < 0.05).sum())),
                     str(int((s["dm_p_holm"] < 0.05).sum())), str(int((s["ewc_p"] < 0.05).sum())),
                     str(int((s["ewc_p_holm"] < 0.05).sum()))])
    return md_table(["$\\alpha$", "Pairs", "NW, p < 0.05", "NW, Holm", "EWC, p < 0.05", "EWC, Holm"], rows, "lrrrrr")


# ---- time structure -----------------------------------------------------------------------------


def regime_table(D: Derived) -> str:
    g = D.regimes.set_index(["method", "alpha", "regime"])["rate_over_alpha"]
    rows = []
    for m in D.methods:
        row = [_mlabel(m)]
        for a in ALPHAS:
            row += [f"{g[(m, a, r)]:.2f}" for r in ("calm", "turbulent")]
        rows.append(row)
    hdr = ["Method"]
    for a in ALPHAS:
        hdr += [f"{ALPHA_LABELS[a]} calm", f"{ALPHA_LABELS[a]} turb."]
    return md_table(hdr, rows, "l" + "r" * 6)


def period_table(D: Derived, methods: Sequence[str] = ("qcnn", "qcnn_w1000", "kde_quantile")) -> str:
    p = D.periods.set_index(["method", "alpha", "period"])["diff_1e5"]
    periods = list(dict.fromkeys(D.periods["period"]))
    rows = []
    for a in ALPHAS:
        for m in methods:
            rows.append([ALPHA_LABELS[a], _mlabel(m)] + [f"{p[(m, a, per)]:+.1f}" for per in periods])
    return md_table(["$\\alpha$", "Method"] + periods, rows, "ll" + "r" * len(periods))


def seed_table(D: Derived) -> str:
    rows = []
    for m in ["qcnn_s0", "qcnn_s1", "qcnn_s2", "qcnn_s3", "qcnn_w1000", "historical", "kde_quantile"]:
        names = {"qcnn_s0": "QCNN, seed of the main run", "qcnn_s1": "QCNN, seed +1", "qcnn_s2": "QCNN, seed +2",
                 "qcnn_s3": "QCNN, seed +3"}
        label = names[m] if m in names else _mlabel(m)
        row = [label]
        row += [pct(D.seed_pooled.loc[(m, a), "rate"]) for a in ALPHAS]
        row += [f"{D.seed_pooled.loc[(m, a), 'pinball_ratio']:.3f}" for a in ALPHAS]
        rows.append(row)
    return md_table(["Method"] + [f"rate {ALPHA_LABELS[a]}" for a in ALPHAS] +
                    [f"pinball ratio {ALPHA_LABELS[a]}" for a in ALPHAS], rows, "lrrrrrr")


def seed_dm_table(D: Derived) -> str:
    d = D.seed_dm
    rows = []
    for ref in ("historical", "kde_quantile", "qcnn_w1000"):
        for a in ALPHAS:
            s = d[(d["ref"] == ref) & (d["alpha"] == a)]
            rows.append([_mlabel(ref), ALPHA_LABELS[a],
                         f"{pval(s['dm_p'].min())} to {pval(s['dm_p'].max())}",
                         f"{pval(s['ewc_p'].min())} to {pval(s['ewc_p'].max())}"])
    return md_table(["QCNN against", "$\\alpha$", "Newey-West p, range over 4 seeds", "EWC p, range over 4 seeds"],
                    rows, "llrr")


# ---- performance (parsed from docs/performance.md) ----------------------------------------------


def performance_summary(root: Path) -> list[dict]:
    """Rows of the 'Per method, one process' table in docs/performance.md."""
    text = (root / "docs" / "performance.md").read_text(encoding="utf8")
    block = text.split("**Per method, one process**")[1].split("**Cross-check")[0]
    rows = []
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[0] not in ("method", "---") and not cells[0].startswith("-"):
            rows.append({"method": cells[0], "baseline": cells[1], "final": cells[2], "speedup": cells[3],
                         "entries": cells[4]})
    return rows


def performance_table(root: Path) -> str:
    rows = []
    for r in performance_summary(root):
        name, _, note = r["method"].partition(" (")
        label = f"`{name}`" + (f" ({note}" if note else "")
        rows.append([label, r["baseline"], r["final"], r["speedup"].replace("**", "")])
    return md_table(["Method", "Baseline (s)", "Final (s)", "Speed-up"], rows, "lrrr")


def detached_table(D: Derived) -> str:
    d = D.detached_split
    rows = []
    for _, r in d.iterrows():
        rows.append([ALPHA_LABELS[r["alpha"]], "detached lower piece" if r["days"] == "detached" else "no detached piece",
                     f"{r['n']:,}", pct(r["share"], 1), pct(r["rate_a"]), pct(r["rate_b"]),
                     num(r["var_ratio"], 3), f"{r['pinball_diff_1e5']:+.2f}"])
    return md_table(["$\\alpha$", "Days", "Symbol-days", "Share", "Rate, HDI KDE", "Rate, KDE quantile",
                     "VaR ratio", "Pinball diff."], rows, "llrrrrrr")
