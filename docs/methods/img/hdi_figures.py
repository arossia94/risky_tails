"""Figure for docs/methods/hdi_bound.md. Run: .venv\\Scripts\\python docs/methods/img/hdi_figures.py

Writes docs/methods/img/hdi_cases.png. The HDI-VaR at level alpha uses the HDR of mass 1 - 2 alpha.
Panels (a)-(c) use exact densities; panel (d) uses a real IBM window (needs the data; skipped
otherwise).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import optimize, stats  # noqa: E402

from tailrisk.methods.hdi import KDEHDI, bandwidth  # noqa: E402

OUT = Path(__file__).resolve().parent / "hdi_cases.png"


def exact_hdr(x, f, mass):
    """Level c and pieces of {f >= c} with the given mass, on a fine grid."""
    dx = x[1] - x[0]
    order = np.argsort(-f)
    c = f[order][np.searchsorted(np.cumsum(f[order]) * dx, mass)]
    inside = np.r_[False, f >= c, False]
    starts = np.flatnonzero(~inside[:-1] & inside[1:])
    stops = np.flatnonzero(inside[:-1] & ~inside[1:]) - 1
    return c, [(x[s], x[e]) for s, e in zip(starts, stops)]


def panel(ax, x, f, cdf_inv, title, alpha=0.05):
    c, pieces = exact_hdr(x, f, 1 - 2 * alpha)
    ax.plot(x, f, color="k", lw=1.2)
    for lo, hi in pieces:
        m = (x >= lo) & (x <= hi)
        ax.fill_between(x[m], f[m], color="tab:blue", alpha=0.3, lw=0)
    ax.axhline(c, color="tab:blue", lw=0.8, ls=":")
    low = pieces[0][0]
    q1, q2 = cdf_inv(alpha), cdf_inv(2 * alpha)
    ax.axvline(low, color="tab:blue", lw=1.5, label=f"HDI bound {low:.2f}")
    ax.axvline(q1, color="tab:red", ls="--", lw=1, label=rf"$q_\alpha$ (VaR) {q1:.2f}")
    ax.axvline(q2, color="tab:green", ls=":", lw=1.2, label=rf"$q_{{2\alpha}}$ {q2:.2f}")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_yticks([])


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))

    x = np.linspace(-5, 5, 200001)
    panel(axes[0, 0], x, stats.norm.pdf(x), stats.norm.ppf, "(a) symmetric: N(0, 1), alpha 5%, 90% HDI")

    sk = stats.skewnorm(-5, loc=1.0)
    x = np.linspace(-5, 2.5, 200001)
    panel(axes[0, 1], x, sk.pdf(x), sk.ppf, "(b) left-skewed: skew-normal(shape -5), alpha 5%")

    w, mu, sd = 0.04, -5.0, 0.3
    x = np.linspace(-7, 4, 400001)
    f = (1 - w) * stats.norm.pdf(x) + w * stats.norm.pdf(x, mu, sd)

    def mix_ppf(p):
        return optimize.brentq(lambda t: (1 - w) * stats.norm.cdf(t) + w * stats.norm.cdf(t, mu, sd) - p, -10, 10)

    panel(axes[1, 0], x, f, mix_ppf, "(c) 96% N(0,1) + 4% N(-5, 0.3), alpha 2.5%, 95% HDR", alpha=0.025)

    ax = axes[1, 1]
    try:
        from tailrisk import config, data

        r = data.log_returns(data.load_prices(["IBM"])["IBM"]).loc[config.START:config.END].dropna()
        # window (2005-09 to 2009-08, incl. 2008) whose 98% region has detached lower pieces
        end = r.index.get_indexer([np.datetime64("2009-08-22")], method="bfill")[0]
        win = r.to_numpy()[end - 1000:end]
        model = KDEHDI()
        d = model._density(win[None, :])
        grid = d["x0"][0] + d["dx"][0] * np.arange(model.grid_size)
        ax.plot(grid, d["f"][0], color="k", lw=1)
        for a, col in {0.01: "tab:purple", 0.05: "tab:blue"}.items():
            pieces, c = model.region(win, a)
            for lo, hi in pieces:
                ax.hlines(c, lo, hi, color=col, lw=3)
            ax.axvline(pieces[0][0], color=col, lw=1,
                       label=f"alpha {100 * a:g}% ({100 * (1 - 2 * a):.0f}% region): {len(pieces)} piece(s), "
                             f"bound {pieces[0][0]:.3f}")
        ax.plot(win, np.full(win.size, 0.015), "|", color="0.4", ms=8)
        ax.set_xlim(-0.1, 0.08)
        ax.set_yscale("log")
        ax.set_ylim(0.01, 80)
        ax.set_ylabel("density (log)", fontsize=8)
        ax.set_title(f"(d) IBM KDE, window to {r.index[end - 1].date()} (Silverman h = {bandwidth(win[None])[0]:.4f})",
                     fontsize=10)
        ax.legend(fontsize=7, loc="upper left")
    except FileNotFoundError:
        ax.text(0.5, 0.5, "data not downloaded", ha="center", transform=ax.transAxes)

    fig.tight_layout()
    fig.savefig(OUT, dpi=130)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
