"""Figure for docs/methods/hdi_bound.md. Run: .venv\\Scripts\\python docs/methods/img/hdi_figures.py

Writes docs/methods/img/hdi_cases.png. Panels (a)-(c) use exact densities; panel (d) uses a
real IBM window (needs the data; skipped otherwise).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import optimize, stats  # noqa: E402

from tailrisk.methods.hdi import KDEHDI, bandwidth  # noqa: E402

OUT = Path(__file__).resolve().parent / "hdi_cases.png"
ALPHA = 0.05


def exact_hdr(x, f, mass):
    """Level c and pieces of {f >= c} with the given mass, on a fine grid."""
    dx = x[1] - x[0]
    order = np.argsort(-f)
    c = f[order][np.searchsorted(np.cumsum(f[order]) * dx, mass)]
    inside = np.r_[False, f >= c, False]
    starts = np.flatnonzero(~inside[:-1] & inside[1:])
    stops = np.flatnonzero(inside[:-1] & ~inside[1:]) - 1
    return c, [(x[s], x[e]) for s, e in zip(starts, stops)]


def panel(ax, x, f, cdf_inv, title, mass=1 - ALPHA):
    c, pieces = exact_hdr(x, f, mass)
    ax.plot(x, f, color="k", lw=1.2)
    for lo, hi in pieces:
        m = (x >= lo) & (x <= hi)
        ax.fill_between(x[m], f[m], color="tab:blue", alpha=0.3, lw=0)
    ax.axhline(c, color="tab:blue", lw=0.8, ls=":")
    low = pieces[0][0]
    ax.axvline(low, color="tab:blue", lw=1.5, label=f"HDI bound {low:.2f}")
    ax.axvline(cdf_inv(ALPHA / 2), color="tab:green", ls="--", lw=1, label=f"$q_{{\\alpha/2}}$ {cdf_inv(ALPHA / 2):.2f}")
    ax.axvline(cdf_inv(ALPHA), color="tab:red", ls="--", lw=1, label=f"$q_\\alpha$ (VaR) {cdf_inv(ALPHA):.2f}")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_yticks([])


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))

    x = np.linspace(-5, 5, 200001)
    panel(axes[0, 0], x, stats.norm.pdf(x), stats.norm.ppf, "(a) symmetric: N(0, 1), 95% HDI")

    sk = stats.skewnorm(-5, loc=1.0)
    x = np.linspace(-5, 2.5, 200001)
    panel(axes[0, 1], x, sk.pdf(x), sk.ppf, "(b) left-skewed: skew-normal(shape -5)")

    w, mu, sd = 0.04, -5.0, 0.3
    x = np.linspace(-7, 4, 400001)
    f = (1 - w) * stats.norm.pdf(x) + w * stats.norm.pdf(x, mu, sd)

    def mix_ppf(p):
        return optimize.brentq(lambda t: (1 - w) * stats.norm.cdf(t) + w * stats.norm.cdf(t, mu, sd) - p, -10, 10)

    panel(axes[1, 0], x, f, mix_ppf, "(c) small left mode: 96% N(0,1) + 4% N(-5, 0.3)")

    ax = axes[1, 1]
    try:
        from tailrisk import config, data

        r = data.log_returns(data.load_prices(["IBM"])["IBM"]).loc[config.START:config.END].dropna()
        # window whose 99% region has a detached lower piece (3 returns near -6%)
        end = r.index.get_indexer([np.datetime64("2016-04-27")], method="bfill")[0]
        win = r.to_numpy()[end - 1000:end]
        model = KDEHDI()
        d = model._density(win[None, :])
        grid = d["x0"][0] + d["dx"][0] * np.arange(model.grid_size)
        ax.plot(grid, d["f"][0], color="k", lw=1)
        colors = {0.01: "tab:purple", 0.05: "tab:blue"}
        for a, col in colors.items():
            pieces, c = model.region(win, a)
            for lo, hi in pieces:
                ax.hlines(c, lo, hi, color=col, lw=3)
            ax.axvline(pieces[0][0], color=col, lw=1, label=f"{100 * (1 - a):.0f}% region: {len(pieces)} pieces, bound {pieces[0][0]:.3f}")
        ax.plot(win, np.full(win.size, 0.015), "|", color="0.4", ms=8)
        ax.set_xlim(-0.11, 0.07)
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
