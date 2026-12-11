"""The figures of the report and the notebook: one builder per name, all calling ``tailrisk.plots``."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from matplotlib.figure import Figure

from tailrisk import plots as P
from .context import CASE_SYMBOL, Context
from .derived import Derived

CASE_ALPHA = 0.01
HDI_WINDOW_END = "2009-08-22"


def _scale(D: Derived) -> dict[float, float]:
    return {a: D.P("historical", a, "pinball") for a in (0.01, 0.025, 0.05)}


BUILDERS: dict[str, Callable[[Context, Derived], Figure]] = {
    "universe": lambda c, D: P.universe_timeline(c.returns),
    "price": lambda c, D: P.price_and_returns(c.prices[CASE_SYMBOL], c.returns[CASE_SYMBOL], CASE_SYMBOL),
    "distribution": lambda c, D: P.return_distribution(c.returns[CASE_SYMBOL], CASE_SYMBOL),
    "volatility": lambda c, D: P.volatility_clustering(c.returns[CASE_SYMBOL], CASE_SYMBOL),
    "moments": lambda c, D: P.universe_moments(c.returns),
    "hdi_cases": lambda c, D: P.hdi_cases(window=c.ibm_window(HDI_WINDOW_END),
                                          window_label=f" ({CASE_SYMBOL}, to {HDI_WINDOW_END[:7]})"),
    "rates": lambda c, D: P.violation_rates(c.results.pooled, c.results.by_symbol),
    "kupiec": lambda c, D: P.pvalue_heatmap(c.results.by_symbol, "kupiec_p", "Kupiec test"),
    "independence": lambda c, D: P.pvalue_heatmap(c.results.by_symbol, "ind_p", "Christoffersen independence test"),
    "gaps": lambda c, D: P.violation_gaps(D.gap_curves),
    "ranks": lambda c, D: P.pinball_ranks(c.results.by_symbol),
    "dm": lambda c, D: P.dm_matrix(c.results.dm, _scale(D)),
    "years": lambda c, D: P.rate_by_year({a: D.year_ratios[a] for a in (0.01, 0.05)}),
    "regimes": lambda c, D: P.regime_performance(D.regimes),
    "paths": lambda c, D: P.var_paths(c.returns[CASE_SYMBOL], c.case_var(CASE_ALPHA), CASE_SYMBOL, CASE_ALPHA),
    "hdi_gap": lambda c, D: P.hdi_vs_quantile(D.hdi_gaps),
    "seeds": lambda c, D: P.seed_spread(D.seed_pooled.reset_index()),
}


def build_figure(name: str, ctx: Context, D: Derived) -> Figure:
    return BUILDERS[name](ctx, D)


def save_figure(fig: Figure, path: Path, dpi: int = 170) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
