"""HDI-VaR: the lower end of the highest-density region (HDR) of the window's returns.

The HDI-VaR at level ``alpha`` is minus the lowest point of the HDR with mass
``m = 1 - 2 alpha`` (``docs/engine_spec.md``, "HDI bound"; revised by the author on 2026-11-22,
it was ``1 - alpha``). For a symmetric unimodal density it equals the alpha-quantile VaR. In
general the mass below the bound lies in ``[0, 2 alpha]``. See ``docs/methods/hdi_bound.md``.

Two estimators:

- :class:`EmpiricalHDI`: the sample HDI, the shortest interval holding ``ceil(m * n)`` of the
  ``n`` sorted window points (arviz's ``method="nearest"`` up to the count, see
  :func:`hdi_count`), made nested across the requested alphas (author's decision 1b).
  Always one interval.
- :class:`KDEHDI`: a Gaussian KDE of the window, evaluated on a grid. Its HDR
  ``{x : f(x) >= c}`` can be a union of intervals, and the bound is the lowest endpoint. This
  is the variant that can react to a secondary lower-tail mode.

And one control (author's decision of 2026-12-08, after review finding H1):

- :class:`KDEQuantile` (``kde_quantile``): the plain alpha-quantile of the same Gaussian KDE,
  exact from the mixture CDF. Same smoothing as :class:`KDEHDI`, no HDR, so comparing the two
  isolates what the highest-density construction adds. Measures ``"var"`` and ``"es"`` only.

Measures of the two HDI estimators, per alpha:

- ``"var"``: ``-lower_bound``.
- ``"es"``: ``-E[r | r <= lower_bound]`` under the same distribution, the expected loss on a day
  that breaches the bound.
- ``"level"``: the model's own mass below the bound, ``P(r < lower_bound)``, in ``[0, 2 alpha]``.
  EmpiricalHDI: share of window points strictly below the bound. KDEHDI: exact KDE CDF.

``KDEQuantile`` shares :func:`bandwidth` and the exact-mixture tail (:func:`_kde_tail`) with
``KDEHDI``; it uses no grid.

Credit: the HDR machinery adapts the author's HDI code in ``LucaMantani/new_smefit``, PR #137
"HDI credible intervals" (https://github.com/LucaMantani/new_smefit/pull/137, merge commit
af809d5de15580a8143492a6633b29d8c6cab8ae, ``smefit/credible_intervals.py``), reused with the
author's permission. Taken from it: one common density threshold for every piece of the
region, the region as the stretches where the density is at least the threshold with each edge
linearly interpolated between grid points (``_above`` there, :func:`_pieces` here), the density
normalised to unit integral on its own grid, and Silverman's rule as the default bandwidth.
Changed: no arviz/getdist (numpy and scipy only), no per-mode split (one KDE of the whole
window), and the threshold is set by the mass of the region under the grid density rather than
by a percentile of the densities at the draws. The explainer gives the reasons.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import fft
from scipy.special import ndtr, ndtri

from tailrisk.engine.base import Key, RiskModel

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def hdi_count(n: int, mass: float) -> int:
    """Number of sorted points in the sample HDI of mass ``mass``: ``ceil(mass * n)``.

    The smallest count whose share of the sample reaches ``mass``. A tolerance absorbs float
    error in ``mass * n`` (``0.95 * 1000`` must give 950, not 951). arviz's ``nearest`` HDI
    holds ``floor(mass * n) + 1`` points, one more than this when ``mass * n`` is an integer.
    """
    k = math.ceil(mass * n - 1e-9)
    return min(max(k, 1), n)


def _check_alphas(alphas: Sequence[float]) -> None:
    if not all(0.0 < a < 0.5 for a in alphas):
        raise ValueError("the HDI-VaR needs 0 < alpha < 0.5 (mass 1 - 2 alpha)")


def sample_hdi(s: np.ndarray, alphas: Sequence[float], nested: bool = True) -> dict[float, np.ndarray]:
    """Start index ``i`` of the sample HDI ``[s_i, s_{i+k-1}]`` of mass ``1 - 2 alpha`` per row.

    ``s``: sorted windows, shape (rows, n), ascending along axis 1. ``k = ceil((1 - 2 alpha) n)``
    (:func:`hdi_count`). Ties in width go to the leftmost interval (``argmin``), as in arviz.

    ``nested=False``: each interval is the plain shortest one. With finite n these need not be
    nested, so the lower end can rise as alpha falls.

    ``nested=True`` (what :class:`EmpiricalHDI` uses): alphas are taken ascending (masses
    descending). The largest-mass interval is the plain shortest one; each next interval is the
    shortest one with its point count inside the previous interval. Nested by construction, so
    the HDI-VaR is non-increasing in alpha. The result at one alpha then depends on the other
    alphas requested.
    """
    rows, n = s.shape
    starts: dict[float, np.ndarray] = {}
    lo = np.zeros(rows, dtype=np.int64)  # allowed start indices: lo .. hi (inclusive)
    prev_k = n
    for a in sorted(alphas):
        k = hdi_count(n, 1.0 - 2.0 * a)
        widths = s[:, k - 1:] - s[:, : n - k + 1]  # interval [s_i, s_{i+k-1}] holds k points
        if nested:
            idx = np.arange(n - k + 1)[None, :]
            hi = lo + (prev_k - k)  # the k-interval must end at or before the previous end
            widths = np.where((idx >= lo[:, None]) & (idx <= hi[:, None]), widths, np.inf)
        i = np.argmin(widths, axis=1)
        starts[a] = i
        if nested:
            lo, prev_k = i, k
    return starts


def _empirical_bounds(s: np.ndarray, alphas: Sequence[float]) -> dict[Key, np.ndarray]:
    """VaR/ES/level columns from sorted windows ``s`` (rows, n) of the nested sample HDI.

    One code path for the 1-row loop and the many-row fast path, so they agree to the bit.
    """
    _check_alphas(alphas)
    n = s.shape[1]
    rows = np.arange(s.shape[0])
    out: dict[Key, np.ndarray] = {}
    for a, i in sample_hdi(s, alphas, nested=True).items():
        low = s[rows, i]
        mask = s <= low[:, None]  # holds s_i, so never empty
        out[("var", a)] = -low
        out[("es", a)] = -(s * mask).sum(axis=1) / mask.sum(axis=1)
        out[("level", a)] = (s < low[:, None]).sum(axis=1) / n
    return out


class EmpiricalHDI(RiskModel):
    """Nested sample HDI of the rolling window.

    The HDI of mass ``m = 1 - 2 alpha`` is the shortest interval ``[s_i, s_{i+k-1}]`` between
    sorted window points holding ``k = ceil(m * n)`` of them (:func:`hdi_count`); the bound is
    ``s_i``. Unimodal by construction. Across the requested alphas the intervals are nested
    (:func:`sample_hdi` with ``nested=True``): the largest-mass one is the plain shortest
    interval, each smaller one is the shortest inside the previous one.

    ES is ``-mean(window points <= bound)``; level is the share of window points ``< bound``,
    at most ``(n - k) / n <= 2 alpha``.
    """

    name = "hdi_empirical"
    measures = ("var", "es", "level")
    refit_every = 1  # fit only sorts the window

    def fit(self, train: np.ndarray, rng: np.random.Generator) -> Any:
        return np.sort(np.asarray(train, dtype=np.float64))[None, :]

    def predict(self, params: Any, recent: np.ndarray, alphas: Sequence[float]) -> dict[Key, float]:
        return {k: float(v[0]) for k, v in _empirical_bounds(params, alphas).items()}

    def forecast_windows(self, windows: np.ndarray, alphas: Sequence[float]) -> dict[Key, np.ndarray]:
        return _empirical_bounds(np.sort(np.asarray(windows, dtype=np.float64), axis=1), alphas)


# ----------------------------------------------------------------------------------------
# KDE HDR
# ----------------------------------------------------------------------------------------

BANDWIDTH_RULES = ("silverman", "scott")


def bandwidth(x: np.ndarray, rule: str | float = "silverman") -> np.ndarray:
    """Gaussian-kernel bandwidth per row of ``x`` (shape (rows, n)), in return units.

    - ``"silverman"``: ``0.9 * min(sd, IQR / 1.349) * n^(-1/5)`` (Silverman 1986, eq. 3.31).
      The IQR guard keeps fat tails from inflating the bandwidth. This is *not* scipy's
      ``bw_method="silverman"``, which scales the sd alone.
    - ``"scott"``: ``1.06 * sd * n^(-1/5)``, the normal-reference rule.
    - a positive float: that bandwidth for every row.

    A row with zero IQR falls back to its sd.
    """
    x = np.atleast_2d(x)
    n = x.shape[1]
    if not isinstance(rule, str):
        h = float(rule)
        if not h > 0:
            raise ValueError("a fixed bandwidth must be positive")
        return np.full(x.shape[0], h)
    sd = x.std(axis=1, ddof=1)
    if rule == "scott":
        spread = sd
        factor = 1.06
    elif rule == "silverman":
        q75, q25 = np.percentile(x, [75, 25], axis=1)
        iqr = (q75 - q25) / 1.349
        spread = np.where(iqr > 0, np.minimum(sd, iqr), sd)
        factor = 0.9
    else:
        raise ValueError(f"unknown bandwidth rule {rule!r}; choose from {BANDWIDTH_RULES} or a float")
    if not (spread > 0).all():
        raise ValueError("a window with zero spread has no density")
    return factor * spread * n ** -0.2


def kde_grid(x: np.ndarray, h: np.ndarray, grid_size: int, pad: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian KDE of each row of ``x`` on its own uniform grid.

    The grid of row r runs from ``min - pad * h`` to ``max + pad * h`` in ``grid_size`` points.
    The points are linearly binned onto it and convolved with the sampled Gaussian kernel by
    FFT (zero padded, so no wrap-around). The density is clipped at 0 (FFT rounding leaves
    values of order 1e-17 of the peak) and normalised to unit trapezoid integral on the grid,
    so its piecewise-linear interpolant is an exact density.

    Returns ``(x0, dx, f)``: grid starts and steps, shape (rows,), and densities, shape
    (rows, grid_size). Every operation acts row by row, so a row gives the same bits alone or
    in a batch.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    rows, n = x.shape
    g = int(grid_size)
    x0 = x.min(axis=1) - pad * h
    dx = (x.max(axis=1) + pad * h - x0) / (g - 1)

    # Linear binning: each point splits its unit weight between the two grid nodes around it.
    pos = (x - x0[:, None]) / dx[:, None]
    j = np.minimum(np.floor(pos).astype(np.int64), g - 2)
    w = pos - j
    flat = (j + g * np.arange(rows)[:, None]).ravel()
    counts = (np.bincount(flat, weights=(1.0 - w).ravel(), minlength=rows * g)
              + np.bincount(flat + 1, weights=w.ravel(), minlength=rows * g)).reshape(rows, g)

    # Sampled kernel on the circular offsets of an FFT of length 2g: 0..g, then -(g-1)..-1.
    # The kernel is even: evaluate offsets 0..g and mirror g-1..1 (bit-identical, z only flips sign).
    length = 2 * g
    z = np.arange(g + 1)[None, :] * (dx / h)[:, None]
    half = np.exp(-0.5 * z * z) / (_SQRT_2PI * h[:, None])
    kernel = np.concatenate([half, half[:, g - 1:0:-1]], axis=1)
    padded = np.zeros((rows, length))
    padded[:, :g] = counts
    # scipy.fft: the same pocketfft algorithm as numpy.fft (bit-identical output), but it transforms
    # several rows per SIMD pass.
    f = fft.irfft(fft.rfft(padded, axis=1) * fft.rfft(kernel, axis=1), n=length, axis=1)[:, :g]
    f = np.maximum(f, 0.0) / n
    total = dx * (f.sum(axis=1) - 0.5 * (f[:, 0] + f[:, -1]))
    return x0, dx, f / total[:, None]


def _mass_curve(dx: np.ndarray, f: np.ndarray):
    """Mass of ``{f >= c}`` under the piecewise-linear density, at every grid value of ``c``.

    In a grid cell where the density rises linearly from ``lo`` to ``hi``, the part at or above
    ``c`` (``lo < c <= hi``) holds ``dx * (hi^2 - c^2) / (2 (hi - lo))``, and the whole cell
    ``dx * (lo + hi) / 2`` once ``c <= lo``. Sweeping ``c`` down through the sorted cell
    values, each cell enters the "crossing" state at ``hi`` and becomes "full" at ``lo``, so the
    total is ``F + P - Q c^2`` with running sums ``F, P, Q``: exact and piecewise quadratic in
    ``c``. Near-flat cells (``hi - lo <= 1e-9 * max f``) are treated as steps, to avoid
    catastrophic cancellation; that moves the mass by under ``1e-9`` of the peak times ``dx``
    per cell.

    Returns event values (descending), the mass at each, and the running sums after each event.
    """
    a, b = f[:, :-1], f[:, 1:]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    full = 0.5 * dx[:, None] * (a + b)
    steep = (hi - lo) > 1e-9 * f.max(axis=1, keepdims=True)
    span = np.where(steep, hi - lo, 1.0)
    q = np.where(steep, 0.5 * dx[:, None] / span, 0.0)
    p = q * hi * hi
    zeros = np.zeros_like(full)
    values = np.concatenate([hi, lo], axis=1)
    d_f = np.concatenate([zeros, full], axis=1)
    d_p = np.concatenate([p, -p], axis=1)
    d_q = np.concatenate([q, -q], axis=1)
    order = np.argsort(-values, axis=1, kind="stable")
    # Sort every array by ``order`` through flat positions: a 1-D gather, cheaper than four
    # take_along_axis calls (each builds a 2-D fancy index). Same elements, same result.
    flat = order + values.shape[1] * np.arange(order.shape[0])[:, None]
    values = values.ravel()[flat]
    cf = np.cumsum(d_f.ravel()[flat], axis=1)
    cp = np.cumsum(d_p.ravel()[flat], axis=1)
    cq = np.cumsum(d_q.ravel()[flat], axis=1)
    mass = cf + cp - cq * values * values
    return values, mass, cf, cp, cq


def _levels(curve, mass: float) -> np.ndarray:
    """Density level ``c`` per row with ``mass({f >= c}) = mass`` (solved in the bracketing segment)."""
    values, m_at, cf, cp, cq = curve
    rows = np.arange(values.shape[0])
    j = np.argmax(m_at >= mass, axis=1)  # first event where the region holds the mass
    if not (m_at[rows, j] >= mass).all():
        raise ValueError(f"grid density holds less than mass={mass}")
    prev = np.maximum(j - 1, 0)
    # Between events prev and j the state after prev holds: mass(c) = F + P - Q c^2.
    rhs = cf[rows, prev] + cp[rows, prev] - mass
    qq = cq[rows, prev]
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.sqrt(np.maximum(rhs, 0.0) / qq)
    c = np.where((j > 0) & (qq > 0) & np.isfinite(c), c, values[rows, j])
    # Rounding guard: the root lies in [values[j], values[prev]] by construction.
    return np.clip(c, values[rows, j], values[rows, prev])


def _lowest_crossing(x0: np.ndarray, dx: np.ndarray, f: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Lowest ``x`` with ``f(x) >= c``: the left edge of the region's first piece."""
    rows = np.arange(f.shape[0])
    i = np.argmax(f >= c[:, None], axis=1)
    below, over = f[rows, np.maximum(i - 1, 0)], f[rows, i]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(i > 0, (c - below) / (over - below), 0.0)
    return x0 + dx * (i - 1 + t) * (i > 0)


def _pieces(x0: float, dx: float, f: np.ndarray, c: float) -> list[tuple[float, float]]:
    """The stretches where ``f >= c``, each edge linearly interpolated between the grid points
    around it; a stretch reaching an end of the grid ends on it (``_above`` in new_smefit)."""
    x = x0 + dx * np.arange(f.size)
    above = np.concatenate([[False], f >= c, [False]])
    starts = np.flatnonzero(~above[:-1] & above[1:])
    stops = np.flatnonzero(above[:-1] & ~above[1:]) - 1

    def crossing(below: int, over: int) -> float:
        return float(np.interp(c, f[[below, over]], x[[below, over]]))

    return [(float(x[s]) if s == 0 else crossing(s - 1, s),
             float(x[e]) if e == f.size - 1 else crossing(e + 1, e))
            for s, e in zip(starts, stops)]


def _kde_tail(x: np.ndarray, h: np.ndarray, bound: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(-E[r | r <= bound], P(r < bound))`` under the exact Gaussian KDE (a mixture of
    normals), per row: the ES and the implied level, not taken from the grid."""
    z = (bound[:, None] - x) / h[:, None]
    cdf = ndtr(z)
    pdf = np.exp(-0.5 * z * z) / _SQRT_2PI
    tail = cdf.sum(axis=1)
    partial = (x * cdf - h[:, None] * pdf).sum(axis=1)
    return -partial / tail, tail / x.shape[1]


class KDEHDI(RiskModel):
    """Highest-density region of a Gaussian KDE of the rolling window.

    The density ``f`` is a Gaussian KDE (bandwidth rule ``bandwidth``) evaluated on a uniform
    grid of ``grid_size`` points spanning the window plus ``pad`` bandwidths on each side
    (:func:`kde_grid`). Between grid points ``f`` is taken as linear. The level ``c`` solves
    ``mass({f >= c}) = 1 - 2 alpha`` exactly for that piecewise-linear density
    (:func:`_mass_curve`), and the bound is the lowest point of ``{f >= c}``. The region may
    be several intervals; :func:`kde_hdr` returns them.

    The bound is non-increasing in ``alpha`` by construction: a lower level gives a
    larger region (level sets are nested), so its lowest point can only move down. Pieces
    merging as ``c`` falls does not break this.

    ES is ``-E[r | r <= bound]`` and level is ``P(r < bound)``, both under the exact (ungridded)
    KDE. The level is in ``[0, 2 alpha]`` up to the grid error (about 1e-6).

    Parameters
    ----------
    bandwidth : "silverman" (default), "scott", or a float
        See :func:`bandwidth`. Silverman's robust rule is the default for fat-tailed returns.
    grid_size : int
        Grid points per window (default 2048; see the explainer for the convergence study).
    pad : float
        Grid margin beyond the extreme points, in bandwidths (default 6: the kernel mass outside
        is below 1e-9 of one point's weight).
    batch : int
        Windows per block in the vectorized path. Results do not depend on it. The default 16
        keeps a block's ``(batch, 2 * grid_size)`` work arrays (0.5 MB each) in the CPU cache;
        256 was 1.5x slower (docs/performance.md).
    """

    name = "hdi_kde"
    measures = ("var", "es", "level")
    refit_every = 1

    def __init__(self, bandwidth: str | float = "silverman", grid_size: int = 2048, pad: float = 6.0,
                 batch: int = 16):
        if isinstance(bandwidth, str) and bandwidth not in BANDWIDTH_RULES:
            raise ValueError(f"unknown bandwidth rule {bandwidth!r}")
        if grid_size < 16:
            raise ValueError("grid_size must be at least 16")
        if pad < 3:
            raise ValueError("pad below 3 bandwidths cuts off kernel mass")
        self.bandwidth, self.grid_size, self.pad, self.batch = bandwidth, int(grid_size), float(pad), int(batch)

    def _density(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        windows = np.atleast_2d(np.asarray(windows, dtype=np.float64))
        h = bandwidth(windows, self.bandwidth)
        x0, dx, f = kde_grid(windows, h, self.grid_size, self.pad)
        return {"x": windows, "h": h, "x0": x0, "dx": dx, "f": f}

    @staticmethod
    def _bounds(d: dict[str, np.ndarray], alphas: Sequence[float]) -> dict[Key, np.ndarray]:
        _check_alphas(alphas)
        curve = _mass_curve(d["dx"], d["f"])
        out: dict[Key, np.ndarray] = {}
        for a in alphas:
            low = _lowest_crossing(d["x0"], d["dx"], d["f"], _levels(curve, 1.0 - 2.0 * a))
            out[("var", a)] = -low
            out[("es", a)], out[("level", a)] = _kde_tail(d["x"], d["h"], low)
        return out

    def fit(self, train: np.ndarray, rng: np.random.Generator) -> Any:
        return self._density(train[None, :])

    def predict(self, params: Any, recent: np.ndarray, alphas: Sequence[float]) -> dict[Key, float]:
        return {k: float(v[0]) for k, v in self._bounds(params, alphas).items()}

    def forecast_windows(self, windows: np.ndarray, alphas: Sequence[float]) -> dict[Key, np.ndarray]:
        parts = [self._bounds(self._density(windows[s:s + self.batch]), alphas)
                 for s in range(0, len(windows), self.batch)]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def region(self, window: np.ndarray, alpha: float) -> tuple[list[tuple[float, float]], float]:
        """The HDR pieces ``[(low, high), ...]`` of mass ``1 - 2 alpha`` and the density level ``c``."""
        _check_alphas([alpha])
        d = self._density(np.asarray(window)[None, :])
        c = float(_levels(_mass_curve(d["dx"], d["f"]), 1.0 - 2.0 * alpha)[0])
        return _pieces(float(d["x0"][0]), float(d["dx"][0]), d["f"][0], c), c


def kde_hdr(window: np.ndarray, alpha: float, **kwargs) -> tuple[list[tuple[float, float]], float]:
    """Convenience: ``KDEHDI(**kwargs).region(window, alpha)``."""
    return KDEHDI(**kwargs).region(window, alpha)


# ----------------------------------------------------------------------------------------
# Control: the alpha-quantile of the same KDE
# ----------------------------------------------------------------------------------------

QUANTILE_TOL = 1e-12  # absolute tolerance on the mixture CDF at the quantile
_MAX_STEPS = 200  # each step at least halves the bracket after a failed Newton step


def kde_quantile(x: np.ndarray, h: np.ndarray, alpha: float, tol: float = QUANTILE_TOL) -> np.ndarray:
    """The alpha-quantile of the Gaussian KDE of each row of ``x``, from the exact mixture CDF.

    Solves ``F(q) = mean_i Phi((q - x_i) / h) = alpha`` per row by safeguarded Newton
    (``rtsafe`` in Numerical Recipes): a bracket ``[lo, hi]`` with ``F(lo) <= alpha <= F(hi)``
    shrinks at every step, and a Newton step is replaced by bisection when it would leave the
    bracket or would not at least halve the step before last. A row stops once
    ``|F(q) - alpha| <= tol``, or when its bracket can no longer shrink in floating point.

    Starting bracket: every term of ``F`` is at most ``Phi((q - min x) / h)`` and at least
    ``Phi((q - max x) / h)``, so ``lo = min x + h Phi^-1(alpha)`` and
    ``hi = max x - h Phi^-1(alpha)`` (``alpha < 1/2``) bracket the root. Start: the sample
    alpha-quantile, clipped to the bracket.

    A row's iterates depend only on that row (finished rows are frozen and only unfinished rows
    are evaluated), so a row gives the same bits alone or in a batch.
    """
    x = np.atleast_2d(x)
    rows = x.shape[0]
    zq = float(ndtri(alpha))
    lo = x.min(axis=1) + h * zq
    hi = x.max(axis=1) - h * zq
    q = np.clip(np.quantile(x, alpha, axis=1), lo, hi)
    step_old = hi - lo  # the step before last, for the halving test
    step = step_old.copy()
    todo = np.arange(rows)
    for _ in range(_MAX_STEPS):
        xa, ha, qa = x[todo], h[todo], q[todo]
        z = (qa[:, None] - xa) / ha[:, None]
        g = ndtr(z).mean(axis=1) - alpha
        dens = (np.exp(-0.5 * z * z) / _SQRT_2PI).mean(axis=1) / ha
        la = np.where(g < 0, qa, lo[todo])
        hb = np.where(g < 0, hi[todo], qa)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = qa - g / dens
        sa, so = step[todo], step_old[todo]
        use_newton = (np.isfinite(newton) & (newton > la) & (newton < hb)
                      & (np.abs(2.0 * g) < np.abs(so * dens)))
        new_q = np.where(use_newton, newton, 0.5 * (la + hb))
        done = (np.abs(g) <= tol) | ~((new_q > la) & (new_q < hb))  # converged, or no room left
        upd = todo[~done]
        q[upd] = new_q[~done]
        lo[upd], hi[upd] = la[~done], hb[~done]
        step_old[upd] = sa[~done]
        step[upd] = np.abs(new_q - qa)[~done]
        todo = upd
        if todo.size == 0:
            break
    return q


class KDEQuantile(RiskModel):
    """Control for :class:`KDEHDI`: the alpha-quantile of the same Gaussian KDE.

    Same density as ``hdi_kde`` (same bandwidth rule and default, same window); the only
    difference is the last step, the alpha-quantile instead of the lower end of the HDR of mass
    ``1 - 2 alpha``. Comparing the two isolates what the highest-density construction adds
    beyond the smoothing (``reports/review.md``, finding H1).

    VaR is ``-q`` with ``q`` the exact quantile of the Gaussian mixture (:func:`kde_quantile`,
    to ``|F(q) - alpha| <= 1e-12``; no grid). ES is ``-E[r | r <= q]`` under the same mixture,
    computed as in :class:`KDEHDI`. No ``level`` measure: it is alpha by construction.

    Parameters
    ----------
    bandwidth : "silverman" (default), "scott", or a float
        See :func:`bandwidth`.
    batch : int
        Windows per block in the vectorized path. Results do not depend on it.
    """

    name = "kde_quantile"
    measures = ("var", "es")
    refit_every = 1

    def __init__(self, bandwidth: str | float = "silverman", batch: int = 256):
        if isinstance(bandwidth, str) and bandwidth not in BANDWIDTH_RULES:
            raise ValueError(f"unknown bandwidth rule {bandwidth!r}")
        self.bandwidth, self.batch = bandwidth, int(batch)

    def _bounds(self, windows: np.ndarray, alphas: Sequence[float]) -> dict[Key, np.ndarray]:
        _check_alphas(alphas)
        x = np.atleast_2d(np.asarray(windows, dtype=np.float64))
        h = bandwidth(x, self.bandwidth)
        out: dict[Key, np.ndarray] = {}
        for a in alphas:
            q = kde_quantile(x, h, a)
            out[("var", a)] = -q
            out[("es", a)] = _kde_tail(x, h, q)[0]
        return out

    def fit(self, train: np.ndarray, rng: np.random.Generator) -> Any:
        return np.asarray(train, dtype=np.float64)[None, :]

    def predict(self, params: Any, recent: np.ndarray, alphas: Sequence[float]) -> dict[Key, float]:
        return {k: float(v[0]) for k, v in self._bounds(params, alphas).items()}

    def forecast_windows(self, windows: np.ndarray, alphas: Sequence[float]) -> dict[Key, np.ndarray]:
        parts = [self._bounds(windows[s:s + self.batch], alphas) for s in range(0, len(windows), self.batch)]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
