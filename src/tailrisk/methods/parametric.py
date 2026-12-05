"""Parametric VaR/ES: Gaussian and Student-t, fitted on the rolling window."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy import optimize, special, stats

from tailrisk.engine.base import Key, RiskModel


class Gaussian(RiskModel):
    """Normal model r ~ N(mu, sigma^2), fitted by sample mean and sample std (ddof=1).

    With z_a = Phi^{-1}(alpha) (negative):
        VaR_a = -(mu + sigma z_a)
        ES_a  = -(mu - sigma phi(z_a) / a)
    """

    name = "gaussian"
    measures = ("var", "es")
    refit_every = 1  # trivial fit

    def fit(self, train: np.ndarray, rng: np.random.Generator) -> Any:
        return float(np.mean(train)), float(np.std(train, ddof=1))

    @staticmethod
    def _formulas(mu, sigma, alphas):
        out = {}
        for a in alphas:
            z = stats.norm.ppf(a)
            out[("var", a)] = -(mu + sigma * z)
            out[("es", a)] = -(mu - sigma * stats.norm.pdf(z) / a)
        return out

    def predict(self, params: Any, recent: np.ndarray, alphas: Sequence[float]) -> dict[Key, float]:
        mu, sigma = params
        return {k: float(v) for k, v in self._formulas(mu, sigma, alphas).items()}

    def forecast_windows(self, windows: np.ndarray, alphas: Sequence[float]) -> dict[Key, np.ndarray]:
        return self._formulas(windows.mean(axis=1), windows.std(axis=1, ddof=1), alphas)


def _nll(theta: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray]:
    """Negative mean log-likelihood of the location-scale t and its gradient.

    theta = (mu, log s, nu).  log f = lgamma((nu+1)/2) - lgamma(nu/2) - log(nu pi)/2 - log s
                                      - (nu+1)/2 log(1 + z^2/nu),  z = (x - mu)/s.
    """
    mu, ls, nu = theta
    s = np.exp(ls)
    z2 = ((x - mu) / s) ** 2
    l1 = np.log1p(z2 / nu)
    ll = (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
          - ls - 0.5 * (nu + 1) * l1)
    w = (nu + 1) / (nu + z2)
    g_mu = np.mean(w * (x - mu) / s ** 2)
    g_ls = np.mean(-1.0 + w * z2)
    g_nu = 0.5 * np.mean(special.digamma((nu + 1) / 2) - special.digamma(nu / 2) - 1 / nu - l1 + w * z2 / nu)
    return -float(np.mean(ll)), -np.array([g_mu, g_ls, g_nu])


class StudentT(RiskModel):
    """Location-scale Student-t, r = mu + s * T_nu, fitted by maximum likelihood.

    IMPORTANT: ``s`` is the scale, NOT the standard deviation. Std = s * sqrt(nu / (nu - 2)).

    Fit: L-BFGS-B on (mu, log s, nu) with analytic gradient, nu bounded to [``nu_min``, ``nu_max``]
    = [2.05, 100] so the variance and ES exist and the problem stays well posed when the data are
    near-Gaussian (nu hits the upper bound). The start point is data-driven (median, MAD, nu=5), so
    a fit never depends on a previous fit: results do not depend on the refit schedule history.

    Formulas (McNeil, Frey and Embrechts, Quantitative Risk Management, Example 2.14, with
    t_a = t_nu^{-1}(alpha), g_nu = standard t density):
        VaR_a = -(mu + s t_a)
        ES_a  = -mu + s * g_nu(t_a) / a * (nu + t_a^2) / (nu - 1)
    """

    name = "student_t"
    measures = ("var", "es")
    refit_every = 5  # an MLE fit is the slow step; see docs/methods/var_es_classical.md for timing

    def __init__(self, nu_min: float = 2.05, nu_max: float = 100.0):
        self.nu_min, self.nu_max = nu_min, nu_max

    def fit(self, train: np.ndarray, rng: np.random.Generator) -> Any:
        x = np.asarray(train, dtype=np.float64)
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med))) * 1.4826
        scale0 = mad if mad > 0 else max(float(np.std(x)), 1e-8)
        # Work in standardized units (x - med) / scale0 for conditioning, then map back.
        y = (x - med) / scale0
        res = optimize.minimize(_nll, np.array([0.0, 0.0, 5.0]), args=(y,), jac=True, method="L-BFGS-B",
                                bounds=[(None, None), (None, None), (self.nu_min, self.nu_max)])
        mu_y, ls_y, nu = res.x
        return med + scale0 * mu_y, scale0 * float(np.exp(ls_y)), float(nu)

    def predict(self, params: Any, recent: np.ndarray, alphas: Sequence[float]) -> dict[Key, float]:
        mu, s, nu = params
        # One scipy.stats call for all alphas: its per-call overhead, not the math, is the cost.
        # The formulas below still run on scalars, one alpha at a time (np.float64 ``** 2`` is not
        # always bit-equal to the array version), so the output is unchanged to the bit.
        t_a = stats.t.ppf(alphas, nu)
        out: dict[Key, float] = {}
        for a, ta, g in zip(alphas, t_a, stats.t.pdf(t_a, nu)):
            out[("var", a)] = float(-(mu + s * ta))
            out[("es", a)] = float(-mu + s * g / a * (nu + ta ** 2) / (nu - 1))
        return out
