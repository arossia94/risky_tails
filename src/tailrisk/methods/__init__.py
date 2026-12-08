"""Risk methods, one independent module each.

Every module depends only on ``tailrisk.engine.base`` (plus numpy/scipy/torch); no method
imports another. Entries are import strings, so a module can be developed or removed without
breaking the others, and this file never needs editing in parallel.
"""

from __future__ import annotations

from importlib import import_module

from ..engine.base import RiskModel

REGISTRY: dict[str, str] = {
    "historical": "tailrisk.methods.historical:HistoricalSimulation",
    "gaussian": "tailrisk.methods.parametric:Gaussian",
    "student_t": "tailrisk.methods.parametric:StudentT",
    "hdi_empirical": "tailrisk.methods.hdi:EmpiricalHDI",
    "hdi_kde": "tailrisk.methods.hdi:KDEHDI",
    "kde_quantile": "tailrisk.methods.hdi:KDEQuantile",
    "qcnn": "tailrisk.methods.qcnn:QuantileCNN",
    "qcnn_w1000": "tailrisk.methods.qcnn:QuantileCNNW1000",
}


def get(name: str) -> type[RiskModel]:
    module, cls = REGISTRY[name].split(":")
    return getattr(import_module(module), cls)


def available() -> list[str]:
    """Registered methods whose module can actually be imported."""
    ok = []
    for name in REGISTRY:
        try:
            get(name)
        except (ImportError, AttributeError):
            continue
        ok.append(name)
    return ok
