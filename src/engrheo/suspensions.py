"""Viscosity of suspensions and emulsions as a function of dispersed-phase volume fraction ``phi``.

>>> from engrheo import suspensions as su
>>> round(su.krieger_dougherty(0.3, phi_max=0.64), 4)
2.7512
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

from ._common import as_1d, check_finite


def _check_phi(phi, upper: float = 1.0) -> np.ndarray:
    check_finite(phi=phi, upper=upper)
    p = np.asarray(phi, float)
    if np.any(p < 0) or np.any(p >= upper):
        raise ValueError(f"Volume fraction phi must satisfy 0 <= phi < {upper}.")
    return p


def einstein(phi):
    """Dilute hard spheres: ``eta_r = 1 + 2.5 phi`` (valid for ``phi <= ~0.03``)."""
    p = _check_phi(phi, 1.0)
    out = 1.0 + 2.5 * p
    return float(out) if np.ndim(phi) == 0 else out


def batchelor(phi):
    """Second-order Brownian hard spheres at low Peclet number (Batchelor 1977):
    ``eta_r = 1 + 2.5 phi + 6.2 phi^2`` (valid for ``phi <= ~0.10-0.15``)."""
    p = _check_phi(phi, 1.0)
    out = 1.0 + 2.5 * p + 6.2 * (p**2)
    return float(out) if np.ndim(phi) == 0 else out


def krieger_dougherty(phi, phi_max: float, intrinsic: float = 2.5):
    """Krieger-Dougherty (1959): ``eta_r = (1 - phi / phi_max)^(-[eta] * phi_max)``."""
    check_finite(phi_max=phi_max, intrinsic=intrinsic)
    if not (0.0 < phi_max <= 1.0) or intrinsic <= 0:
        raise ValueError("Require 0 < phi_max <= 1 and intrinsic > 0.")
    p = _check_phi(phi, phi_max)
    out = (1.0 - p / phi_max) ** (-intrinsic * phi_max)
    return float(out) if np.ndim(phi) == 0 else out


def quemada(phi, phi_max: float):
    """Maron-Pierce (1956) / Quemada (1977): ``eta_r = (1 - phi / phi_max)^(-2)``."""
    check_finite(phi_max=phi_max)
    if not (0.0 < phi_max <= 1.0):
        raise ValueError("Require 0 < phi_max <= 1.")
    p = _check_phi(phi, phi_max)
    out = (1.0 - p / phi_max) ** -2
    return float(out) if np.ndim(phi) == 0 else out


def farris_bimodal(
    phi_total,
    fine_fraction: float,
    phi_max_fine: float = 0.64,
    phi_max_coarse: float = 0.64,
    intrinsic: float = 2.5,
):
    """Farris (1968) non-interacting bimodal suspension relative viscosity at total solids volume fraction
    ``phi_total`` when fine particles occupy fraction ``fine_fraction`` of total solids (with size ratio
    ``d_coarse / d_fine >= ~7-10`` so fine particles + liquid act as an effective continuum around coarse spheres):
    ``phi_f_eff = phi_fine / (1 - phi_coarse)``, ``eta_r = eta_r_fine(phi_f_eff) * eta_r_coarse(phi_coarse)``."""
    check_finite(
        fine_fraction=fine_fraction,
        phi_max_fine=phi_max_fine,
        phi_max_coarse=phi_max_coarse,
        intrinsic=intrinsic,
    )
    if not (0.0 <= fine_fraction <= 1.0):
        raise ValueError("fine_fraction must lie in [0, 1].")
    pt = _check_phi(phi_total, 1.0)
    phi_f = fine_fraction * pt
    phi_c = (1.0 - fine_fraction) * pt
    if np.any(phi_c >= phi_max_coarse):
        raise ValueError("Coarse volume fraction exceeds phi_max_coarse.")
    phi_f_eff = phi_f / (1.0 - phi_c)
    if np.any(phi_f_eff >= phi_max_fine):
        raise ValueError("Effective fine-in-interstices fraction exceeds phi_max_fine.")
    eta_f = krieger_dougherty(phi_f_eff, phi_max_fine, intrinsic)
    eta_c = krieger_dougherty(phi_c, phi_max_coarse, intrinsic)
    out = np.asarray(eta_f) * np.asarray(eta_c)
    return float(out) if np.ndim(phi_total) == 0 else out


def fit_krieger_dougherty(phi, eta_r, fix_intrinsic: float | None = 2.5) -> dict:
    """Fit ``phi_max`` (and ``[eta]`` unless fixed) to relative-viscosity data on log residuals."""
    p, e = as_1d(phi, "phi", 2), as_1d(eta_r, "eta_r", 2)
    if p.size != e.size or np.any(p <= 0) or np.any(p >= 1.0) or np.any(e < 1.0):
        raise ValueError("Require matching lengths with 0 < phi < 1 and eta_r >= 1.")
    if fix_intrinsic is not None:
        check_finite(fix_intrinsic=fix_intrinsic)
        if fix_intrinsic <= 0:
            raise ValueError("fix_intrinsic must be positive.")
        f = lambda x: np.log((1 - p / x[0]) ** (-fix_intrinsic * x[0])) - np.log(e)  # noqa: E731
        res = optimize.least_squares(f, [min(0.99, float(p.max()) + 0.1)], bounds=([float(p.max()) + 1e-6], [1.0]))
        rms = float(np.sqrt(np.mean(res.fun**2)))
        return {"phi_max": float(res.x[0]), "intrinsic": float(fix_intrinsic), "rms": rms}
    if p.size < 3:
        raise ValueError("At least 3 points are required when fitting both phi_max and intrinsic viscosity.")
    f = lambda x: np.log((1 - p / x[0]) ** (-x[1] * x[0])) - np.log(e)  # noqa: E731
    pmax = float(p.max())
    res = optimize.least_squares(f, [min(0.99, pmax + 0.1), 2.5], bounds=([pmax + 1e-6, 0.5], [1.0, 10.0]))
    return {"phi_max": float(res.x[0]), "intrinsic": float(res.x[1]), "rms": float(np.sqrt(np.mean(res.fun**2)))}
