"""Extensional rheology: Trouton ratio and capillary-breakup (CaBER) filament-thinning analysis.

In a capillary-thinning test a liquid bridge between two plates thins under surface tension ``sigma`` while
its mid-filament diameter ``D(t)`` is recorded:
- Viscocapillary Newtonian liquids thin linearly: ``D(t) = 0.1418 (sigma / eta) (t_c - t)`` (Papageorgiou 1995),
  with axial-curvature factor ``X_NEWTONIAN = 0.7127`` so ``eta_E,app = (2X - 1) sigma / (-dD/dt) = 3 eta``.
- Viscoelastic polymer solutions in the cylindrical elasto-capillary regime thin exponentially:
  ``D(t) / D_0 = (G D_0 / (4 sigma))^(1/3) exp(-t / (3 lambda_E))`` (Entov & Hinch 1997), where the uniform
  cylindrical thread has ``X_ELASTOCAPILLARY = 1.0`` (Anna & McKinley, J. Rheol. 45, 115-138, 2001, Eq. 6),
  giving ``eta_E,app = sigma / (-dD/dt)``.

>>> from engrheo import extensional as ex
>>> ex.trouton_ratio(3.0, 1.0)
3.0
"""

from __future__ import annotations

import numpy as np

from ._common import as_1d, check_finite

X_NEWTONIAN = 0.7127        # Papageorgiou (1995) / McKinley & Tripathi (2000) viscocapillary similarity factor
X_ELASTOCAPILLARY = 1.0     # Anna & McKinley (2001) uniform cylindrical elasto-capillary filament factor
C_NEWTONIAN = 0.1418        # D(t) = C_NEWTONIAN * (sigma / eta) * (t_c - t) = (2 * X_NEWTONIAN - 1) / 3 * ...


def trouton_ratio(eta_E, eta):
    """Extensional viscosity divided by shear viscosity (``Tr = 3`` for Newtonian uniaxial extension, ``4`` planar)."""
    check_finite(eta_E=eta_E, eta=eta)
    e_e = np.asarray(eta_E, float)
    e_s = np.asarray(eta, float)
    if np.any(e_s <= 0) or np.any(e_e < 0):
        raise ValueError("Require eta > 0 and non-negative extensional viscosity eta_E.")
    out = e_e / e_s
    return float(out) if (np.ndim(eta_E) == 0 and np.ndim(eta) == 0) else out


def newtonian_thinning(t, D0: float, sigma: float, eta: float):
    """Mid-filament diameter of a viscocapillary Newtonian filament (Papageorgiou 1995):
    ``D(t) = max(D0 - 0.1418 * (sigma / eta) * t, 0)``."""
    check_finite(t=t, D0=D0, sigma=sigma, eta=eta)
    if D0 <= 0 or sigma <= 0 or eta <= 0:
        raise ValueError("Require positive D0, sigma, and eta.")
    t_arr = np.asarray(t, float)
    if np.any(t_arr < 0):
        raise ValueError("Time t must be non-negative.")
    out = np.maximum(D0 - C_NEWTONIAN * sigma / eta * t_arr, 0.0)
    return float(out) if np.ndim(t) == 0 else out


def apparent_extensional_viscosity(
    t,
    D,
    sigma: float,
    X: float | None = None,
    *,
    regime: str = "newtonian",
) -> np.ndarray:
    """Apparent extensional viscosity ``eta_E,app = (2X - 1) * sigma / (-dD/dt)`` from a CaBER thinning curve.

    Pass ``regime="newtonian"`` (default when ``X is None``, ``X = 0.7127``) for viscocapillary Newtonian necks
    or ``regime="elastocapillary"`` (``X = 1.0``, Anna & McKinley 2001) for cylindrical viscoelastic threads,
    or supply an explicit ``X > 0.5``."""
    check_finite(sigma=sigma, X=X)
    if sigma <= 0:
        raise ValueError("Surface tension sigma must be positive.")
    if X is None:
        if regime == "newtonian":
            X_val = X_NEWTONIAN
        elif regime == "elastocapillary":
            X_val = X_ELASTOCAPILLARY
        else:
            raise ValueError("regime must be 'newtonian' or 'elastocapillary'.")
    else:
        if X <= 0.5:
            raise ValueError("Axial force factor X must exceed 0.5.")
        X_val = float(X)

    t, D = as_1d(t, "t", 3), as_1d(D, "D", 3)
    if t.size != D.size or np.any(np.diff(t) <= 0):
        raise ValueError("t must strictly increase and match the length of D.")
    dDdt = np.gradient(D, t)
    active = (D > 0) & (dDdt < 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(active, (2.0 * X_val - 1.0) * sigma / (-dDdt), np.nan)


def fit_elastocapillary(t, D) -> dict:
    """Extensional relaxation time ``lambda_E`` from the exponential elasto-capillary window of a CaBER curve:
    ``ln D(t) = const - t / (3 * lambda_E)``. Automatically requires strictly positive, thinning diameters."""
    t, D = as_1d(t, "t", 3), as_1d(D, "D", 3)
    if t.size != D.size or np.any(np.diff(t) <= 0):
        raise ValueError("t must strictly increase and match the length of D.")
    if np.any(D <= 0):
        raise ValueError("Diameters in fit_elastocapillary must be strictly positive (exclude breakup zeros).")
    slope, intercept = np.polyfit(t, np.log(D), 1)
    if slope >= 0:
        raise ValueError("Filament diameter D(t) is not thinning (d ln D / dt >= 0) over the supplied window.")
    d_pred = np.exp(intercept + slope * t)
    ld = np.log(D)
    r2 = float(1.0 - np.sum((ld - np.log(d_pred)) ** 2) / max(np.sum((ld - np.mean(ld)) ** 2), 1e-300))
    return {"lambda_E": float(-1.0 / (3.0 * slope)), "D_fit0": float(np.exp(intercept)), "r2_log": r2}
