"""Polymer melt rheology from molecular parameters: zero-shear viscosity scaling with molar mass,
entanglement molar mass from the rubbery plateau modulus, and ISO 1133 / ASTM D1238 melt flow index (MFI).

>>> from engrheo import polymers as po
>>> round(po.entanglement_molar_mass(2.0e5, 1000.0, 453.15), 3)       # kg/mol (Ferry convention)
18.838
"""

from __future__ import annotations

import numpy as np

from ._common import check_finite
from .tts import R_GAS

# ISO 1133 / ASTM D1238 standard capillary die and barrel bore (9.550 mm bore determines melt pressure)
MFI_DIE_RADIUS = 2.095e-3 / 2
MFI_DIE_LENGTH = 8.000e-3
MFI_BARREL_RADIUS = 9.55e-3 / 2
MFI_PISTON_RADIUS = MFI_BARREL_RADIUS


def zero_shear_viscosity(M, M_c: float, eta_c: float, exponent: float = 3.4):
    """``eta0(M)``: linear Rouse scaling ``eta_c * (M / M_c)`` below critical molar mass ``M_c``, and
    reptation/tube-fluctuation scaling ``eta_c * (M / M_c)^exponent`` (~3.4) above ``M_c``."""
    check_finite(M=M, M_c=M_c, eta_c=eta_c, exponent=exponent)
    if M_c <= 0 or eta_c <= 0 or exponent <= 0:
        raise ValueError("Require positive M_c, eta_c, and exponent.")
    m = np.asarray(M, float)
    if np.any(m < 0):
        raise ValueError("Molar mass M must be non-negative.")
    out = np.where(m < M_c, eta_c * m / M_c, eta_c * (m / M_c) ** exponent)
    return float(out) if np.ndim(M) == 0 else out


def entanglement_molar_mass(G_N0: float, density: float, T: float, *, convention: str = "ferry") -> float:
    """Entanglement molar mass ``M_e`` (kg/mol) from plateau modulus ``G_N0`` (Pa), melt density (kg/m^3),
    and temperature ``T`` (K):
    - ``convention="ferry"`` (default, Ferry 1980): ``M_e = rho R T / G_N0``;
    - ``convention="doi_edwards"`` (Doi & Edwards 1986, Fetters et al. 1994): ``M_e = (4/5) rho R T / G_N0``."""
    check_finite(G_N0=G_N0, density=density, T=T)
    if G_N0 <= 0 or density <= 0 or T <= 0:
        raise ValueError("Require positive G_N0, density, and temperature T (in kelvin).")
    if convention == "ferry":
        pref = 1.0
    elif convention == "doi_edwards":
        pref = 0.8
    else:
        raise ValueError("convention must be 'ferry' or 'doi_edwards'.")
    return float(pref * density * R_GAS * T / G_N0)


def mfi_conditions(mfi_g_per_10min: float, load_kg: float, melt_density: float) -> dict:
    """Nominal wall shear stress, apparent wall shear rate, and apparent viscosity in an ISO 1133 / ASTM D1238
    melt-flow-index test (``load_kg`` on the 9.55 mm bore above an ``L = 8.000 mm, D = 2.095 mm`` die).
    Note: omits Bagley and Weissenberg-Rabinowitsch corrections because MFI is a single-point QC index."""
    check_finite(mfi_g_per_10min=mfi_g_per_10min, load_kg=load_kg, melt_density=melt_density)
    if mfi_g_per_10min <= 0 or load_kg <= 0 or melt_density <= 0:
        raise ValueError("Require positive mfi_g_per_10min, load_kg, and melt_density.")
    tau = load_kg * 9.80665 / (np.pi * MFI_BARREL_RADIUS**2) * MFI_DIE_RADIUS / (2 * MFI_DIE_LENGTH)
    Q = mfi_g_per_10min * 1e-3 / melt_density / 600.0
    rate = 4 * Q / (np.pi * MFI_DIE_RADIUS**3)
    return {"tau_w": float(tau), "rate_apparent": float(rate), "eta_apparent": float(tau / rate)}
