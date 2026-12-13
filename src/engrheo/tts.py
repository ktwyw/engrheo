"""Temperature dependence and time-temperature superposition (TTS).

For thermorheologically simple materials a change of temperature rescales relaxation times by ``a_T``
(and optionally entropic modulus scale by ``b_T = rho(T) T / (rho(T_ref) T_ref)``): curves measured at
temperature ``T``, plotted as ``y / b_T`` against ``a_T * omega``, superpose onto a master curve at ``T_ref``.
Temperatures are in kelvin (WLF uses temperature differences ``T - T_ref``, provided ``C2 + T - T_ref > 0``).

>>> from engrheo import tts
>>> round(float(tts.wlf(373.15, C1=8.86, C2=101.6, T_ref=373.15)), 12) + 0.0   # log10 aT = 0 at T_ref
0.0
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

from ._common import as_1d, check_finite

R_GAS = 8.314462618  # J/(mol K)


def wlf(T, C1: float, C2: float, T_ref: float):
    """Williams-Landel-Ferry equation: ``log10 aT = -C1 (T - T_ref) / (C2 + T - T_ref)``."""
    check_finite(T=T, C1=C1, C2=C2, T_ref=T_ref)
    if C2 <= 0:
        raise ValueError("WLF constant C2 must be positive.")
    dT = np.asarray(T, float) - T_ref
    if np.any(C2 + dT <= 0):
        raise ValueError("Temperature T lies at or below the WLF/Vogel singularity T_ref - C2.")
    out = -C1 * dT / (C2 + dT)
    return float(out) if np.ndim(T) == 0 else out


def arrhenius(T, Ea: float, T_ref: float):
    """Arrhenius shift: ``ln aT = (Ea / R) (1/T - 1/T_ref)``; returned as ``log10 aT``. ``Ea`` in J/mol, ``T`` in K."""
    check_finite(T=T, Ea=Ea, T_ref=T_ref)
    t_arr = np.asarray(T, float)
    if T_ref <= 0 or np.any(t_arr <= 0):
        raise ValueError("Temperatures T and T_ref for Arrhenius shifting must be positive (in kelvin).")
    out = Ea / R_GAS * (1.0 / t_arr - 1.0 / T_ref) / np.log(10.0)
    return float(out) if np.ndim(T) == 0 else out


def vft(T, A: float, B: float, T0: float):
    """Vogel-Fulcher-Tammann (VFT) viscosity law: ``eta(T) = A * exp(B / (T - T0))`` for ``T > T0`` (in kelvin),
    mathematically equivalent to WLF above ``T_g`` with ``T0 = T_ref - C2`` and ``B = C1 * C2 * ln(10)``."""
    check_finite(T=T, A=A, B=B, T0=T0)
    if A <= 0 or B <= 0 or T0 < 0:
        raise ValueError("Require A > 0, B > 0, and T0 >= 0 (kelvin).")
    t_arr = np.asarray(T, float)
    if np.any(t_arr <= T0):
        raise ValueError("Temperature T must exceed the Vogel singularity T0.")
    out = A * np.exp(B / (t_arr - T0))
    return float(out) if np.ndim(T) == 0 else out


def vertical_shift(T, T_ref: float, rho=1.0, rho_ref: float = 1.0):
    """Entropic rubber-elasticity vertical modulus factor ``b_T = (rho * T) / (rho_ref * T_ref)`` (Ferry 1980).
    Divide measured moduli by ``b_T`` before horizontal frequency shifting when ``b_T`` varies appreciably."""
    check_finite(T=T, T_ref=T_ref, rho=rho, rho_ref=rho_ref)
    t_arr = np.asarray(T, float)
    rho_arr = np.asarray(rho, float)
    if T_ref <= 0 or rho_ref <= 0 or np.any(t_arr <= 0) or np.any(rho_arr <= 0):
        raise ValueError("Temperatures (K) and densities must be positive.")
    out = (rho_arr * t_arr) / (rho_ref * T_ref)
    return float(out) if np.ndim(T) == 0 and np.ndim(rho) == 0 else out


def fit_wlf(T, log10_aT, T_ref: float) -> dict:
    """Least-squares WLF constants ``C1, C2`` from measured shift factors ``log10 aT``."""
    check_finite(T_ref=T_ref)
    t, la = as_1d(T, "T", 3), as_1d(log10_aT, "log10_aT", 3)
    if t.size != la.size:
        raise ValueError("T and log10_aT must have the same length.")
    if np.unique(t[t != T_ref]).size < 2:
        raise ValueError("At least two distinct temperatures differing from T_ref are required to fit WLF.")
    c2_min = max(1.0e-6, float(T_ref - t.min()) + 1.0e-3)
    p0 = [10.0, max(100.0, c2_min + 10.0)]
    res = optimize.least_squares(
        lambda p: -p[0] * (t - T_ref) / (p[1] + t - T_ref) - la,
        p0,
        bounds=([0.0, c2_min], [np.inf, np.inf]),
        xtol=1e-14,
        ftol=1e-14,
    )
    return {"C1": float(res.x[0]), "C2": float(res.x[1]), "rms": float(np.sqrt(np.mean(res.fun**2)))}


def fit_arrhenius(T, log10_aT, T_ref: float) -> dict:
    """Activation energy (J/mol) from shift factors: straight line of ``ln aT`` against ``1/T - 1/T_ref``."""
    check_finite(T_ref=T_ref)
    t, la = as_1d(T, "T", 2), as_1d(log10_aT, "log10_aT", 2)
    if t.size != la.size or T_ref <= 0 or np.any(t <= 0):
        raise ValueError("T and log10_aT must have equal lengths with positive temperatures in kelvin.")
    x = 1.0 / t - 1.0 / T_ref
    denom = float(np.sum(x * x))
    if denom == 0.0:
        raise ValueError("At least one temperature must differ from T_ref.")
    slope = float(np.sum(x * la * np.log(10.0)) / denom)
    return {"Ea": slope * R_GAS, "rms": float(np.sqrt(np.mean((la * np.log(10.0) - slope * x) ** 2)) / np.log(10.0))}


def fit_vft(T, viscosity) -> dict:
    """Fit Vogel-Fulcher-Tammann parameters ``(A, B, T0)`` on log residuals ``ln eta = ln A + B / (T - T0)``."""
    t, eta = as_1d(T, "T", 4), as_1d(viscosity, "viscosity", 4)
    if t.size != eta.size or np.any(t <= 0) or np.any(eta <= 0):
        raise ValueError("T (kelvin) and viscosity must have equal lengths >= 4 with positive values.")
    if np.unique(t).size < 3:
        raise ValueError("At least 3 distinct temperatures are required to fit VFT parameters (A, B, T0).")
    ln_eta = np.log(eta)
    t_min = float(t.min())
    t0_hi = t_min - 1.0
    if t0_hi <= 1.0:
        raise ValueError("Minimum temperature is too close to 0 K for VFT fitting.")

    def profile_rss(t0: float) -> tuple[float, float, float]:
        inv = 1.0 / (t - t0)
        X = np.column_stack([np.ones_like(inv), inv])
        lnA, B_val = np.linalg.lstsq(X, ln_eta, rcond=None)[0]
        if B_val <= 0:
            return 1.0e30, float(lnA), float(B_val)
        res = lnA + B_val * inv - ln_eta
        return float(np.mean(res * res)), float(lnA), float(B_val)

    grid = np.linspace(0.0, t0_hi, 400)
    scores = np.array([profile_rss(float(g))[0] for g in grid])
    k = int(np.argmin(scores))
    lo = float(grid[max(k - 2, 0)])
    hi = float(grid[min(k + 2, grid.size - 1)])
    opt_t0 = float(
        optimize.minimize_scalar(
            lambda x: profile_rss(float(x))[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-10}
        ).x
    )
    _, lnA_opt, B_opt = profile_rss(opt_t0)
    p0 = [lnA_opt, max(B_opt, 1.0), opt_t0]
    sol = optimize.least_squares(
        lambda p: (p[0] + p[1] / (t - p[2])) - ln_eta,
        p0,
        bounds=([-np.inf, 1.0e-9, 0.0], [np.inf, np.inf, t_min - 1.0e-3]),
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-14,
    )
    return {
        "A": float(np.exp(sol.x[0])),
        "B": float(sol.x[1]),
        "T0": float(sol.x[2]),
        "rms_ln": float(np.sqrt(np.mean(sol.fun**2))),
    }


def shift_factor(x_ref, y_ref, x, y, bounds=(-8.0, 8.0)) -> float:
    """Horizontal shift ``log10(a)`` that makes the curve ``(x * a, y)`` overlap ``(x_ref, y_ref)`` best —
    least squares of ``ln y`` against log-log interpolation of the reference over their overlap.
    Raises ``ValueError`` if no shift within ``bounds`` yields at least two overlapping points."""
    xr, x = as_1d(x_ref, "x_ref", 2), as_1d(x, "x", 2)
    if np.any(xr <= 0) or np.any(x <= 0):
        raise ValueError("Frequencies/rates x_ref and x must be positive.")
    check_finite(y_ref=y_ref, y=y, bounds=bounds)
    yr, y = np.asarray(y_ref, float).reshape(xr.size, -1), np.asarray(y, float).reshape(x.size, -1)
    if yr.shape[1] != y.shape[1] or np.any(yr <= 0) or np.any(y <= 0):
        raise ValueError("y_ref and y must be positive with matching column counts.")
    lxr, lx = np.log10(xr), np.log10(x)
    order_r = np.argsort(lxr)
    lxr_s, lyr_s = lxr[order_r], np.log(yr[order_r])
    ly = np.log(y)

    def mismatch(la: float) -> float:
        s = lx + la
        inside = (s >= lxr_s[0]) & (s <= lxr_s[-1])
        if int(inside.sum()) < 2:
            return 1.0e12 * (1.0 + abs(la))
        err = [ly[inside, j] - np.interp(s[inside], lxr_s, lyr_s[:, j]) for j in range(y.shape[1])]
        return float(np.mean(np.concatenate(err) ** 2))

    grid = np.linspace(bounds[0], bounds[1], 321)
    vals = np.array([mismatch(float(v)) for v in grid])
    k = int(np.argmin(vals))
    if vals[k] >= 1.0e12:
        raise ValueError(f"Curves do not overlap for any log10 shift inside bounds={bounds}.")
    lo, hi = float(grid[max(k - 1, 0)]), float(grid[min(k + 1, grid.size - 1)])
    res = optimize.minimize_scalar(mismatch, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    if res.fun >= 1.0e12:
        raise ValueError(f"Curves do not overlap for any log10 shift inside bounds={bounds}.")
    return float(res.x)


def master_curve(
    curves: dict,
    T_ref: float,
    *,
    vertical: bool = False,
    densities: dict | None = None,
) -> dict:
    """Shift curves measured at several temperatures onto a master curve at ``T_ref``.

    ``curves`` maps ``temperature -> (omega, y)``, ``y`` with one or several columns (e.g. ``G'`` and ``G''``).
    When ``vertical=True``, temperatures must be in kelvin and moduli are first scaled by ``1 / b_T`` with
    ``b_T = (rho(T) * T) / (rho(T_ref) * T_ref)``. Returns ``{"log10_aT", "bT", "omega_reduced", "y"}``."""
    temps = sorted(curves)
    if T_ref not in curves:
        raise ValueError("T_ref must be one of the measured temperatures.")
    if densities is not None:
        missing = [T for T in temps if T not in densities]
        if missing:
            raise ValueError(f"densities dict is missing temperature key(s): {missing}.")
    rho_ref = float(densities[T_ref]) if densities is not None else 1.0
    bT = {}
    y_scaled = {}
    for T in temps:
        if vertical:
            rho_T = float(densities[T]) if densities is not None else 1.0
            bT[T] = float(vertical_shift(T, T_ref, rho=rho_T, rho_ref=rho_ref))
        else:
            bT[T] = 1.0
        y_scaled[T] = np.asarray(curves[T][1], float) / bT[T]

    i0 = temps.index(T_ref)
    la = {T_ref: 0.0}
    for direction in (1, -1):
        prev = T_ref
        i = i0 + direction
        while 0 <= i < len(temps):
            T = temps[i]
            w_prev = curves[prev][0]
            w = curves[T][0]
            la[T] = la[prev] + shift_factor(w_prev, y_scaled[prev], w, y_scaled[T])
            prev = T
            i += direction
    return {
        "log10_aT": {T: la[T] for T in temps},
        "bT": bT,
        "omega_reduced": {T: np.asarray(curves[T][0], float) * (10.0 ** la[T]) for T in temps},
        "y": y_scaled,
    }
