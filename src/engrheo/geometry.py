"""Rheometer geometries: from what the instrument measures (torque, rotation speed, pressure drop, flow
rate) to shear stress and shear rate — including non-Newtonian corrections, slip diagnostics, and
measurable operating-window limits. SI units throughout (N m, rad/s, m, Pa, m^3/s).

The corrections use the local slope ``n' = d ln(signal) / d ln(rate)`` of the measured data.

>>> from engrheo import geometry
>>> tau, rate = geometry.cone_plate(torque=1e-3, omega=1.0, R=0.025, theta=0.0349)
>>> round(float(tau), 3), round(float(rate), 2)
(30.558, 28.65)
"""

from __future__ import annotations

import numpy as np

from ._common import as_1d, check_finite, log_slope


def _check_pos(**kw: float) -> None:
    for k, v in kw.items():
        if v <= 0 or not np.isfinite(v):
            raise ValueError(f"Geometry dimension {k} must be finite and positive, got {v!r}.")


def cone_plate(torque, omega, R: float, theta: float):
    """Cone and plate (small cone angle ``theta`` in rad): the shear rate is uniform, so
    ``tau = 3 M / (2 pi R^3)`` and ``rate = omega / theta`` hold for any fluid. Returns ``(stress, rate)``."""
    _check_pos(R=R, theta=theta)
    check_finite(torque=torque, omega=omega)
    M, w = np.asarray(torque, float), np.asarray(omega, float)
    tau, rate = 3 * M / (2 * np.pi * R**3), w / theta
    if np.ndim(torque) == 0 and np.ndim(omega) == 0:
        return float(tau), float(rate)
    return tau, rate


def parallel_plate(torque, omega, R: float, h: float, correct: bool = True):
    """Parallel plates of radius ``R`` and gap ``h``. The shear rate varies from 0 at the centre to
    ``rate_R = omega R / h`` at the rim. Apparent (Newtonian) rim stress ``2 M / (pi R^3)``; with ``correct=True``
    the Soskey-Winter (1984) rim stress correction ``tau_R = M / (2 pi R^3) * (3 + d ln M / d ln rate_R)``.
    Returns ``(rim stress, rim rate, n')``."""
    _check_pos(R=R, h=h)
    M, w = as_1d(torque, "torque"), as_1d(omega, "omega")
    if M.size != w.size:
        raise ValueError("torque and omega must have the same length.")
    rate_R = w * R / h
    if not correct:
        return 2 * M / (np.pi * R**3), rate_R, np.ones_like(M)
    n = log_slope(rate_R, M)
    if np.any(n <= -3.0):
        raise ValueError("Non-physical local torque slope d ln M / d ln rate_R <= -3 encountered.")
    return M / (2 * np.pi * R**3) * (3 + n), rate_R, n


def couette(torque, omega, Ri: float, Ro: float, L: float, correct: bool = True, order: int = 1):
    """Concentric cylinders (bob radius ``Ri``, cup radius ``Ro``, immersed length ``L``): stress and rate at the bob.
    ``tau_bob = M / (2 pi Ri^2 L)``. Newtonian rate ``2 omega Ro^2 / (Ro^2 - Ri^2)``.

    With ``correct=True``:
    - ``order=1`` (default): exact power-law leading term ``rate_bob = 2 omega / (n' (1 - (Ri/Ro)^(2/n')))``
      with ``n' = d ln M / d ln omega``;
    - ``order=2``: Krieger-Elrod (1953) / Krieger (1968) second-order curvature correction multiplying ``rate1`` by
      ``1 + (-n'') * (x s^(2/n') / (1 - s^(2/n'))) * ((x/2) coth(x/2) - 1)`` where ``x = 2 ln(Ro/Ri) / n'``,
      ``n'' = d n' / d ln tau_bob``, and ``s = Ri / Ro``.
    Returns ``(stress, rate, n')``."""
    _check_pos(Ri=Ri, Ro=Ro, L=L)
    check_finite(torque=torque)
    if Ri >= Ro:
        raise ValueError(f"Inner bob radius Ri ({Ri}) must be strictly less than outer cup radius Ro ({Ro}).")
    if order not in (1, 2):
        raise ValueError("order must be 1 (power-law leading term) or 2 (Krieger-Elrod curvature series).")
    M, w = as_1d(torque, "torque"), as_1d(omega, "omega")
    if M.size != w.size:
        raise ValueError("torque and omega must have the same length.")
    tau = M / (2 * np.pi * Ri**2 * L)
    if not correct:
        return tau, 2 * w * Ro**2 / (Ro**2 - Ri**2), np.ones_like(M)
    n = log_slope(w, M)
    if np.any(n <= 0):
        raise ValueError("Local slope n' = d ln M / d ln omega must be positive for Couette gap inversion.")
    s_pow = (Ri / Ro) ** (2.0 / n)
    rate1 = 2.0 * w / (n * (1.0 - s_pow))
    if order == 1:
        return tau, rate1, n
    ln_beta = np.log(Ro / Ri)
    x = 2.0 * ln_beta / n
    dn_dln_tau = np.gradient(n, np.log(tau))
    # Krieger (1968, Trans. Soc. Rheol. 12, 5-11, Eq. 12) second-order curvature correction
    c2 = (-dn_dln_tau) * (x * s_pow / (1.0 - s_pow)) * (0.5 * x / np.tanh(0.5 * x) - 1.0)
    return tau, rate1 * (1.0 + c2), n


def capillary(pressure_drop, flow_rate, R: float, L: float, correct: bool = True):
    """Capillary (tube) rheometer: wall stress ``tau_w = dP R / (2L)``, apparent rate ``4Q / (pi R^3)``. With
    ``correct=True`` the Weissenberg-Rabinowitsch correction ``rate_w = apparent * (3n' + 1) / (4n')``,
    ``n' = d ln tau_w / d ln apparent``. Pressure drop must already be corrected for entrance losses
    (see ``bagley``). Returns ``(wall stress, wall rate, n')``."""
    _check_pos(R=R, L=L)
    dp, Q = as_1d(pressure_drop, "pressure_drop"), as_1d(flow_rate, "flow_rate")
    if dp.size != Q.size:
        raise ValueError("pressure_drop and flow_rate must have the same length.")
    tau_w = dp * R / (2 * L)
    app = 4 * Q / (np.pi * R**3)
    if not correct:
        return tau_w, app, np.ones_like(dp)
    n = log_slope(app, tau_w)
    if np.any(n <= 0):
        raise ValueError("Local slope n' = d ln tau_w / d ln gamma_app must be positive for Rabinowitsch correction.")
    return tau_w, app * (3 * n + 1) / (4 * n), n


def bagley(L_over_R, pressure_drop) -> dict:
    """Bagley correction for entrance and exit pressure losses: at one apparent shear rate, measure ``dP``
    with dies of different ``L/R``. Then ``dP = 2 tau_w (L/R) + dP_ends``; a straight-line fit gives the true
    wall stress (half the slope), end loss ``dP_ends``, and Bagley correction ``e = dP_ends / (2 tau_w)``."""
    x, y = as_1d(L_over_R, "L_over_R", 2), as_1d(pressure_drop, "pressure_drop", 2)
    if x.size != y.size:
        raise ValueError("L_over_R and pressure_drop must have the same length.")
    if np.any(x <= 0) or np.unique(x).size < 2:
        raise ValueError("L_over_R must contain at least two distinct positive die L/R values.")
    slope, intercept = np.polyfit(x, y, 1)
    if slope <= 0:
        raise ValueError("Bagley slope d(dP)/d(L/R) must be positive (physical wall shear stress > 0).")
    return {"tau_w": float(slope / 2), "dp_ends": float(intercept), "e": float(intercept / slope)}


def mooney(size, apparent_rate, kind: str = "capillary") -> dict:
    """Mooney wall-slip analysis: at one wall stress, measure apparent shear rate with different geometry sizes.
    With slip velocity ``u_s`` at each wall:
    capillaries (radius ``R``): ``apparent = true + 4 u_s / R``; plates (gap ``h``): ``apparent = true + 2 u_s / h``.
    Linear regression against ``1 / size`` gives slip-free rate (intercept) and ``u_s`` (slope / 4 or slope / 2)."""
    if kind not in ("capillary", "plates"):
        raise ValueError("kind must be 'capillary' or 'plates'.")
    d, a = as_1d(size, "size", 2), as_1d(apparent_rate, "apparent_rate", 2)
    if d.size != a.size or np.any(d <= 0) or np.unique(d).size < 2:
        raise ValueError("size and apparent_rate must have equal lengths with at least two distinct positive sizes.")
    slope, intercept = np.polyfit(1 / d, a, 1)
    return {"true_rate": float(intercept), "slip_velocity": float(slope / (4 if kind == "capillary" else 2))}


def couette_speed(model: str, params, torque, Ri: float, Ro: float, L: float):
    """Rotation speed (rad/s) of an ideal Couette cell for a fluid obeying ``model`` (see ``engrheo.models``)
    at the given torque: ``omega = integral_{Ri}^{Ro} rate(tau(r)) / r dr`` with ``tau(r) = M / (2 pi r^2 L)``.
    Handles yield-stress fluids whose outer layers remain unyielded (partially sheared gap)."""
    from scipy import integrate

    from .models import rate_from_stress

    _check_pos(Ri=Ri, Ro=Ro, L=L)
    check_finite(torque=torque)
    if Ri >= Ro:
        raise ValueError("Require Ri < Ro for concentric cylinders.")

    def one(M: float) -> float:
        f = lambda r: rate_from_stress(model, M / (2 * np.pi * r**2 * L), *params) / r  # noqa: E731
        return float(integrate.quad(f, Ri, Ro, epsabs=0, epsrel=1e-12, limit=200)[0])

    M = np.atleast_1d(np.asarray(torque, float))
    out = np.array([one(float(m)) for m in M])
    return out if np.ndim(torque) else float(out[0])


def measurable_window(
    rate,
    *,
    R: float = 0.025,
    theta: float | None = np.radians(1.0),
    h: float | None = None,
    M_min: float = 1.0e-7,
    M_max: float = 0.2,
    rho: float = 1000.0,
    Re_crit: float = 10.0,
) -> dict:
    """Instrument operating-window boundaries ``eta(rate)`` (Pa s) for cone-plate (give ``theta``) or
    parallel-plate (give ``h``, ``theta=None``) rotational rheometry:
    low-torque floor ``eta_min_torque``, high-torque ceiling ``eta_max_torque``, and secondary-flow
    sample-inertia floor ``eta_min_inertia`` where ``Re_gap = rho * omega * h_eff^2 / eta = Re_crit``."""
    _check_pos(R=R, M_min=M_min, M_max=M_max, rho=rho, Re_crit=Re_crit)
    if M_min >= M_max:
        raise ValueError("Require M_min < M_max for measurable_window.")
    g = as_1d(rate, "rate", 1)
    if np.any(g <= 0):
        raise ValueError("Shear rates for measurable_window must be positive.")
    if (theta is None) == (h is None):
        raise ValueError("Specify either cone angle theta (with h=None) or plate gap h (with theta=None).")
    if theta is not None:
        _check_pos(theta=theta)
        f_tau = 3.0 / (2.0 * np.pi * R**3)
        h_rim = R * theta
        omega = g * theta
    else:
        _check_pos(h=h)
        f_tau = 2.0 / (np.pi * R**3)
        h_rim = float(h)
        omega = g * h_rim / R
    return {
        "rate": g,
        "eta_min_torque": (f_tau * M_min) / g,
        "eta_max_torque": (f_tau * M_max) / g,
        "eta_min_inertia": (rho * omega * h_rim**2) / Re_crit,
    }


def vane(torque, D: float, H: float, *, end_effects: bool = True):
    """Cylindrical vane yield-stress conversion (Dzuy & Boger 1983, 1985): assuming uniform yield stress ``tau_y``
    over the circumscribed cylinder of diameter ``D`` and height ``H`` (plus both flat circular end caps when
    ``end_effects=True``), peak torque ``M`` gives ``tau_y = M / [(pi D^3 / 2) * (H / D + 1/3)]``
    (or ``2 M / (pi D^2 H)`` when ``end_effects=False``)."""
    _check_pos(D=D, H=H)
    check_finite(torque=torque)
    M = np.asarray(torque, float)
    if np.any(M < 0):
        raise ValueError("Vane peak torque must be non-negative.")
    denom = (0.5 * np.pi * (D**3)) * (H / D + (1.0 / 3.0 if end_effects else 0.0))
    out = M / denom
    return float(out) if np.ndim(torque) == 0 else out


# ------------------------------------------------------------------ Fann 35 (oilfield) viscometer
FANN_RATE_PER_RPM = 1.7023      # 1/s per rpm (Newtonian rate at the bob; R1 bob 1.7245 cm, R2 rotor 1.8415 cm)
FANN_PA_PER_DEGREE = 0.5113     # Pa per dial degree: 1.0678 lbf/100 ft2 x 0.47880 Pa (standard B1 bob, F1 spring)


def fann35(rpm, dial):
    """Convert Fann 35 (API RP 13B) viscometer readings to ``(shear stress in Pa, shear rate in 1/s)`` with the
    standard field factors. The rate is the *Newtonian* rate at the bob, as in oilfield practice."""
    check_finite(rpm=rpm, dial=dial)
    tau = FANN_PA_PER_DEGREE * np.asarray(dial, float)
    rate = FANN_RATE_PER_RPM * np.asarray(rpm, float)
    if np.ndim(rpm) == 0 and np.ndim(dial) == 0:
        return float(tau), float(rate)
    return tau, rate


def api_bingham(theta600: float, theta300: float) -> dict:
    """API field formulas from the 600 and 300 rpm dial readings: plastic viscosity ``PV = theta600 - theta300``
    (mPa s) and yield point ``YP = theta300 - PV`` (lbf/100 ft^2), also returned in SI (Pa s, Pa)."""
    check_finite(theta600=theta600, theta300=theta300)
    if theta600 <= 0 or theta300 <= 0 or theta600 <= theta300:
        raise ValueError("Require positive dial readings with theta600 > theta300.")
    pv = theta600 - theta300
    yp = theta300 - pv
    return {"PV_mPas": float(pv), "YP_lbf100ft2": float(yp), "mu_p": float(pv / 1000.0), "tau_y": float(yp * 0.4788)}


def api_power_law(theta600: float, theta300: float) -> dict:
    """API power-law parameters from two readings: ``n = 3.32 log10(theta600 / theta300)``,
    ``K = 0.5113 theta300 / 511^n`` (Pa s^n)."""
    check_finite(theta600=theta600, theta300=theta300)
    if theta600 <= 0 or theta300 <= 0 or theta600 <= theta300:
        raise ValueError("Require positive dial readings with theta600 > theta300.")
    n = 3.32 * np.log10(theta600 / theta300)
    return {"n": float(n), "K": float(FANN_PA_PER_DEGREE * theta300 / 511.0**n)}
