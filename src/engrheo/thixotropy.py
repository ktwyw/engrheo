"""Thixotropy with a structural-kinetics model (Moore / Houska / Mewis-Wagner type).

A dimensionless structure parameter ``lam in [0, 1]`` (1 = fully structured, 0 = fully broken down) evolves as:
    ``d lam / dt = k_build * (1 - lam) - k_break * |rate| * lam``
with static structural yield threshold ``tau_y_eff(lam) = lam * tau_y`` and active shear stress:
    ``tau(lam, rate) = sgn(rate) * lam * tau_y + (eta_inf + d_eta * lam) * rate``  for ``rate != 0``,
    ``tau(lam, 0) = 0``                                                            at rest (``rate == 0``).

At constant ``|rate|``, ``lam(t)`` relaxes exponentially to ``lam_eq = k_build / (k_build + k_break * |rate|)``
with rate constant ``k_build + k_break * |rate|``. During a rest period (``rate == 0``), active shear stress
vanishes while ``tau_y_eff(t) = lam(t) * tau_y`` rebuilds silently until probed by subsequent shearing.

>>> from engrheo import thixotropy as th
>>> p = th.Params(tau_y=10.0, eta_inf=0.05, d_eta=0.5, k_build=0.01, k_break=0.05)
>>> round(th.equilibrium_structure(p, 0.0), 6), round(th.equilibrium_structure(p, 1.0), 6)
(1.0, 0.166667)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._common import as_1d, check_finite


@dataclass
class Params:
    tau_y: float        # yield stress of the fully built structure (Pa)
    eta_inf: float      # viscosity of the fully broken structure (Pa s)
    d_eta: float        # extra viscosity contributed by the structure (Pa s)
    k_build: float      # build-up (recovery) rate constant (1/s)
    k_break: float      # breakdown constant (dimensionless: per unit strain)

    def __post_init__(self):
        check_finite(
            tau_y=self.tau_y,
            eta_inf=self.eta_inf,
            d_eta=self.d_eta,
            k_build=self.k_build,
            k_break=self.k_break,
        )
        if self.tau_y < 0 or self.eta_inf < 0 or self.d_eta < 0 or self.k_build < 0 or self.k_break < 0:
            raise ValueError("Thixotropy parameters tau_y, eta_inf, d_eta, k_build, k_break must be non-negative.")
        if self.k_build == 0 and self.k_break == 0:
            raise ValueError("At least one of k_build or k_break must be positive.")


def equilibrium_structure(p: Params, rate):
    """Steady-state structure ``lam_eq(|rate|) = k_build / (k_build + k_break * |rate|)``."""
    check_finite(rate=rate)
    r = np.abs(np.asarray(rate, float))
    out = np.where((p.k_build == 0) & (r == 0), 0.0, p.k_build / np.maximum(p.k_build + p.k_break * r, 1.0e-300))
    return float(out) if np.ndim(rate) == 0 else out


def _check_lam(lam) -> np.ndarray:
    check_finite(lam=lam)
    lam_arr = np.asarray(lam, float)
    if np.any(lam_arr < -1.0e-12) or np.any(lam_arr > 1.0 + 1.0e-12):
        raise ValueError("Structure parameter lam must lie in [0, 1].")
    return np.clip(lam_arr, 0.0, 1.0)


def yield_stress(p: Params, lam):
    """Instantaneous structural yield strength ``tau_y_eff = lam * tau_y`` (Pa), defined even at rest."""
    out = _check_lam(lam) * p.tau_y
    return float(out) if np.ndim(lam) == 0 else out


def stress(p: Params, lam, rate):
    """Active shear stress for structure ``lam`` at signed shear rate ``rate`` (zero at rest ``rate == 0``)."""
    lam_arr = _check_lam(lam)
    check_finite(rate=rate)
    r_arr = np.asarray(rate, float)
    out = np.where(r_arr == 0.0, 0.0, np.sign(r_arr) * lam_arr * p.tau_y + (p.eta_inf + p.d_eta * lam_arr) * r_arr)
    return float(out) if (np.ndim(lam) == 0 and np.ndim(rate) == 0) else out


def _flowing_positive_stress(p: Params, lam, rate_pos):
    """Positive flowing-branch stress envelope ``lam * tau_y + (eta_inf + d_eta * lam) * rate_pos``
    including the ``rate -> 0+`` dynamic yield limit ``lam * tau_y``."""
    lam_arr = np.asarray(lam, float)
    r_arr = np.asarray(rate_pos, float)
    return lam_arr * p.tau_y + (p.eta_inf + p.d_eta * lam_arr) * r_arr


def equilibrium_flow_curve(p: Params, rate):
    """Flowing-branch equilibrium stress curve ``tau_eq(rate)`` (approaching ``+tau_y`` as ``rate -> 0+``,
    odd for ``rate < 0``)."""
    r_arr = np.asarray(rate, float)
    lam_eq = np.asarray(equilibrium_structure(p, r_arr), float)
    sgn = np.where(r_arr < 0.0, -1.0, 1.0)
    out = sgn * _flowing_positive_stress(p, lam_eq, np.abs(r_arr))
    return float(out) if np.ndim(rate) == 0 else out


def simulate(p: Params, t, rate, lam0: float = 1.0) -> dict:
    """Structure, static yield strength, and active shear stress for a piecewise-constant shear-rate history
    sampled at times ``t`` (``rate[i]`` applies on ``[t[i], t[i + 1])``), integrated analytically per step."""
    check_finite(lam0=lam0)
    if not (0.0 <= lam0 <= 1.0):
        raise ValueError("Initial structure parameter lam0 must lie in [0, 1].")
    t, r = as_1d(t, "t", 2), as_1d(rate, "rate", 2)
    if t.size != r.size or np.any(np.diff(t) <= 0):
        raise ValueError("t must strictly increase and have the same length as rate.")
    lam = np.empty_like(t)
    lam[0] = lam0
    for i in range(t.size - 1):
        k = p.k_build + p.k_break * abs(float(r[i]))
        if k == 0.0:
            lam[i + 1] = lam[i]
        else:
            eq = p.k_build / k
            lam[i + 1] = eq + (lam[i] - eq) * np.exp(-k * (t[i + 1] - t[i]))
    return {
        "t": t,
        "rate": r,
        "structure": lam,
        "yield_stress": yield_stress(p, lam),
        "stress": stress(p, lam, r),
    }


def hysteresis_loop(p: Params, rate_max: float, t_ramp: float, lam0: float = 1.0, n: int = 400) -> dict:
    """Continuous up-and-down shear-rate ramp (``0+ -> rate_max -> 0+``, each leg in ``t_ramp`` seconds):
    returns flowing-branch stresses along the up and down ramps and enclosed thixotropic loop area (Pa/s)."""
    from scipy import integrate

    check_finite(rate_max=rate_max, t_ramp=t_ramp, lam0=lam0)
    if rate_max <= 0 or t_ramp <= 0 or not (0.0 <= lam0 <= 1.0) or n < 4:
        raise ValueError("Require rate_max > 0, t_ramp > 0, lam0 in [0, 1], and n >= 4.")

    def rate_fn(ts: float) -> float:
        return rate_max * ts / t_ramp if ts <= t_ramp else max(0.0, rate_max * (2.0 * t_ramp - ts) / t_ramp)

    t = np.linspace(0.0, 2.0 * t_ramp, 2 * n + 1)

    def rhs(s_: float, y):
        return [p.k_build * (1.0 - y[0]) - p.k_break * abs(rate_fn(s_)) * y[0]]

    sol = integrate.solve_ivp(
        rhs,
        (0.0, 2.0 * t_ramp),
        [lam0],
        t_eval=t,
        method="Radau",
        rtol=1e-10,
        atol=1e-12,
        max_step=t_ramp / 50.0,
    )
    r = np.array([rate_fn(float(x)) for x in t])
    tau = _flowing_positive_stress(p, sol.y[0], r)
    up, down = slice(0, n + 1), slice(n, 2 * n + 1)
    r_up, s_up = r[up], tau[up]
    r_dn, s_dn = r[down][::-1], tau[down][::-1]
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return {
        "rate_up": r_up,
        "stress_up": s_up,
        "rate_down": r_dn,
        "stress_down": s_dn,
        "structure_up": sol.y[0][up],
        "structure_down": sol.y[0][down][::-1],
        "area": float(trap(s_up, r_up) - trap(s_dn, r_dn)),
    }
