"""Pipe, slit, and mixing flows of non-Newtonian fluids: velocity profiles, flow rate, pressure drop,
Metzner-Reed Reynolds number, Dodge-Metzner & Buckingham-Reiner friction factors, yield-stress mixing
caverns, and Tanner extrudate swell. SI units throughout; friction factors are Fanning factors
(``f = tau_w / (rho V^2 / 2)``, one quarter of the Darcy-Weisbach factor).

>>> from engrheo import flows
>>> r = flows.pipe_power_law(K=0.5, n=0.6, R=0.025, Q=1e-3)
>>> round(r["dp_per_L"], 1)                      # Pa/m
615.0
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

from ._common import check_finite


# ------------------------------------------------------------------ laminar flow: power law
def pipe_power_law(K: float, n: float, R: float, *, dp_per_L: float | None = None, Q: float | None = None) -> dict:
    """Laminar pipe flow of a power-law fluid. Give pressure gradient ``dp_per_L`` (Pa/m) or volumetric flow
    rate ``Q`` (m^3/s). Returns wall stress, flow rate, pressure gradient, mean and centre-line velocity.
    ``Q = pi R^3 n / (3n + 1) * (tau_w / K)^(1/n)``, ``tau_w = dp_per_L * R / 2``."""
    check_finite(K=K, n=n, R=R, dp_per_L=dp_per_L, Q=Q)
    if K <= 0 or n <= 0 or R <= 0:
        raise ValueError("Require positive K, n, and R.")
    if (dp_per_L is None) == (Q is None):
        raise ValueError("Give either dp_per_L or Q.")
    if Q is not None:
        if Q < 0:
            raise ValueError("Q must be non-negative.")
        tau_w = K * ((3 * n + 1) / n * Q / (np.pi * R**3)) ** n if Q > 0 else 0.0
        dp_per_L = 2 * tau_w / R
    if dp_per_L < 0:
        raise ValueError("dp_per_L must be non-negative.")
    tau_w = dp_per_L * R / 2
    Q = np.pi * R**3 * n / (3 * n + 1) * (tau_w / K) ** (1 / n) if tau_w > 0 else 0.0
    V = Q / (np.pi * R**2)
    return {
        "tau_w": float(tau_w),
        "Q": float(Q),
        "dp_per_L": float(dp_per_L),
        "V": float(V),
        "u_max": float(V * (3 * n + 1) / (n + 1)),
    }


def velocity_power_law(r, K: float, n: float, R: float, dp_per_L: float):
    """Symmetric axial velocity profile ``u(r)`` for ``r in [-R, R]``:
    ``u(r) = n / (n + 1) * (dp_per_L / (2 K))^(1/n) * (R^(1 + 1/n) - |r|^(1 + 1/n))``."""
    check_finite(r=r, K=K, n=n, R=R, dp_per_L=dp_per_L)
    if K <= 0 or n <= 0 or R <= 0 or dp_per_L < 0:
        raise ValueError("Require K, n, R > 0 and dp_per_L >= 0.")
    r_in = np.asarray(r, float)
    ra = np.abs(r_in)
    if np.any(ra > R * (1.0 + 1.0e-12)):
        raise ValueError("Radial coordinate |r| must not exceed pipe radius R.")
    ra = np.minimum(ra, R)
    if dp_per_L == 0:
        out = np.zeros_like(ra)
    else:
        out = n / (n + 1) * (dp_per_L / (2 * K)) ** (1 / n) * (R ** (1 + 1 / n) - ra ** (1 + 1 / n))
    return float(out) if np.ndim(r) == 0 else out


# ------------------------------------------------------------------ laminar flow: yield-stress fluids
def flow_rate_hb(tau_w: float, tau_y: float, K: float, n: float, R: float) -> float:
    """Exact closed-form laminar flow rate of a Herschel-Bulkley fluid for wall stress ``tau_w``
    (Bingham when ``n = 1, K = mu_p``); zero if ``tau_w <= tau_y``."""
    check_finite(tau_w=tau_w, tau_y=tau_y, K=K, n=n, R=R)
    if tau_y < 0 or K <= 0 or n <= 0 or R <= 0:
        raise ValueError("Require tau_y >= 0 and K, n, R > 0.")
    if tau_w <= tau_y:
        return 0.0
    m = 1.0 / n
    xi = tau_y / tau_w
    omx = 1.0 - xi
    bracket = (omx**2) / (3.0 + m) + (2.0 * xi * omx) / (2.0 + m) + (xi**2) / (1.0 + m)
    return float(np.pi * (R**3) * ((tau_w / K) ** m) * (omx ** (1.0 + m)) * bracket)


def pipe_hb(
    tau_y: float,
    K: float,
    n: float,
    R: float,
    *,
    dp_per_L: float | None = None,
    Q: float | None = None,
) -> dict:
    """Laminar pipe flow of a Herschel-Bulkley (or Bingham, ``n = 1``) fluid. Give ``dp_per_L`` or ``Q``.
    Returns wall stress, flow rate, pressure gradient, mean velocity, and the radius of the unsheared plug.
    Strictly scale-invariant across arbitrary stress and length unit systems."""
    check_finite(tau_y=tau_y, K=K, n=n, R=R, dp_per_L=dp_per_L, Q=Q)
    if tau_y < 0 or K <= 0 or n <= 0 or R <= 0:
        raise ValueError("Require tau_y >= 0 and K, n, R > 0.")
    if (dp_per_L is None) == (Q is None):
        raise ValueError("Give either dp_per_L or Q.")
    if Q is not None:
        if Q <= 0:
            raise ValueError("Q must be positive.")
        tw_pl = K * (((3.0 * n + 1.0) / n) * Q / (np.pi * (R**3))) ** n
        tau_scale = max(tau_y, tw_pl)
        hi = tau_y + max(2.0 * tw_pl, 1.0e-6 * tau_scale)
        while flow_rate_hb(hi, tau_y, K, n, R) < Q:
            hi = tau_y + 2.0 * (hi - tau_y)
        tau_w = float(
            optimize.brentq(
                lambda t: flow_rate_hb(t, tau_y, K, n, R) - Q,
                tau_y,
                hi,
                xtol=1.0e-14 * tau_scale + 1.0e-300,
                rtol=1.0e-14,
            )
        )
        dp_per_L = 2.0 * tau_w / R
    if dp_per_L < 0:
        raise ValueError("dp_per_L must be non-negative.")
    tau_w = dp_per_L * R / 2.0
    Q_val = flow_rate_hb(tau_w, tau_y, K, n, R)
    return {
        "tau_w": float(tau_w),
        "Q": float(Q_val),
        "dp_per_L": float(dp_per_L),
        "V": float(Q_val / (np.pi * R**2)),
        "plug_radius": float(min(R, R * tau_y / tau_w)) if tau_w > 0 else float(R),
    }


def velocity_hb(r, tau_y: float, K: float, n: float, R: float, dp_per_L: float):
    """Symmetric axial velocity profile of a Herschel-Bulkley fluid for ``r in [-R, R]``:
    sheared outside ``|r| > R * tau_y / tau_w`` and rigid (flat plug) inside ``|r| <= R * tau_y / tau_w``."""
    check_finite(r=r, tau_y=tau_y, K=K, n=n, R=R, dp_per_L=dp_per_L)
    if tau_y < 0 or K <= 0 or n <= 0 or R <= 0 or dp_per_L < 0:
        raise ValueError("Require tau_y >= 0, K, n, R > 0, and dp_per_L >= 0.")
    r_in = np.asarray(r, float)
    ra = np.abs(r_in)
    if np.any(ra > R * (1.0 + 1.0e-12)):
        raise ValueError("Radial coordinate |r| must not exceed pipe radius R.")
    ra = np.minimum(ra, R)
    tau_w = dp_per_L * R / 2.0
    if tau_w <= tau_y:
        out = np.zeros_like(ra)
        return float(out) if np.ndim(r) == 0 else out
    m = 1.0 + 1.0 / n
    rp = R * tau_y / tau_w
    pref = R / (tau_w * m * (K ** (1.0 / n)))
    u_plug = pref * ((tau_w - tau_y) ** m)
    excess = np.maximum(tau_w * ra / R - tau_y, 0.0)
    out = np.where(ra <= rp, u_plug, u_plug - pref * (excess**m))
    return float(out) if np.ndim(r) == 0 else out


# ------------------------------------------------------------------ Reynolds numbers and friction
def reynolds_metzner_reed(rho: float, V: float, D: float, K: float, n: float) -> float:
    """Metzner-Reed Reynolds number for power-law fluids, defined so that laminar pipe flow gives ``f = 16 / Re_MR``:
    ``Re_MR = rho V^(2 - n) D^n / [8^(n - 1) K ((3n + 1)/(4n))^n]``. Reduces to ``rho V D / mu`` at ``n = 1``."""
    check_finite(rho=rho, V=V, D=D, K=K, n=n)
    if rho <= 0 or V < 0 or D <= 0 or K <= 0 or n <= 0:
        raise ValueError("Require rho, D, K, n > 0 and V >= 0.")
    return float(rho * (V ** (2 - n)) * (D**n) / (8 ** (n - 1) * K * ((3 * n + 1) / (4 * n)) ** n))


def critical_reynolds_power_law(n: float) -> float:
    """Laminar-to-turbulent transition Reynolds number for power-law fluids (Ryan & Johnson 1959):
    ``Re_c = 6464 n (2 + n)^((2 + n)/(1 + n)) / (1 + 3n)^2`` (~2099 at ``n = 1``, maximum ~2397 near ``n = 0.4``)."""
    check_finite(n=n)
    if n <= 0:
        raise ValueError("Power-law index n must be positive.")
    return float(6464 * n * (2 + n) ** ((2 + n) / (1 + n)) / (1 + 3 * n) ** 2)


def fanning_power_law(Re: float, n: float) -> float:
    """Fanning friction factor in smooth pipes: ``16 / Re`` in laminar flow (``Re <= Re_c`` of Ryan & Johnson),
    otherwise the Dodge-Metzner (1959) turbulent correlation
    ``1 / sqrt(f) = (4 / n^0.75) log10(Re * f^(1 - n/2)) - 0.4 / n^1.2``."""
    check_finite(Re=Re, n=n)
    if Re <= 0 or n <= 0:
        raise ValueError("Require positive Re and n.")
    if Re <= critical_reynolds_power_law(n):
        return float(16.0 / Re)

    def g(x: float) -> float:  # x = 1 / sqrt(f)
        f = 1.0 / (x * x)
        return x - ((4.0 / (n**0.75)) * np.log10(Re * (f ** (1.0 - 0.5 * n))) - 0.4 / (n**1.2))

    lo_x, hi_x = 0.5, 100.0
    while g(lo_x) > 0:
        lo_x *= 0.5
    while g(hi_x) < 0:
        hi_x *= 2.0
    return float(1.0 / (optimize.brentq(g, lo_x, hi_x, rtol=1e-13) ** 2))


def pressure_drop_power_law(Q: float, D: float, L: float, rho: float, K: float, n: float) -> dict:
    """Pressure drop for a power-law fluid in a smooth circular pipe (laminar or turbulent)."""
    check_finite(Q=Q, D=D, L=L, rho=rho, K=K, n=n)
    if Q <= 0 or D <= 0 or L <= 0:
        raise ValueError("Require positive flow rate Q, pipe diameter D, and length L.")
    V = Q / (np.pi * D**2 / 4)
    Re = reynolds_metzner_reed(rho, V, D, K, n)
    Re_c = critical_reynolds_power_law(n)
    f = fanning_power_law(Re, n)
    regime = "laminar" if Re <= Re_c else "turbulent"
    return {
        "dp": float(4 * f * L / D * rho * V**2 / 2),
        "V": float(V),
        "Re_MR": Re,
        "f_fanning": f,
        "regime": regime,
        "Re_critical": Re_c,
    }


def hedstrom(rho: float, D: float, tau_y: float, mu_p: float) -> float:
    """Hedstrom number ``He = rho * tau_y * D^2 / mu_p^2`` for Bingham plastics."""
    check_finite(rho=rho, D=D, tau_y=tau_y, mu_p=mu_p)
    if rho <= 0 or D <= 0 or tau_y < 0 or mu_p <= 0:
        raise ValueError("Require rho, D, mu_p > 0 and tau_y >= 0.")
    return float(rho * tau_y * D**2 / mu_p**2)


def fanning_bingham_laminar(Re: float, He: float) -> float:
    """Exact laminar Fanning friction factor of a Bingham plastic (Buckingham-Reiner equation),
    with ``Re = rho V D / mu_p`` and ``He = rho tau_y D^2 / mu_p^2``:
    ``f = (16 / Re) * (1 + He / (6 Re) - He^4 / (3 f^3 Re^7))``.

    Bracketed strictly above the physical yield threshold ``f > 2 He / Re^2`` (``tau_w > tau_y``) so the
    spurious sub-yield algebraic root for ``Bn = He / Re > 12.70`` is never entered."""
    check_finite(Re=Re, He=He)
    if Re <= 0 or He < 0:
        raise ValueError("Require Re > 0 and He >= 0.")
    if He == 0:
        return float(16.0 / Re)

    def g(f: float) -> float:
        return f - (16.0 / Re) * (1.0 + He / (6.0 * Re) - (He**4) / (3.0 * (f**3) * (Re**7)))

    # At the exact yield threshold f_yield = 2 He / Re^2 (phi = tau_y / tau_w = 1),
    # g(f_yield) = -16 / Re < 0 identically for all Re, He > 0; for Bn <= 2048^(1/3), 16/Re >= f_yield.
    f_yield = 2.0 * He / (Re * Re)
    lo = f_yield if f_yield >= 16.0 / Re else 16.0 / Re
    hi = max(lo * 1.25, (16.0 / Re) * (1.0 + He / (6.0 * Re)) * 1.05)
    while g(hi) <= 0:
        hi *= 2.0
    return float(optimize.brentq(g, lo, hi, xtol=1.0e-14 * lo + 1.0e-300, rtol=1.0e-13))


# ------------------------------------------------------------------ processing: slits, dies, mixing
def slit_power_law(
    K: float,
    n: float,
    W: float,
    H: float,
    *,
    dp_per_L: float | None = None,
    Q: float | None = None,
) -> dict:
    """Laminar flow of a power-law fluid in a wide planar slit (width ``W >> H``), e.g. a sheet or coat-hanger die:
    ``Q = 2 W (dp_per_L / K)^(1/n) (H/2)^(2 + 1/n) * n / (2n + 1)``, wall stress ``tau_w = dp_per_L * H / 2``."""
    check_finite(K=K, n=n, W=W, H=H, dp_per_L=dp_per_L, Q=Q)
    if K <= 0 or n <= 0 or W <= 0 or H <= 0:
        raise ValueError("Require positive K, n, W, and H.")
    if (dp_per_L is None) == (Q is None):
        raise ValueError("Give either dp_per_L or Q.")
    h = H / 2.0
    if Q is not None:
        if Q < 0:
            raise ValueError("Q must be non-negative.")
        dp_per_L = K * (Q * (2 * n + 1) / (2 * W * n * h ** (2 + 1 / n))) ** n if Q > 0 else 0.0
    if dp_per_L < 0:
        raise ValueError("dp_per_L must be non-negative.")
    Q_val = 2 * W * (dp_per_L / K) ** (1 / n) * h ** (2 + 1 / n) * n / (2 * n + 1) if dp_per_L > 0 else 0.0
    return {
        "Q": float(Q_val),
        "dp_per_L": float(dp_per_L),
        "tau_w": float(dp_per_L * h),
        "rate_w": float((dp_per_L * h / K) ** (1 / n)) if dp_per_L > 0 else 0.0,
    }


def tanner_swell(N1: float, tau_w: float, *, inelastic_offset: float = 0.13) -> float:
    """Tanner's elastic extrudate-swell equation from a circular capillary die (Tanner, *Engineering Rheology*,
    2nd ed., 2000, Eq. 8.39; Nickell, Tanner & Caswell 1974 creeping Newtonian jet offset ``0.13``):
    ``D_extrudate / D_die = 0.13 + [1 + (1/2) * (N1 / (2 tau_w))^2]^(1/6)``."""
    check_finite(N1=N1, tau_w=tau_w, inelastic_offset=inelastic_offset)
    if tau_w <= 0:
        raise ValueError("Wall shear stress tau_w must be positive.")
    return float(inelastic_offset + (1.0 + 0.5 * (N1 / (2.0 * tau_w)) ** 2) ** (1.0 / 6.0))


def mixing_power_laminar(N: float, D: float, K: float, n: float, ks: float, Kp: float) -> dict:
    """Laminar mixing power of a power-law fluid by the Metzner-Otto (1957) method: effective shear rate
    ``rate_avg = ks * N``, apparent viscosity ``eta_app = K * (ks * N)^(n - 1)``, shaft power
    ``P = Kp * eta_app * N^2 * D^3``, and impeller torque ``M = P / (2 pi N)``."""
    check_finite(N=N, D=D, K=K, n=n, ks=ks, Kp=Kp)
    if N <= 0 or D <= 0 or K <= 0 or n <= 0 or ks <= 0 or Kp <= 0:
        raise ValueError("Require positive N, D, K, n, ks, and Kp.")
    rate = ks * N
    eta = K * rate ** (n - 1)
    power = Kp * eta * (N**2) * (D**3)
    return {
        "rate_avg": float(rate),
        "eta_app": float(eta),
        "power": float(power),
        "torque": float(power / (2.0 * np.pi * N)),
    }


def cavern_diameter(
    power: float | None,
    N: float,
    D: float,
    tau_y: float,
    *,
    Po: float | None = None,
    rho: float | None = None,
) -> float:
    """Spherical yield-stress mixing cavern diameter ``D_c`` around an impeller (Solomon, Elson, Nienow & Pace 1981):
    integrating azimuthal yield stress ``tau_y`` over a sphere of diameter ``D_c`` gives resisting torque
    ``M = (pi^2 / 8) * tau_y * D_c^3``; equating to shaft torque ``M = P / (2 pi N)`` yields
    ``D_c = [4 P / (pi^3 N tau_y)]^(1/3)`` (clamped below at ``D``). Pass either shaft ``power`` (W) or
    ``power=None`` together with keyword ``Po`` and ``rho`` (using ``P = Po * rho * N^3 * D^5``). Outside ``D_c``,
    fluid in a tank of diameter ``T > D_c`` remains stagnant."""
    check_finite(power=power, N=N, D=D, tau_y=tau_y, Po=Po, rho=rho)
    if N <= 0 or D <= 0 or tau_y <= 0:
        raise ValueError("Require positive N, D, and tau_y.")
    if power is None:
        if Po is None or rho is None or Po < 0 or rho <= 0:
            raise ValueError("When power is None, supply Po >= 0 and rho > 0.")
        p_val = float(Po) * float(rho) * (N**3) * (D**5)
    else:
        if Po is not None or rho is not None:
            raise ValueError("Specify either shaft power or (Po, rho), not both.")
        if power < 0:
            raise ValueError("Require power >= 0.")
        p_val = float(power)
    return float(max(D, (4.0 * p_val / ((np.pi**3) * N * tau_y)) ** (1.0 / 3.0)))
