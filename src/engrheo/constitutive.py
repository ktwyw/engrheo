"""Nonlinear viscoelastic constitutive models (differential form), solved as ODEs in standard rheometric flows:
start-up and steady shear, uniaxial extension, and large-amplitude oscillatory shear (LAOS).

Each mode has polymer viscosity ``eta_p`` (Pa s) and relaxation time ``lam`` (s); models:
  ``"ucm"``       upper-convected Maxwell (Oldroyd-B when a Newtonian solvent viscosity ``eta_s`` is added)
  ``"giesekus"``  quadratic anisotropic drag with mobility ``alpha`` (``0 <= alpha <= 0.5``): shear thinning, ``N2 < 0``
  ``"ptt"``       Phan-Thien-Tanner (``xi = 0``, ``eps >= 0``) with ``ptt_form="linear"`` or ``"exponential"``

>>> import numpy as np
>>> from engrheo import constitutive as cm
>>> r = cm.startup_shear([cm.Mode(eta_p=100.0, lam=1.0)], rate=1.0, t=np.array([0.0, 50.0]))
>>> round(float(r["stress"][-1]), 6), round(float(r["N1"][-1]), 6)
(100.0, 200.0)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import integrate

from ._common import check_finite


@dataclass
class Mode:
    eta_p: float
    lam: float
    model: str = "ucm"
    alpha: float = 0.0          # Giesekus mobility
    eps: float = 0.0            # PTT extensibility parameter
    ptt_form: str = "linear"    # "linear" or "exponential"

    def __post_init__(self):
        check_finite(eta_p=self.eta_p, lam=self.lam, alpha=self.alpha, eps=self.eps)
        if self.model not in ("ucm", "giesekus", "ptt"):
            raise ValueError("model must be 'ucm', 'giesekus' or 'ptt'.")
        if self.eta_p <= 0 or self.lam <= 0:
            raise ValueError("eta_p and lam must be positive.")
        if not 0 <= self.alpha <= 0.5:
            raise ValueError("Giesekus alpha must lie between 0 and 0.5.")
        if self.eps < 0:
            raise ValueError("PTT extensibility parameter eps must be non-negative.")
        if self.ptt_form not in ("linear", "exponential"):
            raise ValueError("ptt_form must be 'linear' or 'exponential'.")


def _check_modes(modes, eta_s: float = 0.0) -> list[Mode]:
    check_finite(eta_s=eta_s)
    m_list = list(modes)
    if not m_list:
        raise ValueError("At least one viscoelastic Mode is required.")
    if eta_s < 0:
        raise ValueError("Solvent viscosity eta_s must be non-negative.")
    return m_list


def _ptt_factor(m: Mode, tr_tau: float) -> float:
    if m.model != "ptt":
        return 1.0
    z = (m.eps * m.lam / m.eta_p) * tr_tau
    if m.ptt_form == "exponential":
        return float(np.exp(min(z, 700.0)))
    return 1.0 + z


def modes_from_spectrum(g, tau, model: str = "ucm", **params) -> list[Mode]:
    """Modes from a discrete relaxation spectrum (``eta_p,i = g_i * tau_i``), all sharing ``model``."""
    return [Mode(float(gi * ti), float(ti), model, **params) for gi, ti in zip(g, tau) if gi > 0]


def _shear_rhs(modes: list[Mode], rate_fn):
    def rhs(t, y):
        out = np.empty_like(y)
        rate = rate_fn(t)
        for k, m in enumerate(modes):
            xx, yy, xy = y[3 * k : 3 * k + 3]
            f = _ptt_factor(m, xx + yy)
            a = m.alpha * m.lam / m.eta_p if m.model == "giesekus" else 0.0
            out[3 * k] = (-f * xx + 2 * m.lam * rate * xy - a * (xx * xx + xy * xy)) / m.lam
            out[3 * k + 1] = (-f * yy - a * (xy * xy + yy * yy)) / m.lam
            out[3 * k + 2] = (-f * xy + m.lam * rate * yy + m.eta_p * rate - a * xy * (xx + yy)) / m.lam
        return out

    return rhs


def _solve(rhs, n_state: int, t, max_step=np.inf, atol_scale: float = 1.0):
    t = np.asarray(t, float)
    check_finite(t=t)
    if t.ndim != 1 or t.size < 2 or t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ValueError("t must be a 1-D strictly increasing non-negative time array of length >= 2.")
    sol = integrate.solve_ivp(
        rhs,
        (0.0, float(t[-1])),
        np.zeros(n_state),
        t_eval=t,
        method="LSODA",
        rtol=1e-10,
        atol=1e-12 * max(float(atol_scale), 1.0e-300),
        max_step=max_step,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y


def startup_shear(modes, rate: float, t, eta_s: float = 0.0) -> dict:
    """Start-up of steady shear at constant ``rate`` from rest: shear stress, first and second normal-stress
    differences ``N1 = Txx - Tyy``, ``N2 = Tyy - Tzz``, and transient viscosity ``eta+ = stress / rate``
    (with smooth linear-viscoelastic limit as ``rate -> 0``)."""
    m_list = _check_modes(modes, eta_s)
    check_finite(rate=rate, t=t)
    t_arr = np.asarray(t, float)
    if t_arr.ndim != 1 or t_arr.size < 2 or t_arr[0] < 0 or np.any(np.diff(t_arr) <= 0):
        raise ValueError("t must be a 1-D strictly increasing non-negative time array of length >= 2.")
    if rate == 0.0:
        eta_lve = eta_s + sum(m.eta_p * (1.0 - np.exp(-t_arr / m.lam)) for m in m_list)
        z = np.zeros_like(t_arr)
        return {"t": t_arr, "stress": z.copy(), "N1": z.copy(), "N2": z.copy(), "eta_plus": eta_lve}
    s_scale = abs(float(rate)) * sum(m.eta_p for m in m_list)
    y = _solve(_shear_rhs(m_list, lambda _t: rate), 3 * len(m_list), t_arr, atol_scale=s_scale)
    xx, yy, xy = (y[i::3].sum(axis=0) for i in range(3))
    stress = xy + eta_s * rate
    return {"t": t_arr, "stress": stress, "N1": xx - yy, "N2": yy, "eta_plus": stress / rate}


def steady_shear(modes, rates, eta_s: float = 0.0, t_factor: float = 60.0) -> dict:
    """Steady shear viscosity and normal-stress differences as the long-time limit of start-up flow
    (integrated to ``t_factor`` times the longest relaxation time; exact zero-shear plateau at ``rate == 0``)."""
    m_list = _check_modes(modes, eta_s)
    check_finite(rates=rates, t_factor=t_factor)
    if t_factor <= 0:
        raise ValueError("t_factor must be positive.")
    t_end = t_factor * max(m.lam for m in m_list)
    r_arr = np.atleast_1d(np.asarray(rates, float)).ravel()
    out = {"rate": r_arr, "eta": [], "N1": [], "N2": []}
    eta0_total = eta_s + sum(m.eta_p for m in m_list)
    for r in r_arr:
        rf = float(r)
        if rf == 0.0:
            out["eta"].append(eta0_total)
            out["N1"].append(0.0)
            out["N2"].append(0.0)
        else:
            res = startup_shear(m_list, rf, np.array([0.0, t_end]), eta_s)
            out["eta"].append(float(res["eta_plus"][-1]))
            out["N1"].append(float(res["N1"][-1]))
            out["N2"].append(float(res["N2"][-1]))
    return {k: np.asarray(v, float) for k, v in out.items()}


def startup_extension(modes, rate: float, t, eta_s: float = 0.0) -> dict:
    """Start-up of uniaxial extension at constant Hencky strain rate: tensile stress difference
    ``Tzz - Trr`` and transient extensional viscosity ``eta_E+ = (Tzz - Trr) / rate + 3 eta_s``."""
    m_list = _check_modes(modes, eta_s)
    check_finite(rate=rate, t=t)
    t_arr = np.asarray(t, float)
    if t_arr.ndim != 1 or t_arr.size < 2 or t_arr[0] < 0 or np.any(np.diff(t_arr) <= 0):
        raise ValueError("t must be a 1-D strictly increasing non-negative time array of length >= 2.")
    if rate == 0.0:
        eta_e_lve = 3.0 * (eta_s + sum(m.eta_p * (1.0 - np.exp(-t_arr / m.lam)) for m in m_list))
        return {"t": t_arr, "tensile_stress": np.zeros_like(t_arr), "eta_E_plus": eta_e_lve}

    def rhs(_t, y):
        out = np.empty_like(y)
        for k, m in enumerate(m_list):
            zz, rr = y[2 * k : 2 * k + 2]
            f = _ptt_factor(m, zz + 2 * rr)
            a = m.alpha * m.lam / m.eta_p if m.model == "giesekus" else 0.0
            out[2 * k] = (-f * zz + 2 * m.lam * rate * zz + 2 * m.eta_p * rate - a * zz * zz) / m.lam
            out[2 * k + 1] = (-f * rr - m.lam * rate * rr - m.eta_p * rate - a * rr * rr) / m.lam
        return out

    s_scale = abs(float(rate)) * sum(m.eta_p for m in m_list)
    y = _solve(rhs, 2 * len(m_list), t_arr, atol_scale=s_scale)
    diff = y[0::2].sum(axis=0) - y[1::2].sum(axis=0) + 3 * eta_s * rate
    return {"t": t_arr, "tensile_stress": diff, "eta_E_plus": diff / rate}


def laos_shear(
    modes,
    strain_amplitude: float,
    omega: float,
    n_cycles: int | None = None,
    points_per_cycle: int = 256,
    eta_s: float = 0.0,
) -> dict:
    """Oscillatory shear with strain ``gamma_0 * sin(omega * t)``: returns time, strain, and shear stress
    over one full steady-state cycle (``points_per_cycle + 1`` samples including periodic endpoints).
    When ``n_cycles is None`` (default), integrates at least ``max(10, ceil(8 * omega * lam_max / (2 pi)) + 2)``
    cycles so start-up transients decay below ``4e-4`` even at high Deborah number."""
    m_list = _check_modes(modes, eta_s)
    check_finite(strain_amplitude=strain_amplitude, omega=omega)
    if strain_amplitude < 0 or omega <= 0 or points_per_cycle < 16:
        raise ValueError("Require strain_amplitude >= 0, omega > 0, and points_per_cycle >= 16.")
    period = 2.0 * np.pi / omega
    lam_max = max(m.lam for m in m_list)
    min_steady_cycles = max(10, int(np.ceil(8.0 * lam_max / period)) + 2)
    if n_cycles is None:
        n_cyc = min_steady_cycles
    else:
        if n_cycles < 1:
            raise ValueError("n_cycles must be at least 1.")
        n_cyc = int(n_cycles)
        if n_cyc * period < 3.0 * lam_max:
            warnings.warn(
                f"n_cycles={n_cyc} covers only {n_cyc * period / lam_max:.2f} longest relaxation times; "
                "start-up transients may not have decayed.",
                RuntimeWarning,
                stacklevel=2,
            )

    t = np.linspace(0.0, n_cyc * period, n_cyc * points_per_cycle + 1)
    rate_fn = lambda s: strain_amplitude * omega * np.cos(omega * s)  # noqa: E731
    s_scale = max(float(strain_amplitude) * float(omega) * sum(m.eta_p for m in m_list), 1.0e-300)
    y = _solve(_shear_rhs(m_list, rate_fn), 3 * len(m_list), t, max_step=period / 50.0, atol_scale=s_scale)
    last = slice(-points_per_cycle - 1, None)
    tl = t[last]
    t_local = tl - tl[0]
    stress = y[2::3].sum(axis=0)[last] + eta_s * rate_fn(tl)
    return {"t": t_local, "strain": strain_amplitude * np.sin(omega * t_local), "stress": stress}
