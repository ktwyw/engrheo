"""Linear viscoelasticity: mechanical models, discrete relaxation spectra, Boltzmann superposition,
interconversion between relaxation and creep, and regularized NNLS spectrum fitting.

A discrete (generalised Maxwell / Prony) spectrum is a set of moduli ``g_i >= 0`` (Pa) and relaxation times
``tau_i > 0`` (s), plus an optional equilibrium modulus ``Ge >= 0`` (Pa) for viscoelastic solids:
    ``G(t) = Ge + sum_i g_i exp(-t / tau_i)``
    ``G'(w) = Ge + sum_i g_i (w tau_i)^2 / (1 + (w tau_i)^2)``,  ``G''(w) = sum_i g_i w tau_i / (1 + (w tau_i)^2)``

>>> import numpy as np
>>> from engrheo import viscoelastic as ve
>>> Gp, Gpp = ve.moduli([1000.0], [0.1], omega=10.0)          # a Maxwell element at w tau = 1
>>> float(Gp), float(Gpp)
(500.0, 500.0)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize

from ._common import as_1d, check_finite


# ------------------------------------------------------------------ discrete spectra
def _spectrum(g, tau):
    g, tau = np.atleast_1d(np.asarray(g, float)), np.atleast_1d(np.asarray(tau, float))
    if g.shape != tau.shape or g.ndim != 1 or g.size == 0:
        raise ValueError("g and tau must be non-empty 1-D arrays of the same length.")
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(tau))):
        raise ValueError("g and tau must be finite.")
    if np.any(g < 0):
        raise ValueError("Relaxation moduli g_i must be non-negative (thermodynamic passivity).")
    if np.any(tau <= 0):
        raise ValueError("Relaxation times must be positive.")
    return g, tau


def relaxation_modulus(g, tau, t, Ge: float = 0.0):
    """``G(t) = Ge + sum_i g_i exp(-t / tau_i)`` for ``t >= 0``."""
    check_finite(Ge=Ge, t=t)
    if Ge < 0:
        raise ValueError("Equilibrium modulus Ge must be non-negative.")
    g, tau = _spectrum(g, tau)
    t_arr = np.asarray(t, float)
    if np.any(t_arr < 0):
        raise ValueError("Time t for relaxation_modulus must be non-negative.")
    out = Ge + np.sum(g * np.exp(-t_arr[..., None] / tau), axis=-1)
    return float(out) if np.ndim(t) == 0 else out


def moduli(g, tau, omega, Ge: float = 0.0):
    """Storage and loss moduli ``(G', G'')`` of a discrete spectrum at angular frequency ``omega`` (rad/s)."""
    check_finite(Ge=Ge, omega=omega)
    if Ge < 0:
        raise ValueError("Equilibrium modulus Ge must be non-negative.")
    g, tau = _spectrum(g, tau)
    w_arr = np.asarray(omega, float)
    if np.any(w_arr < 0):
        raise ValueError("Angular frequency omega must be non-negative.")
    wt = w_arr[..., None] * tau
    gp = Ge + np.sum(g * wt**2 / (1 + wt**2), axis=-1)
    gpp = np.sum(g * wt / (1 + wt**2), axis=-1)
    if np.ndim(omega) == 0:
        return float(gp), float(gpp)
    return gp, gpp


def zero_shear_viscosity(g, tau, Ge: float = 0.0) -> float:
    """``eta0 = sum_i g_i tau_i`` for viscoelastic liquids (``Ge == 0``); ``inf`` for solids (``Ge > 0``)."""
    check_finite(Ge=Ge)
    if Ge < 0:
        raise ValueError("Equilibrium modulus Ge must be non-negative.")
    g, tau = _spectrum(g, tau)
    if Ge > 0:
        return float(np.inf)
    return float(np.sum(g * tau))


def steady_state_compliance(g, tau, Ge: float = 0.0) -> float:
    """Recoverable compliance ``Je0 = sum_i g_i tau_i^2 / (sum_i g_i tau_i)^2`` for liquids (``Ge == 0``),
    or equilibrium solid compliance ``1 / Ge`` when ``Ge > 0``."""
    check_finite(Ge=Ge)
    if Ge < 0:
        raise ValueError("Equilibrium modulus Ge must be non-negative.")
    g, tau = _spectrum(g, tau)
    if Ge > 0:
        return float(1.0 / Ge)
    eta0 = float(np.sum(g * tau))
    if eta0 <= 0:
        raise ValueError("Require at least one positive mode g_i > 0 to compute steady_state_compliance.")
    return float(np.sum(g * (tau**2)) / (eta0**2))


def _nonneg_time(t):
    check_finite(t=t)
    t_arr = np.asarray(t, float)
    if np.any(t_arr < 0):
        raise ValueError("Time t must be non-negative.")
    return t_arr


# ------------------------------------------------------------------ mechanical models
def maxwell(G: float, eta: float) -> dict:
    """Spring ``G`` in series with dashpot ``eta`` (a viscoelastic liquid). Relaxation time ``tau = eta / G``."""
    check_finite(G=G, eta=eta)
    if G <= 0 or eta <= 0:
        raise ValueError("Require positive G and eta.")
    tau = eta / G

    def creep(t):
        ta = _nonneg_time(t)
        out = 1.0 / G + ta / eta
        return float(out) if np.ndim(t) == 0 else out

    return {
        "tau": float(tau),
        "relaxation": lambda t: relaxation_modulus([G], [tau], t),
        "creep": creep,
        "moduli": lambda w: moduli([G], [tau], w),
    }


def kelvin_voigt(G: float, eta: float) -> dict:
    """Spring ``G`` parallel to dashpot ``eta`` (a viscoelastic solid): creep ``J(t) = (1 - exp(-t G/eta)) / G``."""
    check_finite(G=G, eta=eta)
    if G <= 0 or eta <= 0:
        raise ValueError("Require positive G and eta.")

    def creep(t):
        ta = _nonneg_time(t)
        out = (1.0 - np.exp(-ta * G / eta)) / G
        return float(out) if np.ndim(t) == 0 else out

    def kv_moduli(w):
        check_finite(omega=w)
        wa = np.asarray(w, float)
        if np.any(wa < 0):
            raise ValueError("Angular frequency omega must be non-negative.")
        if np.ndim(w) == 0:
            return float(G), float(eta * wa)
        return G * np.ones_like(wa), eta * wa

    return {
        "tau": float(eta / G),
        "creep": creep,
        "moduli": kv_moduli,
    }


def standard_linear_solid(Ge: float, G1: float, tau1: float) -> dict:
    """Zener model: equilibrium spring ``Ge`` parallel to a Maxwell arm ``(G1, tau1)``.
    Retardation time ``tau_c = tau1 * (Ge + G1) / Ge``."""
    check_finite(Ge=Ge, G1=G1, tau1=tau1)
    if Ge <= 0 or G1 <= 0 or tau1 <= 0:
        raise ValueError("Require positive Ge, G1, and tau1.")
    tau_c = tau1 * (Ge + G1) / Ge

    def creep(t):
        ta = _nonneg_time(t)
        out = 1.0 / Ge - G1 / (Ge * (Ge + G1)) * np.exp(-ta / tau_c)
        return float(out) if np.ndim(t) == 0 else out

    return {
        "tau": float(tau1),
        "tau_retardation": float(tau_c),
        "relaxation": lambda t: relaxation_modulus([G1], [tau1], t, Ge),
        "creep": creep,
        "moduli": lambda w: moduli([G1], [tau1], w, Ge),
    }


def burgers_creep(t, G1: float, eta1: float, G2: float, eta2: float):
    """Burgers 4-parameter liquid (Maxwell in series with Kelvin-Voigt):
    ``J(t) = 1/G1 + t/eta1 + (1 - exp(-t G2 / eta2)) / G2``."""
    check_finite(t=t, G1=G1, eta1=eta1, G2=G2, eta2=eta2)
    if G1 <= 0 or eta1 <= 0 or G2 <= 0 or eta2 <= 0:
        raise ValueError("Require positive G1, eta1, G2, and eta2.")
    t_arr = np.asarray(t, float)
    if np.any(t_arr < 0):
        raise ValueError("Time t must be non-negative.")
    out = 1 / G1 + t_arr / eta1 + (1 - np.exp(-t_arr * G2 / eta2)) / G2
    return float(out) if np.ndim(t) == 0 else out


# ------------------------------------------------------------------ superposition and interconversion
def boltzmann_stress(G_of_t, t, strain):
    """Stress from an arbitrary sampled strain history by Boltzmann superposition,
    ``sigma(t_k) = sum_j G(t_k - t_j) * delta_strain_j`` with increments placed at mid-intervals."""
    t, e = as_1d(t, "t", 2), as_1d(strain, "strain", 2)
    if t.size != e.size or np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly increasing and match the length of strain.")
    de = np.r_[e[0], np.diff(e)]
    tm = np.r_[t[0], 0.5 * (t[1:] + t[:-1])]
    out = np.empty_like(t)
    for k in range(t.size):
        out[k] = np.sum(np.asarray(G_of_t(np.maximum(t[k] - tm[: k + 1], 0.0)), float) * de[: k + 1])
    return out


def _cumulative_integral(G_of_t, x_max: float, x_min: float):
    """Tabulate ``I(x) = integral_0^x G(u) du`` on a fine logarithmic grid resolving sub-step fast modes."""
    lo_exp = min(np.log10(x_min) - 6.0, -12.0)
    u = np.r_[0.0, np.logspace(lo_exp, np.log10(x_max), 40001)]
    Gu = np.asarray(G_of_t(u), float)
    cum = np.r_[0.0, np.cumsum(0.5 * (Gu[1:] + Gu[:-1]) * np.diff(u))]
    return lambda x: np.interp(x, u, cum)


def creep_from_relaxation(G_of_t, t, G_integral=None):
    """Creep compliance ``J(t)`` from relaxation modulus ``G(t)`` by Volterra product integration of
    ``J(0) G(t) + integral_0^t G(t - s) J'(s) ds = 1`` on time grid ``t`` (``t[0] == 0``)."""
    t = as_1d(t, "t", 2)
    if t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError("t must start at 0 and strictly increase.")
    g0 = float(G_of_t(0.0))
    if g0 <= 0 or not np.isfinite(g0):
        raise ValueError("Instantaneous modulus G(0) must be finite and positive.")
    dt_min = float(np.min(np.diff(t)))
    cum = G_integral if G_integral is not None else _cumulative_integral(G_of_t, float(t[-1]), dt_min)
    J = np.empty_like(t)
    J[0] = 1.0 / g0
    for k in range(1, t.size):
        a, b = t[:k], t[1 : k + 1]
        Gbar = (cum(t[k] - a) - cum(t[k] - b)) / (b - a)
        acc = J[0] * float(G_of_t(t[k])) + float(np.sum(Gbar[:-1] * np.diff(J[:k])))
        J[k] = J[k - 1] + (1.0 - acc) / Gbar[-1]
    return J


def creep_from_spectrum(g, tau, t, Ge: float = 0.0):
    """Creep compliance of a discrete relaxation spectrum (using exact analytical ``integral_0^x G(u) du``)."""
    check_finite(Ge=Ge)
    if Ge < 0:
        raise ValueError("Equilibrium modulus Ge must be non-negative.")
    g, tau = _spectrum(g, tau)

    def integral(x):
        x = np.asarray(x, float)
        return Ge * x + np.sum(g * tau * (1 - np.exp(-x[..., None] / tau)), axis=-1)

    return creep_from_relaxation(lambda s: relaxation_modulus(g, tau, s, Ge), t, integral)


# ------------------------------------------------------------------ spectrum fitting
@dataclass
class SpectrumFit:
    g: np.ndarray
    tau: np.ndarray
    Ge: float
    rel_rms: float          # root-mean-square relative misfit of G' and G''
    regularization: float

    def moduli(self, omega):
        return moduli(self.g, self.tau, omega, self.Ge)

    def relaxation(self, t):
        return relaxation_modulus(self.g, self.tau, t, self.Ge)

    @property
    def eta0(self) -> float:
        return zero_shear_viscosity(self.g, self.tau, self.Ge)

    @property
    def Je0(self) -> float:
        return steady_state_compliance(self.g, self.tau, self.Ge)


def _log_curvature_matrix(tau: np.ndarray) -> np.ndarray:
    """Second-derivative operator with respect to ``ln(tau)``, scaled by median spacing squared so
    uniformly log-spaced grids reproduce standard discrete second differences."""
    lt = np.log(tau)
    d = np.diff(lt)
    if np.any(d <= 0):
        raise ValueError("Relaxation times tau must be strictly increasing.")
    n = tau.size
    D = np.zeros((n - 2, n), dtype=float)
    h_med2 = float(np.median(d) ** 2)
    for i in range(n - 2):
        h0, h1 = d[i], d[i + 1]
        hm = 0.5 * (h0 + h1)
        D[i, i] = h_med2 / (h0 * hm)
        D[i, i + 1] = -h_med2 * (1.0 / h0 + 1.0 / h1) / hm
        D[i, i + 2] = h_med2 / (h1 * hm)
    return D


def fit_spectrum(
    omega,
    Gp,
    Gpp,
    n_modes: int | None = None,
    tau=None,
    regularization: float = 0.0,
    solid: bool = False,
) -> SpectrumFit:
    """Fit a passive discrete relaxation spectrum ``g_i >= 0`` (and ``Ge >= 0`` when ``solid=True``) to
    ``G'(omega), G''(omega)`` data by relative-residual non-negative least squares with optional
    Tikhonov ``d^2 g / d(ln tau)^2`` smoothing."""
    check_finite(regularization=regularization)
    if regularization < 0:
        raise ValueError("regularization must be non-negative.")
    w, gp, gpp = as_1d(omega, "omega", 3), as_1d(Gp, "Gp", 3), as_1d(Gpp, "Gpp", 3)
    if not (w.size == gp.size == gpp.size):
        raise ValueError("omega, Gp and Gpp must have the same length.")
    if np.any(w <= 0) or np.any(gp <= 0) or np.any(gpp <= 0):
        raise ValueError("omega, Gp, and Gpp must all be positive.")
    if tau is None:
        if n_modes is not None and n_modes < 1:
            raise ValueError("n_modes must be at least 1.")
        lo, hi = np.log10(1.0 / w.max()) - 1.0, np.log10(1.0 / w.min()) + 1.0
        n_modes = n_modes if n_modes is not None else max(1, int(np.ceil(5.0 * (hi - lo))))
        tau_arr = np.logspace(lo, hi, n_modes)
    else:
        tau_arr = np.sort(as_1d(tau, "tau", 1))
        if np.any(tau_arr <= 0) or np.unique(tau_arr).size != tau_arr.size:
            raise ValueError("Relaxation times tau must be distinct and positive.")

    G_ref = float(np.median(np.hypot(gp, gpp)))
    wt = w[:, None] * tau_arr
    A = G_ref * np.vstack([wt**2 / (1 + wt**2) / gp[:, None], wt / (1 + wt**2) / gpp[:, None]])
    b = np.ones(2 * w.size)
    if solid:
        A = np.hstack([A, G_ref * np.r_[1 / gp, np.zeros(w.size)][:, None]])
    if regularization > 0 and tau_arr.size > 2:
        D = _log_curvature_matrix(tau_arr) * regularization * np.sqrt(2 * w.size)
        if solid:
            D = np.hstack([D, np.zeros((D.shape[0], 1))])
        A, b = np.vstack([A, D]), np.r_[b, np.zeros(D.shape[0])]
    y, _ = optimize.nnls(A, b, maxiter=100 * A.shape[1])
    x = y * G_ref
    g, Ge = (x[:-1], float(x[-1])) if solid else (x, 0.0)
    fp, fpp = moduli(g, tau_arr, w, Ge)
    rel = np.r_[fp / gp - 1, fpp / gpp - 1]
    return SpectrumFit(g, tau_arr, Ge, float(np.sqrt(np.mean(rel**2))), float(regularization))
