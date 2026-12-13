"""Oscillatory (dynamic) rheology: complex modulus and viscosity, loss tangent, crossover, the
linear-viscoelastic limit of amplitude sweeps, the Winter-Chambon gel point, and ``G', G''`` from raw
stress and strain waveforms.

>>> from engrheo import oscillatory
>>> d = oscillatory.complex_quantities(omega=10.0, Gp=300.0, Gpp=400.0)
>>> d["G_star"], round(d["tan_delta"], 4), d["eta_star"]
(500.0, 1.3333, 50.0)
"""

from __future__ import annotations

import numpy as np
from scipy import special

from ._common import as_1d, check_finite, strip_periodic_endpoint


def complex_quantities(omega, Gp, Gpp) -> dict:
    """``|G*| = sqrt(G'^2 + G''^2)``, ``tan(delta) = G'' / G'``, phase angle ``delta`` (degrees),
    complex viscosity ``|eta*| = |G*| / omega``, ``eta' = G'' / omega``, and ``eta'' = G' / omega``."""
    w, gp, gpp = np.asarray(omega, float), np.asarray(Gp, float), np.asarray(Gpp, float)
    check_finite(omega=w, Gp=gp, Gpp=gpp)
    if np.any(w <= 0) or np.any(gp < 0) or np.any(gpp < 0):
        raise ValueError("Require omega > 0 and non-negative moduli Gp, Gpp.")
    G_star = np.hypot(gp, gpp)
    with np.errstate(divide="ignore", invalid="ignore"):
        tan_d = np.where(gp > 0, gpp / gp, np.where(gpp > 0, np.inf, np.nan))
    out = {
        "G_star": G_star,
        "tan_delta": tan_d,
        "delta_deg": np.degrees(np.arctan2(gpp, gp)),
        "eta_star": G_star / w,
        "eta_prime": gpp / w,
        "eta_double_prime": gp / w,
    }
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}


def crossover(omega, Gp, Gpp) -> tuple[float, float] | None:
    """Frequency and modulus where ``G' = G''`` (log-log interpolation between bracketing points, invariant to
    ascending vs descending frequency sweep direction). Returns ``None`` if the curves do not cross."""
    w, gp, gpp = as_1d(omega, "omega", 2), as_1d(Gp, "Gp", 2), as_1d(Gpp, "Gpp", 2)
    if not (w.size == gp.size == gpp.size) or np.any(w <= 0) or np.any(gp <= 0) or np.any(gpp <= 0):
        raise ValueError("omega, Gp, and Gpp must have equal lengths with positive values.")
    order = np.argsort(w)
    w, gp, gpp = w[order], gp[order], gpp[order]
    if np.any(np.diff(w) <= 0):
        raise ValueError("omega values must be distinct.")
    d = np.log(gp) - np.log(gpp)
    exact = np.nonzero(d == 0)[0]
    idx = np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
    if exact.size and (idx.size == 0 or exact[0] <= idx[0]):
        return float(w[exact[0]]), float(gp[exact[0]])
    if idx.size == 0:
        return None
    i = int(idx[0])
    f = d[i] / (d[i] - d[i + 1])
    lw = np.log(w[i]) + f * (np.log(w[i + 1]) - np.log(w[i]))
    lg = np.log(gp[i]) + f * (np.log(gp[i + 1]) - np.log(gp[i]))
    return float(np.exp(lw)), float(np.exp(lg))


def lve_limit(strain, Gp, tolerance: float = 0.05, n_plateau: int = 3) -> float | None:
    """End of the linear-viscoelastic region in an amplitude sweep: the strain at which ``G'`` has fallen by
    ``tolerance`` (default 5 %) below its low-strain plateau (mean of the lowest ``n_plateau`` strain points),
    interpolated on log scales. Immune to single-point low-torque scatter at index 0."""
    check_finite(tolerance=tolerance)
    if not (0.0 < tolerance < 1.0) or n_plateau < 1:
        raise ValueError("Require 0 < tolerance < 1 and n_plateau >= 1.")
    s, gp = as_1d(strain, "strain", n_plateau + 1), as_1d(Gp, "Gp", n_plateau + 1)
    if s.size != gp.size or np.any(s <= 0) or np.any(gp <= 0):
        raise ValueError("strain and Gp must have equal lengths with positive values.")
    order = np.argsort(s)
    s, gp = s[order], gp[order]
    plateau = float(gp[:n_plateau].mean())
    target = (1.0 - tolerance) * plateau
    if np.all(gp >= target):
        return None
    # Locate the first downward crossing from >= target to < target
    crossings = np.nonzero((gp[:-1] >= target) & (gp[1:] < target))[0]
    if crossings.size == 0:
        # All sampled points already sit below target
        return float(s[0])
    i = int(crossings[0]) + 1
    f = (np.log(gp[i - 1]) - np.log(target)) / (np.log(gp[i - 1]) - np.log(gp[i]))
    return float(np.exp(np.log(s[i - 1]) + f * (np.log(s[i]) - np.log(s[i - 1]))))


def gel_point(times, tan_delta) -> float | None:
    """Winter-Chambon gel point from multi-frequency time sweeps: at the critical gel point ``tan(delta)`` is
    independent of frequency. ``tan_delta`` has shape ``(len(times), n_frequencies)``.
    Returns ``None`` if no pair of frequency curves crosses over the measured time interval."""
    from scipy import optimize

    t = as_1d(times, "times", 3)
    td = np.asarray(tan_delta, float)
    if td.shape[0] != t.size or td.ndim != 2 or td.shape[1] < 2:
        raise ValueError("tan_delta must have shape (len(times), n_frequencies >= 2).")
    if np.any(td <= 0) or not np.all(np.isfinite(td)):
        raise ValueError("tan_delta values must be finite and positive.")
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing.")

    ltd = np.log(td)
    # Verify genuine crossing between at least one pair of frequencies across the sweep
    has_crossing = False
    n_freq = ltd.shape[1]
    for j in range(n_freq):
        for k in range(j + 1, n_freq):
            diff = ltd[:, j] - ltd[:, k]
            if np.any(diff == 0) or np.any(np.sign(diff[:-1]) * np.sign(diff[1:]) < 0):
                has_crossing = True
                break
        if has_crossing:
            break
    if not has_crossing:
        return None

    def spread(x: float) -> float:
        return float(np.std([np.interp(x, t, ltd[:, j]) for j in range(n_freq)]))

    i = int(np.argmin(np.std(ltd, axis=1)))
    lo, hi = float(t[max(i - 1, 0)]), float(t[min(i + 1, t.size - 1)])
    return float(optimize.minimize_scalar(spread, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}).x)


def winter_chambon(times, omega, Gp, Gpp) -> dict | None:
    """Full Winter-Chambon critical-gel characterization from multi-frequency ``Gp(t, w), Gpp(t, w)`` sweeps
    (shapes ``(len(times), len(omega))``): returns ``t_gel``, critical relaxation exponent
    ``n = (2 / pi) * delta(t_gel)``, frequency-independent ``tan_delta_gel``, and critical gel strength ``S``
    (Pa s^n, where ``G(t) = S t^(-n)`` and ``G'(w) = Gamma(1 - n) cos(n pi / 2) S w^n``), or ``None``."""
    t = as_1d(times, "times", 3)
    w = as_1d(omega, "omega", 2)
    if np.any(w <= 0) or np.unique(w).size != w.size:
        raise ValueError("omega must contain distinct positive frequencies.")
    gp = np.asarray(Gp, float)
    gpp = np.asarray(Gpp, float)
    check_finite(Gp=gp, Gpp=gpp)
    if gp.shape != (t.size, w.size) or gpp.shape != (t.size, w.size) or np.any(gp <= 0) or np.any(gpp <= 0):
        raise ValueError("Gp and Gpp must be positive arrays of shape (len(times), len(omega)).")
    td = gpp / gp
    tg = gel_point(t, td)
    if tg is None:
        return None
    ltd_g = float(np.mean([np.interp(tg, t, np.log(td[:, j])) for j in range(w.size)]))
    td_gel = float(np.exp(ltd_g))
    n_crit = float(2.0 * np.arctan(td_gel) / np.pi)
    gp_gel = np.array([np.exp(np.interp(tg, t, np.log(gp[:, j]))) for j in range(w.size)])
    pref = float(special.gamma(1.0 - n_crit) * np.cos(0.5 * np.pi * n_crit))
    S_gel = float(np.exp(np.mean(np.log(gp_gel / (pref * (w**n_crit)))))) if 0.0 < n_crit < 1.0 else np.nan
    return {"t_gel": tg, "n": n_crit, "tan_delta_gel": td_gel, "S": S_gel}


def moduli_from_waveforms(t, strain, stress, omega: float) -> dict:
    """First-harmonic ``G'`` and ``G''`` from sampled strain and stress waveforms at frequency ``omega`` (rad/s),
    invariant to arbitrary trigger phase offset and DC drift."""
    check_finite(omega=omega)
    if omega <= 0:
        raise ValueError("Angular frequency omega must be positive.")
    t, e, s = as_1d(t, "t", 8), as_1d(strain, "strain", 8), as_1d(stress, "stress", 8)
    if not (t.size == e.size == s.size):
        raise ValueError("t, strain, and stress must have the same length.")
    t, e, s = strip_periodic_endpoint(t, e, s, omega=omega)
    X = np.column_stack([np.sin(omega * t), np.cos(omega * t), np.ones_like(t)])
    if np.linalg.matrix_rank(X) < 3:
        raise ValueError("Fundamental Fourier basis is rank-deficient on the supplied time grid.")
    ce, cs = np.linalg.lstsq(X, e, rcond=None)[0], np.linalg.lstsq(X, s, rcond=None)[0]
    amp_e, ph_e = float(np.hypot(ce[0], ce[1])), float(np.arctan2(ce[1], ce[0]))
    if amp_e <= 0:
        raise ValueError("Strain waveform has zero fundamental amplitude at frequency omega.")
    amp_s, ph_s = float(np.hypot(cs[0], cs[1])), float(np.arctan2(cs[1], cs[0]))
    delta = float(np.angle(np.exp(1j * (ph_s - ph_e))))
    G_star = amp_s / amp_e
    return {
        "Gp": float(G_star * np.cos(delta)),
        "Gpp": float(G_star * np.sin(delta)),
        "strain_amplitude": amp_e,
        "stress_amplitude": amp_s,
        "delta_deg": float(np.degrees(delta)),
    }


def cox_merz_ratio(rate, eta, omega, eta_star) -> np.ndarray:
    """Cox-Merz rule check: steady shear viscosity ``eta(rate)`` divided by complex viscosity ``|eta*|(omega)``
    at ``omega = rate`` (log-log interpolation of ``|eta*|``, invariant to frequency-sweep ordering)."""
    r, e = as_1d(rate, "rate", 1), as_1d(eta, "eta", 1)
    w, es = as_1d(omega, "omega", 2), as_1d(eta_star, "eta_star", 2)
    if r.size != e.size or w.size != es.size or np.any(r <= 0) or np.any(e <= 0) or np.any(w <= 0) or np.any(es <= 0):
        raise ValueError("rate, eta, omega, and eta_star must be positive with matching pair lengths.")
    order = np.argsort(w)
    w, es = w[order], es[order]
    if np.any(np.diff(w) <= 0):
        raise ValueError("omega values must be distinct.")
    inside = (r >= w[0]) & (r <= w[-1])
    out = np.full(r.shape, np.nan)
    out[inside] = e[inside] / np.exp(np.interp(np.log(r[inside]), np.log(w), np.log(es)))
    return out
