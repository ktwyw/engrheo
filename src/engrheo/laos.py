"""Large-amplitude oscillatory shear (LAOS): phase-aligned Fourier-transform rheology and the Chebyshev
decomposition of Ewoldt, Hosoi & McKinley (J. Rheol. 52, 1427-1458, 2008).

Given any single-frequency sinusoidal strain ``gamma(t) = gamma_0 * sin(omega * t + phi_0) + c_0`` (including
arbitrary trigger delay ``phi_0`` or cosine exports ``gamma_0 * cos(omega * t)``), the time origin is first
shifted to ``theta(t) = omega * t + phi_0`` so ``gamma(t) - c_0 = gamma_0 * sin(theta)`` (Ewoldt et al. 2008,
Eqs. 3-4). The periodic stress is then expanded in odd harmonics of ``theta``:
    ``stress = gamma_0 * sum_{n odd} [G'_n sin(n theta) + G''_n cos(n theta)]``
Elastic Chebyshev coefficients ``e_n = G'_n (-1)^((n-1)/2)``; viscous ``v_n = G''_n / omega``. Material measures:
    ``G'_M = sum n G'_n``                 (minimum-strain tangent modulus)
    ``G'_L = sum G'_n (-1)^((n-1)/2)``    (large-strain secant modulus)
    ``S = (G'_L - G'_M) / G'_L``          (``> 0``: intracycle strain stiffening)
    ``T = (eta'_L - eta'_M) / eta'_L``    (``> 0``: intracycle shear thickening)

>>> import numpy as np
>>> from engrheo import laos
>>> t = np.linspace(0, 2 * np.pi, 512, endpoint=False)
>>> r = laos.chebyshev(t, 0.5 * np.sin(t), 100 * (0.5 * np.sin(t) + (0.5 * np.sin(t))**3), omega=1.0)
>>> round(r["G_L"], 6), round(r["G_M"], 6)
(125.0, 100.0)
"""

from __future__ import annotations

import numpy as np

from ._common import as_1d, check_finite, strip_periodic_endpoint


def harmonics(t, strain, stress, omega: float, n_max: int = 9) -> dict:
    """Phase-aligned odd-harmonic moduli ``G'_n, G''_n`` (``n = 1, 3, ..., n_max``) by least squares over
    whole steady cycles, plus fundamental strain amplitude ``gamma_0``, strain phase ``phase_rad``, and ``I3/I1``."""
    check_finite(omega=omega)
    if omega <= 0 or n_max < 1:
        raise ValueError("Require omega > 0 and n_max >= 1.")
    t, g, s = as_1d(t, "t", 8), as_1d(strain, "strain", 8), as_1d(stress, "stress", 8)
    if not (t.size == g.size == s.size):
        raise ValueError("t, strain, and stress must have the same length.")
    t, g, s = strip_periodic_endpoint(t, g, s, omega=omega)
    ns = np.arange(1, n_max + 1, 2)
    min_samples = max(8, 2 * ns.size + 2)
    if t.size < min_samples:
        raise ValueError(f"Need at least {min_samples} samples to fit odd harmonics up to n_max={n_max}, got {t.size}.")
    base = np.column_stack([np.sin(omega * t), np.cos(omega * t), np.ones_like(t)])
    if np.linalg.matrix_rank(base) < 3:
        raise ValueError("Fundamental Fourier basis is rank-deficient on the supplied time grid.")
    cg = np.linalg.lstsq(base, g, rcond=None)[0]
    gamma0 = float(np.hypot(cg[0], cg[1]))
    if gamma0 <= 0:
        raise ValueError("Strain waveform has zero fundamental amplitude at frequency omega.")
    phi0 = float(np.arctan2(cg[1], cg[0]))
    theta = omega * t + phi0

    X = np.column_stack([f(n * theta) for n in ns for f in (np.sin, np.cos)] + [np.ones_like(t)])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("Odd-harmonic Fourier basis is rank-deficient on the supplied time grid (check Nyquist).")
    c = np.linalg.lstsq(X, s, rcond=None)[0]
    Gp, Gpp = c[0:-1:2] / gamma0, c[1:-1:2] / gamma0
    intensity = np.hypot(Gp, Gpp)
    ratio = float(intensity[1] / intensity[0]) if (ns.size > 1 and intensity[0] > 0) else 0.0
    return {
        "n": ns,
        "Gp": Gp,
        "Gpp": Gpp,
        "strain_amplitude": gamma0,
        "phase_rad": phi0,
        "I3_I1": ratio,
    }


def chebyshev(t, strain, stress, omega: float, n_max: int = 9) -> dict:
    """Phase-aligned Chebyshev coefficients ``(e_n, v_n)`` and Ewoldt-Hosoi-McKinley LAOS material measures
    ``(G'_M, G'_L, eta'_M, eta'_L, S, T)``."""
    h = harmonics(t, strain, stress, omega, n_max)
    n, Gp, Gpp = h["n"], h["Gp"], h["Gpp"]
    sign = (-1.0) ** ((n - 1) // 2)
    e, v = Gp * sign, Gpp / omega
    G_M, G_L = float(np.sum(n * Gp)), float(np.sum(e))
    eta_M, eta_L = float(np.sum(n * v * sign)), float(np.sum(v))

    # Guard IEEE roundoff division 0/0 on purely viscous fluids (G'_L = 0) or purely elastic springs (eta'_L = 0)
    g_scale = max(float(np.hypot(Gp[0], Gpp[0])), float(np.max(np.abs(stress))) / h["strain_amplitude"], 1.0e-30)
    eta_scale = g_scale / omega
    S = 0.0 if abs(G_L) <= 1.0e-11 * g_scale else (G_L - G_M) / G_L
    T = 0.0 if abs(eta_L) <= 1.0e-11 * eta_scale else (eta_L - eta_M) / eta_L
    return {
        "n": n,
        "e": e,
        "v": v,
        "G_M": G_M,
        "G_L": G_L,
        "eta_M": eta_M,
        "eta_L": eta_L,
        "S": float(S),
        "T": float(T),
        "I3_I1": h["I3_I1"],
        "strain_amplitude": h["strain_amplitude"],
        "phase_rad": h["phase_rad"],
    }
