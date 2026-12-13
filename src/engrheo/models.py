"""Steady-shear (generalised Newtonian and viscoplastic) models: shear stress, viscosity, and rate inversion.

All functions accept signed or zero shear rates ``rate`` (1/s) and return signed shear stress ``tau`` (Pa)
satisfying exact odd symmetry ``tau(-rate) = -tau(rate)`` and ``tau(0) = 0``, while ``viscosity`` returns
even apparent viscosity ``eta(-rate) = eta(rate) >= 0`` with exact zero-rate plateaus. Parameters use SI units.

>>> from engrheo import models
>>> round(float(models.stress("herschel_bulkley", 10.0, tau_y=5.0, K=2.0, n=0.5)), 4)
11.3246
>>> round(float(models.viscosity("carreau", 0.0, eta0=10.0, eta_inf=0.0, lam=1.0, n=0.5)), 6)
10.0
"""

from __future__ import annotations

import numpy as np

from ._common import check_finite


def _out(val, ref):
    return float(val) if np.ndim(ref) == 0 else val


def newtonian(rate, mu):
    """Newtonian liquid: ``tau = mu * rate``."""
    check_finite(rate=rate, mu=mu)
    if mu < 0:
        raise ValueError("Viscosity mu must be non-negative.")
    r = np.asarray(rate, dtype=float)
    return _out(mu * r, rate)


def power_law(rate, K, n):
    """Signed Ostwald-de Waele power law: ``tau = sgn(rate) * K * |rate|^n``."""
    check_finite(rate=rate, K=K, n=n)
    if K < 0 or n <= 0:
        raise ValueError("Require K >= 0 and n > 0.")
    r = np.asarray(rate, dtype=float)
    return _out(np.sign(r) * K * (np.abs(r) ** n), rate)


def cross(rate, eta0, eta_inf, lam, m):
    """Signed Cross model: ``eta(rate) = eta_inf + (eta0 - eta_inf) / (1 + (lam * |rate|)^m)``."""
    check_finite(rate=rate, eta0=eta0, eta_inf=eta_inf, lam=lam, m=m)
    if eta0 < 0 or eta_inf < 0 or lam < 0 or m <= 0:
        raise ValueError("Require eta0, eta_inf, lam >= 0 and m > 0.")
    if eta_inf == 0 and m > 1.0 and eta0 > 0 and lam > 0:
        raise ValueError("Cross model with eta_inf = 0 and m > 1 is non-monotonic (d tau / d rate < 0 at high rate).")
    r = np.asarray(rate, dtype=float)
    eta = eta_inf + (eta0 - eta_inf) / (1.0 + (lam * np.abs(r)) ** m)
    return _out(eta * r, rate)


def carreau(rate, eta0, eta_inf, lam, n):
    """Signed Carreau model: ``eta(rate) = eta_inf + (eta0 - eta_inf) * [1 + (lam * rate)^2]^((n - 1)/2)``."""
    check_finite(rate=rate, eta0=eta0, eta_inf=eta_inf, lam=lam, n=n)
    if eta0 < 0 or eta_inf < 0 or lam < 0 or n <= 0:
        raise ValueError("Require eta0, eta_inf, lam >= 0 and n > 0.")
    r = np.asarray(rate, dtype=float)
    lr = lam * np.abs(r)
    # Overflow-safe log evaluation for extreme shear rates (|lam * rate| >> 1e150)
    log_term = 0.5 * (n - 1.0) * np.log1p(lr * lr) if np.all(lr < 1.0e150) else (n - 1.0) * np.where(
        lr > 1.0e150, np.log(np.maximum(lr, 1.0)), 0.5 * np.log1p(np.minimum(lr, 1.0e150) ** 2)
    )
    eta = eta_inf + (eta0 - eta_inf) * np.exp(log_term)
    return _out(eta * r, rate)


def carreau_yasuda(rate, eta0, eta_inf, lam, a, n):
    """Signed Carreau-Yasuda model: ``eta(rate) = eta_inf + (eta0 - eta_inf) * [1 + (lam * |rate|)^a]^((n - 1)/a)``."""
    check_finite(rate=rate, eta0=eta0, eta_inf=eta_inf, lam=lam, a=a, n=n)
    if eta0 < 0 or eta_inf < 0 or lam < 0 or a <= 0 or n <= 0:
        raise ValueError("Require eta0, eta_inf, lam >= 0 and a, n > 0.")
    r = np.asarray(rate, dtype=float)
    lr = lam * np.abs(r)
    cap = 700.0 / max(float(a), 1.0)
    log_lr = np.log(np.maximum(lr, 1.0e-300))
    log_term = np.where(
        a * log_lr > 50.0,
        (n - 1.0) * log_lr,
        ((n - 1.0) / a) * np.log1p(np.exp(np.minimum(a * log_lr, cap))),
    )
    log_term = np.where(lr == 0.0, 0.0, log_term)
    eta = eta_inf + (eta0 - eta_inf) * np.exp(log_term)
    return _out(eta * r, rate)


def sisko(rate, eta_inf, K, n):
    """Signed Sisko model: ``tau = eta_inf * rate + sgn(rate) * K * |rate|^n``."""
    check_finite(rate=rate, eta_inf=eta_inf, K=K, n=n)
    if eta_inf < 0 or K < 0 or n <= 0:
        raise ValueError("Require eta_inf, K >= 0 and n > 0.")
    r = np.asarray(rate, dtype=float)
    return _out(eta_inf * r + np.sign(r) * K * (np.abs(r) ** n), rate)


def bingham(rate, tau_y, mu_p):
    """Signed ideal Bingham plastic (zero active stress at ``rate == 0``): ``tau = sgn(rate) * tau_y + mu_p * rate``."""
    check_finite(rate=rate, tau_y=tau_y, mu_p=mu_p)
    if tau_y < 0 or mu_p < 0:
        raise ValueError("Require tau_y >= 0 and mu_p >= 0.")
    r = np.asarray(rate, dtype=float)
    return _out(np.where(r == 0.0, 0.0, np.sign(r) * tau_y + mu_p * r), rate)


def herschel_bulkley(rate, tau_y, K, n):
    """Signed Herschel-Bulkley model (``tau(0) = 0``): ``tau = sgn(rate) * (tau_y + K * |rate|^n)``."""
    check_finite(rate=rate, tau_y=tau_y, K=K, n=n)
    if tau_y < 0 or K < 0 or n <= 0:
        raise ValueError("Require tau_y, K >= 0 and n > 0.")
    r = np.asarray(rate, dtype=float)
    return _out(np.where(r == 0.0, 0.0, np.sign(r) * (tau_y + K * (np.abs(r) ** n))), rate)


def casson(rate, tau_y, eta_c):
    """Signed Casson model (``tau(0) = 0``): ``tau = sgn(rate) * (sqrt(tau_y) + sqrt(eta_c * |rate|))^2``."""
    check_finite(rate=rate, tau_y=tau_y, eta_c=eta_c)
    if tau_y < 0 or eta_c < 0:
        raise ValueError("Require tau_y >= 0 and eta_c >= 0.")
    r = np.asarray(rate, dtype=float)
    mag = (np.sqrt(tau_y) + np.sqrt(eta_c * np.abs(r))) ** 2
    return _out(np.where(r == 0.0, 0.0, np.sign(r) * mag), rate)


# name -> (function, parameter names, lower bounds, upper bounds)
MODELS = {
    "newtonian": (newtonian, ("mu",), (0,), (np.inf,)),
    "power_law": (power_law, ("K", "n"), (0, 0.01), (np.inf, 3.0)),
    "cross": (cross, ("eta0", "eta_inf", "lam", "m"), (0, 0, 0, 0.05), (np.inf, np.inf, np.inf, 1.0)),
    "carreau": (carreau, ("eta0", "eta_inf", "lam", "n"), (0, 0, 0, 0.01), (np.inf, np.inf, np.inf, 1.5)),
    "carreau_yasuda": (
        carreau_yasuda,
        ("eta0", "eta_inf", "lam", "a", "n"),
        (0, 0, 0, 0.1, 0.01),
        (np.inf, np.inf, np.inf, 10.0, 1.5),
    ),
    "sisko": (sisko, ("eta_inf", "K", "n"), (0, 0, 0.01), (np.inf, np.inf, 1.5)),
    "bingham": (bingham, ("tau_y", "mu_p"), (0, 0), (np.inf, np.inf)),
    "herschel_bulkley": (herschel_bulkley, ("tau_y", "K", "n"), (0, 0, 0.01), (np.inf, np.inf, 3.0)),
    "casson": (casson, ("tau_y", "eta_c"), (0, 0), (np.inf, np.inf)),
}
YIELD_STRESS_MODELS = ("bingham", "herschel_bulkley", "casson")


def _model(name: str):
    if name not in MODELS:
        raise KeyError(f"Unknown model {name!r}. Available: {', '.join(MODELS)}")
    return MODELS[name]


def _parse_params(name: str, args: tuple, kwargs: dict) -> tuple:
    _, names, *_ = _model(name)
    if kwargs:
        if args:
            raise TypeError("Give the parameters either by position or by name.")
        missing = set(names) - set(kwargs)
        if missing:
            raise TypeError(f"Missing parameter(s) for {name}: {', '.join(sorted(missing))}")
        unknown = set(kwargs) - set(names)
        if unknown:
            raise TypeError(f"Unexpected parameter(s) for {name}: {', '.join(sorted(unknown))}")
        args = tuple(kwargs[k] for k in names)
    if len(args) != len(names):
        raise TypeError(f"{name} needs {len(names)} parameters {names}, got {len(args)}.")
    return args


def parameter_names(name: str) -> tuple[str, ...]:
    """Names of a model's parameters, in order."""
    return _model(name)[1]


def stress(name: str, rate, *args, **kwargs):
    """Signed shear stress of model ``name`` at shear rate(s) ``rate`` (parameters by position or name)."""
    fn, *_ = _model(name)
    p = _parse_params(name, args, kwargs)
    r = np.asarray(rate, dtype=float)
    if not np.all(np.isfinite(r)):
        raise ValueError("Shear rates must be finite.")
    return _out(fn(r, *p), rate)


def _zero_rate_viscosity(name: str, p: tuple) -> float:
    if name == "newtonian":
        return float(p[0])
    if name in ("cross", "carreau", "carreau_yasuda"):
        return float(p[0])
    if name == "power_law":
        K, n = p
        if K == 0:
            return 0.0
        return np.inf if n < 1.0 else (float(K) if n == 1.0 else 0.0)
    if name == "sisko":
        eta_inf, K, n = p
        if K == 0:
            return float(eta_inf)
        return np.inf if n < 1.0 else (float(eta_inf + K) if n == 1.0 else float(eta_inf))
    if name == "bingham":
        tau_y, mu_p = p
        return np.inf if tau_y > 0 else float(mu_p)
    if name == "herschel_bulkley":
        tau_y, K, n = p
        if tau_y > 0:
            return np.inf
        return _zero_rate_viscosity("power_law", (K, n))
    if name == "casson":
        tau_y, eta_c = p
        return np.inf if tau_y > 0 else float(eta_c)
    raise KeyError(name)


def viscosity(name: str, rate, *args, **kwargs):
    """Even apparent viscosity ``tau / rate`` (Pa s), with exact analytical limit at ``rate == 0``."""
    p = _parse_params(name, args, kwargs)
    r = np.asarray(rate, dtype=float)
    tau = np.asarray(stress(name, r, *p), dtype=float)
    eta0 = _zero_rate_viscosity(name, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = np.where(r == 0.0, eta0, tau / r)
    return _out(eta, rate)


def rate_from_stress(name: str, tau, *args, **kwargs):
    """Signed inverse of ``stress``: shear rate at which model ``name`` carries shear stress ``tau``
    (zero inside ``|tau| <= tau_y`` for yield-stress models). Scale-invariant across arbitrary stress magnitudes."""
    from scipy import optimize

    fn, *_ = _model(name)
    p = _parse_params(name, args, kwargs)
    # Trigger parameter validation once upfront (e.g. non-monotonic Cross m > 1, eta_inf = 0)
    fn(1.0, *p)

    t_in = np.asarray(tau, dtype=float)
    if not np.all(np.isfinite(t_in)):
        raise ValueError("Shear stress tau must be finite.")
    t = np.atleast_1d(t_in)
    sgn = np.sign(t)
    tabs = np.abs(t)

    if name == "newtonian":
        if p[0] <= 0:
            raise ValueError("Require mu > 0 to invert Newtonian stress.")
        mag = tabs / p[0]
    elif name == "power_law":
        if p[0] <= 0:
            raise ValueError("Require K > 0 to invert power-law stress.")
        mag = (tabs / p[0]) ** (1.0 / p[1])
    elif name == "bingham":
        if p[1] <= 0:
            raise ValueError("Require mu_p > 0 to invert Bingham stress above yield.")
        mag = np.maximum(tabs - p[0], 0.0) / p[1]
    elif name == "herschel_bulkley":
        if p[1] <= 0:
            raise ValueError("Require K > 0 to invert Herschel-Bulkley stress above yield.")
        mag = (np.maximum(tabs - p[0], 0.0) / p[1]) ** (1.0 / p[2])
    elif name == "casson":
        if p[1] <= 0:
            raise ValueError("Require eta_c > 0 to invert Casson stress above yield.")
        mag = np.maximum(np.sqrt(tabs) - np.sqrt(p[0]), 0.0) ** 2 / p[1]
    else:
        if p[0] <= 0 and p[1] <= 0:
            raise ValueError(f"Model {name!r} has identically zero viscosity; stress inversion is undefined.")
        if name == "cross" and p[1] == 0 and p[3] == 1.0 and p[2] > 0:
            tau_max = p[0] / p[2]
            if np.any(tabs >= tau_max):
                raise ValueError(
                    f"Cross model with eta_inf = 0 and m = 1 saturates at tau_max = eta0 / lam = {tau_max}; "
                    "cannot invert |tau| >= tau_max."
                )
        eta_ref = max(float(p[0]), float(p[1]), 1.0e-300)

        def one(ti: float) -> float:
            if ti == 0.0:
                return 0.0
            guess = max(ti / eta_ref, np.finfo(float).tiny * 10.0)
            lo = guess
            while lo > np.finfo(float).tiny and float(fn(lo, *p)) > ti:
                lo *= 0.1
            if float(fn(lo, *p)) > ti:
                lo = 0.0
            hi = max(guess, np.finfo(float).tiny * 10.0)
            for _ in range(400):
                f_hi = float(fn(hi, *p))
                if f_hi >= ti:
                    break
                hi *= 10.0
            else:
                raise ValueError(f"Could not bracket stress {ti} for model {name!r} with parameters {p}.")
            return float(optimize.brentq(lambda g: float(fn(g, *p)) - ti, lo, hi, xtol=1e-14 * hi + 1e-300, rtol=1e-13))

        mag = np.array([one(float(ti)) for ti in tabs], dtype=float)

    out = sgn * mag
    return float(out[0]) if np.ndim(tau) == 0 else out.reshape(t_in.shape)
