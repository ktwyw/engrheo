"""Fitting steady-shear models to flow curves, with parameter uncertainty and model comparison.

Flow curves span decades of shear rate and stress, and rheometer errors are roughly *relative*, so
residuals are taken on the log scale, ``r = ln(tau_model / tau_measured)``: every point counts equally,
whatever its magnitude. Standard errors come from the Gauss-Newton Jacobian covariance at the optimum.

>>> import numpy as np
>>> from engrheo import fitting, models
>>> rate = np.logspace(-1, 3, 20)
>>> fit = fitting.fit_flow_curve(rate, models.stress("power_law", rate, K=3.0, n=0.4), "power_law")
>>> [round(v, 6) for v in fit.params.values()]
[3.0, 0.4]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats

from ._common import as_1d, check_finite, table
from .models import MODELS, YIELD_STRESS_MODELS


@dataclass
class FlowFit:
    model: str
    params: dict
    se: dict
    cov: np.ndarray
    rate: np.ndarray
    stress: np.ndarray
    log_residuals: np.ndarray
    sigma: float            # standard deviation of the log residuals ~ typical relative scatter
    aic: float
    at_bound: list = field(default_factory=list)
    aicc: float = np.nan

    @property
    def n(self) -> int:
        return self.rate.size

    def predict_stress(self, rate):
        return MODELS[self.model][0](np.asarray(rate, float), *self.params.values())

    def predict_viscosity(self, rate):
        from .models import viscosity

        return viscosity(self.model, rate, *self.params.values())

    def conf_int(self, conf: float = 0.95) -> dict:
        """Wald confidence intervals (parameter +/- t * SE)."""
        t = stats.t.ppf(0.5 + conf / 2, max(self.n - len(self.params), 1))
        return {k: (float(v - t * self.se[k]), float(v + t * self.se[k])) for k, v in self.params.items()}

    def __str__(self) -> str:
        ci = self.conf_int()
        rows = [(k, v, self.se[k], ci[k][0], ci[k][1]) for k, v in self.params.items()]
        aicc_str = f", AICc {self.aicc:.2f}" if np.isfinite(self.aicc) else ""
        header = f"{self.model} fit to {self.n} points: relative scatter {100 * self.sigma:.2f} %, AIC {self.aic:.2f}"
        out = [
            f"{header}{aicc_str}",
            table(["parameter", "value", "std. error", "95% low", "95% high"], rows, ".5g"),
        ]
        if self.at_bound:
            out.append(f"note: {', '.join(self.at_bound)} at a bound - standard errors not meaningful")
        return "\n".join(out)


def _initial_guess(model: str, rate: np.ndarray, tau: np.ndarray) -> list:
    order = np.argsort(rate)
    rate, tau = rate[order], tau[order]
    if np.unique(rate).size < 2:
        raise ValueError("Flow-curve fitting requires at least two distinct shear rates.")
    eta = tau / rate
    lr, lt = np.log(rate), np.log(tau)
    n_pl, lnK = np.polyfit(lr, lt, 1)
    K, n = float(np.exp(lnK)), float(np.clip(n_pl, 0.05, 2.0))
    if model == "newtonian":
        return [float(np.median(eta))]
    if model == "power_law":
        return [K, n]
    if model == "sisko":
        return [0.1 * float(eta.min()), K, n]
    if model in ("cross", "carreau", "carreau_yasuda"):
        eta0, eta_inf = float(eta.max()), 0.01 * float(eta.min())
        half = np.nonzero(eta < 0.5 * eta0)[0]
        lam = 1.0 / float(rate[half[0]]) if half.size else 1.0 / float(rate.max())
        slope = np.polyfit(lr[-max(3, rate.size // 3) :], np.log(eta[-max(3, rate.size // 3) :]), 1)[0]
        n_hi = float(np.clip(1 + slope, 0.05, 0.95))
        return {
            "cross": [eta0, eta_inf, lam, float(np.clip(1 - n_hi, 0.2, 0.98))],
            "carreau": [eta0, eta_inf, lam, n_hi],
            "carreau_yasuda": [eta0, eta_inf, lam, 2.0, n_hi],
        }[model]
    if model == "bingham":
        mu_p, ty = np.polyfit(rate, tau, 1)
        return [max(float(ty), 0.1 * float(tau.min())), max(float(mu_p), 1e-12)]
    if model == "herschel_bulkley":
        ty = 0.8 * float(tau.min())
        n2, lnK2 = np.polyfit(lr, np.log(np.maximum(tau - ty, 1e-12 * tau.max())), 1)
        return [ty, float(np.exp(lnK2)), float(np.clip(n2, 0.05, 2.0))]
    if model == "casson":
        b, a = np.polyfit(np.sqrt(rate), np.sqrt(tau), 1)
        return [max(float(a), 1e-6) ** 2, max(float(b), 1e-6) ** 2]
    raise KeyError(model)


def fit_flow_curve(rate, stress=None, model: str = "power_law", viscosity=None, p0=None) -> FlowFit:
    """Fit a steady-shear model (see ``models.MODELS``) to a flow curve given as shear stress or as
    viscosity versus shear rate. Starting values are estimated automatically unless ``p0`` is given."""
    if model not in MODELS:
        raise KeyError(f"Unknown model {model!r}. Available: {', '.join(MODELS)}")
    r = as_1d(rate, "rate", 3)
    if (stress is None) == (viscosity is None):
        raise ValueError("Give either stress or viscosity.")
    if stress is not None:
        tau = as_1d(stress, "stress", 3)
    else:
        visc = as_1d(viscosity, "viscosity", 3)
        if visc.size != r.size:
            raise ValueError("rate and viscosity must have the same length.")
        tau = visc * r
    if r.size != tau.size:
        raise ValueError("rate and stress/viscosity must have the same length.")
    if np.any(r <= 0) or np.any(tau <= 0):
        raise ValueError("Shear rates and stresses must be positive for log-space flow-curve fitting.")
    if np.unique(r).size < 2:
        raise ValueError("Flow-curve fitting requires at least two distinct shear rates.")
    fn, names, lo, hi = MODELS[model]
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if r.size <= len(names):
        raise ValueError(f"{model} has {len(names)} parameters; need more than {len(names)} data points.")
    if p0 is not None:
        p0_arr = as_1d(p0, "p0", len(names))
        if p0_arr.size != len(names):
            raise ValueError(f"p0 for {model} must have length {len(names)}, got {p0_arr.size}.")
        start = p0_arr
    else:
        start = np.asarray(_initial_guess(model, r, tau), float)
    check_finite(start=start)
    start = np.clip(start, lo + 1e-12 * np.maximum(1, np.abs(lo)), np.where(np.isfinite(hi), hi - 1e-9, np.inf))

    def resid(p):
        with np.errstate(all="ignore"):
            m = fn(r, *p)
        return np.log(np.where(m > 0, m, 1e-300) / tau)

    sol = optimize.least_squares(
        resid, start, bounds=(lo, hi), x_scale="jac", ftol=1e-14, xtol=1e-14, gtol=1e-14, max_nfev=20000
    )
    p, res = sol.x, sol.fun
    dof = r.size - p.size
    s2 = float(res @ res) / dof
    scale = np.maximum(np.maximum(np.abs(start), np.abs(p)), 1e-30)
    at_bound = [
        nm
        for nm, v, a, b, sc in zip(names, p, lo, hi, scale)
        if abs(v - a) <= max(1e-6 * sc, 1e-10) or (np.isfinite(b) and abs(b - v) <= max(1e-6 * sc, 1e-10))
    ]
    try:
        cov = s2 * np.linalg.inv(sol.jac.T @ sol.jac)
    except np.linalg.LinAlgError:
        cov = np.full((p.size, p.size), np.nan)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    aic = r.size * np.log(max(float(res @ res) / r.size, np.finfo(float).tiny)) + 2 * p.size
    k_eff = p.size + 1
    aicc = aic + (2 * k_eff * (k_eff + 1)) / (r.size - k_eff - 1) if r.size > k_eff + 1 else np.nan
    return FlowFit(
        model,
        dict(zip(names, map(float, p))),
        dict(zip(names, map(float, se))),
        cov,
        r,
        tau,
        res,
        float(np.sqrt(s2)),
        float(aic),
        at_bound,
        float(aicc),
    )


def compare_models(
    rate,
    stress=None,
    models=("power_law", "carreau", "cross", "sisko"),
    viscosity=None,
    *,
    criterion: str = "aic",
):
    """Fit several models and rank them by ``criterion`` (``"aic"`` default, or small-sample ``"aicc"``;
    lower is better, differences below ~2 are not meaningful). Returns ``(sorted fits, text table)``."""
    crit = criterion.lower()
    if crit not in ("aic", "aicc"):
        raise ValueError("criterion must be 'aic' or 'aicc'.")
    fits = []
    for m in models:
        try:
            fits.append(fit_flow_curve(rate, stress, m, viscosity=viscosity))
        except (ValueError, RuntimeError) as exc:
            warnings.warn(f"Model {m!r} could not be fitted: {exc}", RuntimeWarning, stacklevel=2)
    if not fits:
        raise RuntimeError("No candidate model converged on the supplied flow curve.")
    use_aicc = crit == "aicc" and all(np.isfinite(f.aicc) for f in fits)
    key_fn = (lambda f: f.aicc) if use_aicc else (lambda f: f.aic)
    fits = sorted(fits, key=key_fn)
    best = key_fn(fits[0])
    delta_col = "delta AICc" if use_aicc else "delta AIC"
    rows = [
        (
            f.model,
            len(f.params),
            100 * f.sigma,
            f.aic,
            f.aicc,
            key_fn(f) - best,
            "yes" if f.model in YIELD_STRESS_MODELS else "no",
        )
        for f in fits
    ]
    return fits, table(["model", "parameters", "scatter %", "AIC", "AICc", delta_col, "yield stress"], rows, ".4g")
