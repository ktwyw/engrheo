"""Small helpers shared by the modules."""

from __future__ import annotations

import numpy as np


def as_1d(x, name: str = "x", min_n: int = 1) -> np.ndarray:
    """Convert to a 1-D float array and check it (finite values, at least ``min_n`` of them)."""
    a = np.asarray(x, dtype=float).ravel()
    if a.size < min_n:
        raise ValueError(f"{name} needs at least {min_n} values, got {a.size}.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return a


def check_finite(**kw) -> None:
    """Raise ``ValueError`` if any supplied scalar or array contains ``NaN`` or ``Inf``."""
    for k, v in kw.items():
        if v is not None and not np.all(np.isfinite(np.asarray(v, dtype=float))):
            raise ValueError(f"{k} must be finite, got {v!r}.")


def strip_periodic_endpoint(t: np.ndarray, *signals: np.ndarray, omega: float):
    """Drop a duplicate final periodic endpoint when uniformly sampled ``t`` spans an exact integer
    number of periods ``2 pi / omega`` (e.g. ``np.linspace(0, k * T, k * N + 1)``), preserving exact
    discrete Fourier orthogonality."""
    if t.size >= 9 and np.all(np.diff(t) > 0):
        period = 2.0 * np.pi / omega
        span = float(t[-1] - t[0])
        n_per = round(span / period)
        if n_per >= 1 and abs(span - n_per * period) <= 1.0e-7 * period:
            dt = span / (t.size - 1)
            if np.allclose(np.diff(t), dt, rtol=1.0e-5, atol=1.0e-12 * period):
                return (t[:-1], *(sig[:-1] for sig in signals))
    return (t, *signals)


def log_slope(x, y) -> np.ndarray:
    """Local slope d ln y / d ln x at every point (second-order differences on the log scale; works
    for unevenly spaced data). Used by the rheometer corrections, which need n' = d ln(torque)/d ln(rate)."""
    xa, ya = as_1d(x, "x", 3), as_1d(y, "y", 3)
    if xa.size != ya.size:
        raise ValueError(f"x and y must have the same length, got {xa.size} and {ya.size}.")
    if np.any(xa <= 0) or np.any(np.diff(xa) <= 0):
        raise ValueError("x must be strictly increasing and positive.")
    if np.any(ya <= 0):
        raise ValueError("y must be strictly positive for logarithmic differentiation.")
    return np.gradient(np.log(ya), np.log(xa))


def table(headers, rows, floatfmt: str = ".4g") -> str:
    """Plain-text table (no dependencies)."""
    def fmt(v):
        return format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
    cells = [[fmt(v) for v in r] for r in rows]
    widths = [max(len(str(h)), *(len(r[i]) for r in cells)) if cells else len(str(h)) for i, h in enumerate(headers)]
    line = "  ".join(str(h).rjust(w) for h, w in zip(headers, widths))
    return "\n".join([line, "-" * len(line)] + ["  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in cells])
