"""Worked Solutions for Chapter 00: Python for Rheology Data and Unit Discipline."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(solution_header(0)),
    setup_cell(["from engrheo import datasets, geometry, models"]),
    md(
        r"""
## Exercise 1 — Transducer Low-Torque Audit

**Engineering & Mathematical Strategy:**
For a cone-and-plate fixture of radius $R$ at minimum reliable torque $M_{\mathrm{min}} = 1.0 \times 10^{-6}\ \mathrm{N\cdot m}$, Eq. (0.2) sets a constant minimum stress floor $\tau_{\mathrm{min}}(R) = 3M_{\mathrm{min}} / (2\pi R^3)$ and a rate-dependent viscosity floor $\eta_{\mathrm{min}}(\dot\gamma; R) = \tau_{\mathrm{min}}(R) / \dot\gamma$. Because $\tau_{\mathrm{min}} \propto R^{-3}$, halving the cone radius from $25\ \mathrm{mm}$ to $12.5\ \mathrm{mm}$ raises the minimum measurable stress eightfold. We compute both floors via `geometry.cone_plate` and verify the exact $2^3 = 8$ scaling ratio and minimum signal-to-floor safety margins across the Tier 2 `xanthan_flow_curve.csv` dataset.
"""
    ),
    code(
        r"""df = pd.read_csv(datasets.path("xanthan_flow_curve.csv"), comment="#")
rate = df["shear_rate_1_s"].to_numpy()
tau = df["shear_stress_Pa"].to_numpy()
eta = df["viscosity_Pa_s"].to_numpy()
torque = df["torque_Nm"].to_numpy()

M_min = 1.0e-6  # 1 uN m
beta = np.radians(1.0)
tau_min_25, _ = geometry.cone_plate(M_min, 1.0, R=0.025, theta=beta)
tau_min_12, _ = geometry.cone_plate(M_min, 1.0, R=0.0125, theta=beta)

assert np.isclose(tau_min_12 / tau_min_25, 8.0, rtol=1e-12)

eta_floor_25 = tau_min_25 / rate
eta_floor_12 = tau_min_12 / rate
margin_25 = float(np.min(eta / eta_floor_25))
margin_12 = float(np.min(eta / eta_floor_12))

print(f"R = 25.0 mm: tau_min = {tau_min_25*1e3:.3f} mPa | min safety factor = {margin_25:.2f}x at {rate[np.argmin(eta/eta_floor_25)]:.3g} 1/s")
print(f"R = 12.5 mm: tau_min = {tau_min_12*1e3:.3f} mPa | min safety factor = {margin_12:.2f}x at {rate[np.argmin(eta/eta_floor_12)]:.3g} 1/s")

assert margin_25 > 10.0
assert np.isclose(margin_25 / margin_12, 8.0, rtol=1e-12)"""
    ),
    md(
        r"""
With the $R = 25\ \mathrm{mm}$ cone, the lowest point — at $\dot\gamma = 0.01\ \mathrm{s^{-1}}$ and $M \approx 11.2\ \mathrm{\mu N\cdot m}$ — sits $11.2\times$ above the $1\ \mathrm{\mu N\cdot m}$ torque floor. Switching to the $R = 12.5\ \mathrm{mm}$ cone raises $\tau_{\mathrm{min}}$ from $30.6\ \mathrm{mPa}$ to $244.5\ \mathrm{mPa}$, shrinking the safety margin at $0.01\ \mathrm{s^{-1}}$ to $1.40\times$—dangerously close to transducer drift.

## Exercise 2 — Unit-Prefix & Column-Order Corruption Audit

**Engineering & Mathematical Strategy:**
First we verify that `np.loadtxt` with `delimiter=","` and `skiprows=3` matches the pandas table identically. Next we construct the vendor-corrupted array where rotational speed is reported in $\mathrm{rpm}$ instead of $\dot\gamma$ in $\mathrm{s^{-1}}$, viscosity in $\mathrm{mPa\cdot s}$, and torque in $\mathrm{\mu N\cdot m}$. By computing the empirical ratios $c_{\eta} = \eta_{\mathrm{raw}} / (\tau_{\mathrm{raw}} / \dot\gamma_{\mathrm{SI}})$ and $c_M = M_{\mathrm{raw}} / (\frac{2}{3}\pi R^3 \tau_{\mathrm{raw}})$ alongside the kinematic conversion $\dot\gamma_{\mathrm{SI}} = (2\pi N_{\mathrm{rpm}} / 60) / \beta$, we automatically recover the unit multipliers $10^3$ (corresponding to $\mathrm{mPa\cdot s}$ per $\mathrm{Pa\cdot s}$ unit) and $10^6$ (corresponding to $\mathrm{\mu N\cdot m}$ per $\mathrm{N\cdot m}$ unit).
"""
    ),
    code(
        r"""arr_np = np.loadtxt(datasets.path("xanthan_flow_curve.csv"), delimiter=",", skiprows=3)
assert arr_np.shape == df.shape
assert np.allclose(arr_np, df.to_numpy(), rtol=1e-13, atol=0.0)

# Emulate corrupted vendor export: [speed_rpm, stress_Pa, viscosity_mPas, torque_uNm]
corrupted = np.column_stack([
    (rate * beta) * 60.0 / (2.0 * np.pi),  # rpm
    tau,                                    # Pa
    eta * 1.0e3,                            # mPa s (cP)
    torque * 1.0e6,                         # uN m
])

# Automated mechanical audit
rate_recovered = (corrupted[:, 0] * 2.0 * np.pi / 60.0) / beta
eta_unit_factor = float(np.median(corrupted[:, 2] / (corrupted[:, 1] / rate_recovered)))
M_si_expected = (2.0 * np.pi * (0.025**3) / 3.0) * corrupted[:, 1]
torque_unit_factor = float(np.median(corrupted[:, 3] / M_si_expected))

print(f"Detected viscosity multiplier : {eta_unit_factor:.1f} (1000 => mPa s)")
print(f"Detected torque multiplier    : {torque_unit_factor:.1f} (1e6  => uN m)")
assert np.allclose(rate_recovered, rate, rtol=1e-12)
assert np.isclose(eta_unit_factor, 1.0e3, rtol=1e-4)
assert np.isclose(torque_unit_factor, 1.0e6, rtol=1e-4)"""
    ),
    md(
        r"""
The mechanical identities isolate both unit-prefix errors — $10^3$ on viscosity and $10^6$ on torque — without relying on text labels.

## Exercise 3 — Piecewise Log-Log Interpolator & Grid-Refinement Convergence Study

**Engineering & Mathematical Strategy:**
A smooth function $Y(X) = \ln\eta(e^X)$ interpolated linearly across uniform logarithmic spacing $h = \Delta(\ln\dot\gamma) = \ln(10)/N_{\mathrm{dec}}$ incurs a pointwise truncation error bounded by $\frac{1}{8} h^2 \max \lvert Y''(X)\rvert = O(N_{\mathrm{dec}}^{-2})$, where $Y''(X)$ peaks near the Carreau knee $\dot\gamma \approx 1/\lambda$. We implement `loglog_interp` with strict domain validation, evaluate both linear-axis and log-log interpolation errors on $[0.02, 500]\ \mathrm{s^{-1}}$ across $N_{\mathrm{dec}} \in \{2, 4, 8, 16\}$ points per decade, verify second-order convergence, and plot both Exercise 1's low-torque audit and Exercise 3's convergence curve in a two-panel diagnostic figure.
"""
    ),
    code(
        r"""def loglog_interp(rate_query, rate_data, y_data):
    rq = np.asarray(rate_query, dtype=float)
    rd = np.asarray(rate_data, dtype=float)
    yd = np.asarray(y_data, dtype=float)
    if np.any(rq <= 0) or np.any(rd <= 0) or np.any(yd <= 0):
        raise ValueError("loglog_interp requires strictly positive coordinates and values.")
    if np.any(np.diff(rd) <= 0):
        raise ValueError("rate_data must be strictly increasing.")
    if np.min(rq) < rd[0] or np.max(rq) > rd[-1]:
        raise ValueError("Extrapolation outside [rate_data[0], rate_data[-1]] is forbidden.")
    out = np.exp(np.interp(np.log(rq), np.log(rd), np.log(yd)))
    return float(out) if np.ndim(rate_query) == 0 else out


# Verify domain guardrails
try:
    loglog_interp(2000.0, rate, eta)
    raise AssertionError("Expected ValueError on out-of-bounds query")
except ValueError:
    pass

# Convergence study on exact Carreau law (Tier 1 grid-refinement verification)
q_grid = np.logspace(np.log10(0.02), np.log10(500.0), 1200)
eta_q_exact = models.viscosity("carreau", q_grid, 35.0, 0.002, 12.0, 0.25)

pts_per_dec = np.array([2, 4, 8, 16])
err_lin_max, err_log_max = [], []
for nd in pts_per_dec:
    n_nodes = 5 * nd + 1
    r_nodes = np.logspace(-2, 3, n_nodes)
    e_nodes = models.viscosity("carreau", r_nodes, 35.0, 0.002, 12.0, 0.25)
    e_lin = np.interp(q_grid, r_nodes, e_nodes)
    e_log = loglog_interp(q_grid, r_nodes, e_nodes)
    err_lin_max.append(float(np.max(np.abs(e_lin - eta_q_exact) / eta_q_exact)))
    err_log_max.append(float(np.max(np.abs(e_log - eta_q_exact) / eta_q_exact)))

err_lin_max = np.array(err_lin_max)
err_log_max = np.array(err_log_max)
obs_order = float(np.log2(err_log_max[-2] / err_log_max[-1]))
print("Points/decade :", pts_per_dec.tolist())
print("Linear max err:", [round(x, 5) for x in err_lin_max])
print("Loglog max err:", [round(x, 5) for x in err_log_max])
print(f"Observed log-log refinement order (8 -> 16 pts/dec): p = {obs_order:.2f}")

assert 1.90 <= obs_order <= 2.10
assert np.all(err_log_max < 0.30 * err_lin_max)

# Diagnostic Figure: (a) Exercise 1 Low-Torque Floors, (b) Exercise 3 Interpolation Convergence
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)
ax1.loglog(
    rate, eta, "o", color=COLORS["cobalt"], mfc="white", mew=1.3,
    label="synthetic observations (Tier 2)"
)
ax1.loglog(rate, eta_floor_25, "--", color=COLORS["ink"], lw=1.4, label=r"$R = 25\ \mathrm{mm}$ floor ($1\ \mu\mathrm{N\cdot m}$)")
ax1.loglog(rate, eta_floor_12, "-.", color=COLORS["crimson"], lw=1.5, label=r"$R = 12.5\ \mathrm{mm}$ floor ($1\ \mu\mathrm{N\cdot m}$)")
ax1.fill_between(rate, 1e-4, eta_floor_12, color=COLORS["peach"], alpha=0.55)
ax1.set_ylim(1e-2, 1e2)
ax1.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="lower left", fontsize=7.8)
panel_label(ax1, "(a)")

ax2.loglog(pts_per_dec, err_lin_max, "s--", color=COLORS["crimson"], mfc="white", mew=1.3, label="linear-axis interp.")
ax2.loglog(pts_per_dec, err_log_max, "o-", color=COLORS["cobalt"], mfc="white", mew=1.3, label="log-log interp. (Eq. 0.4)")
slope_triangle(ax2, x0=5.0, y0=0.008, slope=-2.0, width_decades=0.32, label=r"$N_{\mathrm{dec}}^{-2}$", above=False)
ax2.set_ylim(6.0e-4, 0.45)
ax2.set_xticks([2, 4, 8, 16])
ax2.xaxis.set_major_formatter(plt.ScalarFormatter())
ax2.xaxis.set_minor_formatter(plt.NullFormatter())
ax2.set_xlabel(r"Sampling density $N_{\mathrm{dec}}$ ($\mathrm{points/decade}$)")
ax2.set_ylabel(r"Max relative error $L_{\infty}$ ($-$)")
ax2.legend(loc="upper right")
panel_label(ax2, "(b)")

show_figure(fig, "sol00_fig1")"""
    ),
    md(
        r"""
Panel (a) confirms that while all points in `xanthan_flow_curve.csv` clear both $1\ \mathrm{\mu N\cdot m}$ floors, halving the cone radius sacrifices nearly a full decade of low-torque dynamic range. Panel (b) demonstrates clean second-order $O(N_{\mathrm{dec}}^{-2})$ convergence for both schemes, with log-log interpolation reducing maximum full-domain relative error by $3.5\times$ to $4.6\times$ at every grid resolution (and vanishing identically inside pure power-law segments).
"""
    ),
]
