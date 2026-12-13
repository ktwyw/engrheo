"""Worked Solutions for Chapter 06: Thixotropy."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(6)
        + r"""

## Exercise 1 — Pipeline Shutdown & Restart Pressure Envelope (`Verify`)

**Engineering & Mathematical Strategy:**  
We first calibrate `th.Params` to the full rest-probe dataset `cement_paste_step_test.csv` by masking the zero-rate rest interval (`rate > 0`). Starting from steady high-rate circulation at $\dot\gamma_0 = 100\ \mathrm{s^{-1}}$ where $\lambda_0 = k_b / (k_b + k_d \dot\gamma_0)$, quiescent structural recovery obeys $\lambda(t_{\mathrm{rest}}) = 1 - (1 - \lambda_0)\exp(-k_b t_{\mathrm{rest}})$. Axial plug equilibrium Eq. (6.4) then gives $\Delta P_{\mathrm{start}}(t_{\mathrm{rest}}) = 4 \lambda(t_{\mathrm{rest}})\tau_y L / D$, bounded above by $\Delta P_{\max} = 4 \tau_y L / D$.
"""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, thixotropy as th"]),
    code(
        r"""cem_df = pd.read_csv(datasets.path("cement_paste_step_test.csv"), comment="#")
t_cem = cem_df["time_s"].to_numpy()
rate_cem = cem_df["shear_rate_1_s"].to_numpy()
tau_cem = cem_df["shear_stress_Pa"].to_numpy()
active = rate_cem > 0.0


def pred_cem(p_vec: np.ndarray) -> np.ndarray:
    prm_i = th.Params(*p_vec)
    return th.simulate(prm_i, t_cem, rate_cem, lam0=th.equilibrium_structure(prm_i, rate_cem[0]))["stress"]


p_fit = optimize.least_squares(
    lambda p: np.log(pred_cem(p)[active] / tau_cem[active]),
    x0=[12.0, 0.3, 1.0, 0.03, 0.03],
    bounds=(1.0e-6, np.inf),
    x_scale="jac",
).x
prm_cem = th.Params(*p_fit)

D_pipe, L_pipe = 0.050, 200.0
lam0_circ = th.equilibrium_structure(prm_cem, 100.0)
t_rest_grid = np.linspace(0.0, 3600.0, 361)
lam_rest = 1.0 - (1.0 - lam0_circ) * np.exp(-prm_cem.k_build * t_rest_grid)
tau_start_grid = th.yield_stress(prm_cem, lam_rest)
dP_bar_grid = (4.0 * tau_start_grid * L_pipe / D_pipe) / 1.0e5
dP_bar_ceiling = (4.0 * prm_cem.tau_y * L_pipe / D_pipe) / 1.0e5

dP_10min = float(np.interp(600.0, t_rest_grid, dP_bar_grid))
dP_60min = float(np.interp(3600.0, t_rest_grid, dP_bar_grid))
print(f"Initial circulating structure at 100 1/s: lambda_0 = {lam0_circ:.4f}")
print(f"Restart pressure: 10 min rest = {dP_10min:.4f} bar, 60 min rest = {dP_60min:.4f} bar, ceiling = {dP_bar_ceiling:.4f} bar")

assert np.all(np.diff(dP_bar_grid) >= 0.0)
assert np.all(dP_bar_grid <= dP_bar_ceiling + 1.0e-12)
assert abs(dP_60min - dP_bar_ceiling) / dP_bar_ceiling < 1.0e-6
assert dP_10min > 0.99 * dP_bar_ceiling
"""
    ),
    md(
        r"""
## Exercise 2 — Locating Maximum Hysteresis Loop Distortion (`Diagnose`)

**Engineering & Mathematical Strategy:**  
Using `th.hysteresis_loop` on `p_paint = th.Params(3.0, 0.08, 0.40, 0.02, 0.08)` with $\dot\gamma_{\max} = 200\ \mathrm{s^{-1}}$, we maximize enclosed loop area with respect to $\log_{10} t_{\mathrm{ramp}}$ via bounded Brent optimization. Comparing $t_{\mathrm{ramp}}^{\ast}$ against $\tau_{\mathrm{break}}(\dot\gamma_{\max}) = 1 / (k_d \dot\gamma_{\max}) = 0.0625\ \mathrm{s}$ and $\tau_{\mathrm{build}} = 1 / k_b = 50.0\ \mathrm{s}$ reveals why intermediate ramps produce maximal hysteresis.
"""
    ),
    code(
        r"""p_paint = th.Params(tau_y=3.0, eta_inf=0.08, d_eta=0.40, k_build=0.02, k_break=0.08)
rate_top = 200.0
tau_break_top = 1.0 / (p_paint.k_break * rate_top)
tau_build_paint = 1.0 / p_paint.k_build

opt_ramp = optimize.minimize_scalar(
    lambda log_tr: -th.hysteresis_loop(p_paint, rate_max=rate_top, t_ramp=float(10.0 ** log_tr))["area"],
    bounds=(-2.0, 2.0),
    method="bounded",
    options={"xatol": 1e-4},
)
t_ramp_star = float(10.0 ** opt_ramp.x)
area_star = float(-opt_ramp.fun)

print(f"Optimal single-leg ramp time t_ramp* = {t_ramp_star:.3f} s -> max loop area = {area_star:.1f} Pa/s")
print(f"Dimensionless ratios: t_ramp* / tau_break(top) = {t_ramp_star / tau_break_top:.2f}, t_ramp* / tau_build = {t_ramp_star / tau_build_paint:.4f}")

assert tau_break_top < t_ramp_star < tau_build_paint
assert 2.0 < (t_ramp_star / tau_break_top) < 12.0
assert area_star > 190.0
"""
    ),
    md(
        r"""
## Exercise 3 — Stiffness & Stability of Explicit vs. Implicit Euler on Step Breakdown (`Extend`)

**Engineering & Mathematical Strategy:**  
On a constant-rate segment with effective decay rate $k_{\mathrm{eff}} = k_b + k_d \lvert\dot\gamma\rvert$, explicit forward Euler updates homogeneous perturbations by the amplification factor $G_{\mathrm{exp}} = 1 - k_{\mathrm{eff}}\Delta t$, requiring $\Delta t < \Delta t_{\mathrm{crit}} = 2 / k_{\mathrm{eff}}$ for stability and $\Delta t \le 1 / k_{\mathrm{eff}}$ for monotonicity. During the $\dot\gamma = 100\ \mathrm{s^{-1}}$ breakdown stage of our cement paste where $k_{\mathrm{eff}} \approx 2.01\ \mathrm{s^{-1}}$, we find $\Delta t_{\mathrm{crit}} \approx 0.995\ \mathrm{s}$, so $\Delta t = 1.05\ \mathrm{s}$ and $5.0\ \mathrm{s}$ diverge while implicit backward Euler with $G_{\mathrm{imp}} = 1 / (1 + k_{\mathrm{eff}}\Delta t) \in (0, 1)$ remains unconditionally stable and bounded in $[0, 1]$. Figure `sol06_fig1` plots both the pipeline restart envelope and explicit/implicit time-stepping behavior.
"""
    ),
    code(
        r"""def step_rate_schedule(ts: np.ndarray) -> np.ndarray:
    return np.where(
        ts < 200.0,
        10.0,
        np.where(ts < 400.0, 100.0, np.where(ts < 600.0, 10.0, np.where(ts < 900.0, 0.0, 1.0))),
    )


def integrate_euler_schemes(prm: th.Params, dt: float, t_end: float = 1200.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_steps = int(round(t_end / dt))
    ts = np.linspace(0.0, n_steps * dt, n_steps + 1)
    rates = step_rate_schedule(ts)
    lam0 = th.equilibrium_structure(prm, 10.0)
    lam_exp = np.empty_like(ts)
    lam_imp = np.empty_like(ts)
    lam_exp[0] = lam_imp[0] = lam0
    for i in range(n_steps):
        r_i = abs(float(rates[i]))
        k_eff = prm.k_build + prm.k_break * r_i
        lam_exp[i + 1] = lam_exp[i] + dt * (prm.k_build * (1.0 - lam_exp[i]) - prm.k_break * r_i * lam_exp[i])
        lam_imp[i + 1] = (lam_imp[i] + dt * prm.k_build) / (1.0 + dt * k_eff)
    return ts, lam_exp, lam_imp


k_eff_100 = prm_cem.k_build + prm_cem.k_break * 100.0
dt_crit = 2.0 / k_eff_100
print(f"Analytical explicit-Euler stability limit at 100 1/s: dt_crit = {dt_crit:.4f} s")

err_imp = {}
err_exp = {}
trajectories = {}
for dt_val in (0.25, 0.95, 1.05, 5.0):
    ts_d, l_exp, l_imp = integrate_euler_schemes(prm_cem, dt_val)
    l_exact = th.simulate(prm_cem, ts_d, step_rate_schedule(ts_d), lam0=th.equilibrium_structure(prm_cem, 10.0))["structure"]
    err_exp[dt_val] = float(np.max(np.abs(l_exp - l_exact)))
    err_imp[dt_val] = float(np.max(np.abs(l_imp - l_exact)))
    trajectories[dt_val] = (ts_d, l_exp, l_imp, l_exact)
    print(f"dt = {dt_val:4.2f} s: max |explicit err| = {err_exp[dt_val]:.3e}, max |implicit err| = {err_imp[dt_val]:.3e}")
    assert np.all((l_imp >= 0.0) & (l_imp <= 1.0))

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

ax1.plot(t_rest_grid / 60.0, dP_bar_grid, "-", color=COLORS["cobalt"], lw=1.8, label=r"$\Delta P_{\mathrm{start}}(t_{\mathrm{rest}})$")
ax1.axhline(dP_bar_ceiling, color=COLORS["crimson"], ls="--", lw=1.2, label=f"ceiling $4\\tau_y L/D = {dP_bar_ceiling:.2f}$ bar")
ax1.plot([10.0, 60.0], [dP_10min, dP_60min], "o", mfc="none", mec=COLORS["ink"], mew=1.3, ms=5.5, label="10 min & 60 min checks")
ax1.set(xlabel="Shutdown duration $t_{\\mathrm{rest}}$ (min)", ylabel=r"Static restart pressure $\Delta P_{\mathrm{start}}$ (bar)", xlim=(0.0, 62.0))
ax1.legend(loc="lower right", fontsize=7.6)
panel_label(ax1, "(a)", x=0.04, y=0.22)

ts_105, lexp_105, limp_105, lex_105 = trajectories[1.05]
win = (ts_105 >= 195.0) & (ts_105 <= 245.0)
ax2.plot(ts_105[win], lex_105[win], "-", color=COLORS["ink"], lw=1.7, label="exact exponential")
ax2.plot(ts_105[win], limp_105[win], "o--", mfc="none", color=COLORS["cobalt"], ms=3.8, label="implicit Euler (dt = 1.05 s)")
ax2.plot(ts_105[win], np.clip(lexp_105[win], -0.45, 1.15), "s:", mfc="none", color=COLORS["crimson"], ms=3.5, label="explicit Euler (dt = 1.05 s)")
ax2.set(xlabel="Time $t$ (s) around 100 $\\mathrm{s^{-1}}$ step", ylabel=r"Structure $\lambda(t)$ (-)", ylim=(-0.45, 0.58))
ax2.legend(loc="upper left", fontsize=7.2)
panel_label(ax2, "(b)", x=0.04, y=0.18)

show_figure(fig, "sol06_fig1")

assert dt_crit < 1.05 and dt_crit > 0.95
assert err_exp[1.05] > 10.0, "Explicit Euler must diverge above dt_crit"
assert err_imp[0.25] < err_imp[0.95] < err_imp[5.0] < 0.20
"""
    ),
]
