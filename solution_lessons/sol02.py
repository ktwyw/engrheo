"""Worked Solutions for Chapter 02: Rheometers, Measurable Windows, and Experimental Artifacts."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(solution_header(2)),
    setup_cell(["from engrheo import datasets, fitting, geometry, models"]),
    md(
        r"""
## Exercise 1 — Capillary Constitutive Parameter Distortion Audit

**Engineering & Mathematical Strategy:**
We process `polymer_melt_capillary.csv` into three candidate $(\dot\gamma, \tau)$ datasets—raw single-die $(L/R = 10)$, Bagley-only $(\dot\gamma_a, \tau_w)$, and full Bagley + Weissenberg–Rabinowitsch $(\dot\gamma_w, \tau_w)$—fit each with a Carreau model, and evaluate relative prediction error on $[15, 2500]\ \mathrm{s^{-1}}$ against the exact generating Carreau law (where $\eta_0 = 3000\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0$, $\lambda = 0.30\ \mathrm{s}$, and $n = 0.30$ define the melt). Because the capillary sweep starts at $\dot\gamma_w \approx 10\ \mathrm{s^{-1}} > 1/\lambda = 3.33\ \mathrm{s^{-1}}$, all data sit above the Newtonian plateau knee, making $(\eta_0, \lambda)$ weakly identifiable from capillary data alone whereas high-rate viscosity and slope $n$ are sharply constrained.
"""
    ),
    code(
        r"""melt = pd.read_csv(datasets.path("polymer_melt_capillary.csv"), comment="#")
melt["L_over_R"] = melt["die_length_mm"] / melt["die_radius_mm"]
Rd = float(melt["die_radius_mm"].iloc[0]) * 1.0e-3

tau_w, app = [], []
for Q, grp in melt.groupby("flow_rate_m3_s"):
    tau_w.append(geometry.bagley(grp["L_over_R"], grp["pressure_drop_Pa"])["tau_w"])
    app.append(4.0 * Q / (np.pi * Rd**3))
tau_w, app = np.array(tau_w), np.array(app)
_, rate_w, _ = geometry.capillary(2.0 * tau_w, app * np.pi * Rd**3 / 4.0, R=Rd, L=Rd)

single = melt[melt["L_over_R"] == 10.0]
raw_rate = (4.0 * single["flow_rate_m3_s"] / (np.pi * Rd**3)).to_numpy()
raw_tau = (single["pressure_drop_Pa"] / 20.0).to_numpy()

eval_grid = np.logspace(np.log10(15.0), np.log10(2500.0), 120)
eta_true_eval = models.viscosity("carreau", eval_grid, 3000.0, 0.0, 0.30, 0.30)

fit_results = {}
for label, r_data, t_data in (
    ("Raw single die (L/R=10)", raw_rate, raw_tau),
    ("Bagley only (apparent)", app, tau_w),
    ("Bagley + Rabinowitsch", rate_w, tau_w),
):
    f = fitting.fit_flow_curve(r_data, t_data, "carreau", p0=[3000.0, 0.0, 0.30, 0.30])
    max_err = float(np.max(np.abs(f.predict_viscosity(eval_grid) / eta_true_eval - 1.0)))
    fit_results[label] = (f, max_err)
    print(
        f"{label:<25} | eta0 = {f.params['eta0']:6.0f} +/- {f.se['eta0']:5.0f} Pa s | "
        f"n = {f.params['n']:.3f} | max in-range error = {100*max_err:5.1f}%"
    )

assert fit_results["Bagley + Rabinowitsch"][1] < 0.025
assert fit_results["Bagley only (apparent)"][1] > 0.15
assert fit_results["Raw single die (L/R=10)"][1] > 0.80
assert abs(fit_results["Bagley + Rabinowitsch"][0].params["n"] - 0.30) < 0.02"""
    ),
    md(
        r"""
Within the measured capillary domain $[15, 2500]\ \mathrm{s^{-1}}$, full Bagley + Rabinowitsch processing cuts maximum viscosity error from $\sim 98\%$ (raw single die) and $\sim 19\%$ (Bagley without Rabinowitsch) down to $<1.5\%$, while the large standard error on $\eta_0$ confirms that rotational cone/plate data at $\dot\gamma \sim 0.01$-$3\ \mathrm{s^{-1}}$ must be combined with capillary data to pin down the zero-shear plateau.

## Exercise 2 — Taylor-Vortex Onset versus Low-Torque Window in Couette Cells

**Engineering & Mathematical Strategy:**
For a Couette cell with $R_i = 12.5\ \mathrm{mm}$, $R_o = 13.6\ \mathrm{mm}$, gap $d = R_o - R_i = 1.1\ \mathrm{mm}$, and $L = 37.5\ \mathrm{mm}$, the Newtonian bob shear rate per unit angular velocity is $C_{\dot\gamma} = 2 R_o^2 / (R_o^2 - R_i^2)$. At minimum torque $M_{\mathrm{min}} = 10^{-7}\ \mathrm{N\cdot m}$, the minimum measurable bob stress is $\tau_{b,\mathrm{min}} = M_{\mathrm{min}} / (2\pi R_i^2 L)$, giving $\dot\gamma_{\mathrm{min}} = \tau_{b,\mathrm{min}} / \mu$. At the upper end, setting $Ta = \Omega_{\mathrm{crit}}^2 R_i d^3 / \nu^2 = 1700$ gives $\Omega_{\mathrm{crit}} = (\mu / \rho)\sqrt{1700 / (R_i d^3)}$ and $\dot\gamma_{\mathrm{max}} = C_{\dot\gamma}\Omega_{\mathrm{crit}}$. Notice that raising viscosity $\mu$ by $6\times$ lowers $\dot\gamma_{\mathrm{min}}$ by $6\times$ *and* raises $\dot\gamma_{\mathrm{max}}$ by $\sim 5.3\times$, widening the valid dynamic range by more than $30\times$.
"""
    ),
    code(
        r"""Ri, Ro, L_bob, M_min_c = 12.5e-3, 13.6e-3, 37.5e-3, 1.0e-7
d_gap = Ro - Ri
tau_b_min, c_rate, _ = geometry.couette([M_min_c], [1.0], Ri, Ro, L_bob, correct=False)
tau_b_min, c_rate = float(tau_b_min[0]), float(c_rate[0])

couette_windows = {}
for name, mu, rho in (("Water (20 degC)", 1.0e-3, 1000.0), ("50 wt% Glycerol", 6.0e-3, 1126.0)):
    nu = mu / rho
    gdot_min = tau_b_min / mu
    omega_crit = np.sqrt(1700.0 * (nu**2) / (Ri * d_gap**3))
    gdot_max = c_rate * omega_crit
    couette_windows[name] = (gdot_min, gdot_max, omega_crit)
    print(
        f"{name:<18} | valid shear rate: [{gdot_min:5.2f}, {gdot_max:6.1f}] 1/s "
        f"(span {gdot_max/gdot_min:5.1f}x, Taylor onset {omega_crit*60/(2*np.pi):5.0f} rpm)"
    )

assert 115.0 < couette_windows["Water (20 degC)"][1] < 145.0
assert couette_windows["50 wt% Glycerol"][1] / couette_windows["50 wt% Glycerol"][0] > 30.0 * (
    couette_windows["Water (20 degC)"][1] / couette_windows["Water (20 degC)"][0]
)"""
    ),
    md(
        r"""
Water has a valid dynamic window spanning barely $[2.7, 130]\ \mathrm{s^{-1}}$ $(48\times)$ before Taylor vortices set in near $97\ \mathrm{rpm}$, whereas $50\ \mathrm{wt\%}$ glycerol spans $[0.45, 694]\ \mathrm{s^{-1}}$ $(1530\times)$.

## Exercise 3 — Weighted Mooney Regression & Sub-Yield Slip Recovery

**Engineering & Mathematical Strategy:**
Writing $x = 1/h$ and $y = \dot\gamma_a$, ordinary least squares fits $y = \dot\gamma_{\mathrm{true}} + (2 u_s) x$. Below the yield stress $(\tau_R < 120\ \mathrm{Pa})$, bulk deformation vanishes $(\dot\gamma_{\mathrm{true}} \approx 0)$, allowing clean identification of the Navier slip coefficient $\beta_s = \text{mean}(u_s / \tau_R)$ over the sub-yield stresses. Subtracting $2 \hat\beta_s \tau_R / h$ from the $h = 0.5\ \mathrm{mm}$ apparent rates above yield eliminates the noisy point-by-point high-stress differencing artifact while recovering the true Herschel–Bulkley curve cleanly.
"""
    ),
    code(
        r"""def mooney_plates_manual(gaps_m, apparent_rates) -> dict:
    x = 1.0 / np.asarray(gaps_m, dtype=float)
    y = np.asarray(apparent_rates, dtype=float)
    x_bar, y_bar = float(np.mean(x)), float(np.mean(y))
    slope = float(np.sum((x - x_bar) * (y - y_bar)) / np.sum((x - x_bar) ** 2))
    intercept = y_bar - slope * x_bar
    y_hat = intercept + slope * x
    ss_tot = float(np.sum((y - y_bar) ** 2))
    r2 = 1.0 - float(np.sum((y - y_hat) ** 2)) / ss_tot if ss_tot > 0 else 1.0
    return {"true_rate": intercept, "slip_velocity": 0.5 * slope, "r2": r2}


paste = pd.read_csv(datasets.path("toothpaste_plates_slip.csv"), comment="#")
sub_betas = []
for tau_val, grp in paste.groupby("shear_stress_Pa"):
    man = mooney_plates_manual(grp["gap_mm"] * 1.0e-3, grp["apparent_shear_rate_1_s"])
    pkg = geometry.mooney(grp["gap_mm"] * 1.0e-3, grp["apparent_shear_rate_1_s"], kind="plates")
    assert np.isclose(man["true_rate"], pkg["true_rate"], rtol=1e-11, atol=1e-11)
    assert np.isclose(man["slip_velocity"], pkg["slip_velocity"], rtol=1e-11, atol=1e-11)
    if tau_val < 120.0:
        sub_betas.append(man["slip_velocity"] / tau_val)

beta_s_est = float(np.mean(sub_betas))
print(f"Estimated Navier slip coefficient beta_s = {beta_s_est:.3e} m/(Pa s) (true 4.000e-06 m/(Pa s))")
assert abs(beta_s_est / 4.0e-6 - 1.0) < 0.03

# Reconstruct true bulk shear rate from h = 0.5 mm data above yield (tau > 120 Pa)
g05 = paste[(paste["gap_mm"] == 0.5) & (paste["shear_stress_Pa"] > 120.0)].copy()
tau_above = g05["shear_stress_Pa"].to_numpy()
rate_slip_subtracted = g05["apparent_shear_rate_1_s"].to_numpy() - 2.0 * beta_s_est * tau_above / 0.5e-3
rate_true_above = models.rate_from_stress("herschel_bulkley", tau_above, 120.0, 25.0, 0.45)
well_above = tau_above >= 160.0
max_rec_err = float(np.max(np.abs(rate_slip_subtracted[well_above] / rate_true_above[well_above] - 1.0)))
near_yield_abs_err = float(np.max(np.abs(rate_slip_subtracted[~well_above] - rate_true_above[~well_above])))
print(f"Max relative error for tau >= 160 Pa: {100*max_rec_err:.2f}% | near-yield (129.3 Pa) abs diff: {near_yield_abs_err:.3f} 1/s")
assert max_rec_err < 0.05 and near_yield_abs_err < 0.12

# Diagnostic Figure: (a) Ex 1 Capillary Carreau Fits vs Truth, (b) Ex 3 Slip-Subtracted Bulk Recovery
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)
ax1.loglog(eval_grid, eta_true_eval, "-", color=COLORS["ink"], lw=1.6, label="generating Carreau truth")
for (lbl, (f_obj, _)), col, ls in zip(
    fit_results.items(), (COLORS["crimson"], COLORS["cerulean"], COLORS["cobalt"]), ("--", "-.", ":")
):
    ax1.loglog(eval_grid, f_obj.predict_viscosity(eval_grid), ls, color=col, lw=1.6, label=lbl)
ax1.set_ylim(12.0, 2.6e3)
ax1.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Fitted viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="lower left", fontsize=7.4)
panel_label(ax1, "(a)")

r_hb = np.logspace(-1, 3, 200)
ax2.loglog(
    paste.loc[paste["gap_mm"] == 0.5, "apparent_shear_rate_1_s"],
    paste.loc[paste["gap_mm"] == 0.5, "shear_stress_Pa"],
    "s", color=COLORS["crimson"], mfc="white", mew=1.3, label="raw $h = 0.5$ mm (with slip)"
)
ax2.loglog(
    rate_slip_subtracted, tau_above,
    "o", color=COLORS["cobalt"], mfc="white", mew=1.4, label=r"slip-subtracted ($\tau > \tau_y$)"
)
ax2.loglog(
    r_hb, models.stress("herschel_bulkley", r_hb, 120.0, 25.0, 0.45),
    "-", color=COLORS["ink"], lw=1.5, label="true Herschel-Bulkley bulk"
)
ax2.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2.set_ylabel(r"Rim shear stress $\tau_R$ ($\mathrm{Pa}$)")
ax2.legend(loc="lower right", fontsize=7.6)
panel_label(ax2, "(b)")

show_figure(fig, "sol02_fig1")"""
    ),
    md(
        r"""
Panel (a) confirms that only full Bagley + Weissenberg–Rabinowitsch processing recovers the true melt viscosity across $[15, 2500]\ \mathrm{s^{-1}}$. Panel (b) demonstrates how calibrating the Navier wall-slip coefficient $\beta_s$ in the sub-yield regime cleanly restores the true bulk Herschel–Bulkley flow curve from the $h = 0.5\ \mathrm{mm}$ plate data above $\tau_y = 120\ \mathrm{Pa}$.
"""
    ),
]
