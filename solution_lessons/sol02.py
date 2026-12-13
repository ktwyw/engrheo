"""Worked Solutions for Chapter 02: Rheometers, Measurable Windows, and Experimental Artifacts."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(solution_header(2)),
    setup_cell([
        "from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter",
        "from engrheo import datasets, fitting, geometry, models",
    ]),
    md(
        r"""
## Exercise 1 — [Verify] Capillary Constitutive Parameter Distortion Audit

### Engineering & Mathematical Strategy
To quantify how incomplete capillary data processing distorts fitted constitutive parameters used in extrusion or injection-molding CFD software, we reduce `polymer_melt_capillary.csv` — with $R_d = 0.50\ \mathrm{mm} = 5.0 \times 10^{-4}\ \mathrm{m}$, $L / R_d \in \{5, 10, 20, 32\}$ — into three candidate flow curves:
1. **Raw single-die curve (**$L / R_d = 10$**):** Apparent stress $\tau_{\mathrm{raw}} = \Delta P_{10} / 20$ paired with apparent Newtonian shear rate $\dot\gamma_a = 4Q / (\pi R_d^3)$.
2. **Bagley-only curve:** Entrance-corrected land wall stress $\tau_w$ (half the slope of $\Delta P$ versus $L / R_d$ from Eq. 2.4) still paired with $\dot\gamma_a$.
3. **Full Bagley + Weissenberg–Rabinowitsch curve:** True wall stress $\tau_w$ paired with true wall shear rate $\dot\gamma_w = \dot\gamma_a (3n' + 1)/(4n')$ from Eq. (2.5), where $n' = d\ln\tau_w / d\ln\dot\gamma_a$.

We fit the four-parameter Carreau equation $\eta(\dot\gamma) = \eta_{\infty} + (\eta_0 - \eta_{\infty})[1 + (\lambda\dot\gamma)^2]^{(n-1)/2}$ to each candidate dataset and evaluate the maximum relative viscosity prediction error over the overlap rate domain $[15, 2500]\ \mathrm{s^{-1}}$ against the known generating melt — $\eta_0 = 3000\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0$, $\lambda = 0.30\ \mathrm{s}$, $n = 0.30$. Notice an essential **parameter-identifiability insight** before running the solver: at $\dot\gamma \ge 15\ \mathrm{s^{-1}}$, the dimensionless rate satisfies $\lambda\dot\gamma \ge 4.5 \gg 1$, so $(\lambda\dot\gamma)^2 \ge 20.25 \gg 1$. In this asymptotic regime, Carreau reduces approximately to $\eta(\dot\gamma) \approx (\eta_0 \lambda^{n-1})\dot\gamma^{n-1}$: the capillary data constrain the *product* $K_{\mathrm{eff}} = \eta_0 \lambda^{n-1}$ and the exponent $n$ tightly, while individual variations of $\eta_0$ and $\lambda$ trade off along the constant-$K_{\mathrm{eff}}$ ridge with large individual standard errors.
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
### Engineering Interpretation
Look closely at the two distinct lessons in the output table:
1. **High-rate CFD accuracy requires both corrections:** Fitting a Carreau model to raw $L / R_d = 10$ single-die data not only inflates predicted viscosity across $[15, 2500]\ \mathrm{s^{-1}}$ by up to $98\%$, it also corrupts the apparent power-law index upward to $\hat{n} \approx 0.382$ because the Bagley entrance factor $e(\dot\gamma_a)$ grows with shear rate. Applying Bagley without Rabinowitsch recovers the exact slope $\hat{n} = 0.299$ but leaves a $+18.9\%$ viscosity offset across the entire die-design window. Full Bagley + Rabinowitsch reduces in-range Carreau prediction error to $1.4\%$ (matching the $1\%$ synthetic barrel-pressure noise).
2. **Why polymer labs combine rotational SAOS/cone-plate with capillary data:** Even on the fully corrected capillary curve, $\hat\eta_0$ carries an uncertainty of several hundred $\mathrm{Pa\cdot s}$ — with $\pm 15\%$ to $25\%$ — because the lowest capillary wall rate $(\dot\gamma_w \approx 13\ \mathrm{s^{-1}})$ sits fourfold above the plateau onset $1 / \lambda = 3.33\ \mathrm{s^{-1}}$. Standard industrial practice measures $\dot\gamma \in [0.01, 10]\ \mathrm{s^{-1}}$ on a rotational cone/plate (or SAOS via Cox–Merz, Chapter 08) and merges those low-rate points with Bagley/Rabinowitsch capillary points over $[20, 5000]\ \mathrm{s^{-1}}$ so both $\eta_0$ and high-rate $n$ are anchored experimentally.

---

## Exercise 2 — [Diagnose] Taylor-Vortex Onset versus Low-Torque Window in Couette Cells

### Engineering & Mathematical Strategy
Convert the concentric-cylinder dimensions to strict SI: bob radius $R_i = 12.5 \times 10^{-3}\ \mathrm{m}$, cup radius $R_o = 13.6 \times 10^{-3}\ \mathrm{m}$, annular gap $d = R_o - R_i = 1.10 \times 10^{-3}\ \mathrm{m}$, immersed bob length $L = 37.5 \times 10^{-3}\ \mathrm{m}$, and minimum torque $M_{\mathrm{min}} = 0.10\ \mathrm{\mu N\cdot m} = 1.0 \times 10^{-7}\ \mathrm{N\cdot m}$.
1. **Newtonian bob geometry factors:** For a Newtonian liquid — with $n' = 1$, $s = R_i / R_o = 0.9191$ — bob stress and bob shear rate per unit shaft speed are:

$$\tau_{b,\mathrm{min}} = \frac{M_{\mathrm{min}}}{2\pi R_i^2 L}, \qquad C_{\dot\gamma} = \frac{\dot\gamma_b}{\Omega} = \frac{2}{1 - s^2} = \frac{2 R_o^2}{R_o^2 - R_i^2} = 12.885\ \mathrm{rad^{-1}}$$

   Dividing $\tau_{b,\mathrm{min}}$ by Newtonian viscosity $\mu$ gives the **low-torque shear-rate floor** $\dot\gamma_{\mathrm{min}} = \tau_{b,\mathrm{min}} / \mu$.
2. **Centrifugal Taylor-vortex ceiling:** Setting the Taylor number $Ta = \Omega_{\mathrm{crit}}^2 R_i d^3 / \nu^2 = 1700$ with kinematic viscosity $\nu = \mu / \rho$ gives the critical shaft speed and maximum laminar shear rate:

$$\Omega_{\mathrm{crit}} = \frac{\mu}{\rho}\sqrt{\frac{1700}{R_i d^3}}, \qquad \dot\gamma_{\mathrm{max}} = C_{\dot\gamma}\Omega_{\mathrm{crit}}$$

Notice the quadratic dynamic-range scaling: $\dot\gamma_{\mathrm{max}} / \dot\gamma_{\mathrm{min}} \propto \mu^2 / \rho$. Increasing viscosity sixfold from water $(1.0\ \mathrm{mPa\cdot s})$ to $50\ \mathrm{wt\%}$ glycerol $(6.0\ \mathrm{mPa\cdot s})$ simultaneously pushes the torque floor *down* sixfold and lifts the Taylor ceiling *up* by $6 / 1.126 = 5.33\times$, widening the valid shear-rate span by $6 \times 5.33 = 32\times$.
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
### Engineering Interpretation
Even on a research-grade $0.10\ \mathrm{\mu N\cdot m}$ air-bearing rheometer $(\tau_{b,\mathrm{min}} = 2.72\ \mathrm{mPa})$, pure water in an ISO standard $1.1\ \mathrm{mm}$ Couette gap has a surprisingly narrow valid window of $[2.72, 130.4]\ \mathrm{s^{-1}}$ (with $48\times$ dynamic range): above $97\ \mathrm{rpm}$ $(\dot\gamma = 130\ \mathrm{s^{-1}})$, Taylor vortices corrupt the torque upward. Simply calibrating or formulating at $6.0\ \mathrm{mPa\cdot s}$ (with $50\ \mathrm{wt\%}$ glycerol) expands the trustworthy window thirty-two-fold to $[0.45, 694.7]\ \mathrm{s^{-1}}$ — with $1533\times$ span, Taylor onset $515\ \mathrm{rpm}$. Note also a classic hardware design detail: rotating the *outer cup* while holding the inner bob stationary stabilizes the radial angular-momentum stratification against Taylor vortices up to tenfold higher Reynolds numbers, though most modern single-head drag-cup rheometers rotate the inner bob.

---

## Exercise 3 — [Extend] Weighted Mooney Regression & Sub-Yield Slip Recovery

### Engineering & Mathematical Strategy
At each constant rim stress $\tau_R$, Eq. (2.6) expresses apparent parallel-plate shear rate $\dot\gamma_{a,k}$ across gaps $h_k \in \{0.5, 1.0, 2.0\}\ \mathrm{mm}$ as an affine function $y_k = \alpha + \beta x_k$ of reciprocal gap $x_k = 1 / h_k$, where intercept $\alpha = \dot\gamma_{\mathrm{true}}(\tau_R)$ and slope $\beta = 2 u_s(\tau_R)$. Standard closed-form ordinary least squares yields:

$$\hat{\beta} = \frac{\sum_{k=1}^M (x_k - \bar{x})(y_k - \bar{y})}{\sum_{k=1}^M (x_k - \bar{x})^2}, \qquad \hat{\alpha} = \bar{y} - \hat{\beta}\bar{x}, \qquad \hat u_s = \frac{\hat{\beta}}{2}$$

As shown in Chapter 02 Figure 2.3(b), point-by-point estimation of $\hat{\alpha}$ and $\hat u_s$ loses precision above $\tau_R > 250\ \mathrm{Pa}$ because $\dot\gamma_{\mathrm{true}} \gg 2 u_s / h$. However, below the yield stress $(\tau_R < \tau_y = 120\ \mathrm{Pa})$, the bulk paste is completely rigid $(\dot\gamma_{\mathrm{true}} = 0)$, so $100\%$ of the measured shaft rotation comes from lubricating wall slip. Averaging $\hat u_s(\tau_R) / \tau_R$ across the sub-yield stress levels provides a high-precision estimate of the Navier wall-slip coefficient $\hat\beta_s$ — in $\mathrm{m\cdot Pa^{-1}\cdot s^{-1}}$. Once $\hat\beta_s$ is calibrated, we subtract the deterministic wall-slip contribution directly from the smallest-gap $(h = 0.5\ \mathrm{mm})$ sweep above yield:

$$\hat{\dot\gamma}_{\mathrm{bulk}}(\tau_R) = \dot\gamma_a(\tau_R, h) - \frac{2 \hat\beta_s \tau_R}{h} \qquad (\tau_R > \tau_y)$$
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
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
ax1.loglog(eval_grid, eta_true_eval, "-", color=COLORS["ink"], lw=1.6, label="Generating Carreau truth")
for (lbl, (f_obj, _)), col, ls in zip(
    fit_results.items(), (COLORS["crimson"], COLORS["cerulean"], COLORS["cobalt"]), ("--", "-.", ":")
):
    ax1.loglog(eval_grid, f_obj.predict_viscosity(eval_grid), ls, color=col, lw=1.6, label=lbl)
ax1.set_ylim(12.0, 2.6e3)
ax1.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Fitted viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="lower left", fontsize=7.4)
panel_label(ax1, "(a)", "Capillary Carreau fits")

r_hb = np.logspace(-1, 3, 200)
ax2.loglog(
    paste.loc[paste["gap_mm"] == 0.5, "apparent_shear_rate_1_s"],
    paste.loc[paste["gap_mm"] == 0.5, "shear_stress_Pa"],
    "s", color=COLORS["crimson"], mfc="white", mew=1.3, label="Raw $h = 0.5$ mm (with slip)"
)
ax2.loglog(
    rate_slip_subtracted, tau_above,
    "o", color=COLORS["cobalt"], mfc="white", mew=1.4, label=r"Slip-subtracted ($\tau > \tau_y$)"
)
ax2.loglog(
    r_hb, models.stress("herschel_bulkley", r_hb, 120.0, 25.0, 0.45),
    "-", color=COLORS["ink"], lw=1.5, label="True Herschel-Bulkley bulk"
)
ax2.set_ylim(50.0, 780.0)
ax2.yaxis.set_major_locator(FixedLocator([60, 100, 200, 400, 600]))
ax2.yaxis.set_major_formatter(ScalarFormatter())
ax2.yaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2.set_ylabel(r"Rim shear stress $\tau_R$ ($\mathrm{Pa}$)")
ax2.legend(loc="lower right", fontsize=7.5)
panel_label(ax2, "(b)", "Sub-yield slip subtraction")

show_figure(fig, "sol02_fig1")"""
    ),
    md(
        r"""
### Engineering Interpretation & How to Read the Solution Figure
- **Dual Payoff of Sub-Yield Slip Calibration:** Calibrating $\hat\beta_s = 3.98 \times 10^{-6}\ \mathrm{m\cdot Pa^{-1}\cdot s^{-1}}$ — within $0.6\%$ of the true $4.00 \times 10^{-6}\ \mathrm{m\cdot Pa^{-1}\cdot s^{-1}}$ — solves two industrial problems at once: (i) subtracting $2\hat\beta_s\tau_R / h$ recovers the bulk Herschel–Bulkley flow curve within $2.5\%$ for $\tau_R \ge 160\ \mathrm{Pa}$ without amplifying high-rate differencing noise, and (ii) $\hat\beta_s$ itself provides the exact smooth-wall boundary condition needed to predict plug-assisted toothpaste extrusion through smooth stainless-steel filling nozzles.
- **Panel (a) — Capillary Carreau fits (Exercise 1):** Over $[15, 2500]\ \mathrm{s^{-1}}$, the Carreau fit to raw $L / R = 10$ data (dashed crimson) sits nearly a factor of two above the dark ground-truth curve and tilts at a visibly shallower thinning slope $(\hat{n} = 0.38)$, while the Bagley-only fit (dash-dotted cerulean) runs parallel to the truth with a $+19\%$ vertical offset. Only the Bagley + Rabinowitsch fit (dotted cobalt) overlays the generating melt curve across all decades.
- **Panel (b) — Sub-yield slip subtraction (Exercise 3):** Raw $h = 0.5\ \mathrm{mm}$ measurements (open crimson squares) exhibit the classic smooth-plate sub-yield tail extending below $120\ \mathrm{Pa}$ down to $60\ \mathrm{Pa}$. Subtracting the calibrated Navier wall-slip rate shifts the post-yield points (with $\tau_R > 120\ \mathrm{Pa}$, open cobalt circles) over a full decade leftward near $129\ \mathrm{Pa}$ right onto the flat bulk Herschel–Bulkley yield plateau (solid dark curve).
"""
    ),
]
