"""Worked Solutions for Chapter 04: Yield-Stress Fluids: Field Formulas vs. Viscoplastic Protocols."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(solution_header(4)),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, fitting, geometry, models"]),
    md(
        r"""
## Exercise 1 — Oilfield Low-Shear Yield Point $\mathrm{LSYP}$ versus API $\mathrm{YP}$ and Herschel–Bulkley

**Engineering & Mathematical Strategy:**
Linearly extrapolating the $6\ \mathrm{rpm}$ and $3\ \mathrm{rpm}$ Fann 35 dial readings to $0\ \mathrm{rpm}$ gives $\theta_0 = \theta_3 - (\theta_6 - \theta_3) = 2\theta_3 - \theta_6$. Note a classic oilfield unit subtlety in `geometry`: the exact B1–F1 stress factor is $0.5113\ \mathrm{Pa/deg}$ (or $1.0678\ \mathrm{lbf/100\ ft^2}$ per degree), whereas field charts treat $1^{\circ}$ nominally as $1\ \mathrm{lbf/100\ ft^2}$ $(0.4788\ \mathrm{Pa/deg})$. We evaluate both $LSYP_{\mathrm{field}} = 0.4788(2\theta_3 - \theta_6)$ and $LSYP_{\mathrm{exact}} = 0.5113(2\theta_3 - \theta_6)$, compare them against API $\mathrm{YP}$ and Herschel–Bulkley fits, and quantify how API $\mathrm{YP}$ dangerously overestimates static suspension capacity $d_{\mathrm{max}} \propto \tau_y / (\Delta\rho\ g)$.
"""
    ),
    code(
        r"""mud = pd.read_csv(datasets.path("drilling_mud_fann.csv"), comment="#")
th = dict(zip(mud["rpm"], mud["dial_reading_deg"]))

api = geometry.api_bingham(th[600], th[300])
lsyp_field = (2.0 * th[3] - th[6]) * 0.4788
lsyp_exact = (2.0 * th[3] - th[6]) * geometry.FANN_PA_PER_DEGREE

tau_m, rate_m = geometry.fann35(mud["rpm"].to_numpy(), mud["dial_reading_deg"].to_numpy())
idx = np.argsort(rate_m)
hb_fit = fitting.fit_flow_curve(rate_m[idx], tau_m[idx], "herschel_bulkley")

Rb, Rr, L_b = 0.017245, 0.018415, 0.038
omega_m = mud["rpm"].to_numpy(dtype=float) * 2.0 * np.pi / 60.0
M_m = 2.0 * np.pi * Rb**2 * L_b * tau_m
sol_c = optimize.least_squares(
    lambda p: np.log(np.maximum(geometry.couette_speed("herschel_bulkley", tuple(p), M_m, Rb, Rr, L_b), 1e-12) / omega_m),
    [hb_fit.params["tau_y"], hb_fit.params["K"], hb_fit.params["n"]],
    bounds=([0.0, 1e-6, 0.05], [0.999 * float(tau_m.min()), 50.0, 2.0]),
    x_scale="jac",
)
ty_couette = float(sol_c.x[0])

ty_true = 4.80
drho_cut, g_acc = 1600.0, 9.81  # drilled rock cuttings excess density ~1600 kg/m3

estimates = [
    ("API YP (600/300 rpm)", api["tau_y"]),
    ("LSYP field (0.4788 Pa/deg)", lsyp_field),
    ("LSYP exact (0.5113 Pa/deg)", lsyp_exact),
    ("HB fit (Newtonian rates)", hb_fit.params["tau_y"]),
    ("HB fit (Exact Couette gap)", ty_couette),
    ("Generating Truth", ty_true),
]
for label, val in estimates:
    rel_e = 100.0 * (val / ty_true - 1.0)
    h_film = 1e3 * val / (drho_cut * g_acc)
    print(f"{label:<28} | tau_y = {val:5.2f} Pa ({rel_e:+6.1f}%) | characteristic support scale = {h_film:.3f} mm")

assert abs(lsyp_field - ty_true) < 0.50
assert api["tau_y"] > 2.4 * ty_true"""
    ),
    md(
        r"""
Both $\mathrm{LSYP}$ conventions — $5.27\ \mathrm{Pa}$ and $5.62\ \mathrm{Pa}$ — and the full six-speed Herschel–Bulkley inversions — $4.7$ to $5.1\ \mathrm{Pa}$ — bracket the true $4.80\ \mathrm{Pa}$ yield stress closely, whereas API $\mathrm{YP}$ $(12.21\ \mathrm{Pa})$ overpredicts cuttings suspension capacity by $+154\%$.

## Exercise 2 — Rate-Window Truncation Hazard on Extrapolated Yield Stress

**Engineering & Mathematical Strategy:**
We refit `chocolate_casson.csv` with the three-parameter Herschel–Bulkley model while progressively discarding low-shear observations across $\dot\gamma_{\mathrm{min}} \in \{2.0, 5.8, 11.9\}\ \mathrm{s^{-1}}$. In a three-parameter model $\tau = \tau_y + K\dot\gamma^n$, once $\dot\gamma_{\mathrm{min}}$ lies well above the yield knee, variations in $\tau_y$ can be traded off against $(K, n)$ with almost no penalty over the remaining high-rate points, causing $\mathrm{SE}(\hat\tau_y)$ to blow up dramatically.
"""
    ),
    code(
        r"""choc = pd.read_csv(datasets.path("chocolate_casson.csv"), comment="#")
rc, tc = choc["shear_rate_1_s"].to_numpy(), choc["shear_stress_Pa"].to_numpy()

trunc_results = []
for g_min in (2.0, 5.8, 11.9):
    mask = rc >= g_min
    f_hb = fitting.fit_flow_curve(rc[mask], tc[mask], "herschel_bulkley")
    trunc_results.append((g_min, int(mask.sum()), f_hb.params["tau_y"], f_hb.se["tau_y"], f_hb))
    print(
        f"rate >= {g_min:4.1f} 1/s (N = {int(mask.sum()):2d}) | "
        f"tau_y = {f_hb.params['tau_y']:6.2f} +/- {f_hb.se['tau_y']:6.2f} Pa"
    )

# Standard error inflates strongly when low-rate anchor points are dropped
assert trunc_results[-1][3] > 2.0 * trunc_results[0][3]"""
    ),
    md(
        r"""
Dropping the points below $12\ \mathrm{s^{-1}}$ more than doubles the uncertainty on $\hat\tau_y$, underscoring why chocolate standards mandate fixed low-rate measurement points down to $2\ \mathrm{s^{-1}}$ or lower.

## Exercise 3 — Wide-Gap Concrete Couette Plug Simulator & OLS vs. Log-Space Bingham Fit

**Engineering & Mathematical Strategy:**
In a wide-gap coaxial concrete rheometer (with $R_i = 0.100\ \mathrm{m}$, $R_o = 0.150\ \mathrm{m}$, and $L = 0.200\ \mathrm{m}$ dimensions), stress decays by $(R_o/R_i)^2 = 2.25\times$ across the gap. Consequently, the entire annulus yields only when bob stress reaches $\tau_{b,\mathrm{full}} = (R_o/R_i)^2 \tau_y = 2.25 \times 600 = 1350\ \mathrm{Pa}$. Substituting $\tau_{b,\mathrm{full}}$ and $r_{\mathrm{top}} = R_o$ into the Reiner–Riwlin equation (Eq. 4.6) gives the exact critical shaft speed:

$$\Omega_{\mathrm{full}} = \frac{\tau_y}{2\mu_p}\left[\left(\frac{R_o}{R_i}\right)^2 - 1 - 2\ln\left(\frac{R_o}{R_i}\right)\right]$$

We verify this closed-form threshold against `geometry.couette_speed`, compare OLS versus log-space Bingham regression on `concrete_flow_curve.csv`, and plot both Exercise 2's truncation divergence and Exercise 3's concrete dead-zone plug curve in Figure `sol04_fig1`.
"""
    ),
    code(
        r"""conc = pd.read_csv(datasets.path("concrete_flow_curve.csv"), comment="#")
r_conc, t_conc = conc["shear_rate_1_s"].to_numpy(), conc["shear_stress_Pa"].to_numpy()

mup_ols, ty_ols = np.polyfit(r_conc, t_conc, 1)
fit_bing_log = fitting.fit_flow_curve(r_conc, t_conc, "bingham")
print(f"Concrete OLS (linear stress) : tau_y = {ty_ols:.1f} Pa | mu_p = {mup_ols:.2f} Pa s")
print(f"Concrete MLE (log residuals) : tau_y = {fit_bing_log.params['tau_y']:.1f} Pa | mu_p = {fit_bing_log.params['mu_p']:.2f} Pa s")
assert abs(ty_ols - fit_bing_log.params["tau_y"]) < 25.0  # Close because stress spans only ~2x

# Wide-gap concrete rheometer dead-zone simulation (Ri = 100 mm, Ro = 150 mm, L = 200 mm)
Ri_c, Ro_c, L_c = 0.100, 0.150, 0.200
ty_c, mup_c = 600.0, 45.0
tau_b_full = ty_c * (Ro_c / Ri_c) ** 2
M_full = 2.0 * np.pi * Ri_c**2 * L_c * tau_b_full

omega_full_exact = (ty_c / (2.0 * mup_c)) * ((Ro_c / Ri_c) ** 2 - 1.0 - 2.0 * np.log(Ro_c / Ri_c))
omega_full_quad = geometry.couette_speed("bingham", (ty_c, mup_c), M_full, Ri_c, Ro_c, L_c)
assert np.isclose(omega_full_exact, omega_full_quad, rtol=1e-12)
rev_s_full = omega_full_exact / (2.0 * np.pi)
print(f"\nFull-gap concrete yielding requires tau_b >= {tau_b_full:.0f} Pa -> Omega >= {omega_full_exact:.3f} rad/s ({rev_s_full:.3f} rev/s)")

rev_s_grid = np.linspace(0.05, 1.50, 60)
M_yield_c = 2.0 * np.pi * Ri_c**2 * L_c * ty_c
tb_vs_speed, plug_pct = [], []
for rps in rev_s_grid:
    om_t = 2.0 * np.pi * rps
    M_t = optimize.brentq(
        lambda m: geometry.couette_speed("bingham", (ty_c, mup_c), m, Ri_c, Ro_c, L_c) - om_t,
        M_yield_c * 1.00001,
        50.0 * M_full,
    )
    tb_t = M_t / (2.0 * np.pi * Ri_c**2 * L_c)
    ry_t = min(Ro_c, Ri_c * np.sqrt(tb_t / ty_c))
    tb_vs_speed.append(tb_t)
    plug_pct.append(100.0 * (Ro_c - ry_t) / (Ro_c - Ri_c))  # Unyielded dead-zone percentage

plug_pct = np.array(plug_pct)
assert plug_pct[0] > 50.0 and plug_pct[-1] == 0.0

# Diagnostic Figure: (a) Ex 2 Chocolate Truncation Extrapolations, (b) Ex 3 Wide-Gap Concrete Dead-Zone Plug
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)
r_ext = np.linspace(0.0, 52.0, 250)
ax1.plot(rc, tc, "o", color=COLORS["ink"], mfc="white", mew=1.3, label="synthetic observations")
for (g_min, _, ty_v, se_v, f_obj), col, ls in zip(
    trunc_results, (COLORS["cobalt"], COLORS["cerulean"], COLORS["crimson"]), ("-", "-.", "--")
):
    y_c = np.where(r_ext == 0.0, ty_v, f_obj.predict_stress(np.maximum(r_ext, 1e-9)))
    ax1.plot(r_ext, y_c, ls, color=col, lw=1.6, label=rf"$\dot\gamma \geq {g_min:g}$ ($\tau_y={ty_v:.1f}\pm{se_v:.1f}$)")
ax1.set_xlim(0.0, 52.0)
ax1.set_ylim(0.0, 195.0)
ax1.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Shear stress $\tau$ ($\mathrm{Pa}$)")
ax1.legend(loc="lower right", fontsize=7.2)
panel_label(ax1, "(a)")

ax2.plot(rev_s_grid, plug_pct, "-", color=COLORS["crimson"], lw=1.7, label="unyielded outer dead-zone")
ax2.axvline(rev_s_full, color=COLORS["cobalt"], ls="--", lw=1.4, label=f"full yield ({rev_s_full:.2f} rev/s)")
ax2.fill_between(rev_s_grid, 0.0, plug_pct, color=COLORS["peach"], alpha=0.50)
ax2.set_xlim(0.05, 1.50)
ax2.set_ylim(0.0, 85.0)
ax2.set_xlabel(r"Inner cylinder speed $N$ ($\mathrm{rev\cdot s^{-1}}$)")
ax2.set_ylabel(r"Unyielded outer plug thickness (%)")
ax2.legend(loc="upper right", fontsize=7.8)
panel_label(ax2, "(b)")

show_figure(fig, "sol04_fig1")"""
    ),
    md(
        r"""
Panel (a) shows how truncating low-rate observations widens the uncertainty of extrapolated $\hat\tau_y$. Panel (b) reveals a crucial practical hazard in wide-gap concrete rheometry $(R_o / R_i = 1.5)$: below $N_{\mathrm{full}} = 0.47\ \mathrm{rev\cdot s^{-1}}$, an unyielded dead-zone ring of stagnant concrete occupies up to $65\%$ of the outer gap, making linear torque-vs-speed regressions below $0.47\ \mathrm{rev\cdot s^{-1}}$ strongly biased unless the Reiner–Riwlin plug zone is explicitly integrated.
"""
    ),
]
