"""Worked Solutions for Chapter 04: Yield-Stress Fluids: Field Formulas vs. Viscoplastic Protocols."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(solution_header(4)),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, fitting, geometry, models"]),
    md(
        r"""
## Exercise 1 — [Verify] Oilfield Low-Shear Yield Point $\mathrm{LSYP}$ versus API $\mathrm{YP}$ and Herschel–Bulkley

### Engineering & Mathematical Strategy
Because API $\mathrm{YP} = 2\theta_{300} - \theta_{600}$ projects a high-shear secant across $511$ and $1021\ \mathrm{s^{-1}}$ straight back to $\dot\gamma = 0$, API RP 13D (2017) introduced the two-point **Low-Shear Yield Point** $(\mathrm{LSYP})$ anchored at the two lowest Fann 35 speeds — with $N = 3\ \mathrm{rpm} \approx 5.11\ \mathrm{s^{-1}}$ and $N = 6\ \mathrm{rpm} \approx 10.21\ \mathrm{s^{-1}}$. Extrapolating linearly across equal $3\ \mathrm{rpm}$ steps down to $0\ \mathrm{rpm}$ gives the zero-speed dial intercept $\theta_0 = \theta_3 - (\theta_6 - \theta_3) = 2\theta_3 - \theta_6$.

Notice an important oilfield metrology nuance documented in `engrheo.geometry`:
1. **Nominal field convention (`LSYP_field`):** Treats $1^{\circ}$ of Fann dial deflection on the R1–B1–F1 spring assembly as $1\ \mathrm{lbf / 100\ ft^2} = 0.4788\ \mathrm{Pa}$, giving $\tau_{y,\mathrm{LSYP,field}} = 0.4788(2\theta_3 - \theta_6)$.
2. **Exact mechanical bob-stress convention (`LSYP_exact`):** Multiplies by the exact mechanical spring/bob area constant $k_{\mathrm{spring}} / (2\pi R_i^2 L) = 0.5113\ \mathrm{Pa/deg}$ — `geometry.FANN_PA_PER_DEGREE`, $6.8\%$ higher than $0.4788$ — giving $\tau_{y,\mathrm{LSYP,exact}} = 2\tau_{b,3} - \tau_{b,6} = 0.5113(2\theta_3 - \theta_6)$.

To connect each yield-stress estimate directly to static borehole solids suspension during pump shutdowns, we evaluate the characteristic vertical support length scale $h_{\mathrm{support}} = \tau_y / (\Delta\rho_{\mathrm{cut}}\ g)$ for drilled rock cuttings with buoyant density excess $\Delta\rho_{\mathrm{cut}} = 1600\ \mathrm{kg\cdot m^{-3}}$ — $g = 9.81\ \mathrm{m\cdot s^{-2}}$; note that for spherical cuttings of diameter $d$, static entrapment requires $\frac{1}{6}\Delta\rho_{\mathrm{cut}} g d \lesssim Y_c \tau_y$ with critical gravity-yield parameter $Y_c \approx 0.05$ to $0.14$, so maximum suspended particle diameter $d_{\mathrm{max}} \approx 6 Y_c h_{\mathrm{support}}$ scales linearly with $h_{\mathrm{support}}$.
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
### Engineering Interpretation
Compare the errors across the five estimators:
- **Exact Couette-gap Herschel–Bulkley inversion** recovers $\hat\tau_y = 4.89\ \mathrm{Pa}$ (with $+1.8\%$ error, well inside $0.5^{\circ} \approx 0.26\ \mathrm{Pa}$ dial quantization).
- **Newtonian-rate Herschel–Bulkley** gives $5.06\ \mathrm{Pa}$ $(+5.4\%)$, and **two-point** $\mathrm{LSYP}$ gives $5.27\ \mathrm{Pa}$ (with $+9.7\%$ field factor) or $5.62\ \mathrm{Pa}$ (with $+17.2\%$ exact stress factor) because a secant through $5.1$ and $10.2\ \mathrm{s^{-1}}$ on a concave-down $n = 0.62$ curve still sits slightly above the curved descent to $\dot\gamma = 0$. Incidentally, the $6.8\%$ downward offset of the legacy $0.4788\ \mathrm{Pa/deg}$ field conversion fortuitously cancels part of the positive linear-secant bias on $\mathrm{LSYP}$.
- **API** $\mathrm{YP}$ **(**$600/300\ \mathrm{rpm}$**)** predicts $12.21\ \mathrm{Pa}$ $(+154.3\%)$, overpredicting static cuttings and barite suspension scale — with $0.778\ \mathrm{mm}$ vs. $0.306\ \mathrm{mm}$ — by more than $2.5$-fold. On a rig site without a laptop solver, $\mathrm{LSYP} = 2\theta_3 - \theta_6$ is a vastly safer quick check for static sag risk than API $\mathrm{YP}$, and should always be paired with direct $10$-second and $10$-minute Fann gel-strength start-up peaks (Chapter 06) to capture thixotropic aging during tripping or logging shutdowns.

---

## Exercise 2 — [Diagnose] Rate-Window Truncation Hazard on Extrapolated Yield Stress

### Engineering & Mathematical Strategy
Why do standard viscoplastic test protocols (such as ICA Method 46 for chocolate) specify strict low-shear anchor points down to $\dot\gamma_{\mathrm{min}} \le 2\ \mathrm{s^{-1}}$? Consider fitting the three-parameter Herschel–Bulkley model $\tau(\dot\gamma) = \tau_y + K\dot\gamma^n$ over a truncated rate window $[\dot\gamma_{\mathrm{min}}, 50]\ \mathrm{s^{-1}}$ when $\dot\gamma_{\mathrm{min}}$ moves progressively upward from $2.0\ \mathrm{s^{-1}}$ $(N = 10)$ to $5.8\ \mathrm{s^{-1}}$ $(N = 7)$ and $11.9\ \mathrm{s^{-1}}$ $(N = 5)$.

Inspect the logarithmic sensitivity derivative with respect to $\tau_y$:

$$\frac{\partial\ln\tau}{\partial\tau_y} = \frac{1}{\tau_y + K\dot\gamma^n}$$

At high shear rates where $K\dot\gamma^n \gg \tau_y$, $\partial\ln\tau / \partial\tau_y$ becomes small and nearly collinear with variations in $(K, n)$: raising $\tau_y$ by $+4\ \mathrm{Pa}$ while slightly lowering $K$ and increasing $n$ produces almost the exact same stress trajectory over $[12, 50]\ \mathrm{s^{-1}}$. Consequently, the Fisher information matrix $\mathbf{J}^{\mathsf{T}}\mathbf{J}$ becomes nearly singular as $\dot\gamma_{\mathrm{min}}$ rises, causing $\mathrm{SE}(\hat\tau_y)$ to blow up rapidly.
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
### Engineering Interpretation
Look at the progression printed above as low-rate anchors are discarded:
- With the full $10$-point window $(\dot\gamma \ge 2.0\ \mathrm{s^{-1}})$, Herschel–Bulkley estimates $\hat\tau_y = 17.7 \pm 1.3\ \mathrm{Pa}$ — already $5.7\ \mathrm{Pa}$ above the generating Casson $12.0\ \mathrm{Pa}$ truth because Herschel–Bulkley's power-law curvature differs from Casson's $\dot\gamma^{1/2}$ cross-term below $2\ \mathrm{s^{-1}}$.
- Dropping the bottom three points — with $\dot\gamma \ge 5.8\ \mathrm{s^{-1}}$, $N = 7$ — jumps $\hat\tau_y$ to $24.6 \pm 3.2\ \mathrm{Pa}$, more than doubling $\mathrm{SE}(\hat\tau_y)$.
- Dropping the bottom five points — with $\dot\gamma \ge 11.9\ \mathrm{s^{-1}}$, $N = 5$ — inflates $\mathrm{SE}(\hat\tau_y)$ more than **sevenfold** to $\pm 9.9\ \mathrm{Pa}$ — $95\%$ Student-$t$ interval width $\pm 42.6\ \mathrm{Pa}$ with $N - 3 = 2$ degrees of freedom, spanning negative values up to $66\ \mathrm{Pa}$. Whenever low-torque noise or limited spindle speeds restrict measurements to $\dot\gamma_{\mathrm{min}} \ge 10\ \mathrm{s^{-1}}$, fitting a three-parameter Herschel–Bulkley model produces an unidentifiable extrapolated $\hat\tau_y$; either acquire low-shear points down to $0.1$-$1\ \mathrm{s^{-1}}$ or constrain curvature using a physically grounded two-parameter model (such as Casson for chocolate).

---

## Exercise 3 — [Extend] Wide-Gap Concrete Couette Plug Simulator & OLS vs. Log-Space Bingham Fit

### Engineering & Mathematical Strategy
First, compare linear-stress OLS (`np.polyfit(r_conc, t_conc, 1)`) against log-residual MLE (`fitting.fit_flow_curve(..., "bingham")`) on `concrete_flow_curve.csv`. Unlike the five-decade xanthan sweep of Chapter 03 (where stress varied by $100\times$ and OLS failed at low rates), fresh concrete over $\dot\gamma \in [1, 20]\ \mathrm{s^{-1}}$ has stresses spanning only $[645, 1500]\ \mathrm{Pa}$ (with $\approx 2.3\times$ dynamic range), so OLS and log-residual MLE yield consistent estimates within random experimental scatter.

Second, consider testing this concrete — with $\tau_y = 600\ \mathrm{Pa}$, $\mu_p = 45.0\ \mathrm{Pa\cdot s}$ — inside a wide-gap coaxial concrete rheometer (with $R_i = 0.100\ \mathrm{m}$, $R_o = 0.150\ \mathrm{m}$, $L = 0.200\ \mathrm{m}$, annular gap $R_o - R_i = 50\ \mathrm{mm}$ chosen to clear $10\ \mathrm{mm}$ gravel aggregate). Because stress drops across the gap as $\tau(r) = \tau_b (R_i / r)^2$, the outer concrete wall at $r = R_o$ reaches $\tau_y$ only when bob stress reaches:

$$\tau_{b,\mathrm{full}} = \left(\frac{R_o}{R_i}\right)^2 \tau_y = (1.50)^2 (600\ \mathrm{Pa}) = 1350\ \mathrm{Pa}$$

Substituting $\tau_b = (R_o / R_i)^2 \tau_y$ and $r_{\mathrm{top}} = R_o$ into the Reiner–Riwlin equation (Eq. 4.6) yields the exact critical angular velocity $\Omega_{\mathrm{full}}$ above which dead-zone plugs disappear:

$$\Omega_{\mathrm{full}} = \frac{\tau_y}{2\mu_p}\left[\left(\frac{R_o}{R_i}\right)^2 - 1 - 2\ln\left(\frac{R_o}{R_i}\right)\right]$$

For any controlled rotor speed $N_{\mathrm{rps}} \in [0.05, 1.50]\ \mathrm{rev\cdot s^{-1}}$ $(\Omega = 2\pi N_{\mathrm{rps}})$, we invert $\Omega(M) = \Omega$ via Brent's root-finder (`scipy.optimize.brentq`), locate the active yield radius $r_y = \min(R_o, R_i\sqrt{\tau_b / \tau_y})$, and compute the unyielded outer dead-zone percentage $100(R_o - r_y)/(R_o - R_i)$.
"""
    ),
    code(
        r"""conc = pd.read_csv(datasets.path("concrete_flow_curve.csv"), comment="#")
r_conc, t_conc = conc["shear_rate_1_s"].to_numpy(), conc["shear_stress_Pa"].to_numpy()

mup_ols, ty_ols = np.polyfit(r_conc, t_conc, 1)
fit_bing_log = fitting.fit_flow_curve(r_conc, t_conc, "bingham")
print(f"Concrete OLS (linear stress) : tau_y = {ty_ols:.1f} Pa | mu_p = {mup_ols:.2f} Pa s")
print(f"Concrete MLE (log residuals) : tau_y = {fit_bing_log.params['tau_y']:.1f} Pa | mu_p = {fit_bing_log.params['mu_p']:.2f} Pa s")
assert abs(ty_ols - fit_bing_log.params["tau_y"]) < 25.0  # Close because stress spans only ~2.3x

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
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
r_ext = np.linspace(0.0, 52.0, 250)
ax1.plot(rc, tc, "o", color=COLORS["ink"], mfc="white", mew=1.3, label="Synthetic observations")
for (g_min, _, ty_v, se_v, f_obj), col, ls in zip(
    trunc_results, (COLORS["cobalt"], COLORS["cerulean"], COLORS["crimson"]), ("-", "-.", "--")
):
    y_c = np.where(r_ext == 0.0, ty_v, f_obj.predict_stress(np.maximum(r_ext, 1e-9)))
    ax1.plot(r_ext, y_c, ls, color=col, lw=1.6, label=rf"$\dot\gamma \geq {g_min:g}$ ($\tau_y={ty_v:.1f}\pm{se_v:.1f}$)")
ax1.set_xlim(0.0, 52.0)
ax1.set_ylim(0.0, 195.0)
ax1.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Shear stress $\tau$ ($\mathrm{Pa}$)")
ax1.legend(loc="lower right", fontsize=7.1)
panel_label(ax1, "(a)", "Rate-truncation sensitivity")

ax2.plot(rev_s_grid, plug_pct, "-", color=COLORS["crimson"], lw=1.7, label="Unyielded outer plug")
ax2.axvline(rev_s_full, color=COLORS["cobalt"], ls="--", lw=1.4, label=f"Full yield ({rev_s_full:.2f} rev/s)")
ax2.fill_between(rev_s_grid, 0.0, plug_pct, color=COLORS["peach"], alpha=0.50)
ax2.set_xlim(0.05, 1.50)
ax2.set_ylim(0.0, 86.0)
ax2.set_xlabel(r"Inner cylinder speed $N$ ($\mathrm{rev\cdot s^{-1}}$)")
ax2.set_ylabel(r"Unyielded outer plug thickness (%)")
ax2.legend(loc="upper right", fontsize=7.6)
panel_label(ax2, "(b)", "Wide-gap concrete plug zone")

show_figure(fig, "sol04_fig1")"""
    ),
    md(
        r"""
### Engineering Interpretation & How to Read the Solution Figure
- **Wide-Gap Concrete Rheometry SOP Rule:** In coaxial concrete rheometers $(R_o / R_i = 1.50)$, full-gap shearing requires $\Omega \ge \Omega_{\mathrm{full}} = 2.93\ \mathrm{rad\cdot s^{-1}}$ $(N_{\mathrm{full}} = 0.466\ \mathrm{rev\cdot s^{-1}} \approx 28\ \mathrm{rpm})$. Fitting a straight Reiner–Riwlin torque-versus-speed line across data points collected *below* $0.47\ \mathrm{rev\cdot s^{-1}}$ mixes curved partial-plug points into the linear full-gap branch, underestimating $\tau_y$ and overestimating $\mu_p$ unless the partial-plug branch of Eq. (4.6) is fitted explicitly (or shear-induced aggregate migration out of the active inner zone is accounted for).
- **Panel (a) — Rate-truncation sensitivity (Exercise 2):** While all three Herschel–Bulkley fits overlay closely above $12\ \mathrm{s^{-1}}$, progressively dropping the low-shear anchor points $(2.0 \to 5.8 \to 11.9\ \mathrm{s^{-1}})$ allows the extrapolated zero-rate intercept $\hat\tau_y$ to drift while inflating $\mathrm{SE}(\hat\tau_y)$ sharply.
- **Panel (b) — Wide-gap concrete plug zone (Exercise 3):** At $N = 0.05\ \mathrm{rev\cdot s^{-1}}$, the peach-shaded stagnant dead zone occupies nearly $68\%$ of the $50\ \mathrm{mm}$ concrete gap (only a $16\ \mathrm{mm}$ layer adjacent to the rotating inner cylinder actually shears — narrower than two coarse gravel diameters). As rotor speed climbs, the yield front $r_y$ expands outward until reaching the outer cup wall cleanly at the vertical dashed cobalt threshold $N_{\mathrm{full}} = 0.47\ \mathrm{rev\cdot s^{-1}}$.
"""
    ),
]
