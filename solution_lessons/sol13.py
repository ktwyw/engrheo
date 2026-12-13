"""Worked Solutions for Chapter 13: Suspensions and Emulsions."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(13)
        + r"""

## Worked Solutions & Self-Study Tutor Guide

These self-verifying solutions address the three graded exercises in Chapter 13 (`Verify`, `Diagnose`, `Extend`), turning suspension crowding equations into practical plant formulation tools on `glass_beads_suspension.csv` (Tier 2 synthetic teaching dataset). Together they establish three core workflows for multiphase slurry engineering:

1. **Exact Krieger-Dougherty Inversion & Solids Batching Tolerances (Exercise 1):** Deriving closed-form solids targets $\phi(\eta_r)$ from equipment viscosity ceilings and proving why gravimetric moisture and solids feeders must hold sub-$1\ \mathrm{vol\%}$ precision near maximum packing.
2. **Validity Limits of Dilute & Semi-Dilute Formulas (Exercise 2):** Pinpointing the exact volume fractions where Einstein and Batchelor approximations cross $10\%$ and $25\%$ underestimation error, and demonstrating why fitted $\phi_{\mathrm{max}}$ values are model-specific.
3. **Asymmetric Multimodal Slurry Optimization (Exercise 3):** Solving constrained Farris bimodal packing when milled angular fine powders with $\phi_{\mathrm{max},f} = 0.54$ pack more loosely than spherical coarse powders with $\phi_{\mathrm{max},c} = 0.64$."""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, suspensions as su"]),
    md(
        r"""## Exercise 1 — [Verify] Analytical Inversion of Krieger-Dougherty & Solids Dosing Tolerance

### Engineering & Mathematical Strategy

In plant slurry design, process equipment sets a **maximum allowable viscosity ceiling** $\eta_{\max} = \eta_s \eta_{r,\max}$—for example, a slot-die battery coater or centrifugal transfer pump rated up to relative viscosity $\eta_r = 50$—and the formulation engineer needs to solve for the corresponding solids volume fraction $\phi(\eta_r) \in [0, \phi_{\mathrm{max}})$. Starting from the Krieger-Dougherty law (Eq. 13.2), raise both sides to the negative reciprocal exponent $-1 / ([\eta]\phi_{\mathrm{max}})$ and isolate $\phi$:

$$
\eta_r = \left(1 - \frac{\phi}{\phi_{\mathrm{max}}}\right)^{-[\eta]\phi_{\mathrm{max}}} \implies 1 - \frac{\phi}{\phi_{\mathrm{max}}} = \eta_r^{-1 / ([\eta]\phi_{\mathrm{max}})} \implies \phi(\eta_r) = \phi_{\mathrm{max}} \left[ 1 - \eta_r^{-1 / ([\eta]\phi_{\mathrm{max}})} \right].
$$

Check limiting behavior and units: every quantity inside the bracket is dimensionless; at $\eta_r = 1$ (pure solvent), $\phi(1) = 0$; and as $\eta_r \to \infty$, $\eta_r^{-1/([\eta]\phi_{\mathrm{max}})} \to 0$ so $\phi \to \phi_{\mathrm{max}}^{-}$ monotonically from below. Once $\phi(\eta_r)$ is available, the maximum allowable solids overshoot before viscosity climbs by $+25\%$ above nominal $\eta_r = 50$ to $\eta_r = 62.5$ is simply the exact difference $\Delta\phi_{25\%} = \phi(62.5) - \phi(50)$."""
    ),
    code(
        r"""gb_df = pd.read_csv(datasets.path("glass_beads_suspension.csv"), comment="#")
phi_obs = gb_df["volume_fraction"].to_numpy()
etar_obs = gb_df["relative_viscosity"].to_numpy()
pm = su.fit_krieger_dougherty(phi_obs, etar_obs, fix_intrinsic=2.5)["phi_max"]


def invert_kd(etar_target: float, phi_max_val: float, intrinsic_val: float = 2.5) -> float:
    return float(phi_max_val * (1.0 - etar_target ** (-1.0 / (intrinsic_val * phi_max_val))))


for target in (10.0, 50.0, 100.0):
    p_sol = invert_kd(target, pm)
    rt_check = su.krieger_dougherty(p_sol, pm)
    assert np.isclose(rt_check, target, rtol=1e-13)
    print(f"Target eta_r = {target:5.0f} -> phi = {p_sol:.4f} (round-trip check = {rt_check:.2f})")

phi_50 = invert_kd(50.0, pm)
phi_625 = invert_kd(50.0 * 1.25, pm)
dphi_25pct = phi_625 - phi_50
print(f"\nAt eta_r = 50 (phi = {phi_50:.4f}), a +25% viscosity cap allows only delta_phi = +{dphi_25pct:.4f} (+{100*dphi_25pct:.2f} vol% solids)")
assert 0.004 < dphi_25pct < 0.012"""
    ),
    md(
        r"""### Engineering Interpretation

- Look at how rapidly the remaining packing headroom $\phi_{\mathrm{max}} - \phi$ shrinks as relative viscosity climbs for $\phi_{\mathrm{max}} = 0.6136$: increasing $\eta_r$ fivefold from $10$ to $50$ adds $+0.0889$ volume fraction from $47.68\%$ to $56.57\ \mathrm{vol\%}$, whereas doubling $\eta_r$ again from $50$ to $100$ gains barely $+0.0174$ volume fraction from $56.57\%$ to $58.31\ \mathrm{vol\%}$.
- At the $\eta_r = 50$ operating point where $\phi = 0.5657$, holding slurry viscosity within a $+25\%$ process-control band requires holding solids loading within $\Delta\phi = +0.0065$, or just **+0.65 volume percent solids**—meaning less than $1\%$ solvent evaporation from an uncovered mix tank or recirculation hopper is enough to push a high-solids coating slurry out of specification and destabilize wet-film thickness."""
    ),
    md(
        r"""## Exercise 2 — [Diagnose] Quantitative Breakdown Thresholds of Einstein, Batchelor, and Quemada

### Engineering & Mathematical Strategy

Textbook charts often state qualitatively that Einstein's linear law $\eta_r = 1 + 2.5\phi$ applies to "dilute" suspensions and Batchelor's quadratic expansion $\eta_r = 1 + 2.5\phi + 6.2\phi^2$ applies to "semi-dilute" suspensions. To turn those qualitative labels into quantitative engineering cutoffs, we evaluate the fractional underestimation relative to the full multi-body Krieger-Dougherty reference curve $\eta_{r,\mathrm{KD}}(\phi;\ \phi_{\mathrm{max}})$:

$$
\epsilon_{\mathrm{under}}(\phi) = 1 - \frac{\eta_{r,\mathrm{approx}}(\phi)}{\eta_{r,\mathrm{KD}}(\phi;\ \phi_{\mathrm{max}})}.
$$

Scanning $\phi \in (0, 0.50]$ on a fine $2000$-point grid locates the exact concentrations where neglecting higher-order crowding terms first exceeds $10\%$ where $\epsilon_{\mathrm{under}} > 0.10$ and $25\%$ where $\epsilon_{\mathrm{under}} > 0.25$ error. At the same time, tabulating Quemada's inverse-square law $(1 - \phi/\phi_{\mathrm{max}})^{-2}$ demonstrates why fixing the divergence exponent at $2.0$ instead of $[\eta]\phi_{\mathrm{max}} = 1.534$ systematically overpredicts hard-sphere viscosity at high $\phi$ whenever the Krieger-Dougherty $\phi_{\mathrm{max}}$ is plugged in without recalibration."""
    ),
    code(
        r"""comp_table = pd.DataFrame({
    "phi": phi_obs,
    "Synthetic obs.": etar_obs,
    "Einstein": su.einstein(phi_obs),
    "Batchelor": su.batchelor(phi_obs),
    "Krieger-Dougherty": su.krieger_dougherty(phi_obs, pm),
    "Quemada": su.quemada(phi_obs, pm),
})
print(comp_table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

phi_dense = np.linspace(0.001, 0.50, 2000)
kd_ref = su.krieger_dougherty(phi_dense, pm)
err_ein = 1.0 - su.einstein(phi_dense) / kd_ref
err_bat = 1.0 - su.batchelor(phi_dense) / kd_ref

phi_ein_10 = float(phi_dense[np.nonzero(err_ein > 0.10)[0][0]])
phi_ein_25 = float(phi_dense[np.nonzero(err_ein > 0.25)[0][0]])
phi_bat_10 = float(phi_dense[np.nonzero(err_bat > 0.10)[0][0]])
phi_bat_25 = float(phi_dense[np.nonzero(err_bat > 0.25)[0][0]])

print(
    f"\nRelative underestimation vs Krieger-Dougherty (phi_max = {pm:.3f}):\n"
    f"  Einstein  exceeds 10% error at phi = {phi_ein_10:.3f}, 25% error at phi = {phi_ein_25:.3f}\n"
    f"  Batchelor exceeds 10% error at phi = {phi_bat_10:.3f}, 25% error at phi = {phi_bat_25:.3f}"
)
assert 0.08 < phi_ein_10 < phi_bat_10 < 0.28
assert phi_ein_25 < phi_bat_25"""
    ),
    md(
        r"""### Engineering Interpretation

- **Concrete Concentration Cutoffs:** Einstein's linear formula crosses $10\%$ underestimation at $\phi = 0.146$, or $14.6\ \mathrm{vol\%}$, and $25\%$ error at $\phi = 0.239$, becoming unusable—underestimating by $83\%$ at $2.25$ versus $13.30$ reference—by $\phi = 0.50$. Batchelor's two-body $6.2\phi^2$ term extends $10\%$ accuracy out to $\phi = 0.252$ and $25\%$ accuracy to $\phi = 0.337$, before failing rapidly once three-body cages dominate, giving $3.80$ versus $13.30$ reference at $\phi = 0.50$ loading.
- Notice also the `Quemada` column at $\phi = 0.50$: plugging the Krieger-Dougherty $\phi_{\mathrm{max}} = 0.6136$ directly into $(1 - \phi/\phi_{\mathrm{max}})^{-2}$ predicts $\eta_r = 29.19$—more than double the observed $13.14$—because Quemada's steeper exponent $2.0 > 1.534$ corresponds to a higher effective fitted $\phi_{\mathrm{max,Q}}$ parameter. Never transplant $\phi_{\mathrm{max}}$ values fitted under Krieger-Dougherty into Quemada or Maron-Pierce formulas without refitting on the same dataset."""
    ),
    md(
        r"""## Exercise 3 — [Extend — Implement It Yourself] Asymmetric Farris Bimodal Optimizer (Angular Fines + Spherical Coarse Particles)

### Engineering & Mathematical Strategy

In industrial ceramic, cement, and battery cathode slurries, fine powders produced by ball or jet milling have irregular, angular facets that pack more loosely with $\phi_{\mathrm{max},f} = 0.54$ than atomized or spheroidized coarse particles with $\phi_{\mathrm{max},c} = 0.64$. Because $\phi_{\mathrm{max},f} \ne \phi_{\mathrm{max},c}$, the symmetric closed-form theorem in Eq. 13.4 no longer applies directly, and when $\phi_{\mathrm{tot}}$ exceeds $0.54$ or even $0.64$, naive unconstrained evaluation at $x_f = 1$ or $x_f = 0$ hits singular jamming walls.

Before calling a 1-D numerical optimizer at given $\phi_{\mathrm{tot}}$, we solve the two strict physical fluidity inequalities $\phi_c = (1 - x_f)\phi_{\mathrm{tot}} < \phi_{\mathrm{max},c}$ and $\phi_{f,\mathrm{eff}} = x_f\phi_{\mathrm{tot}} / [1 - (1 - x_f)\phi_{\mathrm{tot}}] < \phi_{\mathrm{max},f}$ to bracket the **exact open feasible fine-share window** $(x_{f,\min},\ x_{f,\max})$:

$$
x_{f,\min}(\phi_{\mathrm{tot}}) = \max\left(0,\ 1 - \frac{\phi_{\mathrm{max},c}}{\phi_{\mathrm{tot}}}\right), \qquad x_{f,\max}(\phi_{\mathrm{tot}}) = \min\left(1,\ \frac{\phi_{\mathrm{max},f}(1 - \phi_{\mathrm{tot}})}{\phi_{\mathrm{tot}}(1 - \phi_{\mathrm{max},f})}\right).
$$

Whenever $x_{f,\min} < x_{f,\max}$, $\ln \eta_{r,\mathrm{bimodal}}(x_f)$ is smooth and strictly convex inside $(x_{f,\min}, x_{f,\max})$ and diverges to $+\infty$ at jammed boundaries, guaranteeing a unique interior global minimum via Brent's bounded search (`scipy.optimize.minimize_scalar(..., method="bounded")`). Physically, because angular fines crowd faster per unit interstitial volume since $\phi_{\mathrm{max},f} = 0.54 < 0.64$, balancing marginal crowding between the two populations must shift the optimal blend toward a **smaller fine share** $x_f^{\ast}$ (more spherical coarse particles, fewer angular fines) relative to symmetric spheres."""
    ),
    code(
        r"""pm_f_asym, pm_c_asym = 0.54, 0.64


def optimize_bimodal(phi_tot: float, pm_f: float, pm_c: float) -> tuple[float, float]:
    eps = 1.0e-5
    xf_lo = max(0.0, 1.0 - pm_c / phi_tot) + eps
    xf_hi = min(1.0, pm_f * (1.0 - phi_tot) / (phi_tot * (1.0 - pm_f))) - eps
    if xf_lo >= xf_hi:
        return np.nan, np.inf
    res = optimize.minimize_scalar(
        lambda x: np.log(su.farris_bimodal(phi_tot, float(x), pm_f, pm_c)),
        bounds=(xf_lo, xf_hi),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return float(res.x), float(np.exp(res.fun))


phi_scan = np.linspace(0.45, 0.72, 55)
xf_asym_list, etar_asym_list = [], []
xf_sym_list, etar_sym_list = [], []

for pt in phi_scan:
    xa, ea = optimize_bimodal(float(pt), pm_f_asym, pm_c_asym)
    xs, es = optimize_bimodal(float(pt), pm_c_asym, pm_c_asym)
    xf_asym_list.append(xa)
    etar_asym_list.append(ea)
    xf_sym_list.append(xs)
    etar_sym_list.append(es)

xf_asym_arr = np.asarray(xf_asym_list)
etar_asym_arr = np.asarray(etar_asym_list)
xf_sym_arr = np.asarray(xf_sym_list)
etar_sym_arr = np.asarray(etar_sym_list)

# At phi_tot = 0.58, angular fines (pm_f = 0.54 < pm_c = 0.64) shift optimal x_f* strictly below symmetric x_f*
idx_58 = int(np.argmin(np.abs(phi_scan - 0.58)))
assert xf_asym_arr[idx_58] < xf_sym_arr[idx_58] - 0.03

# Maximum pumpable solids below eta_r <= 25: monodisperse coarse (pm = 0.64) vs asymmetric bimodal vs symmetric bimodal
phi_mono_25 = invert_kd(25.0, pm_c_asym)
phi_asym_25 = float(np.interp(np.log(25.0), np.log(etar_asym_arr), phi_scan))
phi_sym_25 = float(np.interp(np.log(25.0), np.log(etar_sym_arr), phi_scan))

print(
    f"At phi_tot = {phi_scan[idx_58]:.2f}: symmetric x_f* = {xf_sym_arr[idx_58]:.3f} (eta_r = {etar_sym_arr[idx_58]:.2f}) | "
    f"asymmetric x_f* = {xf_asym_arr[idx_58]:.3f} (eta_r = {etar_asym_arr[idx_58]:.2f})\n"
    f"Max pumpable solids at eta_r <= 25:\n"
    f"  Monodisperse spheres (0.64)         : phi_max_25 = {phi_mono_25:.4f}\n"
    f"  Asymmetric bimodal (0.54 fine/0.64) : phi_max_25 = {phi_asym_25:.4f} (+{100*(phi_asym_25-phi_mono_25):.1f} vol% solids)\n"
    f"  Symmetric bimodal  (0.64 fine/0.64) : phi_max_25 = {phi_sym_25:.4f} (+{100*(phi_sym_25-phi_mono_25):.1f} vol% solids)"
)
assert phi_mono_25 < phi_asym_25 < phi_sym_25
assert phi_asym_25 > phi_mono_25 + 0.07  # asymmetric blend adds +7.7 vol% pumpable solids over monodisperse coarse spheres
assert phi_sym_25 > 0.64                 # symmetric blend exceeds monodisperse coarse jamming limit while staying <= 25x viscosity

phi_mono_curve = np.linspace(0.45, 0.625, 100)
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)

ax1.semilogy(
    phi_mono_curve, su.krieger_dougherty(phi_mono_curve, pm_c_asym), ":",
    color=COLORS["muted"], lw=1.5, label="Monodisperse (0.64)",
)
ax1.semilogy(phi_scan, etar_asym_arr, "-", color=COLORS["crimson"], lw=1.7, label="Asymmetric (0.54 / 0.64)")
ax1.semilogy(phi_scan, etar_sym_arr, "--", color=COLORS["cobalt"], lw=1.6, label="Symmetric (0.64 / 0.64)")
ax1.axhline(25.0, color=COLORS["ink"], ls="-.", lw=1.0, label=r"Pumpable limit ($\eta_r = 25$)")
ax1.set_xlabel(r"Total solids volume fraction, $\phi_{\mathrm{tot}}$ ($-$)")
ax1.set_ylabel(r"Minimum relative viscosity, $\eta_{r,\min}$ ($-$)")
ax1.set_ylim(3.0, 440.0)
ax1.legend(loc="upper left", fontsize=6.9, handlelength=1.5)
panel_label(ax1, "(a)", "Minimum bimodal viscosity vs solids")

ax2.plot(phi_scan, xf_sym_arr, "--", color=COLORS["cobalt"], lw=1.6, label="Symmetric Eq. 13.4 (0.64 / 0.64)")
ax2.plot(phi_scan, xf_asym_arr, "-", color=COLORS["crimson"], lw=1.7, label="Asymmetric optimum (0.54 / 0.64)")
ax2.set_xlabel(r"Total solids volume fraction, $\phi_{\mathrm{tot}}$ ($-$)")
ax2.set_ylabel(r"Optimal fine-particle share, $x_f^{\ast}$ ($-$)")
ax2.set_ylim(0.20, 0.52)
ax2.legend(loc="upper right", fontsize=7.2)
panel_label(ax2, "(b)", "Optimal fine share vs total solids")

show_figure(fig, "sol13_fig1")"""
    ),
    md(
        r"""### Engineering Interpretation & How to Read the Solution Figure

- **Panel (a) — Unlocking Extra Pumpable Solids Below the Viscosity Ceiling:** Pure spherical coarse powder with $\phi_{\mathrm{max},c} = 0.64$ (dotted grey curve) crosses the dash-dotted black pumpability ceiling $\eta_r = 25$ at $\phi_{\mathrm{tot}} = 0.5544$, or $55.4\ \mathrm{vol\%}$, and jams vertically at $0.64$. Even when the interstitial fines are angular milled powders with poor unimodal packing where $\phi_{\mathrm{max},f} = 0.54$, optimal bimodal blending (solid crimson curve) pushes the $\eta_r = 25$ pumpability frontier out to $\phi_{\mathrm{tot}} = 0.6318$ (**+7.7 volume percent extra solids**); spheroidizing the fines as well to $\phi_{\mathrm{max},f} = 0.64$ (dashed cobalt curve) extends pumpable solids to $\phi_{\mathrm{tot}} = 0.6471$ (**+9.3 volume percent extra solids**)—exceeding the monodisperse jamming limit while remaining freely pumpable below $\eta_r = 25$.
- **Panel (b) — Why Poorer-Packing Fines Shift the Recipe Toward More Coarse Particles:** Across the entire solids range $\phi_{\mathrm{tot}} \in [0.45, 0.72]$, the asymmetric optimal fine share (solid crimson) sits roughly $7 - 8$ percentage points below the symmetric analytical curve (dashed cobalt): at $\phi_{\mathrm{tot}} = 0.58$, optimal recipe design shifts from $39.3\%$ fines down to **31.5 percent angular fines plus 68.5 percent spherical coarse powder**, giving $\eta_{r,\min} = 14.35$ versus $12.86$. Notice the critical formulation lesson at ultra-high solids such as $\phi_{\mathrm{tot}} = 0.68$: if a formulator blindly applied the symmetric $36\%$ fines rule of thumb to angular milled fines, the interstitial fine concentration $\phi_{f,\mathrm{eff}} = (0.36 \times 0.68) / (1 - 0.64 \times 0.68) = 0.434 / 0.565 \dots$ approaches jamming rapidly, and above $\phi_{\mathrm{tot}} = 0.70$ a $38\%$ fine share exceeds $\phi_{\mathrm{max},f} = 0.54$ and solidifies the interstitial paste completely, whereas the constrained asymmetric optimizer with $x_f^{\ast} \approx 0.28$ keeps both size classes safely inside their fluid packing windows."""
    ),
]
