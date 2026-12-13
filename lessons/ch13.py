"""Chapter 13: Suspensions and Emulsions — Maximum Packing, Farris Design, and Shear Thickening."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(13)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Most formulated industrial fluids are multiphase dispersions of solid particles or liquid droplets suspended in a continuous liquid: lithium-ion battery electrode slurries, ceramic slip-casting pastes, cementitious grouts, mine tailings, molten chocolate, architectural coatings, solid rocket propellants, and food emulsions such as mayonnaise. Across all of these industries, process engineers confront a fundamental formulation trade-off: **maximizing dispersed solids volume fraction** $\phi$ reduces drying energy, shrinkage cracking, and transport volume, yet **viscosity diverges hyperbolically** as $\phi$ approaches geometric jamming at a **maximum packing fraction** $\phi_{\mathrm{max}}$. Within $0.05$ of $\phi_{\mathrm{max}}$, even a $1\%$ moisture loss or batch weighing error can double pipeline pressure drop.

Two physical principles govern industrial high-solids formulation and safe equipment sizing:
1. **Polydisperse Packing Engineering (Farris Effect):** Monodisperse spheres jam around $\phi_{\mathrm{max}} \approx 0.58 - 0.64$. Blending fine particles that fit cleanly inside the liquid interstices between coarse particles, with size ratio $d_{\mathrm{coarse}} / d_{\mathrm{fine}} \gtrsim 7 - 10$ (Farris 1968), slashes slurry viscosity by almost an order of magnitude at high solids loading such as $\phi = 0.58$ without adding a single drop of solvent.
2. **Frictional Shear Thickening (CST & DST):** Concentrated non-Brownian suspensions with $\phi \gtrsim 0.40$ often shear-thin mildly at low stresses while stabilized by lubrication films or electrostatic repulsion, then **thicken abruptly** once shear stress overcomes repulsive barriers and forces rough particles into frictional contact networks—a hazard capable of stalling positive-displacement pumps and snapping mixer shafts.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Contrast the dilute Einstein, semi-dilute Batchelor, and concentrated Krieger-Dougherty / Quemada relative-viscosity laws, derive the Farris (1968) effective-medium bimodal equation and its analytical optimal fine-fraction theorem, and classify shear thinning, continuous shear thickening (CST), and discontinuous shear thickening (DST) via the logarithmic thickening index $\beta = \mathrm{d}\ln\eta / \mathrm{d}\ln\dot\gamma$.
- **Algorithmic & Practical:** Calibrate $\phi_{\mathrm{max}}$ by nonlinear log-residual regression in NumPy/SciPy, design minimum-viscosity bimodal coarse/fine blends at high solids loading $\phi = 0.58$ using `engrheo.suspensions.farris_bimodal`, and locate critical thickening onset shear rate $\dot\gamma_c$ and onset shear stress $\tau_c$ from flow-curve derivatives.
- **Verification:** Verify your from-scratch Krieger-Dougherty fitter and Farris bimodal model to machine precision against `engrheo.suspensions`, confirm the exact analytical minimum fine fraction $x_f^{\ast} = 1 - (1 - \sqrt{1 - \phi_{\mathrm{tot}}}) / \phi_{\mathrm{tot}}$ for symmetric bimodal spheres, and recover $\phi_{\mathrm{max}}$ on `glass_beads_suspension.csv`."""
    ),
    md(
        r"""## 2. Physical Principles & Governing Equations

### 2.1 Concentration Regimes for Rigid Hard Spheres

Let $\eta_s$ denote the Newtonian suspending-liquid viscosity and $\phi = V_{\mathrm{particles}} / V_{\mathrm{total}} \in [0, \phi_{\mathrm{max}})$ denote the solid volume fraction. The dimensionless **relative viscosity** $\eta_r(\phi) = \eta(\phi) / \eta_s$ progresses through three physical concentration regimes:

$$
\eta_{r,\mathrm{Einstein}}(\phi) = 1 + [\eta]\phi \quad (\phi \lesssim 0.03), \qquad \eta_{r,\mathrm{Batchelor}}(\phi) = 1 + 2.5\phi + 6.2\phi^2 \quad (\phi \lesssim 0.12), \tag{13.1}
$$

where the intrinsic viscosity is $[\eta] = 2.5$ for rigid no-slip spheres (higher for rods, platelets, or solvated aggregates) and Batchelor's $6.2\phi^2$ coefficient accounts for pairwise hydrodynamic lubrication and Brownian stresslets in the zero-Peclet-number limit. Across semi-dilute to concentrated loadings approaching geometric jamming at $\phi_{\mathrm{max}}$, effective-medium differential crowding (Krieger & Dougherty 1959) and structural-packing models (Maron & Pierce 1956; Quemada 1977) capture the power-law divergence:

$$
\eta_{r,\mathrm{KD}}(\phi) = \left(1 - \frac{\phi}{\phi_{\mathrm{max}}}\right)^{-[\eta]\phi_{\mathrm{max}}}, \qquad \eta_{r,\mathrm{Q}}(\phi) = \left(1 - \frac{\phi}{\phi_{\mathrm{max}}}\right)^{-2}. \tag{13.2}
$$

Expanding $\eta_{r,\mathrm{KD}}(\phi)$ for $\phi \ll \phi_{\mathrm{max}}$ yields $1 + [\eta]\phi + \frac{1}{2}[\eta]([\eta] + \phi_{\mathrm{max}}^{-1})\phi^2 + O(\phi^3)$, matching Einstein identically at first order while ensuring $\eta_r \to \infty$ as $\phi \to \phi_{\mathrm{max}}^{-}$. Notice that for random close packing of monodisperse spheres with $\phi_{\mathrm{max}} \approx 0.64$ and $[\eta] = 2.5$, the Krieger-Dougherty exponent is $[\eta]\phi_{\mathrm{max}} = 1.60$, slightly less steep than Quemada's fixed exponent $2.0$ (which matches $[\eta]\phi_{\mathrm{max}} = 2$ near $\phi_{\mathrm{max}} \approx 0.60 - 0.64$ when shear-induced clustering elevates effective $[\eta]$ values).

### 2.2 Farris (1968) Bimodal Particle-Size Formulation

Suppose a total solids volume fraction $\phi_{\mathrm{tot}} = \phi_f + \phi_c$ is split between fine spheres of volume fraction $\phi_f = x_f \phi_{\mathrm{tot}}$ and coarse spheres of volume fraction $\phi_c = (1 - x_f)\phi_{\mathrm{tot}}$, with size ratio $d_{\mathrm{coarse}} / d_{\mathrm{fine}} \gtrsim 7 - 10$. Because the fine particles are an order of magnitude smaller than the coarse spheres, the coarse particles experience the **liquid + fine-particle mixture** (whose total volume fraction is $1 - \phi_c$ around the coarse beads) as a homogeneous effective continuum of viscosity $\eta_{\mathrm{eff}} = \eta_s\ \eta_r(\phi_{f,\mathrm{eff}};\ \phi_{\mathrm{max},f})$, where $\phi_{f,\mathrm{eff}}$ is the local concentration of fines *inside the non-coarse interstitial space*:

$$
\phi_{f,\mathrm{eff}} = \frac{\phi_f}{1 - \phi_c} = \frac{x_f \phi_{\mathrm{tot}}}{1 - (1 - x_f)\phi_{\mathrm{tot}}}, \qquad \eta_{r,\mathrm{bimodal}}(\phi_{\mathrm{tot}}, x_f) = \eta_{r,\mathrm{KD}}\left(\phi_{f,\mathrm{eff}};\ \phi_{\mathrm{max},f}\right)\ \eta_{r,\mathrm{KD}}\left(\phi_c;\ \phi_{\mathrm{max},c}\right). \tag{13.3}
$$

Notice the exact variable product $(1 - \phi_{f,\mathrm{eff}})(1 - \phi_c) = 1 - \phi_{\mathrm{tot}}$. When fine and coarse populations share equal packing limits $\phi_{\mathrm{max},f} = \phi_{\mathrm{max},c} = \phi_m$ and intrinsic viscosity $[\eta]$, minimizing $\ln \eta_{r,\mathrm{bimodal}}$ with respect to $x_f \in [0, 1]$ equates the two factors $\phi_{f,\mathrm{eff}} = \phi_c = 1 - \sqrt{1 - \phi_{\mathrm{tot}}}$, yielding the **exact closed-form Farris optimal fine fraction**:

$$
x_f^{\ast}(\phi_{\mathrm{tot}}) = 1 - \frac{1 - \sqrt{1 - \phi_{\mathrm{tot}}}}{\phi_{\mathrm{tot}}} = \frac{\sqrt{1 - \phi_{\mathrm{tot}}} - (1 - \phi_{\mathrm{tot}})}{\phi_{\mathrm{tot}}}. \tag{13.4}
$$

At $\phi_{\mathrm{tot}} = 0.58$, Eq. 13.4 gives $x_f^{\ast} = 0.3932$ (meaning $39.3\%$ fines and $60.7\%$ coarse)—explaining from first principles the empirical $35 - 40\%$ fines rule used across concrete mix design, solid propellants, and battery cathode slurries.

### 2.3 Frictional Shear Thickening and Emulsion Deformability

In concentrated suspensions under increasing shear stress $\tau = \eta\dot\gamma$, the local logarithmic flow-curve slope

$$
\beta(\dot\gamma) = \frac{\mathrm{d}\ln\eta}{\mathrm{d}\ln\dot\gamma}, \qquad \frac{\mathrm{d}\ln\tau}{\mathrm{d}\ln\dot\gamma} = 1 + \beta(\dot\gamma), \tag{13.5}
$$

separates **shear thinning** where $\beta < 0$, **continuous shear thickening (CST)** where $0 < \beta < 1$ or finite positive $\beta$ causes viscosity to rise smoothly with rate, and **discontinuous shear thickening (DST)** where $\beta \to \infty$ on a rate-controlled plot as an S-shaped stress-controlled transition jumps between lubricated and frictional contact branches above a critical onset stress $\tau_c$ (Wyart & Cates 2014). **Emulsions** obey the same dilute-to-concentrated crowding physics at small capillary number $\mathrm{Ca} = \eta_s \dot\gamma R_{\mathrm{drop}} / \Gamma \ll 1$, except deformable liquid droplets flatten into polyhedral films above $\phi_{\mathrm{max}} \approx 0.64$ (for example mayonnaise at $\phi \approx 0.75 - 0.80$ oil fraction), storing interfacial area $\Gamma / R_{\mathrm{drop}}$ as a soft elastic solid with a yield stress rather than jamming rigidly.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Typical Range |
| :--- | :--- | :--- | :--- |
| $\phi,\ \phi_{\mathrm{max}}$ | Dispersed volume fraction and maximum packing limit | $-$ | $0 \le \phi < \phi_{\mathrm{max}} \approx 0.55 - 0.74$ |
| $\eta_s,\ \eta,\ \eta_r = \eta/\eta_s$ | Solvent viscosity, suspension viscosity, and relative viscosity | $\mathrm{Pa\cdot s}$, $\mathrm{Pa\cdot s}$, $-$ | $\eta_r \in [1, 10^4]$ |
| $[\eta]$ | Intrinsic viscosity (equal to $2.5$ for rigid spheres) | $-$ | $2.5$ (spheres) to $> 10$ (rods/flocs) |
| $x_f = \phi_f / \phi_{\mathrm{tot}}$ | Fine-particle share of total solids volume | $-$ | $0 - 1$, optimum $x_f^{\ast} \approx 0.35 - 0.42$ |
| $\phi_{f,\mathrm{eff}} = \phi_f / (1 - \phi_c)$ | Effective fine concentration inside non-coarse interstices | $-$ | $0 \le \phi_{f,\mathrm{eff}} < \phi_{\mathrm{max},f}$ |
| $\beta = \mathrm{d}\ln\eta / \mathrm{d}\ln\dot\gamma$ | Logarithmic shear-thickening exponent | $-$ | $< 0$ thinning; $> 0$ thickening |
| $\dot\gamma_c,\ \tau_c$ | Critical shear rate and stress at shear-thickening onset where $\beta = 0$ | $\mathrm{s}^{-1}$, $\mathrm{Pa}$ | Material-specific onset threshold |"""
    ),
    md(
        r"""## 3. Inside the Algorithm

Below we implement log-residual Krieger-Dougherty parameter estimation and Farris bimodal effective-medium assembly directly in NumPy and SciPy, verifying both against `engrheo.suspensions`:
1. **Log-Space Bounded Least Squares** for $\phi_{\mathrm{max}}$: Because $\eta_r(\phi)$ diverges as $\phi \to \phi_{\mathrm{max}}^{-}$, the solver enforces the strict physical lower bound $\phi_{\mathrm{max}} > \max(\phi_{\mathrm{obs}})$ and minimizes $\sum [\ln\eta_{r,\mathrm{KD}}(\phi_k; \phi_{\mathrm{max}}) - \ln\eta_{r,\mathrm{obs},k}]^2$ so dilute points with $\eta_r \approx 1.1$ and concentrated points with $\eta_r > 15$ carry balanced weight.
2. **Tier 1 Analytical Verification of Farris Optimum** $x_f^{\ast}$: We verify numerically that the derivative of `su.farris_bimodal` vanishes identically at Eq. 13.4 when $\phi_{\mathrm{max},f} = \phi_{\mathrm{max},c}$.

> **Numerical & Experimental Watch-Outs:**
> - **Domain Singularity** $\phi < \phi_{\mathrm{max}}$: Evaluating $(1 - \phi / \phi_{\mathrm{max}})^{-[\eta]\phi_{\mathrm{max}}}$ at $\phi \ge \phi_{\mathrm{max}}$ produces complex numbers or `inf`. In bimodal formulations at very high total solids (for example $\phi_{\mathrm{tot}} = 0.72 > \phi_{\mathrm{max}} = 0.64$ ceiling), pure monodisperse endpoints $x_f = 0$ and $x_f = 1$ are physically jammed; only interior blend windows satisfying *both* $\phi_c < \phi_{\mathrm{max},c}$ and $\phi_{f,\mathrm{eff}} < \phi_{\mathrm{max},f}$ remain liquid.
> - **Collinearity of** $([\eta], \phi_{\mathrm{max}})$ **Without Dilute Points:** Fitting both $[\eta]$ and $\phi_{\mathrm{max}}$ simultaneously requires data spanning both $\phi \lesssim 0.10$ (which anchors the initial slope $[\eta]$ accurately) and $\phi \gtrsim 0.40$ (which anchors the asymptote $\phi_{\mathrm{max}}$ accurately). For rigid spherical particles, fix $[\eta] = 2.5$ (`fix_intrinsic=2.5`) unless shape anisotropy or solvation layers are present.
> - **Wall Slip & Particle Migration in Suspension Rheometry:** Smooth plates slip below yield or at high $\phi$, while shear-thickening suspensions can dilate against normal confinement and eject from open gaps; sandblasted or serrated geometries with roughness $R_a \gtrsim d_{\mathrm{particle}}$ are essential."""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, suspensions as su"]),
    code(
        r"""gb_df = pd.read_csv(datasets.path("glass_beads_suspension.csv"), comment="#")
phi_obs = gb_df["volume_fraction"].to_numpy()
etar_obs = gb_df["relative_viscosity"].to_numpy()


def fit_kd_hand(phi_arr, etar_arr, intrinsic_val=2.5) -> float:
    lo_b = float(np.max(phi_arr)) + 1.0e-6
    res = optimize.least_squares(
        lambda x: -intrinsic_val * x[0] * np.log(1.0 - phi_arr / x[0]) - np.log(etar_arr),
        x0=[min(0.99, float(np.max(phi_arr)) + 0.10)],
        bounds=([lo_b], [1.0]),
    )
    return float(res.x[0])


def farris_hand(phi_tot, xf, pm_f=0.61, pm_c=0.61, intr=2.5):
    phi_f = xf * phi_tot
    phi_c = (1.0 - xf) * phi_tot
    phi_f_eff = phi_f / (1.0 - phi_c)
    eta_f = (1.0 - phi_f_eff / pm_f) ** (-intr * pm_f)
    eta_c = (1.0 - phi_c / pm_c) ** (-intr * pm_c)
    return eta_f * eta_c


pm_hand = fit_kd_hand(phi_obs, etar_obs, intrinsic_val=2.5)
fit_fixed = su.fit_krieger_dougherty(phi_obs, etar_obs, fix_intrinsic=2.5)
fit_free = su.fit_krieger_dougherty(phi_obs, etar_obs, fix_intrinsic=None)
assert np.isclose(pm_hand, fit_fixed["phi_max"], rtol=1e-11)

xf_test = np.linspace(0.05, 0.95, 19)
assert np.allclose(
    [farris_hand(0.58, float(x), pm_hand, pm_hand) for x in xf_test],
    [su.farris_bimodal(0.58, float(x), pm_hand, pm_hand) for x in xf_test],
    rtol=1e-13,
)

# Verify closed-form Farris optimal fine fraction Eq. 13.4 at phi_tot = 0.58
phi_design = 0.58
xf_opt_exact = 1.0 - (1.0 - np.sqrt(1.0 - phi_design)) / phi_design
opt_num = optimize.minimize_scalar(
    lambda x: su.farris_bimodal(phi_design, float(x), pm_hand, pm_hand),
    bounds=(0.01, 0.99),
    method="bounded",
    options={"xatol": 1e-12},
)
assert np.isclose(opt_num.x, xf_opt_exact, rtol=1e-8)

print(
    f"Krieger-Dougherty fit ([eta]=2.5 fixed): phi_max = {fit_fixed['phi_max']:.4f} (generating truth 0.6100, RMS = {100*fit_fixed['rms']:.2f}%)\n"
    f"Two-parameter free fit                 : phi_max = {fit_free['phi_max']:.4f}, [eta] = {fit_free['intrinsic']:.3f}\n"
    f"Exact Farris optimal fine share (phi=0.58): x_f* = {xf_opt_exact:.6f} vs numerical {opt_num.x:.6f}"
)"""
    ),
    md(
        r"""## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Hard-Sphere Jamming Asymptote & Farris Bimodal Formulation at $\phi = 0.58$

We first compare the dilute Einstein law $1 + 2.5\phi$, semi-dilute Brownian Batchelor law $1 + 2.5\phi + 6.2\phi^2$, and calibrated Krieger-Dougherty predictions against `glass_beads_suspension.csv`, a **Tier 2 — Synthetic Teaching Dataset** modeled after $40 - 60\ \mu\mathrm{m}$ glass spheres in silicone oil with $\phi_{\mathrm{max,true}} = 0.61$, $[\eta] = 2.5$, and $3\%$ scatter. In Panel (b), we use `su.farris_bimodal` with the calibrated packing limit $\phi_{\mathrm{max},f} = \phi_{\mathrm{max},c} = \phi_{\mathrm{max,fit}} \approx 0.612$ across three high solids loadings $\phi_{\mathrm{tot}} \in \{0.50, 0.55, 0.58\}$ to demonstrate how blending fine and coarse spheres unlocks dramatic viscosity reductions near the monodisperse jamming wall."""
    ),
    code(
        r"""pm_fit = fit_fixed["phi_max"]
assert abs(pm_fit - 0.61) < 0.015

phi_grid = np.linspace(0.0, 0.585, 250)
xf_grid = np.linspace(0.0, 1.0, 201)

etar_mono_58 = su.krieger_dougherty(0.58, pm_fit)
xf_star_58 = 1.0 - (1.0 - np.sqrt(1.0 - 0.58)) / 0.58
etar_bi_58 = su.farris_bimodal(0.58, float(xf_star_58), pm_fit, pm_fit)
reduction_58 = etar_mono_58 / etar_bi_58

# Quantify dosing sensitivity near monodisperse jamming vs bimodal blend
sens_mono = su.krieger_dougherty(0.59, pm_fit) / etar_mono_58
sens_bi = su.farris_bimodal(0.59, float(xf_star_58), pm_fit, pm_fit) / etar_bi_58

print(
    f"At phi_tot = 0.58 (phi_max = {pm_fit:.3f}):\n"
    f"  Monodisperse relative viscosity  : eta_r = {etar_mono_58:.1f} (+0.01 solids multiplies eta_r by {sens_mono:.2f}x)\n"
    f"  Optimal Farris bimodal (39.3% f) : eta_r = {etar_bi_58:.2f} (+0.01 solids multiplies eta_r by {sens_bi:.2f}x)\n"
    f"  Viscosity reduction factor       : {reduction_58:.2f}x lower viscosity at identical 58 vol% solids"
)
assert reduction_58 > 5.5
assert sens_mono > 1.4 * sens_bi

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.1)

ax1.semilogy(
    phi_obs, etar_obs, "o", ms=4.8, mfc="none", mec=COLORS["cobalt"], mew=1.2,
    label="Glass beads (synthetic obs.)",
)
ax1.semilogy(phi_grid, su.einstein(phi_grid), ":", color=COLORS["muted"], lw=1.4, label=r"Einstein ($1 + 2.5\phi$)")
ax1.semilogy(phi_grid, su.batchelor(phi_grid), "--", color=COLORS["cerulean"], lw=1.4, label=r"Batchelor ($+6.2\phi^2$)")
ax1.semilogy(
    phi_grid, su.krieger_dougherty(phi_grid, pm_fit), "-", color=COLORS["crimson"], lw=1.7,
    label=rf"Krieger-Dougherty ($\phi_{{\mathrm{{max}}}} = {pm_fit:.3f}$)",
)
ax1.axvline(pm_fit, color=COLORS["carmine"], ls="-.", lw=1.0, label=r"Jamming asymptote $\phi_{\mathrm{max}}$")
ax1.set_xlabel(r"Solids volume fraction, $\phi$ (-)")
ax1.set_ylabel(r"Relative viscosity, $\eta_r = \eta / \eta_s$ (-)")
ax1.set_xlim(0.0, 0.64)
ax1.set_ylim(0.9, 150.0)
ax1.legend(loc="upper left", fontsize=7.1)
panel_label(ax1, "(a)", x=0.88, y=0.06, ha="right", va="bottom")

for ptot, col, ls in ((0.50, COLORS["cerulean"], "--"), (0.55, COLORS["cobalt"], "-."), (0.58, COLORS["crimson"], "-")):
    vals = np.array([su.farris_bimodal(ptot, float(x), pm_fit, pm_fit) for x in xf_grid])
    x_st = float(1.0 - (1.0 - np.sqrt(1.0 - ptot)) / ptot)
    y_st = su.farris_bimodal(ptot, x_st, pm_fit, pm_fit)
    ax2.semilogy(xf_grid, vals, ls=ls, color=col, lw=1.6, label=rf"$\phi_{{\mathrm{{tot}}}} = {ptot:.2f}$")
    ax2.plot(x_st, y_st, "D", ms=4.8, mfc="none", mec=col, mew=1.3)

ax2.set_xlabel(r"Fine-particle solids share, $x_f = \phi_f / \phi_{\mathrm{tot}}$ (-)")
ax2.set_ylabel(r"Bimodal relative viscosity, $\eta_{r,\mathrm{bimodal}}$ (-)")
ax2.set_ylim(4.0, 140.0)
ax2.legend(loc="upper center", fontsize=7.6, title="Diamonds = exact Farris optimum")
panel_label(ax2, "(b)")

show_figure(fig, "ch13_packing_and_farris")"""
    ),
    md(
        r"""### How to Read Figure 13.1

- **Panel (a) — Breakdown of Dilute Expansions & Approach to Jamming:** Einstein's linear law (dotted grey) underpredicts relative viscosity once $\phi > 0.05$, and Batchelor's quadratic correction (dashed light-blue) falls behind above $\phi \approx 0.15$ where multi-body lubrication dominates. Krieger-Dougherty (solid crimson) tracks all observations up to $\phi = 0.50$ and diverges steeply toward the vertical carmine jamming wall at $\phi_{\mathrm{max}} \approx 0.612$.
- **Panel (b) — Farris Bimodal Viscosity Trough:** At $\phi_{\mathrm{tot}} = 0.58$ (solid crimson U-curve), a 100% coarse suspension with $x_f = 0$ or 100% fine suspension with $x_f = 1$ sits right against the monodisperse jamming cliff at $\eta_r \approx 90$. Replacing $39.3\%$ of the solids with fine spheres that occupy the coarse interstices drops relative viscosity more than **sixfold** to $\eta_r \approx 13.5$ (open diamond) and restores a forgiving, flat dosing tolerance around the minimum.

### 4.2 Shear Thickening Diagnostics on Concentrated Cornstarch

Finally, we diagnose `cornstarch_flow_curve.csv`, a **Tier 2 — Synthetic Teaching Dataset** modeled after an $\approx 44\ \mathrm{vol\%}$ aqueous cornstarch dispersion on sandblasted parallel plates at $22\ ^{\circ}\mathrm{C}$. Computing $\tau = \eta\dot\gamma$ and the logarithmic thickening exponent $\beta = \mathrm{d}\ln\eta / \mathrm{d}\ln\dot\gamma$ identifies the critical onset shear rate $\dot\gamma_c$ and critical onset stress $\tau_c$ above which lubrication films break down into frictional particle contacts."""
    ),
    code(
        r"""cs_df = pd.read_csv(datasets.path("cornstarch_flow_curve.csv"), comment="#")
rate_cs = cs_df["shear_rate_1_s"].to_numpy()
eta_cs = cs_df["viscosity_Pa_s"].to_numpy()
tau_cs = eta_cs * rate_cs
beta_cs = np.gradient(np.log(eta_cs), np.log(rate_cs))

idx_min_eta = int(np.argmin(eta_cs))
rate_onset = float(rate_cs[idx_min_eta])
eta_min = float(eta_cs[idx_min_eta])
tau_onset = float(tau_cs[idx_min_eta])
beta_max = float(np.max(beta_cs))

print(
    f"Minimum viscosity (thickening onset): eta_min = {eta_min:.2f} Pa s at rate_c = {rate_onset:.2f} 1/s, "
    f"critical onset stress tau_c = {tau_onset:.2f} Pa\n"
    f"Highest tested rate ({rate_cs[-1]:.1f} 1/s)        : eta = {eta_cs[-1]:.1f} Pa s "
    f"({eta_cs[-1]/eta_min:.0f}x jump), peak logarithmic slope beta = {beta_max:.2f}"
)
assert beta_cs[0] < 0.0 and np.min(beta_cs) < -0.20
assert beta_max > 3.0
assert eta_cs[-1] / eta_min > 100.0

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.1)

ax1.axvspan(rate_onset, rate_cs[-1] * 1.15, color=COLORS["peach"], alpha=0.8, label="Frictional thickening zone")
ax1.loglog(
    rate_cs, eta_cs, "o-", ms=4.5, mfc="none", color=COLORS["crimson"], lw=1.5,
    label="Cornstarch ~44 vol% (synthetic obs.)",
)
ax1.plot(rate_onset, eta_min, "D", ms=6.0, color=COLORS["ink"], label=rf"Onset ($\dot\gamma_c \approx {rate_onset:.1f}\ \mathrm{{s}}^{{-1}}$, $\tau_c \approx {tau_onset:.1f}\ \mathrm{{Pa}}$)")
ax1.set_xlabel(r"Shear rate, $\dot\gamma$ (1/s)")
ax1.set_ylabel(r"Apparent viscosity, $\eta(\dot\gamma)$ (Pa s)")
ax1.set_xlim(rate_cs[0] * 0.85, rate_cs[-1] * 1.15)
ax1.legend(loc="upper left", fontsize=7.1)
panel_label(ax1, "(a)", x=0.96, y=0.06, ha="right", va="bottom")

ax2.semilogx(
    rate_cs, beta_cs, "s-", ms=4.2, mfc="none", color=COLORS["cobalt"], lw=1.5,
    label=r"$\beta = \mathrm{d}\ln\eta / \mathrm{d}\ln\dot\gamma$",
)
ax2.axhline(0.0, color=COLORS["ink"], ls="--", lw=1.0, label=r"Thickening onset ($\beta = 0$)")
ax2.axhline(1.0, color=COLORS["carmine"], ls=":", lw=1.1, label=r"Steep frictional regime ($\beta = 1$)")
ax2.axvline(rate_onset, color=COLORS["muted"], ls=":", lw=0.9)
ax2.set_xlabel(r"Shear rate, $\dot\gamma$ (1/s)")
ax2.set_ylabel(r"Thickening exponent, $\beta(\dot\gamma)$ (-)")
ax2.legend(loc="upper left", fontsize=7.3)
panel_label(ax2, "(b)", x=0.96, y=0.06, ha="right", va="bottom")

show_figure(fig, "ch13_cornstarch_shear_thickening")"""
    ),
    md(
        r"""### How to Read Figure 13.2

- **Panel (a) — Two-Regime Non-Brownian Flow Curve:** Below $\dot\gamma_c \approx 1.7 - 2.4\ \mathrm{s}^{-1}$, the suspension shear-thins gently as $\eta$ drops from $3.7$ to $1.66\ \mathrm{Pa\cdot s}$ while weak particle layering reduces hydrodynamic drag and repulsive forces keep surfaces lubricated. Once shear stress exceeds $\tau_c \approx 2.8 - 4\ \mathrm{Pa}$ (black diamond, entering the peach hazard band), hydrodynamic compressive forces push rough starch granules into direct frictional contact, driving a **120-fold viscosity jump** to $201\ \mathrm{Pa\cdot s}$ over barely one decade of shear rate.
- **Panel (b) — Logarithmic Thickening Index** $\beta(\dot\gamma)$: Crossing $\beta = 0$ marks the exact onset of shear thickening where $\mathrm{d}\eta/\mathrm{d}\dot\gamma = 0$, while crossing $\beta = 1$ (where $\mathrm{d}\ln\tau / \mathrm{d}\ln\dot\gamma = 2$, dotted carmine threshold) signals severe frictional thickening where shear stress climbs faster than $\dot\gamma^2$, reaching $\beta_{\mathrm{max}} \approx 3.7$ and $\tau \propto \dot\gamma^{4.7}$. Operating a centrifugal or progressive-cavity pump inside the $\beta > 1$ zone risks abrupt jamming and seal blow-out.

---

## 5. Conceptual Exploration & Self-Check Questions

<details>
<summary><b>Self-Check Question 1:</b> Why does the Farris bimodal viscosity formula in Eq. 13.3 break down if the particle-size ratio $d_{\mathrm{coarse}} / d_{\mathrm{fine}}$ is only $1.5$ instead of $\ge 7 - 10$?</summary>

Farris's factorization $\eta_{r,\mathrm{bimodal}} = \eta_r(\phi_{f,\mathrm{eff}})\ \eta_r(\phi_c)$ relies on **geometric scale separation**: the fine spheres must be small enough to pack freely inside the tetrahedral and octahedral pore throats between touching coarse spheres without pushing coarse neighbors apart (**wall-exclusion free**), so the water-plus-fines mixture acts as an undisturbed continuum around each coarse particle. When $d_{\mathrm{coarse}} / d_{\mathrm{fine}} \approx 1.5$, fine particles bridge and wedge coarse particles apart, producing only a modest increase in $\phi_{\mathrm{max}}$ far weaker than Eq. 13.3 predicts.
</details>

<details>
<summary><b>Self-Check Question 2:</b> How can mayonnaise contain $78\ \mathrm{vol\%}$ dispersed vegetable-oil droplets in water with $\phi = 0.78$ when rigid spheres jam completely at $\phi_{\mathrm{max}} \approx 0.64$?</summary>

Unlike rigid glass beads, surfactant-stabilized liquid oil droplets are **deformable**. Above random close packing near $\phi \approx 0.64$, droplets compress against one another into faceted polyhedra separated by thin aqueous films. Because shearing this compressed foam-like emulsion requires stretching droplet interfaces against Laplace capillary pressure $\sim \Gamma / R_{\mathrm{drop}}$, the dispersion does not have infinite viscosity; instead it acquires a finite **elastic plateau modulus** $G'$ **and yield stress** $\tau_y$ above $\phi \approx 0.64$, flowing smoothly once $\tau > \tau_y$.
</details>

---

## 6. Exercises

1. **[Verify] Analytical Inversion of Krieger-Dougherty & Solids Dosing Tolerance:** Derive the exact algebraic inverse $\phi(\eta_r)$ of Eq. 13.2 for $[\eta] = 2.5$ and the calibrated $\phi_{\mathrm{max}}$ from `glass_beads_suspension.csv`. Compute the solids volume fractions corresponding to $\eta_r \in \{10, 50, 100\}$, verify each by round-trip evaluation in `su.krieger_dougherty`, and determine the maximum allowable solids overshoot $\Delta\phi$ at $\eta_r = 50$ before slurry viscosity rises by $+25\%$.
2. **[Diagnose] Quantitative Breakdown Thresholds of Einstein, Batchelor, and Quemada:** Tabulate `su.einstein`, `su.batchelor`, `su.quemada` using $\phi_{\mathrm{max,fit}}$, and `su.krieger_dougherty` across all concentrations in `glass_beads_suspension.csv` covering $\phi \in [0.02, 0.50]$ as well as noise-free Krieger-Dougherty reference curves. Identify the volume fractions above which Einstein and Batchelor first underestimate Krieger-Dougherty by more than $10\%$ and $25\%$.
3. **[Extend — Implement It Yourself] Asymmetric Farris Bimodal Optimizer (Angular Fines + Spherical Coarse Particles):** In real battery and ceramic slurries, milled fine powders often pack more loosely with $\phi_{\mathrm{max},f} = 0.54$ than spherical coarse particles with $\phi_{\mathrm{max},c} = 0.64$. Write a bounded 1-D optimizer around `su.farris_bimodal` to find the optimal fine share $x_f^{\ast}$ and minimum relative viscosity $\eta_{r,\min}$ across $\phi_{\mathrm{tot}} \in [0.45, 0.72]$, verify how asymmetry shifts $x_f^{\ast}$ toward lower fine fractions compared with Eq. 13.4, and determine the maximum total solids fraction pumpable below a ceiling $\eta_r \le 25$."""
    ),
]
