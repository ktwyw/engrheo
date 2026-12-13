"""Chapter 13: Suspensions and Emulsions — Maximum Packing, Farris Design, and Shear Thickening."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(13)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Whereas Chapters 09 through 12 focused on macromolecular chains whose elasticity arises from entropic coil deformation and topological entanglements, a vast share of industrial process streams are **multiphase particulate suspensions and liquid-in-liquid emulsions** (Mewis & Wagner 2012; Coussot 2005): lithium-ion battery electrode coating slurries, ceramic slip-casting and additive-manufacturing pastes, cementitious grouts, mineral tailings, molten chocolate, architectural paints, solid composite propellants, and food emulsions such as mayonnaise and salad dressings.

Across every one of these formulated products, process and formulation engineers confront the same severe optimization trade-off. **Raising the dispersed volume fraction** $\phi = V_{\mathrm{dispersed}} / V_{\mathrm{total}}$ delivers compelling downstream benefits: less solvent to evaporate in a $60\ \mathrm{m}$ battery-electrode drying oven, lower drying shrinkage and cracking in green ceramic bodies, higher energy density in propellants, and lower water transport costs in mineral pipelines. Yet as $\phi$ approaches geometric particle crowding at a **maximum packing fraction** $\phi_{\mathrm{max}}$, the suspension viscosity $\eta(\phi)$ **diverges hyperbolically to infinity**. Operating within $0.03 - 0.05$ of $\phi_{\mathrm{max}}$ places a plant on a rheological cliff edge where a $1\ \mathrm{vol\%}$ moisture evaporation loss or feeder weighing offset ca nearly double pipeline pressure drop and stall transfer pumps.

Two foundational rheological mechanisms allow engineers to design high-solids formulations safely rather than by trial-and-error batching:
1. **Multimodal Particle-Size Packing (The Farris Effect):** Rigid monodisperse spheres jam near random close packing where $\phi_{\mathrm{max}} \approx 0.58 - 0.64$. By splitting the solids budget between coarse particles and fine particles at least $7 - 10\times$ smaller in diameter (Farris 1968), the fine particles nest inside the liquid pore interstices between coarse spheres rather than pushing coarse neighbors apart. At high loadings such as $\phi_{\mathrm{tot}} = 0.58$, optimal bimodal blending cuts slurry viscosity **more than sixfold** at constant solvent content while dramatically widening batching tolerances.
2. **Lubricated-to-Frictional Shear Thickening (CST & DST):** Concentrated non-Brownian suspensions where $\phi \gtrsim 0.40$ and particle diameters satisfy $d \gtrsim 0.5 - 1\ \mu\mathrm{m}$ typically shear-thin gently at low shear stresses while thin liquid lubrication films or electrostatic and steric repulsive barriers keep particle surfaces separated. Once hydrodynamic compressive stress $\tau = \eta\dot\gamma$ exceeds a critical threshold $\tau_c$ set by surface repulsion, particles are forced into rough frictional contact networks—causing **continuous shear thickening (CST)** or abrupt **discontinuous shear thickening (DST)** capable of seizing progressive-cavity pumps, snapping mixer shafts, and tearing coating webs.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Contrast the dilute Einstein, semi-dilute Brownian Batchelor, and concentrated Krieger-Dougherty and Quemada relative-viscosity laws, derive the Farris (1968) effective-medium bimodal equation alongside its exact analytical optimal fine-fraction theorem, and classify shear thinning, CST, and DST via the logarithmic thickening exponent $\beta = \mathrm{d}\ln\eta / \mathrm{d}\ln\dot\gamma$ as well as deformable emulsion crowding above $\phi_{\mathrm{max}}$.
- **Algorithmic & Practical:** Calibrate $\phi_{\mathrm{max}}$ via bounded log-residual nonlinear regression in NumPy and SciPy, design minimum-viscosity bimodal coarse/fine blends at high solids loading $\phi_{\mathrm{tot}} = 0.58$ using `engrheo.suspensions.farris_bimodal`, and extract critical thickening onset shear rate $\dot\gamma_c$ and critical onset stress $\tau_c$ from flow-curve derivatives.
- **Verification:** Verify your from-scratch Krieger-Dougherty fitter and Farris bimodal evaluator to machine precision against `engrheo.suspensions`, confirm the exact analytical optimal fine fraction $x_f^{\ast} = 1 - (1 - \sqrt{1 - \phi_{\mathrm{tot}}}) / \phi_{\mathrm{tot}}$ for symmetric bimodal spheres, and recover $\phi_{\mathrm{max}}$ on `glass_beads_suspension.csv`."""
    ),
    md(
        r"""## 2. Physical Principles & Governing Equations

### 2.1 From Dilute Spheres to the Concentrated Jamming Singularity

Consider rigid, neutrally buoyant, non-aggregating particles suspended at volume fraction $\phi \in [0, \phi_{\mathrm{max}})$ in a Newtonian continuous phase of viscosity $\eta_s$. Because pure hydrodynamic stress scales proportionally to $\eta_s \dot\gamma$, factoring out the suspending liquid defines the dimensionless **relative viscosity** $\eta_r(\phi) = \eta(\phi) / \eta_s$. Note an immediate practical rule for plant conversions: hydrodynamic equations always act on **volume fraction** $\phi$, never mass fraction $w$. For solids of true particle density $\rho_p$ dispersed in a liquid of density $\rho_s$, mass fraction converts nonlinearly to volume fraction via $\phi = (w / \rho_p) / [w / \rho_p + (1 - w)/\rho_s]$.

As $\phi$ increases from infinite dilution toward geometric jamming, particle-fluid and particle-particle interactions progress through three distinct regimes (Mewis & Wagner 2012, Chs. 2–3):

$$
\eta_{r,\mathrm{Einstein}}(\phi) = 1 + [\eta]\phi \quad (\phi \lesssim 0.03), \qquad \eta_{r,\mathrm{Batchelor}}(\phi) = 1 + 2.5\phi + 6.2\phi^2 \quad (\phi \lesssim 0.12), \tag{13.1}
$$

where the dimensionless **intrinsic viscosity** $[\eta] = \lim_{\phi \to 0} (\eta_r - 1)/\phi$ equals exactly $5/2 = 2.5$ for rigid no-slip spheres and increases for prolate rods, oblate clay or graphite platelets, or porous solvated flocs because tumbling non-spherical particles disturb a larger volume of surrounding fluid per unit solid volume. Einstein's linear law treats each sphere as isolated; Batchelor (1977) added exact two-sphere hydrodynamic lubrication and Brownian thermodynamic stresslets in the low-Peclet limit where $Pe = 6\pi\eta_s a^3 \dot\gamma / k_{\mathrm{B}}T \ll 1$, establishing the quadratic coefficient $+6.2\phi^2$.

Above $\phi \approx 0.15$, three-body and multi-body crowding render finite polynomial expansions useless because no polynomial can diverge at a finite packing ceiling $\phi_{\mathrm{max}}$. Krieger and Dougherty (1959) derived a self-consistent differential crowding law by adding an infinitesimal parcel of solids $\mathrm{d}\phi$ into an existing suspension whose available free space is reduced by $(1 - \phi / \phi_{\mathrm{max}})$, while Maron and Pierce (1956) and Quemada (1977) arrived at an inverse-square structural crowding form:

$$
\eta_{r,\mathrm{KD}}(\phi) = \left(1 - \frac{\phi}{\phi_{\mathrm{max}}}\right)^{-[\eta]\phi_{\mathrm{max}}}, \qquad \eta_{r,\mathrm{Q}}(\phi) = \left(1 - \frac{\phi}{\phi_{\mathrm{max}}}\right)^{-2}. \tag{13.2}
$$

Performing a binomial Taylor expansion of $\eta_{r,\mathrm{KD}}(\phi)$ around $\phi = 0$ yields $1 + [\eta]\phi + \frac{1}{2}[\eta]([\eta] + \phi_{\mathrm{max}}^{-1})\phi^2 + O(\phi^3)$: Krieger-Dougherty **automatically recovers Einstein's exact dilute slope** $[\eta]$ while diverging cleanly as $\phi \to \phi_{\mathrm{max}}^{-}$. Notice also why $\phi_{\mathrm{max}}$ itself depends on shear rate in Brownian colloids: at low shear where $Pe \ll 1$, random thermal motion resists ordered layering so spheres jam earlier around $\phi_{\mathrm{max},0} \approx 0.58 - 0.61$; at high shear where $Pe \gg 1$ prior to frictional thickening, flow-aligned layers pack more efficiently up to $\phi_{\mathrm{max},\infty} \approx 0.64 - 0.71$, producing colloidal shear thinning even in a Newtonian solvent.

### 2.2 Farris (1968) Effective-Medium Theory for Bimodal Formulations

Suppose a fixed total solids volume fraction $\phi_{\mathrm{tot}} = \phi_f + \phi_c$ is partitioned between a **fine** population of volume fraction $\phi_f = x_f \phi_{\mathrm{tot}}$ with fine solids share $x_f \in [0, 1]$ and a **coarse** population of volume fraction $\phi_c = (1 - x_f)\phi_{\mathrm{tot}}$, chosen with a wide particle-size ratio $d_{\mathrm{coarse}} / d_{\mathrm{fine}} \gtrsim 7 - 10$. Why does that size separation allow exact factorization? Because $d_{\mathrm{fine}} \ll d_{\mathrm{coarse}}$, the fine particles do not see individual coarse curvature—they reside inside the non-coarse interstitial volume $(1 - \phi_c)V_{\mathrm{total}}$ surrounding the coarse particles. Their **effective volume fraction inside the suspending liquid + fines medium** is therefore $\phi_{f,\mathrm{eff}} = V_{\mathrm{fine}} / (V_{\mathrm{liquid}} + V_{\mathrm{fine}})$:

$$
\phi_{f,\mathrm{eff}} = \frac{\phi_f}{1 - \phi_c} = \frac{x_f \phi_{\mathrm{tot}}}{1 - (1 - x_f)\phi_{\mathrm{tot}}}, \qquad \eta_{r,\mathrm{bimodal}}(\phi_{\mathrm{tot}}, x_f) = \eta_{r,\mathrm{KD}}\left(\phi_{f,\mathrm{eff}};\ \phi_{\mathrm{max},f}\right)\ \eta_{r,\mathrm{KD}}\left(\phi_c;\ \phi_{\mathrm{max},c}\right). \tag{13.3}
$$

In turn, each coarse particle moves through an effective homogeneous continuum of viscosity $\eta_{\mathrm{eff}} = \eta_s\ \eta_{r,\mathrm{KD}}(\phi_{f,\mathrm{eff}};\ \phi_{\mathrm{max},f})$ and multiplies that continuum viscosity by $\eta_{r,\mathrm{KD}}(\phi_c;\ \phi_{\mathrm{max},c})$, yielding Eq. 13.3 (Farris 1968). Check the volume conservation identity: $(1 - \phi_{f,\mathrm{eff}})(1 - \phi_c) = [1 - \phi_f/(1 - \phi_c)](1 - \phi_c) = 1 - \phi_c - \phi_f = 1 - \phi_{\mathrm{tot}}$. Consequently, when both size classes share identical packing limits $\phi_{\mathrm{max},f} = \phi_{\mathrm{max},c} = \phi_m$ and intrinsic viscosity $[\eta]$, minimizing $\ln\eta_{r,\mathrm{bimodal}}$ subject to $(1 - \phi_{f,\mathrm{eff}})(1 - \phi_c) = 1 - \phi_{\mathrm{tot}}$ occurs by symmetry when **both size classes are equally crowded**, namely $\phi_{f,\mathrm{eff}} = \phi_c = 1 - \sqrt{1 - \phi_{\mathrm{tot}}}$, yielding the **exact closed-form Farris optimal fine share**:

$$
x_f^{\ast}(\phi_{\mathrm{tot}}) = 1 - \frac{1 - \sqrt{1 - \phi_{\mathrm{tot}}}}{\phi_{\mathrm{tot}}} = \frac{\sqrt{1 - \phi_{\mathrm{tot}}} - (1 - \phi_{\mathrm{tot}})}{\phi_{\mathrm{tot}}}. \tag{13.4}
$$

Notice two key consequences of Eq. 13.4: first, for symmetric spheres $x_f^{\ast}$ depends *only* on total solids $\phi_{\mathrm{tot}}$, giving $x_f^{\ast} \to 0.50$ as $\phi_{\mathrm{tot}} \to 0$ and $x_f^{\ast} = 0.393$ at $\phi_{\mathrm{tot}} = 0.58$, favoring a $60:40$ coarse-to-fine split at high loading because coarse spheres displace interstitial volume where fines must fit. Second, bimodal packing remains liquid up to $\phi_{\mathrm{tot},\max} = 1 - (1 - \phi_m)^2$, which reaches $\phi_{\mathrm{tot},\max} = 0.870$ for $\phi_m = 0.64$, well past the monodisperse jamming ceiling.

### 2.3 Frictional Shear Thickening and Compressed Emulsions

To diagnose shear-thickening hazards across a measured flow curve $\eta(\dot\gamma)$ with shear stress $\tau(\dot\gamma) = \eta(\dot\gamma)\dot\gamma$, we evaluate the local **logarithmic thickening exponent** $\beta(\dot\gamma)$ (Mewis & Wagner 2012, Ch. 8):

$$
\beta(\dot\gamma) = \frac{\mathrm{d}\ln\eta}{\mathrm{d}\ln\dot\gamma}, \qquad \frac{\mathrm{d}\ln\tau}{\mathrm{d}\ln\dot\gamma} = 1 + \beta(\dot\gamma). \tag{13.5}
$$

Every value of $\beta$ maps to a distinct physical flow regime:
- $\beta < 0$: **Shear thinning** via hydrodynamic layering or floc breakup, where $\beta \to n - 1 \in (-1, 0)$ for a power-law fluid.
- $\beta = 0$ at local viscosity minimum $\eta_{\min}$, $\dot\gamma_c$, and $\tau_c = \eta_{\min}\dot\gamma_c$: **Critical thickening onset**, where compressive hydrodynamic normal forces $\sim \tau a^2$ begin overcoming electrostatic, steric, or lubrication barriers to create rough frictional particle contacts (making onset fundamentally **stress-controlled** at $\tau_c$ rather than rate-controlled).
- $0 < \beta \lesssim 1$: **Continuous shear thickening (CST)**, where the fraction of frictional contacts grows smoothly with stress.
- $\beta \gg 1$ approaching $\beta \to \infty$ on a rate-controlled plot: **Steep frictional / discontinuous shear thickening (DST)**, where frictional force chains percolate toward the lower frictional jamming limit $\phi_m^{\mu} < \phi_m^{0}$ and shear stress jumps nearly vertically at fixed shear rate.

**How do concentrated emulsions differ from rigid suspensions?** When droplet capillary number $Ca = \eta_s \dot\gamma R_{\mathrm{drop}} / \Gamma \ll 1$ and $\phi < \phi_{\mathrm{max}} \approx 0.64$, surfactant-stabilized droplets remain spherical and follow concentrated crowding curves closely (with Taylor viscosity-ratio modifications if internal droplet circulation occurs). Above $\phi \approx 0.64$, however, liquid droplets **deform into compressed polyhedra** separated by thin liquid films rather than locking into rigid frictional jamming. High-internal-phase emulsions such as mayonnaise where $\phi \approx 0.75 - 0.82$ behave as soft yield-stress elastoplastic solids whose plateau modulus $G' \sim (\Gamma / R_{\mathrm{drop}})\phi^{1/3}(\phi - \phi_{\mathrm{max}})$ and yield stress $\tau_y$ scale directly with Laplace capillary pressure $\Gamma / R_{\mathrm{drop}}$.

### Worked Engineering Hand Calculation

Let us verify Eqs. 13.2 through 13.4 on a pocket calculator for a ceramic casting slurry formulated at total solids volume fraction $\phi_{\mathrm{tot}} = 0.560$ in an aqueous binder solution of viscosity $\eta_s = 0.050\ \mathrm{Pa\cdot s}$, using spherical alumina powders characterized by $[\eta] = 2.50$ and $\phi_{\mathrm{max}} = 0.620$:

1. **Unimodal Slurry Viscosity (Eq. 13.2):**
   - Krieger-Dougherty exponent: $[\eta]\phi_{\mathrm{max}} = (2.50)(0.620) = 1.550$.
   - Free-packing margin: $1 - \phi_{\mathrm{tot}}/\phi_{\mathrm{max}} = 1 - 0.560 / 0.620 = 0.09677$.
   - Relative viscosity: $\eta_{r,\mathrm{mono}} = (0.09677)^{-1.550} = 37.33$, giving $\eta_{\mathrm{mono}} = (0.050\ \mathrm{Pa\cdot s})(37.33) = 1.87\ \mathrm{Pa\cdot s}$. By comparison, Einstein's $1 + 2.5(0.560) = 2.40$ underestimates viscosity by $15.6\times$.
2. **Optimal Farris Bimodal Redesign at Identical 56.0 vol% Solids (Eqs. 13.3–13.4):**
   - Blending $2\ \mu\mathrm{m}$ fines with $24\ \mu\mathrm{m}$ coarse spheres where $d_c / d_f = 12 \ge 10$ and $\phi_{\mathrm{max},f} = \phi_{\mathrm{max},c} = 0.620$, Eq. 13.4 gives $\sqrt{1 - 0.560} = \sqrt{0.440} = 0.66332$ and $x_f^{\ast} = 1 - (1 - 0.66332)/0.560 = 0.3988$, corresponding to $39.9\%$ fines and $60.1\%$ coarse solids.
   - Coarse loading $\phi_c = (0.6012)(0.560) = 0.3367$ and fine loading $\phi_f = (0.3988)(0.560) = 0.2233$.
   - Interstitial fine concentration: $\phi_{f,\mathrm{eff}} = 0.2233 / (1 - 0.3367) = 0.3367 = \phi_c$, confirming exact balanced crowding between the two size scales.
   - Each Krieger-Dougherty factor equals $(1 - 0.3367 / 0.620)^{-1.550} = (0.4569)^{-1.550} = 3.368$, yielding $\eta_{r,\mathrm{bimodal}} = (3.368)^2 = 11.34$ and $\eta_{\mathrm{bimodal}} = 0.567\ \mathrm{Pa\cdot s}$—a **3.3-fold viscosity reduction** at fixed moisture content.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Typical Range |
| :--- | :--- | :--- | :--- |
| $\phi,\ \phi_{\mathrm{max}}$ | Dispersed volume fraction and maximum packing limit | $-$ | $0 \le \phi < \phi_{\mathrm{max}} \approx 0.54 - 0.74$ |
| $\eta_s,\ \eta,\ \eta_r = \eta/\eta_s$ | Solvent viscosity, suspension viscosity, and relative viscosity | $\mathrm{Pa\cdot s}$, $\mathrm{Pa\cdot s}$, $-$ | $\eta_r \in [1, 10^4]$ |
| $[\eta]$ | Intrinsic viscosity (equal to $2.5$ for rigid spheres) | $-$ | $2.5$ (spheres) to $> 10$ (rods/flocs) |
| $x_f = \phi_f / \phi_{\mathrm{tot}}$ | Fine-particle share of total solids volume | $-$ | $0 - 1$, optimum $x_f^{\ast} \approx 0.35 - 0.43$ |
| $\phi_{f,\mathrm{eff}} = \phi_f / (1 - \phi_c)$ | Effective fine concentration inside non-coarse interstices | $-$ | $0 \le \phi_{f,\mathrm{eff}} < \phi_{\mathrm{max},f}$ |
| $\beta = \mathrm{d}\ln\eta / \mathrm{d}\ln\dot\gamma$ | Logarithmic shear-thickening exponent | $-$ | $< 0$ thinning; $> 0$ thickening |
| $\dot\gamma_c,\ \tau_c$ | Critical shear rate and stress at shear-thickening onset where $\beta = 0$ | $\mathrm{s}^{-1}$, $\mathrm{Pa}$ | Material-specific onset threshold |"""
    ),
    md(
        r"""## 3. Inside the Algorithm

### 3.1 Singularity-Safe Bounded Log Regression and Farris Feasibility Bounds

Calibrating and optimizing concentrated suspension models requires respecting hard geometric domain boundaries:
1. **Bounded Log-Residual Regression** for $\phi_{\mathrm{max}}$: Evaluating $\ln(1 - \phi_k / \phi_{\mathrm{max}})$ raises a domain error if a trial Newton step ever tests $\phi_{\mathrm{max}} \le \max(\phi_{\mathrm{obs}})$. `engrheo.suspensions.fit_krieger_dougherty` enforces the strict lower bound $\phi_{\mathrm{max}} \ge \max(\phi_{\mathrm{obs}}) + 10^{-6}$ inside trust-region reflective least squares (`scipy.optimize.least_squares`) on logarithmic residuals $\ln\eta_{r,\mathrm{KD}}(\phi_k) - \ln\eta_{r,\mathrm{obs},k}$, preventing trial steps from crossing the jamming asymptote while weighting dilute points near $\eta_r \approx 1.05$ and concentrated points near $\eta_r \approx 13$ proportionally.
2. **Admissible Fine-Share Interval in Multimodal Optimization:** When $\phi_{\mathrm{tot}}$ exceeds one or both unimodal packing limits (for instance $\phi_{\mathrm{tot}} = 0.68 > \phi_{\mathrm{max}} = 0.64$ ceiling), pure coarse $x_f = 0$ and pure fine $x_f = 1$ endpoints are physically jammed solids. Liquid flow exists strictly on the open interval where $\phi_c < \phi_{\mathrm{max},c}$ and $\phi_{f,\mathrm{eff}} < \phi_{\mathrm{max},f}$, which `su.farris_bimodal` validates explicitly before evaluating Eq. 13.3.

### 3.2 Computational Roadmap

Our three computational cells build from exact verification to plant formulation design and hazard diagnostics:
1. **Cell 1 — From-Scratch Krieger-Dougherty Fitter & Analytical Farris Theorem Verification:** Codes bounded log-space Krieger-Dougherty regression and Farris effective-medium assembly from scratch in NumPy and SciPy, confirms machine-precision agreement within $10^{-11} - 10^{-13}$ relative tolerance against `engrheo.suspensions`, and verifies numerical minimization against the exact analytical optimum $x_f^{\ast}$ in Eq. 13.4.
2. **Cell 2 — Dilute-to-Jamming Regimes & Sixfold Bimodal Viscosity Reduction (Figure 13.1):** Compares Einstein, Batchelor, and calibrated Krieger-Dougherty curves against `glass_beads_suspension.csv`, then designs Farris bimodal blends at $\phi_{\mathrm{tot}} \in \{0.50, 0.55, 0.58\}$ and quantifies batch-dosing sensitivity for $+0.01\ \Delta\phi$.
3. **Cell 3 — Frictional Shear-Thickening Onset & Logarithmic Slope (Figure 13.2):** Differentiates `cornstarch_flow_curve.csv` in log-log coordinates to extract $(\dot\gamma_c, \tau_c, \eta_{\min})$ and map the safe operating window versus the steep frictional thickening hazard zone where $\beta > 1$.

> **Numerical & Experimental Watch-Outs:**
> - **Parameter Collinearity** between $[\eta]$ and $\phi_{\mathrm{max}}$: Attempting a two-parameter free fit of $([\eta], \phi_{\mathrm{max}})$ on concentrated data alone where $\phi > 0.30$ is poorly conditioned because higher $[\eta]$ trades off against higher $\phi_{\mathrm{max}}$. Fix $[\eta] = 2.5$ (`fix_intrinsic=2.5`) for hard spheres unless dilute capillary viscometry across $\phi \in [0.01, 0.08]$ is included to anchor $[\eta]$ independently.
> - **Mass Fraction vs. Volume Fraction Mistakes:** Always convert gravimetric weight percent $w$ using measured pycnometer particle density $\rho_p$ (including occluded pores or surface hydration shells) before calling `su.krieger_dougherty`.
> - **Wall Slip, Sedimentation, and Dilatant Edge Ejection in the Lab:** Smooth rheometer plates slip against concentrated particle layers at low stress, while frictional shear thickening causes positive normal dilation (granular Reynolds dilatancy pushing plates apart) and sample ejection at the rim. Use roughened or serrated parallel plates with roughness $R_a \gtrsim d_{\mathrm{particle}}$ and solvent traps to prevent rim drying (Ewoldt, Johnston & Caretta 2015)."""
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

We first compare the dilute Einstein law $1 + 2.5\phi$, semi-dilute Brownian Batchelor law $1 + 2.5\phi + 6.2\phi^2$, and calibrated Krieger-Dougherty prediction against `glass_beads_suspension.csv`, a **Tier 2 — Synthetic Teaching Dataset** modeled after $40 - 60\ \mu\mathrm{m}$ spherical glass beads in silicone oil generated with $\phi_{\mathrm{max,true}} = 0.61$, $[\eta] = 2.5$, and $3\%$ lognormal scatter. In Panel (b), we evaluate `su.farris_bimodal` using the calibrated packing limit $\phi_{\mathrm{max},f} = \phi_{\mathrm{max},c} = \phi_{\mathrm{max,fit}} = 0.6136$ across three high solids loadings $\phi_{\mathrm{tot}} \in \{0.50, 0.55, 0.58\}$ to quantify both the viscosity reduction and the dosing-sensitivity stabilization achieved near the unimodal jamming boundary."""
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

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)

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
ax1.axvline(pm_fit, color=COLORS["carmine"], ls="-.", lw=1.05, label=r"Jamming asymptote $\phi_{\mathrm{max}}$")
ax1.set_xlabel(r"Solids volume fraction, $\phi$ ($-$)")
ax1.set_ylabel(r"Relative viscosity, $\eta_r = \eta / \eta_s$ ($-$)")
ax1.set_xlim(0.0, 0.64)
ax1.set_ylim(0.9, 165.0)
ax1.legend(loc="upper left", fontsize=7.0)
panel_label(ax1, "(a)", "Hard-sphere jamming asymptote")

for ptot, col, ls in ((0.50, COLORS["cerulean"], "--"), (0.55, COLORS["cobalt"], "-."), (0.58, COLORS["crimson"], "-")):
    vals = np.array([su.farris_bimodal(ptot, float(x), pm_fit, pm_fit) for x in xf_grid])
    x_st = float(1.0 - (1.0 - np.sqrt(1.0 - ptot)) / ptot)
    y_st = su.farris_bimodal(ptot, x_st, pm_fit, pm_fit)
    ax2.semilogy(xf_grid, vals, ls=ls, color=col, lw=1.6, label=rf"$\phi_{{\mathrm{{tot}}}} = {ptot:.2f}$")
    ax2.plot(x_st, y_st, "D", ms=4.8, mfc="none", mec=col, mew=1.3)

ax2.plot([], [], "D", ms=4.8, mfc="none", mec=COLORS["ink"], mew=1.3, label="Exact Farris optimum")
ax2.set_xlabel(r"Fine-particle solids share, $x_f = \phi_f / \phi_{\mathrm{tot}}$ ($-$)")
ax2.set_ylabel(r"Bimodal relative viscosity, $\eta_{r,\mathrm{bimodal}}$ ($-$)")
ax2.set_ylim(5.0, 1.35e2)
ax2.set_yticks([5.0, 10.0, 20.0, 50.0, 100.0])
ax2.set_yticklabels(["5", "10", "20", "50", "100"])
ax2.legend(loc="upper center", fontsize=7.2)
panel_label(ax2, "(b)", "Farris bimodal viscosity trough")

show_figure(fig, "ch13_packing_and_farris")"""
    ),
    md(
        r"""### How to Read Figure 13.1

- **Panel (a) — Progressive Breakdown of Dilute Laws & Hyperbolic Jamming Wall:** Open cobalt circles show `glass_beads_suspension.csv` across $\phi \in [0.02, 0.50]$. Einstein's linear asymptote (dotted grey) separates below the data once $\phi > 0.08$, and Batchelor's two-body quadratic law (dashed cerulean) falls behind above $\phi \approx 0.20$ where multi-particle lubrication cages form. The single-parameter Krieger-Dougherty fit (solid crimson, $\phi_{\mathrm{max}} = 0.614$, log-RMS $= 2.93\%$ versus $3\%$ synthetic noise) captures the entire curvature from dilution up to the steep vertical ascent approaching the dash-dotted carmine jamming wall at $\phi_{\mathrm{max}} = 0.614$.
- **Panel (b) — Sixfold Viscosity Drop and Process Robustness via Farris Bimodal Packing:** Each U-curve traces bimodal relative viscosity from $100\%$ coarse spheres at $x_f = 0$ to $100\%$ fine spheres at $x_f = 1$ at constant total solids. At $\phi_{\mathrm{tot}} = 0.58$ (solid crimson), either unimodal endpoint sits precariously close to $\phi_{\mathrm{max}} = 0.614$ at $\eta_r = 86.2$, where a tiny $+1\ \mathrm{vol\%}$ solids fluctuation from $\phi = 0.58$ to $0.59$ multiplies viscosity by **1.72 times** (a $+72\%$ pressure-drop spike). Blending $x_f^{\ast} = 39.3\%$ fine spheres into $60.7\%$ coarse spheres (open diamond) drops relative viscosity **6.31-fold** down to $\eta_r = 13.66$, and cuts the $+0.01$ solids sensitivity down to just **1.10 times** (only a $+10\%$ change). Note also the broad flat bottom of the U-trough across $x_f \in [0.28, 0.52]$: normal industrial powder feeder variations of $\pm 3\%$ in fine/coarse ratio scarcely alter the blend viscosity.

### 4.2 Frictional Shear-Thickening Diagnostics on Concentrated Cornstarch

Next, we diagnose `cornstarch_flow_curve.csv`, a **Tier 2 — Synthetic Teaching Dataset** modeled after an $\approx 44\ \mathrm{vol\%}$ aqueous cornstarch dispersion tested on sandblasted parallel plates at $22\ ^{\circ}\mathrm{C}$. Computing shear stress $\tau = \eta\dot\gamma$ and the centered log-log derivative $\beta(\dot\gamma) = \mathrm{d}\ln\eta / \mathrm{d}\ln\dot\gamma$ pinpoints the critical onset coordinate $(\dot\gamma_c, \tau_c)$ where protective lubrication breaks down into frictional contact networks."""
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

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)

ax1.axvspan(rate_onset, 25.0, color=COLORS["peach"], alpha=0.8, label="Frictional zone")
ax1.loglog(
    rate_cs, eta_cs, "o-", ms=4.4, mfc="none", color=COLORS["crimson"], lw=1.55,
    label="Cornstarch 44 vol%",
)
ax1.plot(
    rate_onset, eta_min, "D", ms=5.8, color=COLORS["ink"],
    label=rf"Onset ($\dot{{\gamma}}_c = {rate_onset:.1f}\ \mathrm{{s^{{-1}}}}$)",
)
ax1.set_xlabel(r"Shear rate, $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Apparent viscosity, $\eta(\dot{\gamma})$ ($\mathrm{Pa\cdot s}$)")
ax1.set_xlim(0.06, 25.0)
ax1.set_ylim(1.35, 440.0)
ax1.legend(loc="upper left", fontsize=6.9, handlelength=1.45)
panel_label(ax1, "(a)", "Cornstarch shear-thickening curve")

ax2.semilogx(
    rate_cs, beta_cs, "s-", ms=4.2, mfc="none", color=COLORS["cobalt"], lw=1.55,
    label=r"Slope $\beta(\dot{\gamma})$",
)
ax2.axhline(0.0, color=COLORS["ink"], ls="--", lw=1.0, label=r"Onset ($\beta = 0$)")
ax2.axhline(1.0, color=COLORS["carmine"], ls=":", lw=1.15, label=r"Frictional ($\beta = 1$)")
ax2.axvline(rate_onset, color=COLORS["muted"], ls=":", lw=0.95)
ax2.set_xlabel(r"Shear rate, $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2.set_ylabel(r"Thickening exponent, $\beta(\dot{\gamma})$ ($-$)")
ax2.set_xlim(0.06, 25.0)
ax2.set_ylim(-0.7, 4.3)
ax2.legend(loc="upper left", fontsize=6.9, handlelength=1.45)
panel_label(ax2, "(b)", "Logarithmic thickening exponent")

show_figure(fig, "ch13_cornstarch_shear_thickening")"""
    ),
    md(
        r"""### How to Read Figure 13.2

- **Panel (a) — Two-Regime Non-Brownian Suspension Flow Curve:** To the left of the solid black onset diamond where $\dot\gamma < \dot\gamma_c = 1.69\ \mathrm{s}^{-1}$ (white safe operating band), the $44\ \mathrm{vol\%}$ cornstarch slurry shear-thins gently from $3.7\ \mathrm{Pa\cdot s}$ down to $\eta_{\min} = 1.66\ \mathrm{Pa\cdot s}$ as flow organizes granules while steric and hydration repulsion maintains lubricated gaps. Once local shear stress reaches the critical onset stress $\tau_c = \eta_{\min}\dot\gamma_c = 2.80\ \mathrm{Pa}$ (entering the peach frictional hazard zone), compressive hydrodynamic forces push rough granules into direct solid-solid frictional contact, driving a **121-fold viscosity surge** up to $201.5\ \mathrm{Pa\cdot s}$ at $19.9\ \mathrm{s}^{-1}$.
- **Panel (b) — Quantitative Hazard Classification** via $\beta(\dot\gamma) = \mathrm{d}\ln\eta / \mathrm{d}\ln\dot\gamma$: Below $1.69\ \mathrm{s}^{-1}$, $\beta < 0$ (dipping near $-0.45$ slope) confirms mild shear thinning. Crossing the dashed black line $\beta = 0$ marks the exact onset of continuous shear thickening (CST). Around $\dot\gamma \approx 4\ \mathrm{s}^{-1}$, $\beta$ crosses the dotted carmine threshold $\beta = 1$ where $\tau \propto \dot\gamma^{1+\beta} = \dot\gamma^2$ (quadratic inertial-like stress growth) and peaks at $\beta_{\max} = 3.70$ where $\tau \propto \dot\gamma^{4.7}$, signaling severe frictional contact percolation approaching discontinuous shear thickening (DST).
- **Plant Equipment Sizing Rule:** When pumping or agitating a potentially shear-thickening paste (starch slurries, fumed-silica coatings, high-solids mineral slurries, or ceramic slips), **design maximum wall shear stress** $\tau_w$ **everywhere in pipes, valves, and impeller tips to stay safely below** $\tau_c$ (such as $\tau_w \le 0.5\ \tau_c$ maximum operating stress), or add polymeric dispersants that strengthen interparticle repulsion (raising $\tau_c$ proportionally) and broaden the particle-size distribution via Farris blending (raising $\phi_m^{\mu}$ away from $\phi_{\mathrm{tot}}$ loading).

---

## 5. Conceptual Exploration & Self-Check Questions

### Key Takeaways for Industrial Practice

- **Convert Weight Percent to True Volume Fraction First:** Always compute $\phi$ from particle and liquid densities before applying Einstein, Batchelor, Krieger-Dougherty, or Farris formulas; dilute linear and quadratic expansions fail above $\phi \approx 0.12 - 0.25$.
- **Monitor Normalized Packing Proximity** $\phi / \phi_{\mathrm{max}}$, **Not Absolute** $\phi$ **Alone:** A slurry at $\phi = 0.52$ with angular platelets having $\phi_{\mathrm{max}} = 0.54$ where $\phi/\phi_{\mathrm{max}} = 0.96$ is far closer to jamming than spherical beads at $\phi = 0.56$ having $\phi_{\mathrm{max}} = 0.64$ where $\phi/\phi_{\mathrm{max}} = 0.88$.
- **Use Farris Bimodal Blending to Unlock High Solids:** Maintaining $d_{\mathrm{coarse}}/d_{\mathrm{fine}} \gtrsim 7 - 10$ and $x_f \approx 32 - 40\%$ lowers viscosity several-fold at fixed solvent content and desensitizes production lines to minor moisture fluctuations.
- **Treat Shear-Thickening Onset as a Critical Stress** $\tau_c$, **Not Just a Critical Rate** $\dot\gamma_c$: Keep pipe-wall, screen-mesh, and impeller tip stresses below $\tau_c$ where $\beta = 0$ and strictly out of the $\beta > 1$ frictional contact zone.

<details>
<summary><b>Self-Check Question 1:</b> Why does the Farris bimodal viscosity formula in Eq. 13.3 break down if the particle-size ratio $d_{\mathrm{coarse}} / d_{\mathrm{fine}}$ is only $1.5$ instead of $\ge 7 - 10$?</summary>

Farris's product factorization $\eta_{r,\mathrm{bimodal}} = \eta_r(\phi_{f,\mathrm{eff}})\ \eta_r(\phi_c)$ relies on **geometric scale separation**: the fine spheres must be small enough to pack freely inside the tetrahedral and octahedral pore throats between touching coarse spheres (throat radius roughly $0.15 - 0.22\ d_{\mathrm{coarse}}$ diameter) without wedging coarse neighbors apart (**zero wall-exclusion disturbance**), so the liquid-plus-fines mixture acts as a true effective continuum around each coarse sphere. When $d_{\mathrm{coarse}} / d_{\mathrm{fine}} \approx 1.5$, "fine" particles are far larger than the coarse pore throats, disrupting coarse packing and yielding only a modest rise in $\phi_{\mathrm{max}}$ far weaker than Eq. 13.3 predicts.

</details>

<details>
<summary><b>Self-Check Question 2:</b> How can mayonnaise contain $78\ \mathrm{vol\%}$ dispersed vegetable-oil droplets in water with $\phi = 0.78$ when rigid spheres jam completely at $\phi_{\mathrm{max}} \approx 0.64$?</summary>

Unlike rigid glass beads or mineral grains, egg-lecithin-stabilized liquid oil droplets are **deformable**. Once oil volume fraction exceeds random close packing near $\phi \approx 0.64$, droplets press against one another and flatten into space-filling faceted polyhedra separated by thin aqueous films. Because shearing this compressed emulsion requires stretching droplet interfaces against Laplace capillary pressure $\sim \Gamma / R_{\mathrm{drop}}$ so neighbor droplets can swap past one another, the material does not have infinite steady viscosity; instead it behaves as a **viscoplastic yield-stress soft solid** (Chapter 04) with finite elastic modulus $G'$ at rest and smooth shear-thinning flow once $\tau > \tau_y$.

</details>

<details>
<summary><b>Self-Check Question 3:</b> A coatings plant increases the suspending binder viscosity $\eta_s$ twofold (by cooling the jacketed mix tank by $15\ ^{\circ}\mathrm{C}$ temperature) on a $48\ \mathrm{vol\%}$ pigment dispersion whose repulsive onset stress for shear thickening is $\tau_c = 25\ \mathrm{Pa}$. Does the critical impeller speed $\dot\gamma_c$ at which shear thickening starts increase, stay the same, or decrease by half?</summary>

**It decreases by half.** Frictional shear thickening starts when hydrodynamic compressive stress $\tau \approx \eta(\phi)\dot\gamma = \eta_s \eta_r(\phi)\dot\gamma$ overcomes the interparticle repulsive force barrier per unit area, which fixes the **critical onset stress** $\tau_c \approx 25\ \mathrm{Pa}$ nearly independently of solvent viscosity $\eta_s$. Because $\dot\gamma_c = \tau_c / [\eta_s \eta_r(\phi)]$, doubling $\eta_s$ by cooling the batch **halves the safe critical shear rate**, lowering $\dot\gamma_c$ by a factor of two and explaining why cold winter startups frequently trigger unexpected mixer overload trips on concentrated dispersions that ran smoothly at summer ambient temperatures.

</details>

---

## 6. Exercises

1. **[Verify] Analytical Inversion of Krieger-Dougherty & Solids Dosing Tolerance:** Derive the exact algebraic inverse $\phi(\eta_r)$ of Eq. 13.2 for $[\eta] = 2.5$ and the calibrated $\phi_{\mathrm{max}}$ from `glass_beads_suspension.csv`. Compute the solids volume fractions corresponding to $\eta_r \in \{10, 50, 100\}$, verify each by round-trip evaluation in `su.krieger_dougherty`, and determine the maximum allowable solids overshoot $\Delta\phi$ at $\eta_r = 50$ before slurry viscosity rises by $+25\%$.
2. **[Diagnose] Quantitative Breakdown Thresholds of Einstein, Batchelor, and Quemada:** Tabulate `su.einstein`, `su.batchelor`, `su.quemada` using $\phi_{\mathrm{max,fit}}$, and `su.krieger_dougherty` across all concentrations in `glass_beads_suspension.csv` covering $\phi \in [0.02, 0.50]$ as well as dense Krieger-Dougherty reference curves. Identify the volume fractions above which Einstein and Batchelor first underestimate Krieger-Dougherty by more than $10\%$ and $25\%$.
3. **[Extend — Implement It Yourself] Asymmetric Farris Bimodal Optimizer (Angular Fines + Spherical Coarse Particles):** In real battery and ceramic slurries, milled fine powders often pack more loosely with $\phi_{\mathrm{max},f} = 0.54$ than spherical coarse particles with $\phi_{\mathrm{max},c} = 0.64$. Write a bounded 1-D optimizer around `su.farris_bimodal` to find the optimal fine share $x_f^{\ast}$ and minimum relative viscosity $\eta_{r,\min}$ across $\phi_{\mathrm{tot}} \in [0.45, 0.72]$, verify how asymmetry shifts $x_f^{\ast}$ toward lower fine fractions compared with Eq. 13.4, and determine the maximum total solids fraction pumpable below a ceiling $\eta_r \le 25$."""
    ),
]
