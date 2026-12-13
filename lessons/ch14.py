"""Chapter 14 — Extensional Rheology: Trouton Ratio, Strain Hardening, and CaBER Thinning."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(14)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Many high-speed polymer and formulation processes are governed primarily by **extensional (stretching) kinematics** rather than simple shear. Examples include melt fiber spinning, tubular film blowing, slot and curtain coating, agricultural spray atomization, and drop-on-demand inkjet printing. Two polymer solutions formulated to match the same low-shear rotational viscosity can behave oppositely at an inkjet nozzle or coating die: a weakly elastic formulation pinches off cleanly, whereas a trace addition of high-molar-mass flexible polymer produces extreme extensional strain hardening that stabilizes long liquid ligaments and suppresses misting.

Unlike simple shear—where material elements rotate as vorticity partially offsets stretching—extensional flow is irrotational. Polymer coils cannot tumble away from the principal stretching axis. Once the Hencky extension rate $\dot\varepsilon$ exceeds the coil-stretch threshold $Wi = \lambda\dot\varepsilon = 1/2$, macromolecular chains unravel rapidly, raising the extensional viscosity $\eta_E$ by orders of magnitude above the Newtonian Trouton baseline. Measuring $\eta_E$ directly in mobile liquids requires free-surface capillary-thinning techniques such as **Capillary Breakup Extensional Rheometry (CaBER)**, where an axially stretched liquid bridge thins under its own surface tension $\sigma$.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate uniaxial and planar Trouton ratios, explain why the upper-convected Maxwell (UCM) model diverges at $Wi = 0.5$, contrast bounded strain hardening in Giesekus and linear Phan-Thien-Tanner (PTT) models against high-rate strain softening in exponential PTT, and distinguish the viscocapillary axial force factor $X = 0.7127$ from the cylindrical elasto-capillary factor $X = 1.0$.
- **Algorithmic & Practical:** Integrate differential viscoelastic ODEs in uniaxial startup extension from scratch in SciPy, extract the extensional relaxation time $\lambda_E$ from the exponential elasto-capillary window of a CaBER diameter trace, and compute apparent extensional viscosity $\eta_{E,\mathrm{app}}(t)$ using the physically appropriate regime factor.
- **Verification:** Verify computed startup and steady Trouton ratios against the exact analytical UCM solution for $Wi < 0.5$ and asymptotic linear-PTT bounds, and quantify the $2.35\times$ systematic underestimation caused by misapplying the Newtonian neck factor $X = 0.7127$ to a viscoelastic thread.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Uniaxial Extensional Kinematics and the Trouton Ratio

In homogeneous uniaxial extension along the $z$-axis at constant Hencky strain rate $\dot\varepsilon > 0$, incompressibility $\nabla\cdot\mathbf{v} = 0$ dictates radial contraction at half the axial rate:

$$\mathbf{v} = \left(-\frac{1}{2}\dot\varepsilon x,\ -\frac{1}{2}\dot\varepsilon y,\ \dot\varepsilon z\right), \qquad \varepsilon_H(t) = \int_0^t \dot\varepsilon\ dt' = \ln\left(\frac{L(t)}{L_0}\right) = 2\ln\left(\frac{D_0}{D(t)}\right) \tag{14.1}$$

Because the radially inward traction is isotropic with $\tau_{xx} = \tau_{rr}$, the net tensile stress driving extension is the normal-stress difference $\sigma_E = T_{zz} - T_{rr} = \tau_{zz} - \tau_{rr} + 3\eta_s\dot\varepsilon$, where $\eta_s$ is any Newtonian solvent contribution. The transient extensional viscosity and dimensionless **Trouton ratio** are defined by

$$\eta_E^+(t, \dot\varepsilon) = \frac{\sigma_E(t)}{\dot\varepsilon}, \qquad Tr = \frac{\eta_E(\dot\varepsilon)}{\eta(\dot\gamma)} \tag{14.2}$$

For a Newtonian fluid of shear viscosity $\eta$, $\tau_{zz} = 2\eta\dot\varepsilon$ and $\tau_{rr} = -\eta\dot\varepsilon$, giving $\eta_E = 3\eta$ and $Tr = 3$ in uniaxial extension, whereas planar extension $\mathbf{v} = (-\dot\varepsilon x, 0, \dot\varepsilon z)$ yields $\eta_{E,p} = 4\eta$ and $Tr = 4$. For viscoelastic fluids in the linear limit $Wi = \lambda\dot\varepsilon \to 0$, $\eta_E^+(t) \to 3\eta^+(t)$ at all times $t \ge 0$.

### 2.2 Coil-Stretch Singularity vs. Bounded Nonlinear Constitutive Models

For a single viscoelastic mode with polymer viscosity $\eta_p$ and relaxation time $\lambda$, the axial $\tau_{zz}$ and radial $\tau_{rr}$ polymeric stress components in homogeneous uniaxial startup from rest with $\tau_{zz}(0) = \tau_{rr}(0) = 0$ obey

$$\lambda \frac{d\tau_{zz}}{dt} + f(\operatorname{tr}\boldsymbol{\tau})\tau_{zz} - 2\lambda\dot\varepsilon\tau_{zz} + \frac{\alpha\lambda}{\eta_p}\tau_{zz}^2 = 2\eta_p\dot\varepsilon, \qquad \lambda \frac{d\tau_{rr}}{dt} + f(\operatorname{tr}\boldsymbol{\tau})\tau_{rr} + \lambda\dot\varepsilon\tau_{rr} + \frac{\alpha\lambda}{\eta_p}\tau_{rr}^2 = -\eta_p\dot\varepsilon \tag{14.3}$$

where $\operatorname{tr}\boldsymbol{\tau} = \tau_{zz} + 2\tau_{rr}$, $\alpha \in [0, 0.5]$ is the Giesekus anisotropic mobility parameter, and the PTT stress-destruction function $f(\operatorname{tr}\boldsymbol{\tau})$ with extensibility parameter $\epsilon \ge 0$ takes one of three forms:
- **UCM / Giesekus:** $f(\operatorname{tr}\boldsymbol{\tau}) = 1$ (with $\alpha = 0$ for UCM).
- **Linear PTT** (Phan-Thien & Tanner 1977): $f(\operatorname{tr}\boldsymbol{\tau}) = 1 + (\epsilon\lambda / \eta_p)(\tau_{zz} + 2\tau_{rr})$.
- **Exponential PTT** (Phan-Thien 1978): $f(\operatorname{tr}\boldsymbol{\tau}) = \exp[(\epsilon\lambda / \eta_p)(\tau_{zz} + 2\tau_{rr})]$.

Setting $d/dt = 0$, $\alpha = 0$, and $f = 1$ in Eq. (14.3) yields the steady UCM extensional viscosity:

$$\frac{\eta_{E,\mathrm{UCM}}(Wi)}{\eta_p} = \frac{2}{1 - 2Wi} + \frac{1}{1 + Wi} = \frac{3}{(1 - 2Wi)(1 + Wi)} \qquad (Wi = \lambda\dot\varepsilon < 0.5) \tag{14.4}$$

At $Wi \ge 0.5$, the linear relaxation rate $1/\lambda$ can no longer balance the upper-convected stretching rate $2\dot\varepsilon$, so Hookean dumbbells stretch without bound: $\tau_{zz}(t) \propto \exp[(2Wi - 1)t/\lambda]$. Finite chain extensibility or anisotropic drag regularizes this singularity: as $Wi \to \infty$, single-mode Giesekus approaches a plateau $\eta_E / \eta_p \to 2 / \alpha$, linear PTT approaches $\eta_E / \eta_p \to 2 / \epsilon$, and exponential PTT exhibits a strain-hardening maximum followed by high-rate extensional thinning as exponential network destruction outpaces convective stretching.

### 2.3 Capillary-Breakup (CaBER) Filament Thinning and Axial Force Factor $X$

In a CaBER test, a liquid drop placed between coaxial plates is stepped rapidly to an axial separation where capillary pressure $2\sigma / D(t)$ drives radial necking of the mid-filament diameter $D(t)$. Balancing capillary driving pressure against axial viscous/elastic resistance yields the general mid-plane force balance (McKinley & Tripathi 2000; Anna & McKinley 2001):

$$\eta_{E,\mathrm{app}}(t) = \frac{(2X - 1)\sigma}{-dD/dt}, \qquad \dot\varepsilon(t) = -\frac{2}{D(t)}\frac{dD}{dt} \tag{14.5}$$

where $X$ is the dimensionless ratio of axial filament tension to $\pi\sigma D / 2$, determined by the axial curvature profile of the neck:

1. **Viscocapillary Newtonian regime** (Papageorgiou 1995): self-similar slender-jet necking gives $X_{\mathrm{Newt}} = 0.7127$, so $2X_{\mathrm{Newt}} - 1 = 0.4254 \approx 3 \times 0.1418$ and the diameter decays linearly to breakup at $t_c$:

   $$D(t) = D_0 - 0.1418\frac{\sigma}{\eta}t = 0.1418\frac{\sigma}{\eta}(t_c - t) \tag{14.6}$$

   Substituting $-dD/dt = 0.1418\sigma / \eta$ and $X = 0.7127$ into Eq. (14.5) recovers $\eta_{E,\mathrm{app}} = 3\eta$ identically.

2. **Viscoelastic elasto-capillary regime** (Entov & Hinch 1997; Anna & McKinley 2001): stretched polymer chains form a **uniform cylindrical thread** connecting the stagnant end-drops. Because axial curvature vanishes along a uniform cylinder, $X_{\mathrm{EC}} = 1.0$ (`regime="elastocapillary"`), so $2X_{\mathrm{EC}} - 1 = 1.0$. Balancing elastic stress $\tau_{zz} \propto \exp(-2t/(3\lambda_E)) \cdot (D_0/D)^2$ against $2\sigma / D(t)$ produces exponential thinning at a self-selected Weissenberg number $Wi_{\mathrm{EC}} = \lambda_E\dot\varepsilon = 2/3 > 1/2$:

   $$D(t) = D_1 \exp\left(-\frac{t}{3\lambda_E}\right), \qquad \eta_{E,\mathrm{app}}(t) = \frac{\sigma}{-dD/dt} = \frac{3\lambda_E\sigma}{D(t)} \tag{14.7}$$

Applying the Newtonian factor $X_{\mathrm{Newt}} = 0.7127$ to a cylindrical viscoelastic filament multiplies the true apparent extensional viscosity by $2X_{\mathrm{Newt}} - 1 = 0.4254$, underestimating $\eta_{E,\mathrm{app}}$ by a factor of $1 / 0.4254 = 2.3507$.

### Notation & SI Units

| Symbol | Meaning | SI Unit |
| :--- | :--- | :--- |
| $\dot\varepsilon,\ \varepsilon_H$ | Uniaxial Hencky strain rate and accumulated Hencky strain | $\mathrm{s^{-1}}$, dimensionless |
| $\sigma_E,\ \eta_E,\ \eta_E^+$ | Net tensile stress difference, steady and transient extensional viscosity | $\mathrm{Pa}$, $\mathrm{Pa\cdot s}$, $\mathrm{Pa\cdot s}$ |
| $Tr$ | Trouton ratio $\eta_E / \eta$ (3 uniaxial Newtonian, 4 planar Newtonian) | dimensionless |
| $\eta_p,\ \lambda,\ Wi$ | Modal polymer viscosity, relaxation time, and Weissenberg number $\lambda\dot\varepsilon$ | $\mathrm{Pa\cdot s}$, $\mathrm{s}$, dimensionless |
| $\alpha,\ \epsilon$ | Giesekus mobility factor and PTT extensibility parameter | dimensionless |
| $D(t),\ \sigma,\ \lambda_E$ | Mid-filament diameter, surface tension, and CaBER extensional relaxation time | $\mathrm{m}$, $\mathrm{N\cdot m^{-1}}$, $\mathrm{s}$ |
| $X$ | CaBER axial force factor (0.7127 Newtonian neck; 1.0 cylindrical thread) | dimensionless |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

To remove any black-box opacity from `engrheo.constitutive.startup_extension` and `engrheo.extensional`, we implement two core algorithms directly with NumPy and SciPy:

1. **Direct ODE integration of Eq. (14.3)** for linear and exponential PTT modes using `scipy.integrate.solve_ivp` on the state vector $\mathbf{y}(t) = [\tau_{zz}(t),\ \tau_{rr}(t)]^T$.
2. **Direct log-linear regression and central-difference differentiation** on the elasto-capillary window of a CaBER trace: fitting $\ln D(t) = a + b t$ yields $\lambda_E = -1 / (3b)$, while central differences `np.gradient(D, t)` provide $-dD/dt$ for Eq. (14.5).

> **Numerical & Experimental Watch-Outs:**
> - **Finite-time integration above the UCM critical rate:** For UCM at $Wi \ge 0.5$, an ODE solver over any finite interval $[0, t_{\mathrm{end}}]$ returns finite numbers without raising an error, even though no steady state exists. Always check whether $d\ln\eta_E^+/dt$ has decayed to zero before reporting a long-time value as a steady viscosity.
> - **Regime-dependent CaBER prefactor** $X$: `ex.apparent_extensional_viscosity` defaults to `regime="newtonian"` with $X = 0.7127$ for viscocapillary calibration checks; for polymer filaments in the cylindrical elasto-capillary regime, always pass `regime="elastocapillary"` with $X = 1.0$ so $\eta_{E,\mathrm{app}} = \sigma / (-dD/dt)$.
> - **Window selection and optical floor in CaBER:** Early times with $t < 20\ \mathrm{ms}$ after step stretch include plate deceleration and inertial capillary oscillations, whereas late times approach finite-extensibility drainage and micrometer optical resolution zeros where $D \le 0$. Fitting $\ln D(t)$ without excluding post-breakup zeros causes $-\infty$ log singularities or severely downward-biased $\lambda_E$.
"""
    ),
    setup_cell(
        [
            "from scipy import integrate",
            "from engrheo import constitutive as cm, datasets, extensional as ex",
        ]
    ),
    code(
        r"""# 1. From-scratch ODE solver for single-mode PTT uniaxial startup extension
def ptt_extension_scratch(eta_p: float, lam: float, eps: float, rate: float, t: np.ndarray, form: str = "linear") -> np.ndarray:
    def rhs(_t, y):
        zz, rr = y
        z = (eps * lam / eta_p) * (zz + 2.0 * rr)
        f_tr = np.exp(z) if form == "exponential" else (1.0 + z)
        dzz = (-f_tr * zz + 2.0 * lam * rate * zz + 2.0 * eta_p * rate) / lam
        drr = (-f_tr * rr - lam * rate * rr - eta_p * rate) / lam
        return [dzz, drr]

    sol = integrate.solve_ivp(rhs, (float(t[0]), float(t[-1])), [0.0, 0.0], t_eval=t, method="LSODA", rtol=1e-10, atol=1e-12)
    return (sol.y[0] - sol.y[1]) / rate


eta_p_demo, lam_demo, eps_demo = 10.0, 0.1, 0.05
t_demo = np.concatenate(([0.0], np.logspace(-3, 0.7, 120)))
rate_demo = 2.0 / lam_demo  # Wi = 2.0

for ptt_kind in ("linear", "exponential"):
    eta_scratch = ptt_extension_scratch(eta_p_demo, lam_demo, eps_demo, rate_demo, t_demo, form=ptt_kind)
    mode_pkg = cm.Mode(eta_p=eta_p_demo, lam=lam_demo, model="ptt", eps=eps_demo, ptt_form=ptt_kind)
    eta_pkg = cm.startup_extension([mode_pkg], rate=rate_demo, t=t_demo)["eta_E_plus"]
    rel_err = float(np.linalg.norm(eta_scratch[1:] - eta_pkg[1:]) / np.linalg.norm(eta_pkg[1:]))
    print(f"PTT ({ptt_kind:<11}) startup relative L2 discrepancy vs engrheo: {rel_err:.3e}")
    assert np.allclose(eta_scratch[1:], eta_pkg[1:], rtol=1e-8, atol=1e-10)

# 2. From-scratch CaBER elasto-capillary regression and apparent viscosity on Tier-2 synthetic data
caber_df = pd.read_csv(datasets.path("polymer_solution_caber.csv"), comment="#")
t_cab = caber_df["time_s"].to_numpy()
D_cab = caber_df["diameter_m"].to_numpy()
sigma_peo = 0.062  # N/m

ec_mask = (t_cab >= 0.020) & (t_cab <= 0.150)
slope_lnD, intercept_lnD = np.polyfit(t_cab[ec_mask], np.log(D_cab[ec_mask]), 1)
lam_E_scratch = float(-1.0 / (3.0 * slope_lnD))
fit_pkg = ex.fit_elastocapillary(t_cab[ec_mask], D_cab[ec_mask])

dDdt_scratch = np.gradient(D_cab, t_cab)
valid_thin = (D_cab > 0.0) & (dDdt_scratch < 0.0)
eta_ec_scratch = np.full_like(D_cab, np.nan, dtype=float)
eta_ec_scratch[valid_thin] = (2.0 * ex.X_ELASTOCAPILLARY - 1.0) * sigma_peo / (-dDdt_scratch[valid_thin])
eta_ec_pkg = ex.apparent_extensional_viscosity(t_cab, D_cab, sigma_peo, regime="elastocapillary")

assert np.isclose(lam_E_scratch, fit_pkg["lambda_E"], rtol=1e-12)
assert np.allclose(eta_ec_scratch[ec_mask], eta_ec_pkg[ec_mask], rtol=1e-12, equal_nan=True)
print(f"CaBER lambda_E: scratch = {lam_E_scratch * 1e3:.3f} ms, engrheo = {fit_pkg['lambda_E'] * 1e3:.3f} ms (R^2 = {fit_pkg['r2_log']:.4f})")"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Constitutive Models in Uniaxial Extension: UCM Singularity vs. Bounded PTT and Giesekus

We first compare four constitutive closures sharing identical linear-viscoelastic parameters $\eta_p = 10\ \mathrm{Pa\cdot s}$ and $\lambda = 0.1\ \mathrm{s}$: UCM, Giesekus with $\alpha = 0.1$, linear PTT with $\epsilon = 0.05$, and exponential PTT with $\epsilon = 0.05$. In panel (a) we evaluate transient startup $\eta_E^+(t) / \eta_p$ below the coil-stretch transition at $Wi = 0.1$ and above it at $Wi = 2.0$. In panel (b) we sweep $Wi \in [0.02, 10]$ and verify:
- Exact agreement with the analytical UCM formula Eq. (14.4) for all $Wi \le 0.45$ (Tier 1 analytical verification).
- High-$Wi$ convergence of linear PTT toward $2 / \epsilon = 40$ and Giesekus toward $2 / \alpha = 20$, contrasted against the strain-hardening peak and subsequent extensional softening of exponential PTT.
"""
    ),
    code(
        r"""eta_p, lam = 10.0, 0.1
t_grid = np.concatenate(([0.0], np.logspace(-3, 0.8, 220)))
cols = palette(4)

model_specs = [
    ("UCM", cm.Mode(eta_p, lam, "ucm"), cols[0]),
    ("Giesekus (alpha = 0.10)", cm.Mode(eta_p, lam, "giesekus", alpha=0.10), cols[1]),
    ("Linear PTT (eps = 0.05)", cm.Mode(eta_p, lam, "ptt", eps=0.05, ptt_form="linear"), cols[2]),
    ("Exp. PTT (eps = 0.05)", cm.Mode(eta_p, lam, "ptt", eps=0.05, ptt_form="exponential"), cols[3]),
]

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

# Panel (a): Startup transient Trouton ratio at Wi = 0.1 and Wi = 2.0
for label, mode_obj, col in model_specs:
    r_hi = cm.startup_extension([mode_obj], rate=2.0 / lam, t=t_grid)
    ax1.loglog(t_grid[1:] / lam, r_hi["eta_E_plus"][1:] / eta_p, "-", color=col, label=f"{label}, Wi = 2.0")
    r_lo = cm.startup_extension([mode_obj], rate=0.1 / lam, t=t_grid)
    ax1.loglog(t_grid[1:] / lam, r_lo["eta_E_plus"][1:] / eta_p, ":", color=col, lw=1.2)

ax1.axhline(3.0, color=COLORS["muted"], ls="--", lw=1.0, label="Newtonian Tr = 3")
ax1.set(
    xlabel=r"Dimensionless time $t / \lambda$ (-)",
    ylabel=r"Transient Trouton ratio $\eta_E^+ / \eta_p$ (-)",
    xlim=(1e-2, 60.0),
    ylim=(0.3, 1.5e3),
)
ax1.legend(loc="upper left", fontsize=7.0)
panel_label(ax1, "(a)", x=0.96, y=0.95, ha="right")

# Panel (b): Steady Trouton ratio vs Weissenberg number Wi
wi_ucm = np.linspace(0.02, 0.46, 80)
tr_ucm_exact = 3.0 / ((1.0 - 2.0 * wi_ucm) * (1.0 + wi_ucm))
wi_ucm_pts = np.array([0.03, 0.08, 0.15, 0.25, 0.35, 0.43])
# Integrate to 200*lam so critical slowing down 1/(1 - 2*Wi) near Wi -> 0.5 decays below 1e-11
tr_ucm_num = np.array(
    [cm.startup_extension([cm.Mode(eta_p, lam, "ucm")], w / lam, np.array([0.0, 200.0 * lam]))["eta_E_plus"][-1] / eta_p for w in wi_ucm_pts]
)

wi_sweep = np.logspace(np.log10(0.02), 1.0, 45)
ax2.semilogx(wi_ucm, tr_ucm_exact, "-", color=cols[0], label="UCM analytical (Wi < 0.5)")
ax2.semilogx(wi_ucm_pts, tr_ucm_num, "o", color=cols[0], mfc="none", ms=4.5, label="UCM ODE solver")

steady_curves = {}
for label, mode_obj, col in model_specs[1:]:
    vals = np.array(
        [cm.startup_extension([mode_obj], w / lam, np.array([0.0, 40.0 * lam]))["eta_E_plus"][-1] / eta_p for w in wi_sweep]
    )
    steady_curves[label] = vals
    ax2.semilogx(wi_sweep, vals, "-", color=col, label=label)

ax2.axvline(0.5, color=COLORS["carmine"], ls="--", lw=1.0, label="Coil-stretch Wi = 0.5")
ax2.axhline(3.0, color=COLORS["muted"], ls=":", lw=0.9)
ax2.set(
    xlabel=r"Weissenberg number $Wi = \lambda\dot{\varepsilon}$ (-)",
    ylabel=r"Steady ratio $\eta_E / \eta_p$ (-)",
    xlim=(0.02, 10.0),
    ylim=(0.0, 52.0),
)
ax2.legend(loc="upper left", fontsize=7.0)
panel_label(ax2, "(b)", x=0.96, y=0.95, ha="right")

show_figure(fig, "ch14_constitutive_extension")

# Tier-1 analytical & asymptotic benchmark assertions
ucm_ref = 3.0 / ((1.0 - 2.0 * wi_ucm_pts) * (1.0 + wi_ucm_pts))
ucm_rel_err = float(np.max(np.abs(tr_ucm_num - ucm_ref) / ucm_ref))
lptt_hi = float(cm.startup_extension([model_specs[2][1]], 50.0 / lam, np.array([0.0, 20.0 * lam]))["eta_E_plus"][-1] / eta_p)
eppt_peak = float(np.max(steady_curves["Exp. PTT (eps = 0.05)"]))
eppt_end = float(steady_curves["Exp. PTT (eps = 0.05)"][-1])

print(f"Max relative error of UCM ODE vs Eq. (14.4) on Wi <= 0.43: {ucm_rel_err:.3e}")
print(f"Linear PTT high-Wi ratio at Wi = 50: {lptt_hi:.2f} (asymptotic 2/eps = {2.0 / 0.05:.1f})")
print(f"Exponential PTT peak ratio: {eppt_peak:.2f}, falling to {eppt_end:.2f} at Wi = 10")
assert ucm_rel_err < 1e-6
assert abs(lptt_hi - 40.0) / 40.0 < 0.03
assert eppt_peak > eppt_end * 1.4"""
    ),
    md(
        r"""
### How to Read Figure 14.1

- **Panel (a):** Solid curves show numerical ODE integrations of Eq. (14.3) at $Wi = 2.0$; dotted curves show the same four models at $Wi = 0.1$, where all four collapse smoothly onto a plateau just above the Newtonian Trouton baseline $Tr = 3$ (dashed horizontal line). At $Wi = 2.0$, the UCM curve diverges exponentially without bound, Giesekus and linear PTT saturate monotonically at finite plateaus, and exponential PTT passes through a mild transient maximum before settling to a lower bounded plateau.
- **Panel (b):** The solid indigo curve plots the exact analytical UCM steady formula Eq. (14.4) up to the vertical dashed coil-stretch asymptote at $Wi = 0.5$, matched pointwise by open markers from the numerical ODE solver. Beyond $Wi = 0.5$, linear PTT with $\epsilon = 0.05$ climbs monotonically toward $2 / \epsilon = 40$ and Giesekus with $\alpha = 0.10$ climbs toward $2 / \alpha = 20$, whereas exponential PTT reaches a peak near $Wi \approx 1.3$ and then strain-softens at higher extension rates.

---

### 4.2 CaBER Filament Breakup and the $X = 1.0$ vs. $X = 0.7127$ Regime Audit

We now analyze `polymer_solution_caber.csv` (**Tier 2 — Synthetic Teaching Dataset** generated from an elasto-capillary PEO inkjet model with $\lambda_E = 12.0\ \mathrm{ms}$ and $\sigma = 0.062\ \mathrm{N\cdot m^{-1}}$, followed by finite-extensibility drainage and optical noise).

In panel (a) we fit the exponential elasto-capillary regime over $t \in [20, 150]\ \mathrm{ms}$ (`ex.fit_elastocapillary`) to recover $\lambda_E$. In panel (b) we directly contrast `regime="elastocapillary"` [where $X = 1.0$, Anna & McKinley 2001] against `regime="newtonian"` [where $X = 0.7127$, Papageorgiou 1995], confirming that using the Newtonian neck factor underestimates viscoelastic apparent extensional viscosity by $1 / (2 \times 0.7127 - 1) = 2.3507\times$ across the entire thread lifetime.
"""
    ),
    code(
        r"""# Tier-2 synthetic recovery & axial force factor comparison on polymer_solution_caber.csv
ec_win = (t_cab >= 0.020) & (t_cab <= 0.150)
fit_ec = ex.fit_elastocapillary(t_cab[ec_win], D_cab[ec_win])

eta_app_ec = ex.apparent_extensional_viscosity(t_cab, D_cab, sigma_peo, regime="elastocapillary")
eta_app_newt_factor = ex.apparent_extensional_viscosity(t_cab, D_cab, sigma_peo, regime="newtonian")

# Smooth analytical elasto-capillary trajectory implied by Eq. (14.7)
t_fit_line = np.linspace(0.020, 0.150, 100)
D_fit_line = fit_ec["D_fit0"] * np.exp(-t_fit_line / (3.0 * fit_ec["lambda_E"]))
eta_ec_theory = 3.0 * fit_ec["lambda_E"] * sigma_peo / D_fit_line

pos_D = D_cab > 0.0
clean_eta = np.isfinite(eta_app_ec) & (t_cab <= 0.160)

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

# Panel (a): Semilog diameter decay D(t) and elasto-capillary fit
ax1.axvspan(20.0, 150.0, color=COLORS["ice"], alpha=0.7, label="Elasto-capillary window")
ax1.semilogy(
    t_cab[pos_D] * 1e3,
    D_cab[pos_D] * 1e6,
    "o",
    color=COLORS["cobalt"],
    mfc="none",
    ms=3.5,
    mew=0.9,
    label="Synthetic observations",
)
ax1.semilogy(
    t_fit_line * 1e3,
    D_fit_line * 1e6,
    "-",
    color=COLORS["crimson"],
    lw=1.8,
    label=rf"EC fit ($\lambda_E = {fit_ec['lambda_E'] * 1e3:.2f}$ ms)",
)
ax1.set(
    xlabel="Time $t$ (ms)",
    ylabel=r"Mid-filament diameter $D(t)$ ($\mu$m)",
    xlim=(0.0, 240.0),
    ylim=(0.08, 500.0),
)
ax1.legend(loc="lower left", fontsize=7.5)
panel_label(ax1, "(a)", x=0.96, y=0.95, ha="right")

# Panel (b): Apparent extensional viscosity with X = 1.0 vs X = 0.7127
ax2.semilogy(
    t_cab[clean_eta] * 1e3,
    eta_app_ec[clean_eta],
    "o",
    color=COLORS["crimson"],
    mfc="none",
    ms=3.5,
    mew=0.9,
    label="Cylindrical EC (X = 1.0, observations)",
)
ax2.semilogy(
    t_fit_line * 1e3,
    eta_ec_theory,
    "-",
    color=COLORS["carmine"],
    lw=1.6,
    label=r"EC smooth trend $3\lambda_E\sigma / D(t)$",
)
ax2.semilogy(
    t_cab[clean_eta] * 1e3,
    eta_app_newt_factor[clean_eta],
    "s",
    color=COLORS["cerulean"],
    mfc="none",
    ms=3.2,
    mew=0.9,
    label="Misapplied Newtonian X = 0.7127",
)
ax2.set(
    xlabel="Time $t$ (ms)",
    ylabel=r"Apparent $\eta_{E,\mathrm{app}}$ (Pa$\cdot$s)",
    xlim=(0.0, 170.0),
    ylim=(1.0, 1.5e3),
)
ax2.legend(loc="upper left", fontsize=7.2)
panel_label(ax2, "(b)", x=0.96, y=0.14, ha="right")

show_figure(fig, "ch14_caber_breakup")

# Quantitative verification of Tier-2 recovery and axial-curvature factor ratio
lam_true = 0.012
rel_lam_err = abs(fit_ec["lambda_E"] - lam_true) / lam_true
factor_ratio = float(np.nanmedian(eta_app_ec[clean_eta] / eta_app_newt_factor[clean_eta]))
exact_ratio = (2.0 * ex.X_ELASTOCAPILLARY - 1.0) / (2.0 * ex.X_NEWTONIAN - 1.0)

print(f"Recovered lambda_E = {fit_ec['lambda_E'] * 1e3:.3f} ms vs true 12.000 ms (rel. diff = {100 * rel_lam_err:.2f}%)")
print(f"Ratio eta_E,app(X=1.0) / eta_E,app(X=0.7127) = {factor_ratio:.4f} (exact 1 / 0.4254 = {exact_ratio:.4f})")
assert rel_lam_err < 0.05
assert np.isclose(factor_ratio, exact_ratio, rtol=1e-12)
assert abs(factor_ratio - 2.3507) < 1e-3"""
    ),
    md(
        r"""
### How to Read Figure 14.2

- **Panel (a):** Open blue circles represent Tier-2 synthetic observations from `polymer_solution_caber.csv` (positive diameters plotted on logarithmic scale). Over the shaded elasto-capillary interval $20 - 150\ \mathrm{ms}$, $\ln D(t)$ decays linearly with slope $-1/(3\lambda_E)$ (solid crimson regression line), recovering $\lambda_E$ within $2\%$ of the $12.0\ \mathrm{ms}$ generating parameter. Beyond $160\ \mathrm{ms}$, polymer chains approach full extension and the thread breaks rapidly amid micrometer-level optical noise.
- **Panel (b):** Open crimson circles and the smooth carmine curve show $\eta_{E,\mathrm{app}}(t)$ computed with `regime="elastocapillary"` [where $X = 1.0$, Anna & McKinley 2001], rising from $\sim 7\ \mathrm{Pa\cdot s}$ to over $400\ \mathrm{Pa\cdot s}$ as Hencky strain accumulates. Open cerulean squares show the same derivative data evaluated with the Newtonian neck similarity factor $X = 0.7127$, which shifts the entire curve downward by $2.35\times$.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Limiting Regimes in Free-Surface Extensional Flows

Unlike a filament-stretching rheometer (FiSER) that imposes a user-selected extension rate $\dot\varepsilon$ via servo-controlled endplates, a CaBER filament selects its own kinematics. In the elasto-capillary regime, $D(t) \propto \exp(-t / (3\lambda_E))$ implies $\dot\varepsilon = -(2/D)(dD/dt) = 2 / (3\lambda_E)$, locking the Weissenberg number at $Wi_{\mathrm{EC}} = \lambda_E\dot\varepsilon = 2/3$. Because $2/3 > 1/2$, CaBER automatically probes coils above the coil-stretch transition, explaining why dilute polymer solutions with shear viscosities near water [around $\eta_0 \approx 2 - 5\ \mathrm{mPa\cdot s}$] exhibit apparent extensional viscosities exceeding $10^2\ \mathrm{Pa\cdot s}$ prior to breakup.

<details>
<summary><b>Self-Check Question 1:</b> Why can a steady shear flow curve never reveal whether two polymer melts (for example, linear LLDPE versus long-chain-branched LDPE) will exhibit stable bubble formation during tubular film blowing?</summary>

In simple shear, vorticity continuously rotates macromolecular segments away from the principal stretching direction at $45^{\circ}$ to flow, so both linear and branched melts typically shear-thin monotonically across processing shear rates. Tubular film blowing imposes biaxial/planar extension along the bubble; long-chain-branched LDPE develops pronounced transient extensional strain hardening—captured by low-$\epsilon$ PTT or multi-mode pom-pom closures—that heals local thin spots in the film, whereas linear LLDPE lacks strong strain hardening at comparable shear viscosity and is prone to draw-resonance thickness instabilities.
</details>

<details>
<summary><b>Self-Check Question 2:</b> An operator analyzes a cylindrical viscoelastic CaBER filament using instrument default software set to the Papageorgiou Newtonian factor $X = 0.7127$. Does this error corrupt the extracted relaxation time $\lambda_E$, the apparent extensional viscosity $\eta_{E,\mathrm{app}}$, or both?</summary>

It corrupts **only** $\eta_{E,\mathrm{app}}$, underestimating it by a constant factor of $1 / (2 \times 0.7127 - 1) = 2.351$. The extensional relaxation time $\lambda_E$ is extracted from the logarithmic slope $d\ln D / dt = -1 / (3\lambda_E)$ via Eq. (14.7), which depends solely on the exponential decay rate of $D(t)$ and is independent of both $\sigma$ and $X$.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Viscocapillary Newtonian Breakup and Exact Trouton Recovery:** A pure glycerol liquid bridge with $D_0 = 3.0\ \mathrm{mm}$, $\eta = 1.0\ \mathrm{Pa\cdot s}$, and $\sigma = 0.063\ \mathrm{N\cdot m^{-1}}$ thins in the viscocapillary Newtonian regime. Generate $D(t)$ with `ex.newtonian_thinning`, determine the analytical breakup time $t_c = D_0\eta / (0.1418\sigma)$ and compare it with the survival time of the dilute PEO filament in `polymer_solution_caber.csv`. Then evaluate `ex.apparent_extensional_viscosity(..., regime="newtonian")` prior to breakup and verify via `assert` that $\eta_{E,\mathrm{app}} / \eta = 3.0$ to machine precision.
2. **[Diagnose] Inkjet Drop Detachment and the Intrinsic Deborah Number:** An aqueous drop-on-demand inkjet printhead [nozzle radius $R_0 = 20\ \mu\mathrm{m}$, density $\rho = 1000\ \mathrm{kg\cdot m^{-3}}$, surface tension $\sigma = 0.062\ \mathrm{N\cdot m^{-1}}$, and zero-shear viscosity $\eta_0 = 4.0\ \mathrm{mPa\cdot s}$] jets inks formulated with trace PEO giving extensional relaxation times $\lambda_E \in [0.002,\ 12.0]\ \mathrm{ms}$. Compute the inertio-capillary Rayleigh timescale $t_{\mathrm{cap}} = \sqrt{\rho R_0^3 / \sigma}$, the Ohnesorge number $Oh = \eta_0 / \sqrt{\rho\sigma R_0}$, and the intrinsic Deborah number $De_0 = \lambda_E / t_{\mathrm{cap}}$, and diagnose why the $\lambda_E = 12\ \mathrm{ms}$ formulation suppresses fast satellite misting yet fails high-frequency jetting via persistent beads-on-a-string ligaments.
3. **[Extend — Implement It Yourself] Window-Cutoff Sensitivity of CaBER Relaxation-Time Extraction:** Write a reusable sweep over upper fitting cutoffs $t_{\mathrm{max}} \in [70,\ 240]\ \mathrm{ms}$ [with fixed start $t_{\min} = 20\ \mathrm{ms}$, filtering $D > 0$] on `polymer_solution_caber.csv`. Quantify how encroaching past $160\ \mathrm{ms}$ into terminal breakup and sub-micrometer optical noise degrades $R^2$ and destabilizes $\lambda_E$, and build a two-panel diagnostic plot comparing Newtonian linear vs. PEO exponential thinning alongside $\lambda_E(t_{\mathrm{max}})$.
"""
    ),
]
