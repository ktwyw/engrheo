"""Chapter 14 — Extensional Rheology: Trouton Ratio, Strain Hardening, and CaBER Thinning."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(14)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Many high-speed polymer and formulation processes are governed primarily by **extensional (irrotational stretching) kinematics** rather than simple viscometric shear:

- **Tubular film blowing and cast-film drawdown:** As molten polyolefin exits an annular blown-film die, internal air pressure inflates the bubble circumferentially while nip rolls draw the web axially. Local thin spots in the bubble survive only if stretching increases local tensile stress faster than cross-sectional area shrinks—a self-healing mechanism driven by **transient extensional strain hardening**. Two polyethylene grades blended to match the same rotational shear flow curve can behave oppositely on a film tower: linear LLDPE suffers draw-resonance thickness waves or bubble tears, whereas blending $10 - 20\ \mathrm{wt\%}$ long-chain-branched LDPE stabilizes the bubble immediately.
- **Drop-on-demand inkjet printing and high-speed roll/curtain coating:** When a piezoelectric printhead ejects a $20\ \mu\mathrm{m}$ aqueous droplet at $5 - 10\ \mathrm{m\cdot s^{-1}}$, or when a fast-moving paper web splits a coating meniscus exiting a roll nip, a slender liquid ligament bridges the detaching fluid and the upstream reservoir. A Newtonian ink pinches off into fine **satellite droplets** (misting) that foul nozzle plates. Dosing $50 - 200\ \mathrm{ppm}$ of a flexible high-molar-mass polymer shifts benchtop shear viscosity $\eta_0$ by less than $1\ \mathrm{mPa\cdot s}$ yet elevates extensional resistance by orders of magnitude: moderate elasticity retracts tails cleanly, whereas excessive elasticity tethers drops via persistent cobwebbing ligaments.
- **Agricultural spray drift control and fiber spinning:** Hydraulic herbicide nozzles rely on polymeric drift retardants to suppress respirable sub-$100\ \mu\mathrm{m}$ aerosols without choking shear pumps, while synthetic fiber spinlines depend on controlled extensional stress growth to build molecular orientation without cohesive spinline fracture.

Why does stretching differ so sharply from simple shear? In simple shear $\mathbf{v} = (\dot\gamma y, 0, 0)$, the velocity gradient splits equally into a symmetric deformation rate (principal stretching axis at $45^{\circ}$ to flow) and an antisymmetric **vorticity tensor** of equal magnitude. Fluid rotation continuously tumbles dissolved polymer coils away from the $45^{\circ}$ stretching axis, interrupting chain unraveling and producing steady **shear thinning**. Extensional flow is **irrotational** [with $\boldsymbol{\Omega} = \mathbf{0}$]: chains remain permanently aligned along the stretching axis. Once the Hencky extension rate $\dot\varepsilon$ crosses the **coil-stretch threshold** $Wi = \lambda\dot\varepsilon = 1/2$, entropic retraction can no longer balance convective drag, and macromolecular coils unravel rapidly.

Because low-viscosity inks, coatings, and polymer solutions cannot be gripped between solid tensile clamps, industrial laboratories measure mobile-liquid $\eta_E$ via **Capillary Breakup Extensional Rheometry (CaBER)**, stepping a liquid drop axially between coaxial plates and tracking mid-filament diameter $D(t)$ as capillary pressure $2\sigma / D(t)$ drives radial necking.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate uniaxial and planar extensional kinematics and Trouton ratios [$Tr = 3$ uniaxial, $Tr = 4$ planar], explain algebraically why the upper-convected Maxwell (UCM) model diverges at $Wi = 0.5$, contrast bounded strain hardening in Giesekus and linear Phan-Thien-Tanner (PTT) models against high-rate softening in exponential PTT, and distinguish the Papageorgiou viscocapillary axial force factor $X = 0.7127$ from the cylindrical elasto-capillary factor $X = 1.0$.
- **Algorithmic & Practical:** Integrate differential viscoelastic ODEs in uniaxial startup extension from scratch in SciPy, extract the extensional relaxation time $\lambda_E$ via log-linear regression on the exponential elasto-capillary window of a CaBER trace, and compute apparent extensional viscosity $\eta_{E,\mathrm{app}}(t)$ with the physically appropriate regime prefactor.
- **Verification:** Benchmark numerical startup and steady Trouton ratios against the exact analytical UCM solution for $Wi < 0.5$ and asymptotic linear-PTT bounds, verify synthetic recovery on noisy CaBER data, and quantify the $2.3507\times$ underestimation caused by misapplying $X = 0.7127$ to a viscoelastic thread.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Uniaxial Extensional Kinematics, Hencky Strain, and the Trouton Ratio

Consider an incompressible fluid cylinder of length $L(t)$ and diameter $D(t)$ stretched homogeneously along $z$ at axial strain rate $\partial v_z / \partial z = \dot\varepsilon(t) > 0$ with stress-free lateral boundaries. Continuity $\nabla\cdot\mathbf{v} = 0$ requires axisymmetric radial contraction at half the axial rate:

$$\mathbf{v} = \left(-\frac{1}{2}\dot\varepsilon x,\ -\frac{1}{2}\dot\varepsilon y,\ \dot\varepsilon z\right), \qquad \mathbf{D} = \operatorname{diag}\left(-\frac{1}{2}\dot\varepsilon,\ -\frac{1}{2}\dot\varepsilon,\ \dot\varepsilon\right) \tag{14.1a}$$

Integrating $dL / dt = \dot\varepsilon L$ at constant volume $L(t) D(t)^2 = L_0 D_0^2$ defines the logarithmic **Hencky strain** $\varepsilon_H(t)$:

$$\varepsilon_H(t) = \int_0^t \dot\varepsilon(t')\ dt' = \ln\left(\frac{L(t)}{L_0}\right) = 2\ln\left(\frac{D_0}{D(t)}\right) \tag{14.1b}$$

Note the factor of $2$: a $100:1$ diameter reduction imparts $\varepsilon_H = 2\ln(100) = 9.21$ Hencky strain units [an axial stretch ratio $L / L_0 = 10^4$]. Writing the Cauchy total stress as $\mathbf{T} = -p\mathbf{I} + \boldsymbol{\tau} + 2\eta_s\mathbf{D}$ [polymeric extra stress $\boldsymbol{\tau}$, solvent viscosity $\eta_s$] and enforcing zero radial traction $T_{rr} = -p + \tau_{rr} - \eta_s\dot\varepsilon = 0$ on the free lateral surface fixes pressure $p = \tau_{rr} - \eta_s\dot\varepsilon$. Eliminating $p$ from $T_{zz}$ isolates the net tensile stress difference $\sigma_E$, transient extensional viscosity $\eta_E^+$, and **Trouton ratio** $Tr$ (Trouton 1906):

$$\sigma_E(t) = T_{zz} - T_{rr} = \tau_{zz} - \tau_{rr} + 3\eta_s\dot\varepsilon, \qquad \eta_E^+(t, \dot\varepsilon) = \frac{\sigma_E(t)}{\dot\varepsilon}, \qquad Tr = \frac{\eta_E(\dot\varepsilon)}{\eta(\dot\gamma)} \tag{14.2}$$

For a Newtonian fluid of viscosity $\eta$, $\sigma_E = 2\eta\dot\varepsilon - (-\eta\dot\varepsilon) = 3\eta\dot\varepsilon$, so $\eta_E = 3\eta$ and $Tr = 3$ in uniaxial extension, whereas planar extension $\mathbf{v} = (-\dot\varepsilon x, 0, \dot\varepsilon z)$ gives $\eta_{E,p} = 4\eta$ and $Tr = 4$. In the linear viscoelastic limit $Wi = \lambda\dot\varepsilon \to 0$, $\eta_E^+(t) \to 3\eta^+(t)$ at all times $t \ge 0$.

### 2.2 Coil-Stretch Singularity vs. Bounded Nonlinear Constitutive Models

For a single viscoelastic mode with polymer viscosity $\eta_p$ and relaxation time $\lambda$ starting from rest [where $\tau_{zz}(0) = \tau_{rr}(0) = 0$], the diagonal velocity gradient keeps $\boldsymbol{\tau}(t)$ diagonal with $\tau_{xx} = \tau_{yy} \equiv \tau_{rr}$. Evaluating the axial and radial components of the unified Giesekus / PTT differential equation gives

$$\lambda \frac{d\tau_{zz}}{dt} + f(\operatorname{tr}\boldsymbol{\tau})\tau_{zz} - 2\lambda\dot\varepsilon\tau_{zz} + \frac{\alpha\lambda}{\eta_p}\tau_{zz}^2 = 2\eta_p\dot\varepsilon \tag{14.3a}$$

$$\lambda \frac{d\tau_{rr}}{dt} + f(\operatorname{tr}\boldsymbol{\tau})\tau_{rr} + \lambda\dot\varepsilon\tau_{rr} + \frac{\alpha\lambda}{\eta_p}\tau_{rr}^2 = -\eta_p\dot\varepsilon \tag{14.3b}$$

where $\operatorname{tr}\boldsymbol{\tau} = \tau_{zz} + 2\tau_{rr}$, $\alpha \in [0, 0.5]$ is the Giesekus anisotropic drag mobility parameter, and $f(\operatorname{tr}\boldsymbol{\tau})$ with extensibility parameter $\varepsilon \ge 0$ selects the closure:
- **UCM / Giesekus:** $f(\operatorname{tr}\boldsymbol{\tau}) = 1$ [with $\alpha = 0$ for Hookean-dumbbell UCM, and $\alpha > 0$ for Giesekus (1982) quadratic anisotropic drag].
- **Linear PTT** (Phan-Thien & Tanner 1977): $\alpha = 0$ and $f(\operatorname{tr}\boldsymbol{\tau}) = 1 + (\varepsilon\lambda / \eta_p)(\tau_{zz} + 2\tau_{rr})$.
- **Exponential PTT** (Phan-Thien 1978): $\alpha = 0$ and $f(\operatorname{tr}\boldsymbol{\tau}) = \exp[(\varepsilon\lambda / \eta_p)(\tau_{zz} + 2\tau_{rr})]$.

In Eq. (14.3a), upper-convected axial stretching $-2\lambda\dot\varepsilon\tau_{zz}$ opposes linear relaxation $+\tau_{zz}$, whereas radial contraction $+\lambda\dot\varepsilon\tau_{rr}$ assists relaxation in Eq. (14.3b). Setting $d/dt = 0$, $\alpha = 0$, and $f = 1$ yields the exact steady UCM Trouton ratio:

$$\frac{\eta_{E,\mathrm{UCM}}(Wi)}{\eta_p} = \frac{2}{1 - 2Wi} + \frac{1}{1 + Wi} = \frac{3}{(1 - 2Wi)(1 + Wi)} \qquad (Wi = \lambda\dot\varepsilon < 0.5) \tag{14.4}$$

At $Wi \ge 0.5$, linear spring relaxation $1/\lambda$ cannot balance convective stretching $2\dot\varepsilon$, so Hookean dumbbells stretch unboundedly as $\tau_{zz}(t) \propto \exp[(2Wi - 1)t/\lambda]$ and no steady state exists. Finite chain extensibility or anisotropic drag regularizes this singularity: as $Wi \to \infty$, balancing dominant quadratic terms in Eq. (14.3a) gives $\tau_{zz} \to 2\eta_p\dot\varepsilon / \alpha$ for Giesekus [plateau $\eta_E / \eta_p \to 2 / \alpha$] and $\tau_{zz} \to 2\eta_p\dot\varepsilon / \varepsilon$ for linear PTT [plateau $\eta_E / \eta_p \to 2 / \varepsilon$], whereas exponential network destruction in exponential PTT produces a strain-hardening peak followed by high-rate extensional thinning.

### 2.3 Capillary-Breakup (CaBER) Filament Thinning and Axial Force Factor $X$

In CaBER, capillary pressure $2\sigma / D(t)$ squeezes the mid-plane neck $D(t)$ after step plate separation. Balancing capillary pressure against tensile stress across the mid-plane yields (McKinley & Tripathi 2000; Anna & McKinley 2001):

$$\dot\varepsilon(t) = -\frac{2}{D(t)}\frac{dD}{dt}, \qquad \eta_{E,\mathrm{app}}(t) = \frac{(2X - 1)\sigma}{-dD/dt} \tag{14.5}$$

where $X = F_z / (\pi\sigma D)$ is the dimensionless axial force factor set by filament axial curvature:

1. **Viscocapillary Newtonian regime** (Papageorgiou 1995): An hourglass viscous neck gives $X_{\mathrm{Newt}} = 0.7127$, so $2X_{\mathrm{Newt}} - 1 = 0.4254 = 3 \times 0.1418$. Enforcing $\eta_{E,\mathrm{app}} = 3\eta$ gives linear diameter decay to breakup at $t_c$:

   $$D(t) = D_0 - 0.1418\frac{\sigma}{\eta}t = 0.1418\frac{\sigma}{\eta}(t_c - t) \tag{14.6}$$

2. **Viscoelastic elasto-capillary regime** (Entov & Hinch 1997; Anna & McKinley 2001): Stretched polymer chains stabilize a **uniform cylindrical thread** connecting the stagnant end-drops. Vanishing axial curvature fixes $X_{\mathrm{EC}} = 1.0$, so $2X_{\mathrm{EC}} - 1 = 1.0$. Balancing $\tau_{zz}(t) = 2\sigma / D(t)$ [so $d\tau_{zz}/dt = \frac{1}{2}\dot\varepsilon\tau_{zz}$] inside $\lambda_E(d\tau_{zz}/dt - 2\dot\varepsilon\tau_{zz}) + \tau_{zz} = 0$ gives $(1 - \frac{3}{2}\lambda_E\dot\varepsilon)\tau_{zz} = 0$, locking the thread at $Wi_{\mathrm{EC}} = \lambda_E\dot\varepsilon = 2/3 > 1/2$ and producing exponential thinning:

   $$D(t) = D_1 \exp\left(-\frac{t}{3\lambda_E}\right), \qquad \eta_{E,\mathrm{app}}(t) = \frac{\sigma}{-dD/dt} = \frac{3\lambda_E\sigma}{D(t)} \tag{14.7}$$

Applying the Newtonian default $X_{\mathrm{Newt}} = 0.7127$ to a cylindrical viscoelastic thread multiplies true apparent viscosity by $0.4254$, underestimating $\eta_{E,\mathrm{app}}$ by $1 / 0.4254 = 2.3507\times$.

### 2.4 Worked Engineering Hand Calculation

Let us check two practical shop-floor scenarios by pocket calculator in strict SI units before running code:

1. **Constitutive check for UCM vs. Linear PTT:** Take a single-mode resin with $\eta_p = 10.0\ \mathrm{Pa\cdot s}$, $\lambda = 0.10\ \mathrm{s}$, and linear-PTT extensibility $\varepsilon = 0.05$.
   - At $\dot\varepsilon = 2.5\ \mathrm{s^{-1}}$, $Wi = 0.10 \times 2.5 = 0.25 < 0.5$. Equation (14.4) gives $\eta_{E,\mathrm{UCM}} / \eta_p = 3 / [(1 - 0.50)(1.25)] = 3 / 0.625 = 4.80$, or $\eta_{E,\mathrm{UCM}} = 48.0\ \mathrm{Pa\cdot s}$.
   - At $\dot\varepsilon = 20.0\ \mathrm{s^{-1}}$, $Wi = 2.0 > 0.5$: UCM diverges exponentially in time, whereas linear PTT is bounded above by its high-rate ceiling $\eta_E / \eta_p \to 2 / \varepsilon = 40.0$, giving $\eta_{E,\max} = 400\ \mathrm{Pa\cdot s}$.

2. **CaBER hand extraction:** Suppose an aqueous PEO thread with $\sigma = 0.062\ \mathrm{N\cdot m^{-1}}$ thins exponentially from $D(t_1) = 180\ \mu\mathrm{m} = 1.80 \times 10^{-4}\ \mathrm{m}$ at $t_1 = 30\ \mathrm{ms}$ to $D(t_2) = 24.4\ \mu\mathrm{m} = 2.44 \times 10^{-5}\ \mathrm{m}$ at $t_2 = 102\ \mathrm{ms}$ [elapsed $\Delta t = 0.072\ \mathrm{s}$].
   - Accumulated Hencky strain Eq. (14.1b): $\Delta\varepsilon_H = 2\ln(180 / 24.4) = 2 \times 1.998 = 4.00$.
   - Decay rate and relaxation time Eq. (14.7): $\Delta\ln D / \Delta t = -1.998 / 0.072\ \mathrm{s} = -27.75\ \mathrm{s^{-1}} = -1 / (3\lambda_E)$, giving $\lambda_E = 1 / (3 \times 27.75) = 0.0120\ \mathrm{s} = 12.0\ \mathrm{ms}$ and self-selected strain rate $\dot\varepsilon = 2 / (3\lambda_E) = 55.6\ \mathrm{s^{-1}}$.
   - Apparent extensional viscosity at $t_2$ with cylindrical factor $X = 1.0$: $\eta_{E,\mathrm{app}}(t_2) = 3\lambda_E\sigma / D(t_2) = (3 \times 0.0120 \times 0.062) / (2.44 \times 10^{-5}) = 91.5\ \mathrm{Pa\cdot s}$ [whereas misapplying $X = 0.7127$ would report only $38.9\ \mathrm{Pa\cdot s}$].

### Notation & SI Units

| Symbol | Meaning | SI Unit |
| :--- | :--- | :--- |
| $\dot\varepsilon,\ \varepsilon_H$ | Uniaxial Hencky strain rate and accumulated logarithmic Hencky strain | $\mathrm{s^{-1}}$, dimensionless |
| $\sigma_E,\ \eta_E,\ \eta_E^+$ | Net tensile stress $T_{zz} - T_{rr}$, steady and transient extensional viscosity | $\mathrm{Pa}$, $\mathrm{Pa\cdot s}$, $\mathrm{Pa\cdot s}$ |
| $Tr$ | Trouton ratio $\eta_E / \eta$ [$3$ uniaxial Newtonian, $4$ planar Newtonian] | dimensionless |
| $\eta_p,\ \lambda,\ Wi$ | Modal polymer viscosity, relaxation time, and Weissenberg number $\lambda\dot\varepsilon$ | $\mathrm{Pa\cdot s}$, $\mathrm{s}$, dimensionless |
| $\alpha,\ \varepsilon$ | Giesekus mobility factor and PTT extensibility parameter | dimensionless |
| $D(t),\ \sigma,\ \lambda_E$ | Mid-filament diameter, surface tension, and CaBER extensional relaxation time | $\mathrm{m}$, $\mathrm{N\cdot m^{-1}}$, $\mathrm{s}$ |
| $X$ | CaBER axial force factor [$0.7127$ Newtonian neck; $1.0$ cylindrical EC thread] | dimensionless |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### Computational Roadmap

The code cells below execute a three-stage verification and analysis sequence:
1. **Stage 1 — From-Scratch Solvers (Cells 1-2):** We implement `ptt_extension_scratch` directly in SciPy to integrate Eqs. (14.3a)-(14.3b) for linear and exponential PTT at $Wi = 2.0$, asserting agreement against `cm.startup_extension`. In the same cell, we implement log-linear least squares on $\ln D(t)$ and central differences `np.gradient(D, t)` on `polymer_solution_caber.csv`, verifying machine-precision equivalence against `ex.fit_elastocapillary` and `ex.apparent_extensional_viscosity`.
2. **Stage 2 — Constitutive Benchmarks (Section 4.1):** We compare transient startup at $Wi = 0.1$ and $Wi = 2.0$ and steady sweeps across $Wi \in [0.01, 12]$, verifying our UCM solver against Eq. (14.4) and checking high-rate PTT plateaus (`Figure 14.1`).
3. **Stage 3 — CaBER Parameter Recovery & Prefactor Audit (Section 4.2):** We extract $\lambda_E$ from the Tier-2 synthetic PEO trace and audit the $2.3507\times$ discrepancy between $X = 1.0$ and $X = 0.7127$ (`Figure 14.2`).

### Step-by-Step Numerical Mechanics

1. **Adaptive ODE integration of Eqs. (14.3a)-(14.3b):** Advancing $\mathbf{y}(t) = [\tau_{zz}(t),\ \tau_{rr}(t)]^T$ from $[0, 0]^T$ with `scipy.integrate.solve_ivp(..., method="LSODA")` automatically switches from non-stiff Adams steps during linear startup to implicit BDF steps once exponential PTT stress destruction $\exp[(\varepsilon\lambda/\eta_p)(\tau_{zz} + 2\tau_{rr})]$ turns stiff at high $Wi$.
2. **CaBER log-linear regression and central differences:** Fitting $\ln D(t) = b\ t + a$ via `np.polyfit` over $t \in [20, 150]\ \mathrm{ms}$ yields $\lambda_E = -1 / (3b)$ and $D_1 = \exp(a)$, while `np.gradient(D, t)` evaluates second-order central differences masked to strictly thinning positive diameters where $D > 0$ and $dD/dt < 0$.

> **Numerical & Experimental Watch-Outs:**
> - **Finite-time integration and critical slowing down near the UCM threshold:** At $Wi \ge 0.5$, any finite integration interval $[0, t_{\mathrm{end}}]$ returns finite numbers even though no steady state exists. Just below $Wi = 0.5$ [for example at $Wi = 0.43$], critical slowing down stretches the effective axial relaxation time to $\lambda / (1 - 2Wi) \approx 7.1\lambda$; integrating out to $200\lambda$ ensures startup transients decay below $10^{-11}$ before comparing with Eq. (14.4).
> - **Regime-dependent CaBER prefactor:** `ex.apparent_extensional_viscosity` defaults to `regime="newtonian"` [with $X = 0.7127$] for viscocapillary calibration standards; always specify `regime="elastocapillary"` [with $X = 1.0$] on cylindrical polymer threads.
> - **Window bounds in CaBER:** Exclude early step-stretch plate deceleration and inertial ringing [at $t < 20\ \mathrm{ms}$] as well as late finite-extensibility pinch-off and micrometer optical zeros [at $t > 155\ \mathrm{ms}$] so $\ln D(t)$ never hits $-\infty$ or downward-biased terminal slopes.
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

We compare four models sharing identical linear-viscoelastic parameters $\eta_p = 10\ \mathrm{Pa\cdot s}$ and $\lambda = 0.1\ \mathrm{s}$: UCM, Giesekus [with $\alpha = 0.10$], linear PTT [with $\varepsilon = 0.05$], and exponential PTT [with $\varepsilon = 0.05$]. Panel (a) contrasts transient startup $\eta_E^+(t) / \eta_p$ below the coil-stretch threshold at $Wi = 0.1$ and above it at $Wi = 2.0$. Panel (b) sweeps steady Trouton ratio across $Wi \in [0.01, 12]$ for **Tier 1 — Independent Numerical Verification** against the exact analytical UCM solution Eq. (14.4) and high-rate PTT asymptotes.
"""
    ),
    code(
        r"""eta_p, lam = 10.0, 0.1
t_grid = np.concatenate(([0.0], np.logspace(-3.3, 0.8, 240)))
cols = palette(4)

model_specs = [
    ("UCM", cm.Mode(eta_p, lam, "ucm"), cols[0]),
    (r"Giesekus ($\alpha = 0.10$)", cm.Mode(eta_p, lam, "giesekus", alpha=0.10), cols[1]),
    (r"Lin. PTT ($\varepsilon = 0.05$)", cm.Mode(eta_p, lam, "ptt", eps=0.05, ptt_form="linear"), cols[2]),
    (r"Exp. PTT ($\varepsilon = 0.05$)", cm.Mode(eta_p, lam, "ptt", eps=0.05, ptt_form="exponential"), cols[3]),
]

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.4)

# Panel (a): Startup transient Trouton ratio at Wi = 0.1 and Wi = 2.0
for idx, (label, mode_obj, col) in enumerate(model_specs):
    r_hi = cm.startup_extension([mode_obj], rate=2.0 / lam, t=t_grid)
    ax1.loglog(t_grid[1:] / lam, r_hi["eta_E_plus"][1:] / eta_p, "-", color=col, label=f"{label}, $Wi = 2.0$")
    r_lo = cm.startup_extension([mode_obj], rate=0.1 / lam, t=t_grid)
    lo_lbl = r"All 4 models ($Wi = 0.1$)" if idx == 0 else "_nolegend_"
    ax1.loglog(t_grid[1:] / lam, r_lo["eta_E_plus"][1:] / eta_p, ":", color=COLORS["ink"], lw=1.25, label=lo_lbl)

ax1.axhline(3.0, color=COLORS["muted"], ls="--", lw=1.0, label=r"Newtonian $Tr = 3$")
ax1.set(
    xlabel=r"Dimensionless time $t / \lambda$ ($-$)",
    ylabel=r"Transient Trouton ratio $\eta_E^+ / \eta_p$ ($-$)",
    xlim=(5.0e-3, 60.0),
    ylim=(0.25, 6.0e3),
)
ax1.legend(loc="upper left", fontsize=6.7)
panel_label(ax1, "(a)", "Uniaxial startup Trouton ratio")

# Panel (b): Steady Trouton ratio vs Weissenberg number Wi
wi_ucm = np.linspace(0.01, 0.46, 90)
tr_ucm_exact = 3.0 / ((1.0 - 2.0 * wi_ucm) * (1.0 + wi_ucm))
wi_ucm_pts = np.array([0.02, 0.06, 0.14, 0.25, 0.35, 0.43])
# Integrate to 200*lam so critical slowing down 1/(1 - 2*Wi) near Wi -> 0.5 decays below 1e-11
tr_ucm_num = np.array(
    [cm.startup_extension([cm.Mode(eta_p, lam, "ucm")], w / lam, np.array([0.0, 200.0 * lam]))["eta_E_plus"][-1] / eta_p for w in wi_ucm_pts]
)

wi_sweep = np.logspace(np.log10(0.01), np.log10(12.0), 50)
ax2.semilogx(wi_ucm, tr_ucm_exact, "-", color=cols[0], label=r"UCM exact ($Wi < 0.5$)")
ax2.semilogx(wi_ucm_pts, tr_ucm_num, "o", color=cols[0], mfc="none", ms=4.4, label="UCM ODE solver")

steady_curves = {}
for label, mode_obj, col in model_specs[1:]:
    vals = np.array(
        [cm.startup_extension([mode_obj], w / lam, np.array([0.0, 40.0 * lam]))["eta_E_plus"][-1] / eta_p for w in wi_sweep]
    )
    steady_curves[label] = vals
    ax2.semilogx(wi_sweep, vals, "-", color=col, label=label)

ax2.axvline(0.5, color=COLORS["carmine"], ls="--", lw=1.0, label=r"Coil-stretch $Wi = 0.5$")
ax2.axhline(3.0, color=COLORS["muted"], ls=":", lw=0.95, label=r"Newtonian $Tr = 3$")
ax2.set(
    xlabel=r"Weissenberg number $Wi = \lambda\dot{\varepsilon}$ ($-$)",
    ylabel=r"Steady Trouton ratio $\eta_E / \eta_p$ ($-$)",
    xlim=(6.0e-3, 12.0),
    ylim=(0.0, 56.0),
)
ax2.legend(loc="upper left", fontsize=6.7)
panel_label(ax2, "(b)", r"Steady Trouton ratio vs. $Wi$")

show_figure(fig, "ch14_constitutive_extension")

# Tier-1 analytical & asymptotic benchmark assertions
ucm_ref = 3.0 / ((1.0 - 2.0 * wi_ucm_pts) * (1.0 + wi_ucm_pts))
ucm_rel_err = float(np.max(np.abs(tr_ucm_num - ucm_ref) / ucm_ref))
lptt_hi = float(cm.startup_extension([model_specs[2][1]], 50.0 / lam, np.array([0.0, 20.0 * lam]))["eta_E_plus"][-1] / eta_p)
eppt_key = r"Exp. PTT ($\varepsilon = 0.05$)"
eppt_peak = float(np.max(steady_curves[eppt_key]))
eppt_end = float(steady_curves[eppt_key][-1])

print(f"Max relative error of UCM ODE vs Eq. (14.4) on Wi <= 0.43: {ucm_rel_err:.3e}")
print(f"Linear PTT high-Wi ratio at Wi = 50: {lptt_hi:.2f} (asymptotic 2/eps = {2.0 / 0.05:.1f})")
print(f"Exponential PTT peak ratio: {eppt_peak:.2f}, falling to {eppt_end:.2f} at Wi = 12")
assert ucm_rel_err < 1e-6
assert abs(lptt_hi - 40.0) / 40.0 < 0.03
assert eppt_peak > eppt_end * 1.4"""
    ),
    md(
        r"""
### How to Read Figure 14.1

- **Panel (a) — Startup Envelope and Nonlinear Bifurcation:** All eight ODE integrations start along the universal linear viscoelastic envelope $\eta_E^+(t)/\eta_p = 3[1 - \exp(-t/\lambda)]$ for $t / \lambda \ll 1$. At $Wi = 0.1$, all four models collapse onto the single dotted black curve saturating near $3.4$ just above the Newtonian dashed line $Tr = 3$, proving that sub-critical stretching cannot distinguish $\alpha$ from $\varepsilon$. At $Wi = 2.0$, UCM (solid indigo) diverges exponentially past $t / \lambda \approx 1$, whereas linear PTT [coral, plateau $\approx 31$ at $Wi = 2.0$], Giesekus [cerulean, plateau $\approx 16$], and exponential PTT [carmine, plateau $\approx 14.7$] saturate smoothly at finite tensile resistances.
- **Panel (b) — Steady Coil-Stretch Singularity and Constitutive Selection:** Open indigo circles from the ODE solver match the analytical UCM curve Eq. (14.4) up to the vertical dashed carmine asymptote $Wi = 0.5$ to relative error $8.71 \times 10^{-12}$. Beyond $Wi = 0.5$, linear PTT climbs monotonically toward $2 / \varepsilon = 40.0$ [reaching $39.64$ at $Wi = 50$] and Giesekus climbs toward $2 / \alpha = 20.0$, making them well suited for polymer solutions with monotonic finite-extensibility hardening. Exponential PTT peaks at $\eta_E / \eta_p = 16.25$ near $Wi \approx 1.2$ before softening to $5.40$ at $Wi = 12$, capturing the network-slip turnover observed in branched polyolefin melts.

---

### 4.2 CaBER Filament Breakup and the $X = 1.0$ vs. $X = 0.7127$ Regime Audit

We next analyze `polymer_solution_caber.csv` [**Tier 2 — Synthetic Inverse Benchmark** generated from an elasto-capillary PEO inkjet model with $\lambda_{E,\mathrm{true}} = 12.0\ \mathrm{ms}$ and $\sigma = 0.062\ \mathrm{N\cdot m^{-1}}$, followed by terminal drainage and micrometer optical noise]. Panel (a) fits the exponential window $t \in [20, 150]\ \mathrm{ms}$ to recover $\lambda_E$, while Panel (b) contrasts `regime="elastocapillary"` [where $X = 1.0$] against `regime="newtonian"` [where $X = 0.7127$].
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

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

# Panel (a): Semilog diameter decay D(t) and elasto-capillary fit
ax1.axvspan(20.0, 150.0, color=COLORS["ice"], alpha=0.7, label="EC fit window")
ax1.semilogy(
    t_cab[pos_D] * 1e3,
    D_cab[pos_D] * 1e6,
    "o",
    color=COLORS["cobalt"],
    mfc="none",
    ms=3.5,
    mew=0.9,
    label="Synthetic CaBER data",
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
    xlim=(0.0, 330.0),
    ylim=(0.08, 700.0),
)
ax1.legend(loc="upper right", fontsize=6.9)
panel_label(ax1, "(a)", "CaBER filament diameter decay")

# Panel (b): Apparent extensional viscosity with X = 1.0 vs X = 0.7127
ax2.semilogy(
    t_cab[clean_eta] * 1e3,
    eta_app_ec[clean_eta],
    "o",
    color=COLORS["crimson"],
    mfc="none",
    ms=3.5,
    mew=0.9,
    label=r"Cylindrical EC ($X = 1.0$)",
)
ax2.semilogy(
    t_fit_line * 1e3,
    eta_ec_theory,
    "-",
    color=COLORS["carmine"],
    lw=1.6,
    label=r"Smooth EC $3\lambda_E\sigma / D(t)$",
)
ax2.semilogy(
    t_cab[clean_eta] * 1e3,
    eta_app_newt_factor[clean_eta],
    "s",
    color=COLORS["cerulean"],
    mfc="none",
    ms=3.2,
    mew=0.9,
    label=r"Newtonian factor ($X = 0.7127$)",
)
ax2.set(
    xlabel="Time $t$ (ms)",
    ylabel=r"Apparent $\eta_{E,\mathrm{app}}$ ($\mathrm{Pa\cdot s}$)",
    xlim=(0.0, 170.0),
    ylim=(1.0, 4.0e3),
)
ax2.legend(loc="upper left", fontsize=6.9)
panel_label(ax2, "(b)", "Apparent extensional viscosity")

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

- **Panel (a) — Three Physical Stages of CaBER Thinning:** Open cobalt circles plot positive mid-filament readings $D(t)$ on semilogarithmic coordinates. Following initial step-stretch relaxation over $0 - 20\ \mathrm{ms}$ [dropping from $350\ \mu\mathrm{m}$ to $\sim 200\ \mu\mathrm{m}$], the filament enters the shaded pale-ice elasto-capillary window [$20 - 150\ \mathrm{ms}$], decaying exponentially down to $\sim 5.5\ \mu\mathrm{m}$ [an additional $\Delta\varepsilon_H \approx 7.2$ Hencky units]. The solid crimson log-linear fit extracts $\lambda_E = 12.20\ \mathrm{ms}$ with $R^2 = 0.9969$, within $1.70\%$ of the $12.00\ \mathrm{ms}$ ground truth. Past $160\ \mathrm{ms}$, finite chain extensibility accelerates breakup into sub-micrometer optical noise.
- **Panel (b) — Derivative Scatter and Axial-Factor Shift:** Open crimson circles show point-by-point $\eta_{E,\mathrm{app}}(t) = \sigma / (-dD/dt)$ with $X = 1.0$, climbing from $\sim 7\ \mathrm{Pa\cdot s}$ to $> 400\ \mathrm{Pa\cdot s}$ along the smooth carmine trend $3\lambda_E\sigma / D_{\mathrm{fit}}(t)$ as Hencky strain accumulates [with derivative scatter widening once $D < 20\ \mu\mathrm{m}$ after $100\ \mathrm{ms}$]. Open cerulean squares apply the Newtonian neck factor $X = 0.7127$ to the identical derivatives, shifting the entire viscosity trace downward by the exact factor $2.3507\times$.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Self-Selected Kinematics in Free-Surface vs. Imposed-Rate Rheometry

Unlike imposed-rate instruments (FiSER or SER drums) where a motor sets $\dot\varepsilon$ externally, a CaBER thread selects its own kinematics. Inside the elasto-capillary balance Eq. (14.7), $D(t) \propto \exp(-t / (3\lambda_E))$ locks $\dot\varepsilon = 2 / (3\lambda_E)$ and $Wi_{\mathrm{EC}} = \lambda_E\dot\varepsilon = 2/3 > 1/2$. Consequently, CaBER automatically stretches chains above the coil-stretch threshold, explaining why dilute aqueous polymer solutions with $\eta_0 \approx 2 - 5\ \mathrm{mPa\cdot s}$ reach apparent extensional viscosities above $10^2\ \mathrm{Pa\cdot s}$ [giving $Tr \sim 10^4 - 10^5$] prior to pinch-off.

### Key Takeaways for Industrial Practice

- **Match test kinematics to process kinematics:** Never rely on steady shear viscosity alone to predict blown-film stability, curtain-coating breakup, spray misting, or inkjet tailing; trace high-molar-mass chains transform extensional hardening above $Wi = 0.5$ while scarcely shifting $\eta(\dot\gamma)$.
- **Select bounded nonlinear closures above the coil-stretch threshold:** Replace UCM/Oldroyd-B with linear PTT or Giesekus for monotonic solution hardening, and use exponential PTT when modeling branched melts that soften at extreme extension rates.
- **Verify CaBER windows and report the axial factor explicitly:** Inspect $\ln D(t)$ on semilog axes to exclude early plate ringing and late optical noise, and specify $X = 1.0$ for cylindrical elasto-capillary threads rather than default $X = 0.7127$.
- **Scale relaxation time against the nozzle Rayleigh clock:** In drop detachment and atomization, compare $\lambda_E$ against $t_{\mathrm{cap}} = \sqrt{\rho R_0^3 / \sigma}$ via $De_0 = \lambda_E / t_{\mathrm{cap}}$ [$De_0 \sim 1 - 5$ suppresses satellite mist; $De_0 \gg 10$ causes cobwebbing failure].

<details>
<summary><b>Self-Check Question 1:</b> Why can a steady shear flow curve fail to distinguish linear LLDPE from long-chain-branched LDPE even when the two melts behave oppositely during tubular film blowing?</summary>

In simple shear, fluid vorticity equals the strain-rate magnitude and continuously tumbles macromolecules away from the $45^{\circ}$ principal stretching axis, causing both linear and branched melts to shear-thin smoothly across extruder shear rates. Tubular film blowing imposes irrotational biaxial/planar extension; without vorticity, backbone segments trapped between LDPE branch points generate steep transient extensional strain hardening that heals local thin spots in the bubble, whereas linear LLDPE lacks strong hardening and suffers draw-resonance gauge waves or bubble rupture.

</details>

<details>
<summary><b>Self-Check Question 2:</b> An operator analyzes a cylindrical viscoelastic CaBER filament using default instrument software set to the Papageorgiou Newtonian factor $X = 0.7127$. Does this error corrupt $\lambda_E$, $\eta_{E,\mathrm{app}}(t)$, or both?</summary>

It corrupts **only** $\eta_{E,\mathrm{app}}(t)$, underestimating every point by $(2 \times 1.0 - 1) / (2 \times 0.7127 - 1) = 1 / 0.4254 = 2.3507\times$. The relaxation time $\lambda_E$ comes directly from the logarithmic diameter slope $d\ln D / dt = -1 / (3\lambda_E)$ in Eq. (14.7), which is independent of both $\sigma$ and $X$.

</details>

<details>
<summary><b>Self-Check Question 3:</b> A polymer coating solution has $\eta_0 = 0.050\ \mathrm{Pa\cdot s}$, $\sigma = 0.060\ \mathrm{N\cdot m^{-1}}$, and CaBER relaxation time $\lambda_E = 25.0\ \mathrm{ms}$. When its cylindrical thread thins through $D(t^{\ast}) = 45\ \mu\mathrm{m}$, what are $\dot\varepsilon$, $\eta_{E,\mathrm{app}}(t^{\ast})$, and the apparent Trouton ratio $\eta_{E,\mathrm{app}}(t^{\ast}) / \eta_0$?</summary>

Inside the cylindrical elasto-capillary regime [with $X = 1.0$], $\dot\varepsilon = 2 / (3\lambda_E) = 2 / (3 \times 0.025\ \mathrm{s}) = 26.67\ \mathrm{s^{-1}}$ [giving $Wi_{\mathrm{EC}} = 2/3$]. Equation (14.7) gives $\eta_{E,\mathrm{app}}(t^{\ast}) = 3\lambda_E\sigma / D(t^{\ast}) = (3 \times 0.025 \times 0.060) / (4.5 \times 10^{-5}) = 100.0\ \mathrm{Pa\cdot s}$, yielding an apparent Trouton ratio of $100.0 / 0.050 = 2000$—nearly three orders of magnitude above the Newtonian baseline $Tr = 3$.

</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Viscocapillary Newtonian Breakup and Exact Trouton Recovery:** A pure glycerol calibration bridge with $D_0 = 3.0\ \mathrm{mm}$, $\eta = 1.0\ \mathrm{Pa\cdot s}$, and $\sigma = 0.063\ \mathrm{N\cdot m^{-1}}$ thins linearly in the viscocapillary Newtonian regime. Generate $D(t)$ with `ex.newtonian_thinning`, compute analytical breakup time $t_c = D_0\eta / (0.1418\sigma)$, and compare it with the survival time of the dilute PEO filament in `polymer_solution_caber.csv`. Evaluate `ex.apparent_extensional_viscosity(..., regime="newtonian")` prior to breakup and verify via `assert` that $\eta_{E,\mathrm{app}} / \eta = 3.0$ to machine precision.
2. **[Diagnose] Inkjet Drop Detachment and the Intrinsic Deborah Number:** An aqueous inkjet printhead [nozzle radius $R_0 = 20\ \mu\mathrm{m}$, $\rho = 1000\ \mathrm{kg\cdot m^{-3}}$, $\sigma = 0.062\ \mathrm{N\cdot m^{-1}}$, $\eta_0 = 4.0\ \mathrm{mPa\cdot s}$] evaluates five polymeric anti-misting candidates giving $\lambda_E \in \{0.002,\ 0.015,\ 0.050,\ 0.50,\ 12.0\}\ \mathrm{ms}$. Compute the Rayleigh capillary time $t_{\mathrm{cap}} = \sqrt{\rho R_0^3 / \sigma}$, Ohnesorge number $Oh = \eta_0 / \sqrt{\rho\sigma R_0}$, and intrinsic Deborah number $De_0 = \lambda_E / t_{\mathrm{cap}}$, and diagnose why $\lambda_E = 12.0\ \mathrm{ms}$ fails $10\ \mathrm{kHz}$ printing while $\lambda_E \in [15, 50]\ \mu\mathrm{s}$ hits the printable window.
3. **[Extend — Implement It Yourself] Window-Cutoff Sensitivity of CaBER Relaxation-Time Extraction:** Sweep upper fitting cutoffs $t_{\mathrm{max}} \in [70,\ 240]\ \mathrm{ms}$ [fixed $t_{\min} = 20\ \mathrm{ms}$, filtering $D > 0$] on `polymer_solution_caber.csv`. Quantify how extending $t_{\mathrm{max}}$ past $155\ \mathrm{ms}$ into terminal breakup and optical noise degrades $R^2$ and biases $\lambda_E$, and build a two-panel diagnostic plot comparing normalized Newtonian linear vs. PEO exponential thinning alongside $\lambda_E(t_{\mathrm{max}})$.
"""
    ),
]
