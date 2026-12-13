"""Chapter 01: What Rheology Measures: Process Rates, De, and Wi."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(1)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Quality-control certificates for industrial fluids — architectural coatings, food hydrocolloids, agrochemical suspension concentrates, drilling muds, personal-care emulsions, and thermoplastic melts — routinely summarize flow behavior as a single number labeled "viscosity," often measured on a single rotational spindle at one arbitrary speed. When engineers educated exclusively in Newtonian fluid mechanics carry that single number into plant calculations, puzzling failures multiply across the production line: two coating batches with identical single-point QC viscosity behave completely differently on vertical walls (one sags and curtains while the other holds a crisp edge); a thickener solution sized with a low-shear datasheet viscosity requires a pump motor five times smaller than predicted once flowing at $2\ \mathrm{m\cdot s^{-1}}$; and a molten polymer that pumps smoothly through a long heated transfer pipe swells to twice the orifice diameter upon exiting a short spinneret die.

Undergraduate Newtonian fluid mechanics rests on two tacit assumptions that fail in almost every formulated material:
1. **Rate-independent viscosity (**$\eta = \mu = \text{const}$**):** Simple low-molar-mass liquids (water, organic solvents, mineral oils) relax molecular orientations on picosecond time scales $(\lambda \sim 10^{-12}\ \mathrm{s})$. No macroscopic pump, mixer, or nozzle deforms them fast enough to perturb equilibrium structure, so a single scalar $\mu(T, P)$ governs every shear rate. Structured industrial fluids, by contrast, contain macromolecules, droplets, or particle networks with microstructural relaxation times spanning milliseconds to tens of seconds. Across the six to eight decades of shear rate $\dot\gamma$ separating shelf storage $(\sim 10^{-3}\ \mathrm{s^{-1}})$ from spray atomization $(\sim 10^{5}\ \mathrm{s^{-1}})$, flow aligns or breaks down that microstructure, changing apparent viscosity by factors of $10^{3}$ to $10^{5}$.
2. **Instantaneous stress relaxation (zero fluid memory):** In a Navier–Stokes liquid, stress depends solely on the *instantaneous* rate-of-deformation tensor; the moment motion stops, viscous stress vanishes identically. Structured fluids store elastic free energy over a characteristic relaxation time $\lambda$. Whether a material behaves like a viscous liquid, a Hookean elastic solid, or a nonlinear viscoelastic fluid with normal-stress differences $(N_1)$ and extrudate swell depends on how $\lambda$ compares against *two independent process scales*: the process residence or observation time $t_{\mathrm{obs}}$ and the local deformation rate $\dot\gamma$.

In this chapter we translate plant unit operations into quantitative kinematic shear-rate windows and separate the two dimensionless groups that organize all of engineering rheology — the **Deborah number** $De = \lambda / t_{\mathrm{obs}}$ and the **Weissenberg number** $Wi = \lambda\dot\gamma$ — following the rigorous conventions of Dealy (2010) and Macosko (1994).

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate planar simple-shear kinematics and stress tensor components $(\dot\gamma, \tau, N_1, \eta)$, derive characteristic shear-rate estimates across industrial unit operations (including the non-Newtonian Rabinowitsch pipe wall factor), and distinguish the Deborah number $De = \lambda / t_{\mathrm{obs}}$ from the Weissenberg number $Wi = \lambda\dot\gamma$.
- **Algorithmic & Practical:** Compute macroscopic shaft torque integrals across uniform-shear (cone-and-plate) and radially varying (parallel-plate) rotational fixtures via numerical quadrature, test constitutive parity invariants at $\dot\gamma = 0$, and map multi-operation plant windows onto constitutive flow curves and $(De, Wi)$ Pipkin diagrams.
- **Verification:** Verify Gauss–Kronrod radial torque integrals and power-law pipe wall shear rates against exact analytical closed-form solutions (**Tier 1 verification**).
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Simple-Shear Kinematics and the Stress Tensor

Consider an incompressible fluid layer of uniform thickness $h$ confined between a stationary lower wall at $y = 0$ and a parallel upper plate at $y = h$ translating steadily at speed $V$ along the $+x$ (flow) axis, with $y$ denoting the velocity-gradient direction and $z$ the neutral (vorticity) direction. In steady laminar simple shear, fluid layers slide parallel to the walls with velocity field $\mathbf{u} = (u_x(y), 0, 0) = (\dot\gamma y, 0, 0)$, producing a spatially uniform **shear rate** (velocity gradient):

$$\dot\gamma = \frac{\partial u_x}{\partial y} = \frac{V}{h} \tag{1.1}$$

Notice the physical units of Eq. (1.1): speed $(\mathrm{m\cdot s^{-1}})$ divided by distance $(\mathrm{m})$ leaves reciprocal time $(\mathrm{s^{-1}})$. Geometrically, $\dot\gamma$ equals the time rate of change of the shear angle $\gamma(t) = \Delta x(t) / h = \dot\gamma t$ swept out by an initially vertical material line element.

Maintaining steady motion of an upper plate of wetted area $A$ requires an external tangential force $F_x$, which balances the fluid **shear stress** $\tau = \tau_{yx} = \tau_{xy} = F_x / A$ (in $\mathrm{Pa} = \mathrm{N\cdot m^{-2}}$ units). Dividing shear stress by shear rate defines the **apparent steady-shear viscosity**:

$$\eta(\dot\gamma) = \frac{\tau(\dot\gamma)}{\dot\gamma} \tag{1.2}$$

In three dimensions, simple shear generates more than a single scalar stress $\tau_{yx}$. While symmetry of angular momentum enforces $\tau_{xy} = \tau_{yx}$ and isotropy in the neutral plane leaves $\tau_{xz} = \tau_{yz} = 0$, stretched polymer chains or deformed droplets act like tensioned elastic bands along the flow streamlines $(x)$, pulling inward along gradient lines $(y)$. This anisotropy produces unequal normal stresses $\tau_{xx} \ne \tau_{yy} \ne \tau_{zz}$. Because hydrostatic pressure shifts all three diagonal stresses equally, rheologists measure two pressure-independent **normal-stress differences**:

$$N_1(\dot\gamma) = \tau_{xx} - \tau_{yy}, \qquad N_2(\dot\gamma) = \tau_{yy} - \tau_{zz} \tag{1.3}$$

For any Newtonian fluid, $N_1 = N_2 = 0$ identically and $\eta(\dot\gamma) = \mu$ is constant. For viscoelastic polymer solutions and melts (explored in detail in Chapter 10), $N_1 > 0$ grows quadratically as $\Psi_1 \dot\gamma^2$ at low rates, pushing cone-and-plate fixtures apart axially, driving rod climbing (the Weissenberg effect), and causing extrudate die swell. Symmetry under flow reversal $(\dot\gamma \to -\dot\gamma)$ mandates that shear stress is an **odd** function $(\tau(-\dot\gamma) = -\tau(\dot\gamma))$, whereas apparent viscosity and normal-stress differences are **even** functions (for $\eta(-\dot\gamma) = \eta(\dot\gamma) \ge 0$, $N_1(-\dot\gamma) = N_1(\dot\gamma)$ values).

### 2.2 Estimating Characteristic Process Shear Rates Across a Plant

Before programming a laboratory rheometer sweep, an engineer estimates the characteristic shear rate $\dot\gamma_{\mathrm{proc}} \sim U / \ell$ of every unit operation in the product lifecycle so that laboratory measurements cover the actual plant operating window (Barnes, Hutton & Walters, 1989; Mezger, 2020):

1. **Gravitational sedimentation in storage** — $10^{-4}$ to $10^{-2}\ \mathrm{s^{-1}}$: A suspended particle or droplet of diameter $d$ creeping at terminal speed $v_s$ disturbs the surrounding fluid over length scale $d$, imposing characteristic shear rate $\dot\gamma_{\mathrm{sed}} \sim v_s / d$. Shelf-life stability is therefore governed strictly by ultra-low-shear viscosity — or yield stress $\tau_y$ — never by a $20\ \mathrm{rpm}$ QC spindle reading.
2. **Coating sag and levelling under gravity** — $10^{-2}$ to $2\ \mathrm{s^{-1}}$: A wet paint or chocolate layer of thickness $h$ on a wall inclined at angle $\alpha$ from horizontal experiences maximum wall shear stress $\tau_w = \rho g h \sin\alpha$ from its own weight; dividing by low-shear viscosity $\eta$ gives $\dot\gamma_{\mathrm{sag}} = \tau_w / \eta$.
3. **Agitated mixing tanks** — $10^{0}$ to $10^{2}\ \mathrm{s^{-1}}$: Around a rotating impeller running at shaft speed $N$ — in $\mathrm{rev\cdot s^{-1}}$ — shear varies spatially from blade tips to tank walls. Metzner & Otto (1957) showed that laminar impeller power draw matches a single effective tank shear rate $\dot\gamma_{\mathrm{eff}} \approx k_s N$, where the dimensionless Metzner–Otto constant $k_s \approx 10$ to $13$ for standard Rushton turbines, pitched-blade turbines, and helical ribbons.
4. **Gravity pouring, bottle dosing, and dip coating** — $10^{1}$ to $3 \times 10^{2}\ \mathrm{s^{-1}}$: Pouring at $U \sim 0.5$ to $1\ \mathrm{m\cdot s^{-1}}$ across a neck radius or film thickness $\ell \sim 3$ to $10\ \mathrm{mm}$ generates $\dot\gamma \sim U / \ell \sim 50$ to $300\ \mathrm{s^{-1}}$.
5. **Pressure-driven pipe transfer and extrusion die lands** — $50$ to $5 \times 10^{3}\ \mathrm{s^{-1}}$: Consider steady laminar flow at mean velocity $V = Q / (\pi R^2)$ through a circular tube of inner diameter $D = 2R$. Axial force balance on a cylindrical fluid core of radius $r$ mandates a linear radial stress distribution $\tau(r) = \tau_w (r / R)$ for *any* constitutive law. For a Newtonian fluid $(\tau = \mu(-du_z/dr))$, integrating gives the Poiseuille parabola $u_z(r) = 2V[1 - (r/R)^2]$, whose wall shear rate is $\dot\gamma_{w,\mathrm{N}} = -du_z/dr\rvert_{r=R} = 4V / R = 8V / D$. For a shear-thinning power-law fluid (for $\tau = K(-du_z/dr)^n$ with $n < 1$ values), viscosity drops near the high-stress wall, flattening the core velocity into a blunted plug and steepening the velocity gradient at the wall by the **Rabinowitsch amplification factor** $(3n + 1)/(4n)$ (Rabinowitsch, 1929):

$$\dot\gamma_w = \frac{3n + 1}{4n}\left(\frac{8V}{D}\right) \tag{1.4}$$

Check the sanity limits of Eq. (1.4): at $n = 1$ (Newtonian), $(3 + 1)/4 = 1$, recovering $8V / D$; at $n = 0.25$ (our xanthan solution), $(0.75 + 1)/1.0 = 1.75$, meaning the true wall shear rate is $75\%$ higher than $8V / D$.
6. **Blade/roll coating, screen printing, and spray atomization** — $10^{3}$ to $10^{6}\ \mathrm{s^{-1}}$: Pulling a web at $U = 2\ \mathrm{m\cdot s^{-1}}$ beneath a $100\ \mathrm{\mu m}$ metering blade produces $\dot\gamma = U / h = 2 \times 10^{4}\ \mathrm{s^{-1}}$, while airless spray nozzles reach $10^{5}$ to $10^{6}\ \mathrm{s^{-1}}$.

### 2.3 Deborah Number $De$ versus Weissenberg Number $Wi$

Because both $1/t_{\mathrm{obs}}$ and $\dot\gamma$ have units of $\mathrm{s^{-1}}$, introductory notes frequently confuse the **Deborah number** $De$ with the **Weissenberg number** $Wi$. Following the standard nomenclature codified by Dealy (2010), the two dimensionless groups answer fundamentally different physical questions when a material possesses a dominant relaxation time $\lambda$:

$$De = \frac{\lambda}{t_{\mathrm{obs}}}, \qquad Wi = \lambda\dot\gamma \tag{1.5}$$

- **Deborah number** $De = \lambda / t_{\mathrm{obs}}$ **(transient memory ratio):** Compares the material relaxation time $\lambda$ to the **kinematic residence time, transit time, or oscillation period** $t_{\mathrm{obs}}$ over which a fluid element experiences changing deformation conditions. In oscillatory shear at angular frequency $\omega$, $t_{\mathrm{obs}} = 1/\omega$ so $De = \lambda\omega$; in flow through an extrusion die or contraction of axial length $L$ at mean speed $V$, $t_{\mathrm{obs}} = L / V$ so $De = \lambda V / L$; in sudden impact lasting $\Delta t$, $t_{\mathrm{obs}} = \Delta t$. When $De \ll 1$, microstructural memory of upstream or initial states decays completely within the process duration; when $De \gg 1$, the fluid has no time to relax and responds with solid-like elastic memory.
- **Weissenberg number** $Wi = \lambda\dot\gamma$ **(nonlinear chain-stretching intensity):** Compares the local deformation rate $\dot\gamma$ against the thermal relaxation rate $1/\lambda$, measuring the degree of **anisotropy and nonlinear orientation** induced by flow. Notice that in oscillatory shear $\gamma(t) = \gamma_0 \sin(\omega t)$, the peak shear rate is $\dot\gamma_{\mathrm{max}} = \gamma_0 \omega$, so $Wi = \lambda \gamma_0 \omega = \gamma_0 De$.

Plotting processes in the two-dimensional $(De, Wi)$ **Pipkin operating plane** immediately separates four distinct rheological regimes:
1. **Viscous / Newtonian liquid regime** — $De \ll 1$, $Wi \ll 1$: Microstructure remains near isotropic equilibrium and fully relaxed; constant zero-shear viscosity $\eta_0$ suffices.
2. **Steady nonlinear viscometric flow** — $De \ll 1$, $Wi \gtrsim 1$: Steady shear maintained for $t_{\mathrm{obs}} \gg \lambda$ — such as a rotational rheometer after steady-state equilibration or flow through a long pipeline with $L/D \gg 100$. Even though $De \to 0$, large $Wi = \lambda\dot\gamma$ aligns chains strongly, driving shear thinning and steady normal stresses $N_1$.
3. **Linear viscoelasticity (SAOS)** — $De \gtrsim 1$, $Wi \ll 1$: Small-amplitude oscillatory shear $(\gamma_0 \le 0.01)$ at moderate-to-high frequency $\omega$. Because $Wi = \gamma_0 De \ll 1$, microstructure is never stretched far from equilibrium (response stays linear), while sweeping $De = \lambda\omega$ probes both viscous loss and elastic storage moduli.
4. **Nonlinear elastic transients** — $De \gtrsim 1$, $Wi \gtrsim 1$: Short extrusion dies (with $L \sim D$ at high throughput), abrupt $4:1$ contractions, filament stretching, or high-speed putty impact, where large nonlinear stretching coexists with unrelaxed transient history.

### 2.4 Worked Engineering Hand Calculation

Let us compare two units in the same polymer-solution processing line using a pocket calculator before running Python. An aqueous polymer dope has dominant relaxation time $\lambda = 0.50\ \mathrm{s}$ and follows a power law $\tau = K\dot\gamma^n$ above $\dot\gamma = 5\ \mathrm{s^{-1}}$ with $K = 4.0\ \mathrm{Pa\cdot s^{0.40}}$ and $n = 0.40$.

**Case A — Plant Transfer Pipeline:** Mean velocity $V_A = 1.50\ \mathrm{m\cdot s^{-1}}$ through a pipe of inner diameter $D_A = 50.0\ \mathrm{mm} = 0.0500\ \mathrm{m}$ and length $L_A = 30.0\ \mathrm{m}$.
1. Nominal Newtonian wall rate and Rabinowitsch true wall shear rate (Eq. 1.4):

$$\frac{8 V_A}{D_A} = \frac{8(1.50)}{0.0500} = 240.0\ \mathrm{s^{-1}}, \qquad \frac{3n + 1}{4n} = \frac{3(0.40) + 1}{4(0.40)} = \frac{2.20}{1.60} = 1.375$$

$$\dot\gamma_{w,A} = 1.375 \times 240.0 = 330.0\ \mathrm{s^{-1}}$$

2. Wall shear stress and apparent wall viscosity:

$$\tau_{w,A} = 4.0 \times (330.0)^{0.40} = 4.0 \times 10.17 = 40.7\ \mathrm{Pa}, \qquad \eta(\dot\gamma_{w,A}) = \frac{40.7}{330.0} = 0.123\ \mathrm{Pa\cdot s}$$

3. Residence time, $De$, and $Wi$ (Eq. 1.5):

$$t_{\mathrm{obs},A} = \frac{L_A}{V_A} = \frac{30.0}{1.50} = 20.0\ \mathrm{s} \implies De_A = \frac{0.50}{20.0} = 0.025 \ll 1, \qquad Wi_A = 0.50 \times 330.0 = 165 \gg 1$$

*Decision:* Entry memory from the pump decays completely inside the first meter of pipe $(De_A = 0.025)$, so steady viscometric shear-thinning pipe equations apply accurately, even though $Wi_A = 165$ is large.

**Case B — Short Dispensing Nozzle at the End of the Line:** Same volumetric throughput enters a short nozzle tip of diameter $D_B = 2.0\ \mathrm{mm} = 0.0020\ \mathrm{m}$ and land length $L_B = 10.0\ \mathrm{mm} = 0.010\ \mathrm{m}$ at regulated mean speed $V_B = 2.00\ \mathrm{m\cdot s^{-1}}$.
1. Wall shear rate:

$$\dot\gamma_{w,B} = 1.375 \times \frac{8(2.00)}{0.0020} = 1.375 \times 8000 = 1.10 \times 10^{4}\ \mathrm{s^{-1}}$$

2. Residence time, $De$, and $Wi$:

$$t_{\mathrm{obs},B} = \frac{0.010}{2.00} = 0.0050\ \mathrm{s} = 5.0\ \mathrm{ms} \implies De_B = \frac{0.50}{0.0050} = 100 \gg 1, \qquad Wi_B = 0.50 \times 1.10 \times 10^{4} = 5500 \gg 1$$

*Decision:* Both $De_B = 100$ and $Wi_B = 5500$ sit deep in the elastic-transient quadrant; steady shear viscosity alone cannot predict nozzle pressure drop or jet die swell because converging entrance stretch has only $0.01\ \lambda$ to relax before exiting into air.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Defining Relation |
| :--- | :--- | :--- | :--- |
| $V, h, D$ | Characteristic velocity, gap height, pipe diameter | $\mathrm{m\cdot s^{-1}}$, $\mathrm{m}$, $\mathrm{m}$ | Geometric dimensions |
| $\dot\gamma, \dot\gamma_w$ | Simple-shear rate and pipe wall shear rate | $\mathrm{s^{-1}}$ | $\dot\gamma = V/h$; Eq. (1.4) |
| $\tau, N_1$ | Shear stress $\tau_{yx}$ and first normal-stress difference $\tau_{xx}-\tau_{yy}$ | $\mathrm{Pa}$ | Eqs. (1.2)-(1.3) |
| $\eta$ | Apparent steady-shear viscosity | $\mathrm{Pa\cdot s}$ | $\eta = \tau / \dot\gamma$ |
| $\lambda$ | Characteristic or longest material relaxation time | $\mathrm{s}$ | Constitutive time scale |
| $t_{\mathrm{obs}}$ | Process residence, transit, or oscillation time scale | $\mathrm{s}$ | $L/V$ or $1/\omega$ |
| $De$ | Deborah number (transient memory ratio) | $-$ | $\lambda / t_{\mathrm{obs}}$ |
| $Wi$ | Weissenberg number (nonlinear stretching intensity) | $-$ | $\lambda\dot\gamma$ |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### 3.1 Radial Torque Quadrature Across Uniform and Non-Uniform Rotational Fixtures

How does a constitutively nonlinear shear stress $\tau(\dot\gamma)$ generate macroscopic shaft torque $M$ when shear rate varies with radial position $r$? Across any axisymmetric disk fixture of outer radius $R$, summing torque contributions $dM = r \cdot \tau(\dot\gamma(r)) \cdot 2\pi r\ dr$ over concentric rings yields the master integral:

$$M = \int_0^R \tau\bigl(\dot\gamma(r)\bigr)\ 2\pi r^2\ dr \tag{1.6}$$

Compare how Eq. (1.6) behaves in the two primary disk geometries:
1. **Cone-and-plate** $(\dot\gamma(r) = \Omega / \beta = \text{const})$: Because $\dot\gamma$ does not depend on $r$, $\tau(\Omega / \beta)$ pulls straight outside the integral for *any* constitutive law, leaving $\int_0^R 2\pi r^2\ dr = \frac{2}{3}\pi R^3$ and $M_{\mathrm{CP}} = \frac{2}{3}\pi R^3 \tau(\Omega / \beta)$.
2. **Parallel disks (parallel plates)** of uniform gap $h$: Tangential speed $\Omega r$ divided by constant gap $h$ makes shear rate grow linearly from zero at the rotation axis to a maximum $\dot\gamma_R = \Omega R / h$ at the outer rim:

$$\dot\gamma(r) = \frac{\Omega r}{h} = \dot\gamma_R \left(\frac{r}{R}\right)$$

Substituting a power-law fluid $\tau(\dot\gamma) = K\dot\gamma^n$ into Eq. (1.6) exposes how non-Newtonian thinning shifts the geometric torque prefactor:

$$M_{\mathrm{PP}} = 2\pi K \left(\frac{\Omega}{h}\right)^n \int_0^R r^{n+2}\ dr = 2\pi K \left(\frac{\Omega}{h}\right)^n \frac{R^{n+3}}{n + 3} = \frac{2\pi R^3}{n + 3}\ K\dot\gamma_R^n \tag{1.7}$$

When $n = 1$ (Newtonian), the prefactor is $2\pi R^3 / 4 = \frac{1}{2}\pi R^3$, giving $M_{\mathrm{PP,N}} = \frac{1}{2}\pi R^3 \mu\dot\gamma_R = \frac{\pi R^4 \mu \Omega}{2h}$. When $n \to 0$ (extreme shear thinning or yield-stress limit), $\tau(r)$ becomes nearly uniform across the disk and the prefactor approaches $2\pi R^3 / 3$, matching the cone-and-plate factor. For a multi-regime constitutive model such as Carreau (where the disk center $r \approx 0$ sits on the $\eta_0$ plateau while the outer rim $r \approx R$ shears deep in the power-law regime), no elementary closed form exists and adaptive Gauss–Kronrod numerical quadrature (`scipy.integrate.quad`) integrates Eq. (1.6) directly to machine precision.

### 3.2 Computational Roadmap

Our executed Python workflow proceeds in three verified stages:
1. **Tier 1 Radial Quadrature & Parity Verification (Cell 1):** Integrate Eq. (1.6) numerically with `scipy.integrate.quad` for a power-law fluid in both cone-plate and parallel-plate fixtures, assert $10^{-12}$ relative agreement against the analytical formulas (Eq. 1.7), and test signed physical admissibility of `engrheo.models` across $\dot\gamma \in \{-50, -0.5, 0, +0.5, +50\}\ \mathrm{s^{-1}}$ (verifying exact zero stress at rest, finite zero-rate viscosity $\eta(0) = \eta_0$ without `0/0` division, odd stress symmetry, and even viscosity symmetry).
2. **Multi-Decade Plant Audit &** $(De, Wi)$ **Regime Classification (Cell 2):** Evaluate apparent xanthan viscosity across seven industrial unit operations spanning $10^{-2}$ to $10^{5}\ \mathrm{s^{-1}}$, and compute $(De, Wi)$ coordinates for five canonical laboratory and processing flows.
3. **Two-Panel Process & Regime Visualization (Cell 2):** Plot five well-separated benchmark operations onto the constitutive viscosity window in Figure 1.1(a) alongside the four-quadrant Pipkin–Dealy operating diagram in Figure 1.1(b).

> **Numerical & Experimental Watch-Outs:**
> - **Extreme rim sensitivity of parallel-plate torque:** Because the integrand in Eq. (1.6) carries an $r^2$ geometric weight (and $r^3$ for Newtonian stress), the outer $20\%$ of a parallel-plate radius $(0.8R \le r \le R)$ generates $1 - 0.8^4 = 59\%$ of total Newtonian torque. Underfilling, overfilling, or rim solvent drying by just $1\ \mathrm{mm}$ on a $25\ \mathrm{mm}$ plate corrupts measured viscosity by $15\%$ to $20\%$.
> - **Sign-safe constitutive coding at** $\dot\gamma = 0$**:** Never evaluate $\tau(\dot\gamma) = \eta(\dot\gamma)\dot\gamma$ via raw `rate ** (n - 1) * rate` at `rate = 0`, which triggers `0.0 ** (-0.75) = inf` and `inf * 0.0 = nan`. Always compute $\eta(\lvert\dot\gamma\rvert)$ from a strictly positive plateau formula (or guard $\dot\gamma = 0$ explicitly with $\operatorname{sgn}(\dot\gamma)\lvert\dot\gamma\rvert^n$ values).
> - **Keep** $De$ **and** $Wi$ **distinct in steady pipe and viscometer flows:** Long steady pipelines have $De \ll 1$ yet often operate at $Wi \gg 1$; small-strain high-frequency SAOS probes operate at $De \gg 1$ yet strictly maintain $Wi \ll 1$.
"""
    ),
    setup_cell(["from scipy import integrate", "from engrheo import models"]),
    code(
        r"""# 1. Tier 1 Verification: Radial torque quadrature (Eq. 1.6) vs exact closed forms (Eq. 1.7)
R_disk, h_gap, beta_cone, omega_s = 0.025, 1.0e-3, np.radians(1.0), 4.0
K_pl, n_pl = 3.2, 0.42

M_cp_quad, _ = integrate.quad(
    lambda r: models.stress("power_law", omega_s / beta_cone, K_pl, n_pl) * 2.0 * np.pi * r**2,
    0.0,
    R_disk,
    epsrel=1e-13,
)
M_cp_exact = (2.0 / 3.0) * np.pi * R_disk**3 * K_pl * (omega_s / beta_cone) ** n_pl

M_pp_quad, _ = integrate.quad(
    lambda r: models.stress("power_law", omega_s * r / h_gap, K_pl, n_pl) * 2.0 * np.pi * r**2,
    0.0,
    R_disk,
    epsrel=1e-13,
)
rate_rim = omega_s * R_disk / h_gap
M_pp_exact = (2.0 * np.pi * R_disk**3 / (n_pl + 3.0)) * K_pl * rate_rim**n_pl

print(f"Cone-plate torque    : quad = {M_cp_quad:.8e} N m | exact = {M_cp_exact:.8e} N m")
print(f"Parallel-plate torque: quad = {M_pp_quad:.8e} N m | exact = {M_pp_exact:.8e} N m")
assert np.isclose(M_cp_quad, M_cp_exact, rtol=1e-12)
assert np.isclose(M_pp_quad, M_pp_exact, rtol=1e-12)

# 2. Tier 1 Physical Admissibility: odd stress symmetry, even viscosity parity, exact zero-rate plateau
signed_rates = np.array([-50.0, -0.5, 0.0, 0.5, 50.0])
tau_signed = models.stress("carreau", signed_rates, 35.0, 0.002, 12.0, 0.25)
eta_signed = models.viscosity("carreau", signed_rates, 35.0, 0.002, 12.0, 0.25)
assert tau_signed[2] == 0.0 and eta_signed[2] == 35.0
assert np.allclose(tau_signed, -tau_signed[::-1], rtol=1e-14)
assert np.allclose(eta_signed, eta_signed[::-1], rtol=1e-14)"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

Let us now evaluate our $0.5\ \mathrm{wt\%}$ xanthan gum Carreau formulation — with $\eta_0 = 35.0\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$, $\lambda = 12.0\ \mathrm{s}$, $n = 0.25$ — across seven plant unit operations spanning $\dot\gamma = 10^{-2}$ to $10^{5}\ \mathrm{s^{-1}}$, contrasting it against Newtonian glycerol — with $\mu = 1.4\ \mathrm{Pa\cdot s}$ at $20^{\circ}\mathrm{C}$. To keep Figure 1.1(a) visually crisp across eight logarithmic decades, we print all seven operations in the quantitative audit table and highlight five evenly spaced unit operations (`settling`, `coating sag`, `impeller mixing`, `pipe pumping`, and `airless spraying`) on the viscosity curve. In Figure 1.1(b), we place four polymeric/viscoelastic benchmark flows onto the $(De, Wi)$ Pipkin diagram — noting from the table that pure water with $\lambda \approx 10^{-12}\ \mathrm{s}$ sits ten decades further left at $De = 10^{-13}$, $Wi = 2.4 \times 10^{-10}$.
"""
    ),
    code(
        r"""# Seven industrial unit operations and characteristic shear rates (1/s)
operations = [
    ("Sedimentation (100 um particle)", 1.0e-6 / 100.0e-6),
    ("Wall-coating sag (0.5 mm wet film)", 0.50),
    ("Impeller mixing (k_s=11, 2 rev/s)", 11.0 * 2.0),
    ("Bottle pouring (0.6 m/s, 6 mm neck)", 0.6 / 6.0e-3),
    ("Pipe transfer (Rabinowitsch, 50 mm)", 1.75 * 8.0 * 1.5 / 0.05),
    ("Blade coating (1 m/s, 0.1 mm gap)", 1.0 / 1.0e-4),
    ("Airless spray atomization", 1.0e5),
]

op_names = [op[0] for op in operations]
op_rates = np.array([op[1] for op in operations])
op_eta_xanthan = models.viscosity("carreau", op_rates, 35.0, 0.002, 12.0, 0.25)

eta_ratio = float(op_eta_xanthan.max() / op_eta_xanthan.min())
print(f"Xanthan viscosity spans {op_eta_xanthan.max():.2f} Pa s down to {op_eta_xanthan.min()*1e3:.2f} mPa s ({eta_ratio:.0f}x change):\n")
for nm, rt, ev in zip(op_names, op_rates, op_eta_xanthan):
    print(f"  {nm:<40} | rate = {rt:9.3g} 1/s | eta = {ev:9.4g} Pa s")
assert eta_ratio > 5000.0

# Five benchmark regimes in (De, Wi) space: (label, lambda [s], t_obs [s], shear_rate [1/s])
de_wi_cases = [
    ("Water in transfer pipe", 1.0e-12, 10.0, 240.0),
    ("Long-pipe polymer flow", 0.5, 50.0, 120.0),
    ("SAOS gel probe (gamma0=0.01)", 2.0, 0.05, 0.01 * (1.0 / 0.05)),
    ("Short extrusion die", 0.5, 0.04, 4000.0),
    ("Silicone putty impact (1 ms)", 1.0, 1.0e-3, 500.0),
]
de_vals = np.array([lam / t_obs for _, lam, t_obs, _ in de_wi_cases])
wi_vals = np.array([lam * gdot for _, lam, _, gdot in de_wi_cases])
assert de_vals[1] < 0.05 and wi_vals[1] > 10.0  # Long pipe: small De, large Wi
assert de_vals[2] > 10.0 and wi_vals[2] < 0.5   # High-freq SAOS: large De, small Wi

# Figure 1.1: Process Shear-Rate Map & (De, Wi) Operating Diagram
rate_grid = np.logspace(-3, 5.6, 400)
eta_xanthan_grid = models.viscosity("carreau", rate_grid, 35.0, 0.002, 12.0, 0.25)
eta_glycerol_grid = models.viscosity("newtonian", rate_grid, 1.4)

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
ax1.loglog(rate_grid, eta_xanthan_grid, "-", color=COLORS["cobalt"], lw=1.7, label="0.5 wt% xanthan (Carreau)")
ax1.loglog(rate_grid, eta_glycerol_grid, "--", color=COLORS["muted"], lw=1.3, label="Glycerol (Newtonian)")

# Plot 5 well-separated unit operations across the 7 decades with clean open-space callouts
sel_ops = [
    (0, "settling", (0, -18), "center"),
    (1, "coating sag", (14, 11), "left"),
    (2, "impeller mixing", (13, 3), "left"),
    (4, "pipe pumping", (13, 10), "left"),
    (6, "airless spraying", (-2, 24), "right"),
]
sel_idx = [s[0] for s in sel_ops]
ax1.loglog(
    op_rates[sel_idx], op_eta_xanthan[sel_idx], "o",
    color=COLORS["crimson"], mfc="white", mew=1.4, ms=5.5, label="Unit operations"
)
for idx_lbl, txt, xy_off, h_align in sel_ops:
    ax1.annotate(
        txt,
        xy=(op_rates[idx_lbl], op_eta_xanthan[idx_lbl]),
        xytext=xy_off,
        textcoords="offset points",
        ha=h_align,
        va="center",
        fontsize=7.8,
        color=COLORS["ink"],
        arrowprops=dict(arrowstyle="-", lw=0.65, color=COLORS["muted"], shrinkA=0, shrinkB=3),
    )
ax1.set_xlim(1.0e-3, 4.0e5)
ax1.set_ylim(1.5e-3, 1.6e2)
ax1.set_xlabel(r"Process shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="lower left", fontsize=7.6)
panel_label(ax1, "(a)", "Process shear-rate windows")

# Panel (b): (De, Wi) operating space (water at De=1e-13 omitted so viscoelastic quadrants are well resolved)
ax2.axvspan(1.0, 6.5e3, color=COLORS["ice"], alpha=0.50)
ax2.axhline(1.0, color=COLORS["muted"], ls=":", lw=1.0)
ax2.axvline(1.0, color=COLORS["muted"], ls=":", lw=1.0)
case_colors = palette(4)
short_labels = [
    ("long pipe", (8, -2), "left"),
    ("SAOS probe", (8, -3), "left"),
    ("extrusion die", (8, 2), "left"),
    ("putty impact", (-8, -11), "right"),
]
for (_, _, _, _), de_v, wi_v, col, (slbl, off, hal) in zip(
    de_wi_cases[1:], de_vals[1:], wi_vals[1:], case_colors, short_labels
):
    ax2.loglog(de_v, wi_v, "o", color=col, mfc="white", mew=1.5, ms=6.2)
    ax2.annotate(
        slbl, xy=(de_v, wi_v), xytext=off, textcoords="offset points",
        ha=hal, va="center", fontsize=7.8, color=col
    )

ax2.text(1.4e-2, 2.5e-2, "Viscous\nliquid", fontsize=7.8, color=COLORS["muted"])
ax2.text(3.0e0, 2.5e-2, "Linear\nelastic", fontsize=7.8, color=COLORS["indigo"])
ax2.text(1.4e-2, 1.8e3, "Steady\nnonlinear", fontsize=7.8, color=COLORS["cobalt"])
ax2.text(3.0e0, 5.2e3, "Elastic\ntransient", fontsize=7.8, color=COLORS["carmine"])
ax2.set_xlim(3.0e-3, 6.5e3)
ax2.set_ylim(1.0e-2, 2.0e4)
ax2.set_xlabel(r"Deborah number $De = \lambda / t_{\mathrm{obs}}$ ($-$)")
ax2.set_ylabel(r"Weissenberg number $Wi = \lambda \dot{\gamma}$ ($-$)")
panel_label(ax2, "(b)", "Pipkin De-Wi operating space")

show_figure(fig, "ch01_fig1_process_windows")"""
    ),
    md(
        r"""
### How to Read Figure 1.1
- **Panel (a) — Process shear-rate windows (Tier 1 exact constitutive evaluation):** Comparing the solid cobalt xanthan curve against the horizontal dashed glycerol reference $(\mu = 1.4\ \mathrm{Pa\cdot s})$ explains why shear-thinning polymers are indispensable formulation additives. Below $\dot\gamma = 1\ \mathrm{s^{-1}}$ — `settling` at $0.01\ \mathrm{s^{-1}}$ and `coating sag` at $0.50\ \mathrm{s^{-1}}$ — $0.5\ \mathrm{wt\%}$ xanthan is $6\times$ to $25\times$ *more viscous* than pure glycerol — with $\eta = 34.8$ and $9.0\ \mathrm{Pa\cdot s}$ — arresting particle sedimentation and vertical-wall drainage. Above $\dot\gamma = 10\ \mathrm{s^{-1}}$, the curves cross: during `impeller mixing` — with $22\ \mathrm{s^{-1}}$, $\eta = 0.53\ \mathrm{Pa\cdot s}$ — `pipe pumping` — with $420\ \mathrm{s^{-1}}$ including the $1.75\times$ Rabinowitsch wall factor, $\eta = 0.059\ \mathrm{Pa\cdot s}$ — and `airless spraying` (with $10^{5}\ \mathrm{s^{-1}}$, $\eta = 3.7\ \mathrm{mPa\cdot s}$, barely $3.7\times$ water), xanthan thins by over $9{,}300$-fold so pumps and atomizers consume minimal energy. A single QC point measured near the crossover — with $\dot\gamma \approx 6\ \mathrm{s^{-1}}$, where both fluids read $1.4\ \mathrm{Pa\cdot s}$ — would falsely judge xanthan and glycerol identical.
- **Panel (b) — Pipkin** $De$**-**$Wi$ **operating space (Tier 1 dimensionless regime classification):** Dotted reference lines at $De = 1$ and $Wi = 1$ divide rheological response into four distinct quadrants (with the transient elastic domain $De > 1$ shaded ice-blue). Notice the two off-diagonal quadrants that cannot exist if $De$ and $Wi$ are conflated into a single number: `long pipe` (with $De = 0.01$, $Wi = 60$, upper-left quadrant) has fully forgotten pump entry transients yet operates deep in nonlinear shear thinning, whereas `SAOS probe` (with $De = 40$, $Wi = 0.40$, lower-right quadrant) deforms an unrelaxed elastic network fast enough to measure solid-like storage modulus $G'$ while keeping strain amplitude $\gamma_0 = 0.01$ small enough to preserve strict linearity. By contrast, `extrusion die` — with $De = 12.5$, $Wi = 2000$ — and `putty impact` — with $De = 1000$, $Wi = 500$ — sit in the upper-right `Elastic transient` quadrant where finite-strain viscoelastic models (Chapters 10 and 14) are mandatory.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Industrial Limiting Cases
- **Picosecond molecular limit** $(\lambda \to 0)$: For water and low-molar-mass solvents $(\lambda \sim 10^{-12}\ \mathrm{s})$, even ultrasonic atomization at $10^{6}\ \mathrm{s^{-1}}$ yields $Wi \sim 10^{-6} \ll 1$ and $De \ll 1$. All non-Newtonian memory and normal-stress effects vanish, reducing rheology strictly to a scalar viscosity $\mu(T, P)$.
- **Plug-flow wall boundary-layer limit** (with $n \to 0$ in Eq. 1.4): As shear thinning intensifies $(n \to 0)$, the Rabinowitsch factor $(3n + 1)/(4n) \sim 1/(4n)$ grows without bound. The pipe core translates almost as a rigid solid plug while all velocity drop concentrates inside a thin, low-viscosity lubricating layer adjacent to the pipe wall. Using nominal $8V/D$ instead of Eq. (1.4) underestimates wall shear rate and overestimates effective wall viscosity.

### Key Takeaways for Industrial Practice
- **Match laboratory protocols to plant shear rates:** Before stepping up to a rheometer, bracket $\dot\gamma_{\mathrm{proc}} \sim U / \ell$ for every critical step (storage, levelling, mixing, pumping, coating/spraying) so the laboratory test window spans the actual failure modes.
- **Apply the Rabinowitsch wall factor** $(3n + 1)/(4n)$ **in internal flows:** Shear thinning steepens wall gradients in pipes, tubing, and extrusion dies relative to the Newtonian $8V / D$ formula.
- **Separate time-history memory (**$De = \lambda / t_{\mathrm{obs}}$**) from rate nonlinearity (**$Wi = \lambda\dot\gamma$**):** Steady rotational viscometry measures high-$Wi$, zero-$De$ properties; applying steady flow curves directly to short dies or contractions fails whenever $De \gtrsim 1$.
- **Trim parallel-plate samples accurately at the rim:** Because parallel-plate torque weights outer radii as $r^3$ to $r^4$ per unit ring width, rim loading errors dominate instrument uncertainty.

<details>
<summary><b>Self-Check Question 1:</b> Two architectural latex paints have identical viscosity $(0.12\ \mathrm{Pa\cdot s})$ at $\dot\gamma = 10^{4}\ \mathrm{s^{-1}}$ (brush and roller application), so painters report identical brush drag. Paint A has $\eta(0.1\ \mathrm{s^{-1}}) = 2.0\ \mathrm{Pa\cdot s}$, whereas Paint B has $\eta(0.1\ \mathrm{s^{-1}}) = 45\ \mathrm{Pa\cdot s}$. How will their vertical-wall sag behavior differ immediately after brushing stops?</summary>

The instant the brush leaves a vertical wall, a wet paint film of thickness $h = 150\ \mathrm{\mu m}$ and density $\rho = 1300\ \mathrm{kg\cdot m^{-3}}$ experiences gravitational wall shear stress $\tau_w = \rho g h = 1300 \times 9.81 \times 1.5 \times 10^{-4} \approx 1.91\ \mathrm{Pa}$. In Paint A $(\eta \approx 2.0\ \mathrm{Pa\cdot s})$, that gravitational stress drives a wall shear rate $\dot\gamma_w = 1.91 / 2.0 \approx 0.96\ \mathrm{s^{-1}}$ and mean downward sag speed $v_{\mathrm{sag}} = \tau_w h / (3\eta) \approx 48\ \mathrm{\mu m\cdot s^{-1}}$ (with $\approx 17\ \mathrm{mm}$ of curtain sag within six minutes before drying). In Paint B $(\eta \approx 45\ \mathrm{Pa\cdot s})$, $\dot\gamma_w \approx 0.042\ \mathrm{s^{-1}}$ and sag velocity drops more than twentyfold to $< 0.8\ \mathrm{mm}$ over six minutes, holding a clean film thickness while surface tension levels fine brush ridges (analyzed further with thixotropic recovery kinetics in Chapter 06).
</details>

<details>
<summary><b>Self-Check Question 2:</b> Why is it physically incorrect to report $De = \lambda\dot\gamma$ for a steady-shear viscosity point recorded after waiting $60\ \mathrm{s}$ per step on a rotational rheometer when $\lambda = 2\ \mathrm{s}$ and $\dot\gamma = 25\ \mathrm{s^{-1}}$?</summary>

At a step dwell time of $t_{\mathrm{obs}} = 60\ \mathrm{s}$ with $\lambda = 2\ \mathrm{s}$, start-up transients have decayed by $\exp(-t_{\mathrm{obs}}/\lambda) = \exp(-30) \approx 10^{-13}$: the flow is Eulerian and Lagrangian steady for every simple-shear streamline, giving $De = \lambda / t_{\mathrm{obs}} = 2 / 60 = 0.033 \ll 1$. Meanwhile, the dimensionless rate product is the **Weissenberg number** $Wi = \lambda\dot\gamma = 2 \times 25 = 50 \gg 1$, quantifying strong steady chain alignment and normal stress $N_1$ (Dealy, 2010). Calling $\lambda\dot\gamma$ "the Deborah number" obscures why the same fluid at the same $\dot\gamma_w = 25\ \mathrm{s^{-1}}$ behaves completely differently inside a $0.05\ \mathrm{s}$ orifice (with $De = 40$, unrelaxed entry stretch) versus a $60\ \mathrm{s}$ pipe (with $De = 0.033$, fully developed viscometric flow).
</details>

<details>
<summary><b>Self-Check Question 3:</b> During an oscillatory amplitude/frequency test $\gamma(t) = \gamma_0 \sin(\omega t)$ on a polymer gel with $\lambda = 4.0\ \mathrm{s}$ at angular frequency $\omega = 10\ \mathrm{rad\cdot s^{-1}}$ and strain amplitude $\gamma_0 = 0.005$ $(0.5\%)$, compute $De$ and $Wi$ and identify which Pipkin quadrant the test occupies.</summary>

In sinusoidal shear, the characteristic time scale of deformation reversal is $t_{\mathrm{obs}} = 1/\omega = 0.10\ \mathrm{s}$, giving Deborah number $De = \lambda\omega = 4.0 \times 10 = 40 \gg 1$. The shear rate is $\dot\gamma(t) = \gamma_0 \omega \cos(\omega t)$ with peak magnitude $\dot\gamma_{\mathrm{max}} = \gamma_0 \omega = 0.005 \times 10 = 0.050\ \mathrm{s^{-1}}$, giving Weissenberg number $Wi = \lambda\dot\gamma_{\mathrm{max}} = \gamma_0 De = 4.0 \times 0.050 = 0.20 < 1$. Thus $(De, Wi) = (40, 0.20)$ sits cleanly in the **lower-right linear-elastic (SAOS) quadrant**: the gel network does not have time to relax during a $0.10\ \mathrm{s}$ oscillation radian $(G' \gg G'')$, yet the $0.5\%$ strain never stretches network strands into nonlinear distortion.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify]** **Rabinowitsch Pipe Wall Shear Rate Amplification:** Water $(n = 1.0)$ and two shear-thinning polymer solutions (with $n = 0.50$ and $n = 0.25$ flow indices) are pumped at mean velocity $V = 2.0\ \mathrm{m\cdot s^{-1}}$ through a sanitary transfer line of inner diameter $D = 50\ \mathrm{mm}$. Derive the power-law axial velocity profile $u_z(r) = V \frac{3n + 1}{n + 1}\bigl[1 - (r/R)^{(n+1)/n}\bigr]$, verify by numerical quadrature (`scipy.integrate.quad`) that $\frac{2}{R^2}\int_0^R u_z(r)\ r\ dr = V$ and $-du_z/dr\rvert_{r=R}$ equals Eq. (1.4), and quantify the percentage underestimate in wall shear rate if $8V/D$ is used naively.
2. **[Diagnose]** **Die-Land Scaling Audit** for $De$ and $Wi$ in Extrusion: A molten polymer with dominant relaxation time $\lambda = 0.45\ \mathrm{s}$ and high-rate power-law index $n = 0.35$ is extruded at mean speed $V = 0.40\ \mathrm{m\cdot s^{-1}}$ through a cylindrical die of diameter $D = 1.2\ \mathrm{mm}$ and land length $L = 18\ \mathrm{mm}$. Compute the true wall shear rate $\dot\gamma_w$, $Wi$, residence time $t_{\mathrm{res}} = L / V$, and $De$. Determine the minimum land-to-diameter ratio $L/D$ required at the same throughput to allow elastic memory to relax below $De \le 0.20$, and explain why $Wi$ remains unchanged by lengthening the die.
3. **[Extend — Implement It Yourself]** **Parallel-Plate Radial Stress Contribution & Rim-Trim Error Simulator:** Write a function `parallel_plate_torque(model_name, params, omega, R, h)` that computes shaft torque by integrating Eq. (1.6) for any constitutive model in `engrheo.models`. Use it to compare a Newtonian fluid $(\mu = 10\ \mathrm{Pa\cdot s})$ against the Chapter 00 Carreau xanthan fluid at rim shear rate $\dot\gamma_R = 100\ \mathrm{s^{-1}}$ (using $R = 25\ \mathrm{mm}$ and $h = 1.0\ \mathrm{mm}$ geometry), and compute the fractional torque loss when sample underfilling leaves the outer $5\%$ of the plate radius $(0.95R < r \le R)$ dry.
"""
    ),
]
