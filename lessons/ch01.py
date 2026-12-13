"""Chapter 01: What Rheology Measures: Process Rates, De, and Wi."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(1)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Specification sheets for industrial fluids—architectural coatings, food hydrocolloids, personal-care emulsions, drilling muds, and polymer melts—frequently quote a single number labeled "viscosity." Yet a formulation that passes a single-point quality-control check can fail on the plant floor by settling in storage tanks, sagging on vertical walls, overloading transfer pumps, or swelling unpredictably out of an extrusion die.

Two physical realities explain why a single scalar viscosity is insufficient for engineering design:
1. **Process shear-rate breadth:** Unit operations on a single product span six to eight decades of shear rate $\dot\gamma$, across which structured fluids thin or thicken by factors of $10^3$ to $10^5$.
2. **Material memory and time scales:** Structured fluids store elastic energy over a characteristic relaxation time $\lambda$. Whether a material responds like a Newtonian liquid, an elastic solid, or a nonlinear viscoelastic fluid depends on two distinct dimensionless groups—the **Deborah number** $De$ and the **Weissenberg number** $Wi$.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate simple-shear kinematics and stress $(\dot\gamma,\ \tau,\ \eta)$, estimate characteristic shear rates across industrial unit operations, and distinguish the Deborah number $De = \lambda / t_{\mathrm{obs}}$ from the Weissenberg number $Wi = \lambda\dot\gamma$ following Dealy (2010).
- **Algorithmic & Practical:** Compute radial torque integrals across uniform-rate (cone-plate) and non-uniform-rate (parallel-plate) rotational fixtures via numerical quadrature, and map multi-operation process windows onto constitutive viscosity curves.
- **Verification:** Verify quadrature-computed rotational torques and power-law pipe wall shear rates against exact analytical closed-form solutions (**Tier 1 verification**).
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Simple-Shear Kinematics and Stress Tensor Components

Consider a planar fluid layer of thickness $h$ confined between a stationary lower wall $(y = 0)$ and an upper plate $(y = h)$ translating at steady speed $V$ along the $x$-axis. In laminar simple shear, the velocity field is $\mathbf{u} = (\dot\gamma y, 0, 0)$ with uniform shear rate:

$$\dot\gamma = \frac{\partial u_x}{\partial y} = \frac{V}{h} \tag{1.1}$$

Driving the upper plate of wetted area $A$ at constant velocity requires tangential force $F$, defining the shear stress $\tau = \tau_{yx} = F / A$ (measured in $\mathrm{Pa} = \mathrm{N\cdot m^{-2}}$ units) and the apparent steady-shear viscosity:

$$\eta(\dot\gamma) = \frac{\tau(\dot\gamma)}{\dot\gamma} \tag{1.2}$$

For an incompressible **Newtonian fluid** (water, simple solvents, low-molar-mass mineral oils), $\eta(\dot\gamma) = \mu$ is independent of $\dot\gamma$ at fixed temperature and pressure. For structured fluids (polymer solutions, melts, colloidal suspensions, emulsions), $\eta(\dot\gamma)$ varies strongly with $\dot\gamma$ because flow reorganizes the internal microstructure.

### 2.2 Characteristic Process Shear Rates

Before programming a rheometer protocol, a process engineer estimates the characteristic shear rate $\dot\gamma_{\mathrm{proc}} \sim U / \ell$ of every unit operation the fluid must survive:
- **Gravitational sedimentation** of a particle of diameter $d$ settling at speed $v_s$: $\dot\gamma \sim v_s / d$, spanning $10^{-4}$ to $10^{-2}\ \mathrm{s^{-1}}$.
- **Sagging and levelling** of a wet coating film of thickness $h$ on a substrate of inclination $\alpha$: $\tau_{\mathrm{wall}} = \rho g h \sin\alpha$, typically producing $\dot\gamma \sim 10^{-2}$ to $1\ \mathrm{s^{-1}}$.
- **Agitated mixing vessels** running an impeller at rotational speed $N$ in $\mathrm{rev\cdot s^{-1}}$: Metzner & Otto (1957) established the effective tank shear rate $\dot\gamma_{\mathrm{eff}} \approx k_s N$, with $k_s \approx 10$-$13$ for standard turbines.
- **Circular pipe or die land** of diameter $D = 2R$ carrying mean velocity $V$: for a Newtonian parabola, the wall shear rate is $\dot\gamma_{w,\mathrm{N}} = 8V / D$; for a power-law fluid $(\tau = K\dot\gamma^n)$, flatter plug-like core flow steepens the wall velocity gradient by the Rabinowitsch factor:

$$\dot\gamma_w = \frac{3n + 1}{4n}\ \frac{8V}{D} \tag{1.3}$$

- **Blade coating, spraying, and high-speed lubrication** across micron-scale gaps: $\dot\gamma = U / h \sim 10^{4}$ to $10^{6}\ \mathrm{s^{-1}}$.

### 2.3 Deborah Number $De$ versus Weissenberg Number $Wi$

Following Reiner (1964) and Dealy (2010), two distinct dimensionless groups govern viscoelasticity when a material possesses a dominant relaxation time $\lambda$:

$$De = \frac{\lambda}{t_{\mathrm{obs}}}, \qquad Wi = \lambda\dot\gamma \tag{1.4}$$

Here $t_{\mathrm{obs}}$ is the characteristic **residence time or transient deformation period** of the process (for example, $t_{\mathrm{obs}} = L / V$ for transit through a die of length $L$, or $t_{\mathrm{obs}} = 1/\omega$ in oscillatory shear at angular frequency $\omega$ rad/s), whereas $\dot\gamma$ is the local **deformation rate** stretching the microstructure:
- **Steady viscometric shear** in a rotational rheometer after waiting $t_{\mathrm{obs}} \gg \lambda$: $De \to 0$ (time-steady kinematics), yet $Wi = \lambda\dot\gamma$ can be arbitrarily large (where $Wi \gtrsim 1$ produces normal-stress differences $N_1$ and shear thinning).
- **Small-amplitude high-frequency vibration** $(\gamma_0 \ll 1,\ \omega\lambda \gg 1)$: $De = \lambda\omega \gg 1$ (elastic solid response), while the maximum rate $Wi = \lambda\gamma_0\omega$ remains small enough that the response stays strictly linear.
- **Short extrusion dies or contractions** (where $L \sim D$ at high throughput): both $De = \lambda V / L \gtrsim 1$ and $Wi = \lambda\dot\gamma_w \gg 1$, triggering unrelaxed elastic memory and pronounced extrudate die swell.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Defining Relation |
| :--- | :--- | :--- | :--- |
| $V, h, D$ | Characteristic speed, film gap, pipe diameter | $\mathrm{m\cdot s^{-1}}$, $\mathrm{m}$, $\mathrm{m}$ | Geometric dimensions |
| $\dot\gamma, \dot\gamma_w$ | Shear rate and pipe wall shear rate | $\mathrm{s^{-1}}$ | $\dot\gamma = V/h$; Eq. (1.3) |
| $\tau, \eta$ | Shear stress and apparent shear viscosity | $\mathrm{Pa}$, $\mathrm{Pa\cdot s}$ | $\eta = \tau / \dot\gamma$ |
| $\lambda$ | Longest or characteristic material relaxation time | $\mathrm{s}$ | Constitutive time scale |
| $t_{\mathrm{obs}}$ | Process residence, transit, or observation time | $\mathrm{s}$ | $L/V$ or $1/\omega$ |
| $De$ | Deborah number (transient memory ratio) | $-$ | $\lambda / t_{\mathrm{obs}}$ |
| $Wi$ | Weissenberg number (nonlinear stretching intensity) | $-$ | $\lambda\dot\gamma$ |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### 3.1 Radial Torque Quadrature Across Rotational Geometries

To connect local constitutive laws $\tau(\dot\gamma)$ to macroscopic shaft torque $M$, we integrate differential torque contributions across the wetted disk radius $r \in [0, R]$:

$$M = \int_0^R \tau\bigl(\dot\gamma(r)\bigr)\ 2\pi r^2\ dr \tag{1.5}$$

For a cone-and-plate fixture $(\dot\gamma(r) = \Omega / \beta)$, $\tau$ is independent of $r$, giving $M_{\mathrm{CP}} = \frac{2}{3}\pi R^3 \tau(\Omega/\beta)$ for *any* fluid. For parallel plates of gap $h$, however, $\dot\gamma(r) = \Omega r / h$ varies from $0$ at the centerline to $\dot\gamma_R = \Omega R / h$ at the rim. Substituting a power-law fluid $\tau = K\dot\gamma^n$ into Eq. (1.5) yields:

$$M_{\mathrm{PP}} = 2\pi K \left(\frac{\Omega}{h}\right)^n \int_0^R r^{n+2}\ dr = \frac{2\pi R^3}{n + 3}\ K\dot\gamma_R^n \tag{1.6}$$

Notice that when $n = 1$ (Newtonian), the denominator is $n + 3 = 4$, giving $M_{\mathrm{PP,N}} = \frac{\pi}{2} R^3 \mu \dot\gamma_R = \frac{\pi R^4 \mu \Omega}{2h}$. Below, we evaluate Eq. (1.5) numerically using Gauss-Kronrod quadrature (`scipy.integrate.quad`) for both Newtonian and Carreau fluids and verify exact agreement against Eq. (1.6) and signed constitutive parity $\tau(-\dot\gamma) = -\tau(\dot\gamma)$.

> **Numerical & Experimental Watch-Outs:**
> - **Rim-dominated torque weighting** via $r^2\ dr$: In parallel plates, the outer $20\%$ of the radius $(0.8R \le r \le R)$ generates $1 - 0.8^4 = 59\%$ of the Newtonian torque. Even minor underfilling, overfilling, or solvent evaporation at the rim corrupts $M$ by $10$-$20\%$ because torque scales as $R^3$ to $R^4$.
> - **Do not conflate** $De$ and $Wi$ **in steady pipe or rotational flows:** In a long pipeline $(L/D = 5000)$, residence time $t_{\mathrm{obs}} = L/V$ is hundreds of seconds $(De \ll 1)$, yet wall $Wi = \lambda\dot\gamma_w$ can still exceed $10$, driving strong shear thinning and normal stresses.
"""
    ),
    setup_cell(["from scipy import integrate", "from engrheo import models"]),
    code(
        r"""# 1. Tier 1 Verification: Radial torque quadrature (Eq. 1.5) vs exact closed forms (Eq. 1.6)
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

Let us map seven representative industrial operations onto the constitutive viscosity curve of our $0.5\ \mathrm{wt\%}$ xanthan gum formulation — with $\eta_0 = 35\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$, $\lambda = 12\ \mathrm{s}$, and $n = 0.25$ — alongside a Newtonian glycerol reference (with $\mu = 1.4\ \mathrm{Pa\cdot s}$ at $20^{\circ}\mathrm{C}$ temperature), and then classify five benchmark engineering processes in the two-dimensional $(De, Wi)$ Pipkin-Dealy operating space.
"""
    ),
    code(
        r"""# Industrial unit operations and characteristic shear rates (1/s)
operations = [
    ("Sedimentation (100 um particle)", 1.0e-6 / 100.0e-6),
    ("Wall-coating sag / drainage", 1.0e-2 / 1.0e-3),
    ("Impeller mixing (k_s=11, 2 rev/s)", 11.0 * 2.0),
    ("Bottle pouring (1 m/s, 5 mm neck)", 1.0 / 5.0e-3),
    ("Pipe transfer (8V/D, 1.5 m/s, 50 mm)", 8.0 * 1.5 / 0.05),
    ("Brush / roll application (1 m/s, 0.1 mm)", 1.0 / 1.0e-4),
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

# Five benchmark regimes in (De, Wi) space
# (label, lambda [s], t_obs [s], shear_rate [1/s])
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
rate_grid = np.logspace(-3, 5.5, 400)
eta_xanthan_grid = models.viscosity("carreau", rate_grid, 35.0, 0.002, 12.0, 0.25)
eta_glycerol_grid = models.viscosity("newtonian", rate_grid, 1.4)

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.1)
ax1.loglog(rate_grid, eta_xanthan_grid, "-", color=COLORS["cobalt"], lw=1.7, label="0.5 wt% xanthan (Carreau)")
ax1.loglog(rate_grid, eta_glycerol_grid, "--", color=COLORS["muted"], lw=1.3, label="glycerol (Newtonian)")
ax1.loglog(
    op_rates, op_eta_xanthan, "o", color=COLORS["crimson"], mfc="white", mew=1.4, ms=5.5,
    label="unit-operation points"
)
for idx_lbl, txt, xy_off in (
    (0, "settling", (6, -11)),
    (2, "mixing", (6, 4)),
    (4, "pumping", (6, 4)),
    (6, "spraying", (-38, 8)),
):
    ax1.annotate(
        txt,
        xy=(op_rates[idx_lbl], op_eta_xanthan[idx_lbl]),
        xytext=xy_off,
        textcoords="offset points",
        fontsize=8.0,
        color=COLORS["ink"],
    )
ax1.set_ylim(1.5e-3, 1.4e2)
ax1.set_xlabel(r"Process shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="lower left", fontsize=7.8)
panel_label(ax1, "(a)")

# Panel (b): (De, Wi) operating space (exclude water at 1e-13 so polymer/putty regimes are well resolved)
ax2.axvspan(1.0, 1.0e4, color=COLORS["ice"], alpha=0.55)
ax2.axhline(1.0, color=COLORS["muted"], ls=":", lw=1.0)
ax2.axvline(1.0, color=COLORS["muted"], ls=":", lw=1.0)
case_colors = palette(4)
short_labels = ["long pipe", "SAOS probe", "extrusion die", "putty impact"]
offsets = [(6, -10), (-42, 7), (-50, -12), (-54, -12)]
for (lbl, _, _, _), de_v, wi_v, col, slbl, off in zip(
    de_wi_cases[1:], de_vals[1:], wi_vals[1:], case_colors, short_labels, offsets
):
    ax2.loglog(de_v, wi_v, "o", color=col, mfc="white", mew=1.5, ms=6.5)
    ax2.annotate(slbl, xy=(de_v, wi_v), xytext=off, textcoords="offset points", fontsize=8.0, color=col)

ax2.text(2.5e-2, 2.5e-2, "Viscous\nliquid", fontsize=8.0, color=COLORS["muted"])
ax2.text(1.8e2, 2.5e-2, "Linear\nelastic", fontsize=8.0, color=COLORS["indigo"])
ax2.text(2.0e-2, 2.5e2, "Steady\nnonlinear", fontsize=8.0, color=COLORS["cobalt"])
ax2.text(1.5e2, 1.8e3, "Elastic\ntransient", fontsize=8.0, color=COLORS["carmine"])
ax2.set_xlim(3.0e-3, 3.0e3)
ax2.set_ylim(1.0e-2, 1.0e4)
ax2.set_xlabel(r"Deborah number $De = \lambda / t_{\mathrm{obs}}$ ($-$)")
ax2.set_ylabel(r"Weissenberg number $Wi = \lambda \dot{\gamma}$ ($-$)")
panel_label(ax2, "(b)")

show_figure(fig, "ch01_fig1_process_windows")"""
    ),
    md(
        r"""
### How to Read Figure 1.1
- **Panel (a) — Unit-operation viscosity window (Tier 1 exact constitutive evaluation):** The solid cobalt curve evaluates the exact Carreau model across eight decades of shear rate, contrasted against Newtonian glycerol (dashed gray line). Open crimson markers locate specific plant unit operations: xanthan gum presents $\eta = 35.0\ \mathrm{Pa\cdot s}$ to a settling particle $(\dot\gamma = 10^{-2}\ \mathrm{s^{-1}})$ yet drops to $\eta = 0.10\ \mathrm{Pa\cdot s}$ during pipe transfer $(\dot\gamma = 240\ \mathrm{s^{-1}})$ and $3.7\ \mathrm{mPa\cdot s}$ during spray atomization $(\dot\gamma = 10^{5}\ \mathrm{s^{-1}})$.
- **Panel (b) — Pipkin-Dealy regime map (Tier 1 dimensionless scaling)** in $(De, Wi)$ coordinates: Dotted lines at $De = 1$ and $Wi = 1$ partition flow regimes into four quadrants. Notice that steady flow in a long pipeline sits in the upper-left quadrant (where $De = 0.01 \ll 1$ and $Wi = 60 \gg 1$: time-steady nonlinear shear), whereas a high-frequency small-strain oscillatory probe sits in the lower-right quadrant (where $De = 40 \gg 1$ and $Wi = 0.4 < 1$: linear viscoelastic solid response).
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Industrial Limiting Cases
- **Newtonian limit** $(\lambda \to 0)$: Both $De \to 0$ and $Wi \to 0$ for all macroscopic process rates and residence times (for liquid water, $\lambda \sim 10^{-12}\ \mathrm{s}$ at room temperature). A single temperature-dependent viscosity $\mu(T)$ completely characterizes laminar momentum transport.
- **Extreme shear-thinning wall concentration** as $n \to 0$ in Eq. (1.3): As the power-law exponent $n$ decreases toward zero, the Rabinowitsch factor $(3n + 1)/(4n)$ diverges as $1/(4n)$: the core of a pipe translates nearly as a rigid plug while intense shear concentrates in a thin lubricating boundary layer along the pipe wall. Using the Newtonian nominal shear rate $8V/D$ instead of Eq. (1.3) underpredicts the true wall shear rate and overpredicts apparent viscosity.

<details>
<summary><b>Self-Check Question 1:</b> Two paint formulations have identical viscosity at $\dot\gamma = 10^{4}\ \mathrm{s^{-1}}$ (brush application), so both feel equally easy to brush. Formulation A has $\eta(0.05\ \mathrm{s^{-1}}) = 2\ \mathrm{Pa\cdot s}$, whereas Formulation B has $\eta(0.05\ \mathrm{s^{-1}}) = 45\ \mathrm{Pa\cdot s}$. How will their finish quality and vertical-wall behavior differ right after brushing stops?</summary>

Once the brush leaves the wall, gravity imposes a low shear stress $\tau_w = \rho g h \approx 1$-$3\ \mathrm{Pa}$ on a $100$-$250\ \mathrm{\mu m}$ wet film, corresponding to $\dot\gamma \sim 0.02$-$0.5\ \mathrm{s^{-1}}$. Formulation A $(\eta = 2\ \mathrm{Pa\cdot s})$ levels brush marks rapidly via surface tension, but sag velocity scales as $v_{\mathrm{sag}} \propto \rho g h^2 / \eta$, so it will curtain and sag down a vertical wall. Formulation B $(\eta = 45\ \mathrm{Pa\cdot s})$ resists sagging more than twentyfold better, though excessive low-rate viscosity can freeze brush marks if recovery occurs faster than levelling (explored quantitatively in Chapter 06).
</details>

<details>
<summary><b>Self-Check Question 2:</b> Why is it imprecise to define the Deborah number as $\lambda\dot\gamma$ in steady simple shear?</summary>

In steady simple shear maintained for a duration $t_{\mathrm{exp}} \gg \lambda$, the kinematics of every fluid element are stationary in time: the observation time scale is $t_{\mathrm{exp}} \to \infty$, so $De = \lambda / t_{\mathrm{exp}} \to 0$. The product $\lambda\dot\gamma$ measures the steady balance between flow-induced chain stretching and thermal relaxation—which is the **Weissenberg number** $Wi$ (Dealy, 2010). Keeping $De$ and $Wi$ distinct prevents confusion when analyzing entry flows, short dies, and oscillatory rheometry where transient residence time and deformation rate vary independently.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify]** **Rabinowitsch Pipe Wall Shear Rate Amplification:** Water $(n = 1.0)$ and two shear-thinning polymer solutions (with $n = 0.50$ and $n = 0.25$ flow indices) are pumped at mean velocity $V = 2.0\ \mathrm{m\cdot s^{-1}}$ through a sanitary transfer line of inner diameter $D = 50\ \mathrm{mm}$. Derive the power-law axial velocity profile $u_z(r) = V \frac{3n + 1}{n + 1}\bigl[1 - (r/R)^{(n+1)/n}\bigr]$, verify by numerical quadrature (`scipy.integrate.quad`) that $\frac{2}{R^2}\int_0^R u_z(r)\ r\ dr = V$ and $-du_z/dr\rvert_{r=R}$ equals Eq. (1.3), and quantify the percentage underestimate in wall shear rate if $8V/D$ is used naively.
2. **[Diagnose]** **Die-Land Scaling Audit** for $De$ and $Wi$ in Extrusion: A molten polymer with dominant relaxation time $\lambda = 0.45\ \mathrm{s}$ and high-rate power-law index $n = 0.35$ is extruded at mean speed $V = 0.40\ \mathrm{m\cdot s^{-1}}$ through a cylindrical die of diameter $D = 1.2\ \mathrm{mm}$ and land length $L = 18\ \mathrm{mm}$. Compute the true wall shear rate $\dot\gamma_w$, $Wi$, residence time $t_{\mathrm{res}} = L / V$, and $De$. Determine the minimum land-to-diameter ratio $L/D$ required at the same throughput to allow elastic memory to relax below $De \le 0.20$, and explain why $Wi$ remains unchanged by lengthening the die.
3. **[Extend — Implement It Yourself]** **Parallel-Plate Radial Stress Contribution & Rim-Trim Error Simulator:** Write a function `parallel_plate_torque(model_name, params, omega, R, h)` that computes shaft torque by integrating Eq. (1.5) for any constitutive model in `engrheo.models`. Use it to compare a Newtonian fluid $(\mu = 10\ \mathrm{Pa\cdot s})$ against the Chapter 00 Carreau xanthan fluid at rim shear rate $\dot\gamma_R = 100\ \mathrm{s^{-1}}$ (using $R = 25\ \mathrm{mm}$ and $h = 1.0\ \mathrm{mm}$ geometry), and compute the fractional torque loss when sample underfilling leaves the outer $5\%$ of the plate radius $(0.95R < r \le R)$ dry.
"""
    ),
]
