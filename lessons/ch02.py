"""Chapter 02: Rheometers, Measurable Windows, and Experimental Artifacts."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(2)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Every commercial rheometer exports tidy spreadsheet columns labeled "Shear Rate $(1/\mathrm{s})$," "Shear Stress $(\mathrm{Pa})$," and "Viscosity $(\mathrm{Pa\cdot s})$." To an engineer accustomed to direct thermocouples or pressure gauges, it is tempting to treat those exported numbers as direct physical measurements. In reality, *no rheometer measures stress or strain rate directly*. Rotational instruments record shaft torque $M$ and shaft angular velocity $\Omega$; high-pressure capillary instruments record barrel pressure drop $\Delta P$ and piston volumetric flow rate $Q$. Inside the instrument firmware, raw mechanical signals are converted into $(\tau, \dot\gamma)$ using idealized viscometric equations derived for a **homogeneous Newtonian liquid** obeying strict no-slip boundary conditions, zero entrance pressure loss, and purely laminar one-dimensional shear.

When an industrial engineer tests a real formulated product — a mineral-filled thermoplastic melt, a silica-thickened toothpaste, a bentonite drilling mud, a coarse ceramic slurry, or a low-viscosity aqueous coating — at least one of those firmware assumptions routinely breaks down:
1. **Non-uniform shear kinematics across the fixture gap:** In parallel plates, shear rate grows from zero at the centerline to $\dot\gamma_R$ at the rim; in concentric cylinders, shear stress decays radially as $1/r^2$; in capillary dies, velocity profiles flatten into shear-thinning plugs. Applying default Newtonian geometry factors to a strongly shear-thinning fluid introduces $15\%$ to $40\%$ systematic stress or rate bias even when the experiment itself is flawless.
2. **Instrument window boundaries (transducer floors and fluid inertia):** Below a minimum torque $M_{\mathrm{min}}$, data reflect bearing noise rather than material stress; above a critical gap Reynolds or Taylor number, centrifugal inertia drives secondary vortices that transport extra momentum across the gap and masquerade as shear thickening.
3. **Entrance losses and boundary wall slip:** Short capillary dies add large extensional entrance pressure drops $(\Delta P_{\mathrm{ends}})$ in series with wall shear, inflating apparent melt viscosity by $50\%$ to $100\%$. Smooth metallic plates allow concentrated suspensions and emulsions to slide over a micron-thin depleted solvent layer, creating a false sub-yield flow tail that conceals the true bulk yield stress.

An experienced rheometry engineer builds reliable datasets around two disciplines: (i) **proactive fixture and measurable-window design** (matching gap $h \ge 10 d_{\mathrm{max}}$ to particle size and mapping torque and inertia boundaries *before* trusting data; Ewoldt, Johnston & Caretta, 2015), and (ii) **exact non-Newtonian kinematic and boundary inversions** — Soskey–Winter (1984) for parallel plates, Krieger–Elrod (1953, 1968) for concentric cylinders, Bagley (1957) paired with Weissenberg–Rabinowitsch (Rabinowitsch, 1929) for capillary dies, and multi-gap Mooney (1931) differencing for wall slip.

In this chapter we combine **Tier 1 exact analytical and quadrature verifications** with two **Tier 2 — Synthetic Teaching Datasets**: `polymer_melt_capillary.csv` (four-die capillary extrusion of a Carreau polymer melt with entrance pressure losses and $1\%$ pressure scatter) and `toothpaste_plates_slip.csv` (three-gap smooth parallel-plate sweeps of a Herschel–Bulkley paste undergoing Navier wall slip with $2\%$ rate scatter).

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Select an appropriate rheometer fixture for a target industrial formulation, derive the rotational measurable window (low-torque floor, high-torque ceiling, and secondary-flow inertia boundary), and derive exact non-Newtonian conversions for parallel plates, Couette cells, and capillary dies.
- **Algorithmic & Practical:** Implement Soskey–Winter, second-order Krieger–Elrod, Bagley, Weissenberg–Rabinowitsch, and multi-gap Mooney slip algorithms from scratch in NumPy/SciPy and cross-check them against `engrheo.geometry`.
- **Verification:** Quantify uncorrected Newtonian-factor and single-die biases against exact constitutive truth (**Tier 1**) and recover bulk flow curves and wall-slip coefficients from noisy multi-die and multi-gap synthetic exports (**Tier 2**).
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Industrial Fixture Selection Matrix

No mathematical post-processing can salvage a dataset ruined by particle jamming across an undersized gap (with $h < 10 d_{\mathrm{max}}$, where $d_{\mathrm{max}}$ is the largest suspended particle or aggregate diameter), edge fracture in an open rim, or unmitigated wall slip on polished steel. Table 2.1 summarizes how industrial laboratories match fixture geometry to material microstructure and target shear-rate windows (Macosko, 1994; Coussot, 2005; Mezger, 2020).

| Fixture Geometry | Typical $\eta$ & $\dot\gamma$ Window | Particle-Size Rule $h \ge 10 d_{\mathrm{max}}$ | Primary Artifacts & Failure Modes | First Normal Stress $N_1$? |
| :--- | :--- | :--- | :--- | :--- |
| **Cone-and-Plate** with $R = 12$-$30\ \mathrm{mm}$, $\beta = 0.5^{\circ}$-$4^{\circ}$ | $10^{-2}$ to $10^{5}\ \mathrm{Pa\cdot s}$; $10^{-3}$ to $10^{3}\ \mathrm{s^{-1}}$ | **Unsuitable** for $d_{\mathrm{max}} > 5$-$10\ \mathrm{\mu m}$ — apex truncation gap is only $25$-$50\ \mathrm{\mu m}$ — | Edge fracture at high $N_1$; rim solvent drying; secondary radial flow | **Yes**, via direct axial thrust $F_N = \frac{1}{2}\pi R^2 N_1$ |
| **Parallel Plates** with $R = 10$-$30\ \mathrm{mm}$, $h = 0.3$-$3\ \mathrm{mm}$ | $10^{-1}$ to $10^{7}\ \mathrm{Pa\cdot s}$; $10^{-3}$ to $10^{3}\ \mathrm{s^{-1}}$ | User-set gap handles $d_{\mathrm{max}}$ up to $200\ \mathrm{\mu m}$; easy to serrate or sandblast | Radially varying $\dot\gamma(r)$ requires Soskey–Winter correction; rim trim error $(\propto R^4)$ | Indirect, giving $N_1 - N_2$ from $d F_N / d\ln\dot\gamma_R$ |
| **Concentric Cylinders / Double-Gap** with $R_o - R_i \approx 0.4$-$1.5\ \mathrm{mm}$ | $10^{-4}$ to $10^{4}\ \mathrm{Pa\cdot s}$; $10^{-2}$ to $3\times 10^{3}\ \mathrm{s^{-1}}$ | Moderate, for $d_{\mathrm{max}} \lesssim 100\ \mathrm{\mu m}$ in standard cup | Taylor vortices at high $\Omega$; partial-gap plug when $\tau(R_o) < \tau_y$; end drag | No |
| **Vane-in-Cup** (4- or 6-blade rotor in wide baffled cup) | Yield-stress pastes, gels, slurries from $1$ to $10^{5}\ \mathrm{Pa}$ | Handles coarse particles & flocs with $d_{\mathrm{max}}$ up to several $\mathrm{mm}$ | Non-viscometric blade-tip vortex shedding at high rotation speeds | No |
| **High-Pressure Capillary / Slit Die** with $R = 0.25$-$1\ \mathrm{mm}$ | Melts & coatings at high rates from $10^{1}$ to $10^{5}\ \mathrm{s^{-1}}$ | Fine fillers only, requiring $d_{\mathrm{max}} \le 0.1 R_{\mathrm{die}}$ | Entrance pressure loss (Bagley); viscous heating $(Br \gtrsim 0.1)$; sharkskin/melt fracture | Indirect (exit pressure or die-swell correlation) |

### 2.2 Exact Non-Uniform Shear Inversions in Rotational Fixtures

1. **Parallel Plates (Soskey & Winter, 1984):** Between parallel disks of radius $R$ separated by gap $h$ at angular velocity $\Omega$, local shear rate $\dot\gamma(r) = \Omega r / h = \dot\gamma_R (r / R)$ varies linearly from $0$ to the rim shear rate $\dot\gamma_R = \Omega R / h$. Substituting $r = (R / \dot\gamma_R)\dot\gamma$ and $dr = (R / \dot\gamma_R)d\dot\gamma$ into the torque integral $M = \int_0^R 2\pi r^2 \tau(\dot\gamma(r))\ dr$ transforms the spatial integral into a constitutive integral over shear rate:

$$M(\dot\gamma_R) = \frac{2\pi R^3}{\dot\gamma_R^3}\int_0^{\dot\gamma_R} \tau(\dot\gamma)\ \dot\gamma^2\ d\dot\gamma \implies \dot\gamma_R^3 M(\dot\gamma_R) = 2\pi R^3 \int_0^{\dot\gamma_R} \tau(\dot\gamma)\ \dot\gamma^2\ d\dot\gamma$$

Differentiating both sides with respect to $\dot\gamma_R$ via the Leibniz rule $(3\dot\gamma_R^2 M + \dot\gamma_R^3 dM/d\dot\gamma_R = 2\pi R^3 \tau(\dot\gamma_R)\dot\gamma_R^2)$ and noting that $(\dot\gamma_R / M)(dM / d\dot\gamma_R) = d\ln M / d\ln\dot\gamma_R$ yields the exact rim shear stress $\tau_R = \tau(\dot\gamma_R)$ without assuming *any* functional model for $\tau(\dot\gamma)$:

$$\tau_R = \frac{M}{2\pi R^3}\left(3 + \frac{d\ln M}{d\ln\dot\gamma_R}\right), \qquad \dot\gamma_R = \frac{\Omega R}{h} \tag{2.1}$$

Notice what happens if firmware reports the uncorrected Newtonian stress $\tau_{R,\mathrm{N}} = 2M / (\pi R^3)$ — which assumes $d\ln M / d\ln\dot\gamma_R = 1$: for a power-law fluid of exponent $n$, $\tau_{R,\mathrm{N}} / \tau_R = 4 / (3 + n)$, overestimating rim stress by $+16.9\%$ at $n = 0.42$ and $+23.1\%$ at $n = 0.25$.

2. **Concentric Cylinders (Krieger–Elrod Curvature Expansion & Partial Yielding):** Consider an inner bob of radius $R_i$ and immersed length $L$ rotating at $\Omega$ inside a stationary cup of radius $R_o$. Moment balance on any cylindrical fluid shell of radius $r \in [R_i, R_o]$ requires $2\pi r^2 L \tau(r) = M$, so shear stress decays inversely with radius squared: $\tau(r) = \tau_b (R_i / r)^2$, where $\tau_b = M / (2\pi R_i^2 L)$ is the exact stress at the bob wall. Using the cylindrical shear-rate kinematics $\dot\gamma(r) = -r\ d\omega / dr$, integrating from $R_i$ $(\omega = \Omega)$ to $R_o$ $(\omega = 0)$ gives $\Omega = \int_{R_i}^{R_o} [\dot\gamma(\tau(r)) / r]\ dr = \frac{1}{2}\int_{\tau_c}^{\tau_b} [\dot\gamma(\tau) / \tau]\ d\tau$, where $\tau_c = s^2 \tau_b$ is the cup stress and $s = R_i / R_o < 1$. Differentiating with respect to $\tau_b$ yields the exact finite-difference functional equation $\dot\gamma(\tau_b) - \dot\gamma(s^2 \tau_b) = 2\tau_b d\Omega / d\tau_b$. Letting $n' = d\ln M / d\ln\Omega = d\ln\tau_b / d\ln\Omega$ and $x = (2 / n')\ln(R_o / R_i)$, Krieger & Elrod (1953) and Krieger (1968) inverted this difference operator via Euler–Maclaurin series:

$$\dot\gamma_b^{(1)} = \frac{2\Omega}{n'\bigl(1 - s^{2/n'}\bigr)}, \qquad \dot\gamma_b^{(2)} = \dot\gamma_b^{(1)}\left[1 - \frac{dn'}{d\ln\tau_b}\ \frac{x s^{2/n'}}{1 - s^{2/n'}}\left(\frac{x/2}{\tanh(x/2)} - 1\right)\right] \tag{2.2}$$

The leading-order formula $\dot\gamma_b^{(1)}$ (`order=1`) is exact for any pure power-law fluid across an arbitrarily wide gap, while the second-order correction $\dot\gamma_b^{(2)}$ (`order=2`) removes curvature bias where $n'(\tau_b)$ changes across a Carreau transition knee. Crucially, Eq. (2.2) assumes the *entire* annulus $[R_i, R_o]$ shears. If the fluid possesses a yield stress $\tau_y$ and $\tau_c = s^2 \tau_b < \tau_y < \tau_b$, shear stops at the yield radius $r_y = R_i\sqrt{\tau_b / \tau_y} < R_o$, leaving an unyielded solid ring $[r_y, R_o]$ and requiring direct integration over the active sub-layer:

$$\Omega(M) = \int_{R_i}^{\min(R_o, r_y)} \frac{\dot\gamma\bigl(\tau(r)\bigr)}{r}\ dr \tag{2.3}$$

### 2.3 Capillary Corrections (Bagley & Weissenberg–Rabinowitsch) and Mooney Wall Slip

1. **Bagley (1957) Multi-Die Entrance Pressure Correction:** When molten polymer is forced from a wide reservoir barrel into a narrow capillary die of radius $R$ and land length $L$ at volumetric rate $Q$, total barrel pressure $\Delta P$ pays for two dissipative and elastic processes in series: (i) strong extensional and vortex losses $\Delta P_{\mathrm{ends}}$ in the converging die entry (plus minor exit residual pressure), and (ii) fully developed wall shear $\Delta P_{\mathrm{land}} = (2L / R)\tau_w$ along the cylindrical land:

$$\Delta P\left(\dot\gamma_a, \frac{L}{R}\right) = 2\tau_w(\dot\gamma_a)\left(\frac{L}{R}\right) + \Delta P_{\mathrm{ends}}(\dot\gamma_a) = 2\tau_w(\dot\gamma_a)\left(\frac{L}{R} + e(\dot\gamma_a)\right), \qquad \dot\gamma_a = \frac{4Q}{\pi R^3} \tag{2.4}$$

Here $\dot\gamma_a = 4Q / (\pi R^3) = 8V / D$ is the **apparent Newtonian wall shear rate** and $e = \Delta P_{\mathrm{ends}} / (2\tau_w)$ is the dimensionless **Bagley end-correction factor** (representing how many extra die radii of land friction equal the entrance pressure drop). Extruding at matched $\dot\gamma_a$ through three or four dies of varying $L / R$ — at fixed $R$ — produces a straight line of slope $2\tau_w$ and vertical intercept $\Delta P_{\mathrm{ends}}$.

2. **Weissenberg–Rabinowitsch Wall Shear Rate (Rabinowitsch, 1929):** Once Bagley regression isolates the true land wall stress $\tau_w(\dot\gamma_a)$, integrating $Q = \int_0^R 2\pi r u_z(r)\ dr$ by parts with $u_z(R) = 0$ and $\tau(r) = \tau_w (r / R)$ gives $\dot\gamma_a = \frac{4Q}{\pi R^3} = \frac{4}{\tau_w^3}\int_0^{\tau_w} \dot\gamma(\tau)\ \tau^2\ d\tau$. Differentiating $\tau_w^3 \dot\gamma_a$ with respect to $\tau_w$ yields the exact wall shear rate $\dot\gamma_w = \dot\gamma(\tau_w)$ for *any* steady laminar constitutive law:

$$\dot\gamma_w = \dot\gamma_a\left(\frac{3n' + 1}{4n'}\right), \qquad n' = \frac{d\ln\tau_w}{d\ln\dot\gamma_a} \tag{2.5}$$

3. **Mooney (1931) Multi-Gap Wall-Slip Separation:** In concentrated suspensions, pastes, and emulsions sheared between smooth parallel plates separated by gap $h$, steric exclusion depletes particles within a thin wall layer $\delta \sim 0.1$-$1\ \mathrm{\mu m}$ of low solvent viscosity $\eta_s$, producing an apparent wall slip velocity $u_s(\tau_R)$ at both the upper and lower plates. Across gap $h$, the upper rim speed $\Omega R$ splits into bottom slip $u_s$, bulk deformation $h\dot\gamma_{\mathrm{true}}(\tau_R)$, and top slip $u_s$, so $\Omega R = h\dot\gamma_{\mathrm{true}}(\tau_R) + 2 u_s(\tau_R)$. Dividing by $h$ shows that apparent rim shear rate $\dot\gamma_a = \Omega R / h$ varies linearly with reciprocal gap $1 / h$ at fixed rim stress $\tau_R$:

$$\dot\gamma_a(\tau_R, h) = \dot\gamma_{\mathrm{true}}(\tau_R) + \frac{2 u_s(\tau_R)}{h} \tag{2.6}$$

Plotting $\dot\gamma_a$ versus $1 / h$ across two or three gaps at constant stress $\tau_R$ yields a straight line whose vertical intercept at $1 / h \to 0$ (infinite gap) recovers the true bulk shear rate $\dot\gamma_{\mathrm{true}}(\tau_R)$ and whose slope equals $2 u_s(\tau_R)$.

### 2.4 Rotational Measurable Operating Window

Following Ewoldt, Johnston & Caretta (2015), a steady rotational point $(\dot\gamma, \eta)$ in cone-and-plate (for $f_{\tau} = 3 / (2\pi R^3)$, $h_{\mathrm{rim}} = R\beta$, $\Omega = \dot\gamma\beta$ values) or parallel-plate (for $f_{\tau} = 2 / (\pi R^3)$, $h_{\mathrm{rim}} = h$, $\Omega = \dot\gamma h / R$ values) fixtures is mechanically trustworthy only when it clears three simultaneous instrument boundaries: (i) above the **minimum torque floor** $M \ge M_{\mathrm{min}}$, (ii) below the **maximum torque ceiling** $M \le M_{\mathrm{max}}$, and (iii) below the **critical gap Reynolds number** $Re_{\mathrm{gap}} = \rho\Omega h_{\mathrm{rim}}^2 / \eta \le Re_{\mathrm{crit}}$ (where $Re_{\mathrm{crit}} \approx 10$ marks the onset of inertia-driven secondary radial circulation that inflates shaft torque):

$$\eta_{\mathrm{min,torque}}(\dot\gamma) = \frac{f_{\tau} M_{\mathrm{min}}}{\dot\gamma}, \qquad \eta_{\mathrm{max,torque}}(\dot\gamma) = \frac{f_{\tau} M_{\mathrm{max}}}{\dot\gamma}, \qquad \eta_{\mathrm{min,inertia}}(\dot\gamma) = \frac{\rho\ \Omega(\dot\gamma)\ h_{\mathrm{rim}}^2}{Re_{\mathrm{crit}}} \tag{2.7}$$

### 2.5 Worked Engineering Hand Calculation

Suppose a polymer-processing lab extrudes a melt at fixed apparent shear rate $\dot\gamma_a = 400\ \mathrm{s^{-1}}$ through two capillary dies of radius $R = 0.50\ \mathrm{mm}$ $(D = 1.00\ \mathrm{mm})$: a short die of length $L_1 = 5.0\ \mathrm{mm}$ $(L_1 / R = 10)$ gives $\Delta P_1 = 3.00\ \mathrm{MPa}$, and a long die of length $L_2 = 15.0\ \mathrm{mm}$ $(L_2 / R = 30)$ gives $\Delta P_2 = 7.00\ \mathrm{MPa}$. Nearby flow rates establish the local Bagley-corrected log-log slope $n' = d\ln\tau_w / d\ln\dot\gamma_a = 0.35$. Compare the naive single-die viscosity from Die 1 against the true Bagley + Rabinowitsch viscosity.

1. **Naive single-die calculation on Die 1** (ignoring $\Delta P_{\mathrm{ends}}$ and Rabinowitsch):

$$\tau_{w,\mathrm{raw}} = \frac{\Delta P_1}{2(L_1 / R)} = \frac{3.00 \times 10^6\ \mathrm{Pa}}{20} = 1.50 \times 10^5\ \mathrm{Pa} = 150\ \mathrm{kPa}, \qquad \eta_{\mathrm{raw}} = \frac{1.50 \times 10^5}{400} = 375\ \mathrm{Pa\cdot s}$$

2. **Bagley entrance correction** across $L / R \in \{10, 30\}$ (Eq. 2.4):
   - Slope with respect to $L / R$: $2\tau_w = (\Delta P_2 - \Delta P_1)/(30 - 10) = (7.00 - 3.00)\ \mathrm{MPa} / 20 = 0.200\ \mathrm{MPa} = 2.00 \times 10^5\ \mathrm{Pa}$, so **true wall shear stress** is $\tau_w = 1.00 \times 10^5\ \mathrm{Pa} = 100\ \mathrm{kPa}$.
   - Entrance pressure intercept: $\Delta P_{\mathrm{ends}} = \Delta P_1 - 2\tau_w(10) = 3.00 - 2.00 = 1.00\ \mathrm{MPa}$ (one-third of Die 1's entire pressure reading), giving Bagley end factor $e = \Delta P_{\mathrm{ends}} / (2\tau_w) = 1.00 / 0.200 = 5.0$ die radii.

3. **Weissenberg–Rabinowitsch wall shear rate** at $n' = 0.35$ (Eq. 2.5):

$$\dot\gamma_w = 400 \times \frac{3(0.35) + 1}{4(0.35)} = 400 \times \frac{2.05}{1.40} = 400 \times 1.4643 = 585.7\ \mathrm{s^{-1}}$$

4. **True melt viscosity:**

$$\eta_{\mathrm{true}}(\dot\gamma_w = 586\ \mathrm{s^{-1}}) = \frac{1.00 \times 10^5\ \mathrm{Pa}}{585.7\ \mathrm{s^{-1}}} = 170.7\ \mathrm{Pa\cdot s}$$

*Conclusion:* Reporting $\eta_{\mathrm{raw}} = 375\ \mathrm{Pa\cdot s}$ from a single $L / R = 10$ die overpredicts the true viscosity at that shear stress $(171\ \mathrm{Pa\cdot s})$ by $+120\%$ (more than a factor of two).

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Governing Equation |
| :--- | :--- | :--- | :--- |
| $M_{\mathrm{min}}, M_{\mathrm{max}}$ | Transducer minimum and maximum torque | $\mathrm{N\cdot m}$ | Eq. (2.7) |
| $\tau_R, \dot\gamma_R$ | Parallel-plate rim shear stress and rim shear rate | $\mathrm{Pa}$, $\mathrm{s^{-1}}$ | Eq. (2.1) |
| $R_i, R_o, r_y$ | Couette inner bob, outer cup, and yield radius | $\mathrm{m}$ | Eqs. (2.2)-(2.3) |
| $\Delta P, \Delta P_{\mathrm{ends}}, e$ | Total barrel pressure drop, end loss, Bagley end factor | $\mathrm{Pa}$, $\mathrm{Pa}$, $-$ | Eq. (2.4) |
| $\dot\gamma_a, \dot\gamma_w, n'$ | Apparent shear rate, true wall shear rate, local log slope | $\mathrm{s^{-1}}$, $\mathrm{s^{-1}}$, $-$ | Eqs. (2.4)-(2.5) |
| $u_s(\tau_R)$ | Wall slip velocity at rim shear stress $\tau_R$ | $\mathrm{m\cdot s^{-1}}$ | Eq. (2.6) |
| $Re_{\mathrm{gap}}, Re_{\mathrm{crit}}$ | Gap Reynolds number and secondary-flow onset threshold | $-$ | Eq. (2.7) |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### 3.1 Structural Unity of Viscometric Inversions and Noise Sensitivity

Compare Eqs. (2.1), (2.2), and (2.5) side by side: every exact non-Newtonian viscometric correction replaces a constant Newtonian multiplier with an algebraic function of the local logarithmic derivative $n' = d\ln(\text{torque or wall stress}) / d\ln(\text{speed or apparent rate})$:
- Parallel-plate Soskey–Winter: $\tau_R = \tau_{R,\mathrm{N}}\ (3 + n') / 4$,
- Capillary Weissenberg–Rabinowitsch: $\dot\gamma_w = \dot\gamma_a\ (3n' + 1) / (4n')$,
- Couette Krieger–Elrod (`order=1` and `order=2`): $\dot\gamma_b$ depends on both $n'$ and the second logarithmic derivative $dn' / d\ln\tau_b = d^2\ln\tau_b / (d\ln\tau_b \cdot d\ln\Omega)$.

Because these inversions differentiate experimental logs directly, **order of operations** and **signal-to-noise conditioning** determine whether an implementation succeeds or amplifies artifacts:
1. In capillary rheometry, Bagley linear regression across $L / R$ at fixed $\dot\gamma_a$ *must precede* Weissenberg–Rabinowitsch differentiation so that $n'$ reflects pure land shear $\tau_w(\dot\gamma_a)$ rather than entrance pressure scaling $\Delta P_{\mathrm{ends}}(\dot\gamma_a)$.
2. In wide-gap concentric cylinders $(s = R_i / R_o = 0.78)$ across a curved Carreau transition knee, `order=2` uses a second derivative $dn' / d\ln\tau_b$, cutting deterministic truncation bias below $1\%$ on smooth curves while requiring clean or smoothed torque sweeps when experimental scatter is large.
3. In Mooney multi-gap slip extraction $(\dot\gamma_a = \dot\gamma_{\mathrm{true}} + 2u_s / h)$, linear least squares on $(x_k, y_k) = (1 / h_k, \dot\gamma_{a,k})$ estimates slope $2 u_s$ from differences across gaps. When bulk shear $\dot\gamma_{\mathrm{true}}$ grows twenty- to fiftyfold larger than $2u_s / h$ well above yield, small $2\%$ percentage errors in $\dot\gamma_a$ become larger than the entire gap-to-gap slip difference, causing unconstrained point-by-point Mooney slopes to scatter erratically or turn negative.

### 3.2 Computational Roadmap

Our executed code cells verify every correction layer by layer:
1. **Tier 1 Rotational Inversions & Partial-Gap Audit (Cell 1):** Verify manual `np.gradient` Soskey–Winter against `geometry.parallel_plate` (with $10^{-13}$ match, removing $+16.9\%$ Newtonian bias); benchmark Newtonian, `order=1`, and `order=2` Krieger–Elrod inversions against exact forward quadrature (`geometry.couette_speed`) in a wide Couette gap $(R_i / R_o = 0.78)$; and solve for the active sheared-gap fraction in an oilfield Fann 35 cell when testing a Bingham fluid near yield.
2. **Rotational Measurable-Window Visualization (Cell 2, Figure 2.1):** Map Eq. (2.7) boundaries for `CP50-1` — with $R = 25\ \mathrm{mm}$, $\beta = 1^{\circ}$ — versus `PP50` $(h = 1.0\ \mathrm{mm})$ alongside our wide-gap Couette error benchmark.
3. **Tier 2 Multi-Die Capillary Inversion (Cell 3, Figure 2.2):** Process `polymer_melt_capillary.csv` across $L / R \in \{5, 10, 20, 32\}$, verify manual Rabinowitsch equivalence against `geometry.capillary`, and compare single-die, Bagley-only, and full Bagley + Rabinowitsch viscosity curves against the generating Carreau melt.
4. **Tier 2 Multi-Gap Wall-Slip Diagnostics (Cell 4, Figure 2.3):** Apply `geometry.mooney` across $h \in \{0.5, 1.0, 2.0\}\ \mathrm{mm}$ on `toothpaste_plates_slip.csv`, separating reliable sub-yield/near-yield slip recovery from high-stress bulk-dominated noise.

> **Numerical & Experimental Watch-Outs:**
> - **Never apply Weissenberg–Rabinowitsch before Bagley:** Differentiating raw single-die $\Delta P(\dot\gamma_a)$ mixes the rate exponent of entrance extensional stress into $n'$, corrupting both $\tau_w$ and $\dot\gamma_w$.
> - **Mooney conditioning Breakdown at high stress:** Once wall slip contributes less than $\sim 10\%$ to $15\%$ of apparent shear rate $\dot\gamma_a$, $2\%$ rate noise overwhelms gap differencing. In the lab, eliminate slip physically using serrated, cross-hatched, or sandblasted plates — surface roughness $R_a \sim d_{\mathrm{particle}}$ — whenever bulk properties rather than slip laws are desired.
> - **Couette partial-gap plug formation:** Standard Couette conversion (`geometry.couette`) assumes $100\%$ of $[R_i, R_o]$ is shearing; for yield-stress fluids whenever $\tau_b < (R_o / R_i)^2 \tau_y$, invert Eq. (2.3) directly (`geometry.couette_speed`, Chapter 04).
"""
    ),
    setup_cell([
        "from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter",
        "from scipy import optimize",
        "from engrheo import datasets, fitting, geometry, models",
    ]),
    code(
        r"""# 1. Tier 1 Verification: Parallel-Plate Soskey-Winter from scratch vs geometry.parallel_plate
R_pp, h_pp = 0.025, 1.0e-3
omega_grid = np.logspace(-2, 2, 33)
rate_R = omega_grid * R_pp / h_pp
K_test, n_test = 2.4, 0.42
M_exact_pl = 2.0 * np.pi * K_test * (rate_R**n_test) * (R_pp**3) / (n_test + 3.0)

n_slope_manual = np.gradient(np.log(M_exact_pl), np.log(rate_R))
tau_sw_manual = M_exact_pl / (2.0 * np.pi * R_pp**3) * (3.0 + n_slope_manual)
tau_newt_pp, _, _ = geometry.parallel_plate(M_exact_pl, omega_grid, R_pp, h_pp, correct=False)
tau_sw_pkg, _, _ = geometry.parallel_plate(M_exact_pl, omega_grid, R_pp, h_pp, correct=True)

tau_true_rim = K_test * (rate_R**n_test)
newt_bias = float(np.mean(tau_newt_pp / tau_true_rim - 1.0))
sw_max_err = float(np.max(np.abs(tau_sw_pkg / tau_true_rim - 1.0)))

print(f"Parallel-plate Newtonian rim stress bias : +{100*newt_bias:.2f}% (exact 4/(3+n) - 1 = +{100*(4/(3+n_test)-1):.2f}%)")
print(f"Soskey-Winter max relative error         : {sw_max_err:.3e}")
assert np.allclose(tau_sw_manual, tau_sw_pkg, rtol=1e-13)
assert sw_max_err < 1.0e-12

# 2. Tier 1 Verification: Wide-gap Couette (Ri/Ro = 0.78) on a curved Carreau knee: order=1 vs order=2
Ri_w, Ro_w, L_w = 0.014, 0.018, 0.040
car_params = (40.0, 0.01, 2.0, 0.30)
tau_b_grid = np.logspace(-0.5, 2.2, 45)
M_couette = 2.0 * np.pi * Ri_w**2 * L_w * tau_b_grid
omega_couette = geometry.couette_speed("carreau", car_params, M_couette, Ri_w, Ro_w, L_w)

_, rate_c_newt, _ = geometry.couette(M_couette, omega_couette, Ri_w, Ro_w, L_w, correct=False)
_, rate_c_ord1, _ = geometry.couette(M_couette, omega_couette, Ri_w, Ro_w, L_w, correct=True, order=1)
_, rate_c_ord2, _ = geometry.couette(M_couette, omega_couette, Ri_w, Ro_w, L_w, correct=True, order=2)
rate_c_true = models.rate_from_stress("carreau", tau_b_grid, *car_params)

interior = slice(4, -4)
err_newt_c = float(np.max(np.abs(rate_c_newt[interior] / rate_c_true[interior] - 1.0)))
err_ord1_c = float(np.max(np.abs(rate_c_ord1[interior] / rate_c_true[interior] - 1.0)))
err_ord2_c = float(np.max(np.abs(rate_c_ord2[interior] / rate_c_true[interior] - 1.0)))
print(f"Wide-gap Couette bob rate max interior error: Newtonian {100*err_newt_c:.1f}% | order=1 {100*err_ord1_c:.2f}% | order=2 {100*err_ord2_c:.3f}%")
assert err_ord2_c < 0.25 * err_ord1_c < 0.05 * err_newt_c

# 3. Partially sheared Fann 35 Couette gap for a Bingham fluid (tau_y = 5.0 Pa, mu_p = 0.03 Pa s)
Rb_f, Rr_f, L_f = 0.017245, 0.018415, 0.038
M_yield = 2.0 * np.pi * Rb_f**2 * L_f * 5.0
partial_rows = []
for rpm in (3, 6, 100, 600):
    om = rpm * 2.0 * np.pi / 60.0
    M_sol = optimize.brentq(
        lambda m: geometry.couette_speed("bingham", (5.0, 0.03), m, Rb_f, Rr_f, L_f) - om,
        M_yield * 1.000001,
        1.0,
    )
    r_y = min(Rr_f, float(np.sqrt(M_sol / (2.0 * np.pi * L_f * 5.0))))
    frac = (r_y - Rb_f) / (Rr_f - Rb_f)
    partial_rows.append((rpm, M_sol * 1e3, 100.0 * frac))
print("\nFann 35 Bingham sheared-gap fraction:", [f"{r} rpm: {f:.1f}%" for r, _, f in partial_rows])
assert partial_rows[0][2] < 70.0 and np.isclose(partial_rows[-1][2], 100.0, rtol=1e-12)"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

The console verification above confirms three foundational facts before we touch noisy experimental exports: (i) Soskey–Winter removes the $+16.96\%$ parallel-plate Newtonian rim-stress bias down to floating-point rounding $(10^{-16})$; (ii) across a wide Couette gap $(R_i / R_o = 0.78)$, second-order Krieger–Elrod cuts the maximum bob shear-rate error from $37.9\%$ (Newtonian) and $3.54\%$ (`order=1`) down to $0.76\%$ (`order=2`); and (iii) even in a narrow oilfield Fann 35 gap $(R_o - R_i = 1.17\ \mathrm{mm})$, a $5.0\ \mathrm{Pa}$ yield stress leaves more than one-third of the gap stagnant at $3\ \mathrm{rpm}$ (with $65.7\%$ sheared).

We now generate and interpret three publication diagnostic figures:
1. **Figure 2.1 — Rotational Measurable-Window Map & Couette Curvature Verification:** Mapping Eq. (2.7) boundaries for an air-bearing research rheometer — with $M_{\mathrm{min}} = 0.1\ \mathrm{\mu N\cdot m}$, $M_{\mathrm{max}} = 0.2\ \mathrm{N\cdot m}$, $Re_{\mathrm{crit}} = 10$ — with `CP50-1` — with $R = 25\ \mathrm{mm}$, $\beta = 1^{\circ}$ — versus `PP50` — with $R = 25\ \mathrm{mm}$, $h = 1.0\ \mathrm{mm}$ — paired with the wide-gap Couette error profiles.
2. **Figure 2.2 — Multi-Die Capillary Bagley & Weissenberg–Rabinowitsch Recovery (Tier 2):** Processing `polymer_melt_capillary.csv` across $L / R \in \{5, 10, 20, 32\}$ $(R = 0.5\ \mathrm{mm})$ to recover the generating Carreau polymer melt — with $\eta_0 = 3000\ \mathrm{Pa\cdot s}$, $\lambda = 0.30\ \mathrm{s}$, $n = 0.30$.
3. **Figure 2.3 — Multi-Gap Parallel-Plate Mooney Wall-Slip Diagnostics (Tier 2):** Separating smooth-plate wall slip $(u_s = 4 \times 10^{-6}\tau_R\ \mathrm{m\cdot s^{-1}})$ from bulk Herschel–Bulkley flow — with $\tau_y = 120\ \mathrm{Pa}$, $K = 25\ \mathrm{Pa\cdot s^{0.45}}$, $n = 0.45$ — across $h \in \{0.5, 1.0, 2.0\}\ \mathrm{mm}$ in `toothpaste_plates_slip.csv`.
"""
    ),
    code(
        r"""# Figure 2.1: Rotational Rheometry Measurable-Window Map & Wide-Gap Couette Inversion
g_win = np.logspace(-3, 4, 300)
win_cp = geometry.measurable_window(g_win, R=0.025, theta=np.radians(1.0), M_min=1.0e-7, M_max=0.2, Re_crit=10.0)
win_pp = geometry.measurable_window(g_win, R=0.025, theta=None, h=1.0e-3, M_min=1.0e-7, M_max=0.2, Re_crit=10.0)

eta_lower_cp = np.maximum(win_cp["eta_min_torque"], win_cp["eta_min_inertia"])
valid_cp = eta_lower_cp < win_cp["eta_max_torque"]

fig1, (ax1a, ax1b) = figure(1, 2, width=7.6, height=3.35)
ax1a.fill_between(
    g_win[valid_cp], eta_lower_cp[valid_cp], win_cp["eta_max_torque"][valid_cp],
    color=COLORS["ice"], alpha=0.65, label="Valid CP50-1 window"
)
ax1a.loglog(g_win, win_cp["eta_min_torque"], "--", color=COLORS["cobalt"], lw=1.4, label=r"Low-$M$ floor ($0.1\ \mu\mathrm{N\cdot m}$)")
ax1a.loglog(g_win, win_cp["eta_max_torque"], "-", color=COLORS["indigo"], lw=1.4, label=r"High-$M$ ceiling ($0.2\ \mathrm{N\cdot m}$)")
ax1a.loglog(g_win, win_cp["eta_min_inertia"], "-", color=COLORS["crimson"], lw=1.6, label="CP50-1 inertia limit")
ax1a.loglog(g_win, win_pp["eta_min_inertia"], "-.", color=COLORS["vermilion"], lw=1.4, label=r"PP50 inertia ($h=1\ \mathrm{mm}$)")
ax1a.loglog(g_win, models.viscosity("carreau", g_win, 35.0, 0.002, 12.0, 0.25), "-", color=COLORS["ink"], lw=1.5, label="0.5 wt% xanthan")
ax1a.axhline(1.0e-3, color=COLORS["cerulean"], ls=":", lw=1.3, label="Water (1 mPa s)")
ax1a.set_xlim(1.0e-3, 1.0e4)
ax1a.set_ylim(1.0e-4, 1.5e8)
ax1a.yaxis.set_major_locator(FixedLocator([1e-4, 1e-2, 1e0, 1e2, 1e4, 1e6]))
ax1a.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1a.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1a.legend(loc="upper right", fontsize=6.9, labelspacing=0.25, handlelength=1.5)
panel_label(ax1a, "(a)", "Rotational measurable window")

ax1b.semilogx(
    tau_b_grid[interior], 100.0 * (rate_c_newt[interior] / rate_c_true[interior] - 1.0),
    "--", color=COLORS["crimson"], lw=1.5, label="Newtonian conversion"
)
ax1b.semilogx(
    tau_b_grid[interior], 100.0 * (rate_c_ord1[interior] / rate_c_true[interior] - 1.0),
    "-.", color=COLORS["cerulean"], lw=1.6, label="Power-law leading (order=1)"
)
ax1b.semilogx(
    tau_b_grid[interior], 100.0 * (rate_c_ord2[interior] / rate_c_true[interior] - 1.0),
    "-", color=COLORS["cobalt"], lw=1.7, label="Krieger-Elrod (order=2)"
)
ax1b.axhline(0.0, color=COLORS["muted"], ls=":", lw=1.0)
ax1b.set_ylim(-41.0, 6.5)
ax1b.set_xlabel(r"Bob shear stress $\tau_b$ ($\mathrm{Pa}$)")
ax1b.set_ylabel(r"Bob shear-rate error (%)")
ax1b.legend(loc="lower left", fontsize=7.8)
panel_label(ax1b, "(b)", "Wide-gap Couette error")

show_figure(fig1, "ch02_fig1_measurable_window")"""
    ),
    md(
        r"""
### How to Read Figure 2.1
- **Panel (a) — Rotational measurable window (Tier 1 analytical instrument boundaries, Eq. 2.7):** The ice-blue polygon delineates every $(\dot\gamma, \eta)$ point accessible to an $R = 25\ \mathrm{mm}$, $\beta = 1.0^{\circ}$ cone-and-plate geometry — `CP50-1`, rim gap $h_{\mathrm{rim}} = R\beta = 0.436\ \mathrm{mm}$. Follow two contrasting test fluids across the window: our $0.5\ \mathrm{wt\%}$ xanthan curve (solid dark curve) sits three decades above the $0.1\ \mathrm{\mu N\cdot m}$ low-torque floor at $\dot\gamma = 10^{-3}\ \mathrm{s^{-1}}$ and enters the crimson secondary-flow inertia zone only near $\dot\gamma \approx 5 \times 10^3\ \mathrm{s^{-1}}$ — where xanthan has thinned to $\sim 12\ \mathrm{mPa\cdot s}$. By contrast, pure water at $1\ \mathrm{mPa\cdot s}$ (dotted cerulean line) survives inside `CP50-1` only across a narrow two-decade corridor $[3, 300]\ \mathrm{s^{-1}}$: below $3\ \mathrm{s^{-1}}$ torque drops beneath $0.1\ \mathrm{\mu N\cdot m}$, and above $300\ \mathrm{s^{-1}}$ centrifugal inertia generates secondary circulation $(Re_{\mathrm{gap}} > 10)$. Worse still, switching to parallel plates at gap $h = 1.0\ \mathrm{mm}$ (`PP50`, dash-dotted vermilion boundary) raises $\Omega h^2 = \dot\gamma h^3 / R$ by $12\times$, shifting water's inertial ceiling down to $\dot\gamma \approx 25\ \mathrm{s^{-1}}$ — explaining why low-viscosity inks and biological buffers require narrow double-gap concentric cylinders rather than $1\ \mathrm{mm}$ parallel plates.
- **Panel (b) — Wide-gap Couette error (Tier 1 exact quadrature benchmark):** Across a Carreau fluid sheared in a wide Couette annulus $(R_i / R_o = 0.78)$, default Newtonian conversion (dashed crimson) smoothly transitions from $0\%$ error on the low-stress Newtonian plateau $(\tau_b < 1\ \mathrm{Pa})$ down to $-38\%$ shear-rate underestimation once power-law thinning develops $(\tau_b > 30\ \mathrm{Pa})$. First-order power-law inversion (`order=1`, dash-dotted cerulean) eliminates the high-stress asymptote completely, but overshoots by $+3.5\%$ inside the curved transition knee $(3 \le \tau_b \le 30\ \mathrm{Pa})$ where $dn' / d\ln\tau_b < 0$. Second-order Krieger–Elrod (`order=2`, solid cobalt) incorporates that local curvature term, bounding error within $\pm 0.8\%$ everywhere.
"""
    ),
    code(
        r"""# Capillary Corrections on Tier 2 synthetic dataset polymer_melt_capillary.csv
melt = pd.read_csv(datasets.path("polymer_melt_capillary.csv"), comment="#")
melt["L_over_R"] = melt["die_length_mm"] / melt["die_radius_mm"]
R_die = float(melt["die_radius_mm"].iloc[0]) * 1.0e-3

tau_w_bag, e_bag, rate_app = [], [], []
bag_groups = list(melt.groupby("flow_rate_m3_s"))
for Q_val, grp in bag_groups:
    res_b = geometry.bagley(grp["L_over_R"], grp["pressure_drop_Pa"])
    tau_w_bag.append(res_b["tau_w"])
    e_bag.append(res_b["e"])
    rate_app.append(4.0 * Q_val / (np.pi * R_die**3))

tau_w_bag = np.array(tau_w_bag)
e_bag = np.array(e_bag)
rate_app = np.array(rate_app)

# Verify manual Rabinowitsch formula against geometry.capillary
n_prime_man = np.gradient(np.log(tau_w_bag), np.log(rate_app))
rate_w_man = rate_app * (3.0 * n_prime_man + 1.0) / (4.0 * n_prime_man)
_, rate_w_pkg, n_prime_pkg = geometry.capillary(
    2.0 * tau_w_bag, rate_app * np.pi * R_die**3 / 4.0, R=R_die, L=R_die, correct=True
)
assert np.allclose(rate_w_man, rate_w_pkg, rtol=1e-13)

# Compare uncorrected single-die (L/R = 10), Bagley-only, and full Bagley + Rabinowitsch against generating truth
single_10 = melt[melt["L_over_R"] == 10.0]
rate_raw_10 = (4.0 * single_10["flow_rate_m3_s"] / (np.pi * R_die**3)).to_numpy()
tau_raw_10 = (single_10["pressure_drop_Pa"] / (2.0 * 10.0)).to_numpy()
eta_raw_10 = tau_raw_10 / rate_raw_10
eta_bag_only = tau_w_bag / rate_app
eta_full_corr = tau_w_bag / rate_w_pkg

rel_err_raw = float(np.max(np.abs(eta_raw_10 / models.viscosity("carreau", rate_raw_10, 3000.0, 0.0, 0.3, 0.3) - 1.0)))
rel_err_bag = float(np.max(np.abs(eta_bag_only / models.viscosity("carreau", rate_app, 3000.0, 0.0, 0.3, 0.3) - 1.0)))
rel_err_full = float(np.max(np.abs(eta_full_corr / models.viscosity("carreau", rate_w_pkg, 3000.0, 0.0, 0.3, 0.3) - 1.0)))

print(f"Bagley end factor e spans {e_bag.min():.2f} to {e_bag.max():.2f} die radii")
print(f"Max viscosity error vs Carreau truth: raw L/R=10 {100*rel_err_raw:.1f}% | Bagley-only {100*rel_err_bag:.1f}% | Full {100*rel_err_full:.2f}%")
assert rel_err_full < 0.05 and rel_err_bag > 0.15 and rel_err_raw > 0.70

# Figure 2.2: Bagley Plot & Capillary Viscosity Recovery
fig2, (ax2a, ax2b) = figure(1, 2, width=7.6, height=3.3)
sel_indices = [0, 3, 6, 9, 11] if len(bag_groups) >= 12 else list(range(0, len(bag_groups), max(1, len(bag_groups) // 5)))
cols_bag = palette(len(sel_indices))
lr_line = np.linspace(0.0, 34.0, 60)

for idx_g, col in zip(sel_indices, cols_bag):
    Q_val, grp = bag_groups[idx_g]
    res_b = geometry.bagley(grp["L_over_R"], grp["pressure_drop_Pa"])
    g_a = 4.0 * Q_val / (np.pi * R_die**3)
    ax2a.plot(
        grp["L_over_R"], grp["pressure_drop_Pa"] * 1.0e-6,
        "o", color=col, mfc="white", mew=1.3, label=rf"$\dot\gamma_a = {g_a:.0f}\ \mathrm{{s^{{-1}}}}$"
    )
    ax2a.plot(lr_line, (2.0 * res_b["tau_w"] * lr_line + res_b["dp_ends"]) * 1.0e-6, "-", color=col, lw=1.3)

ax2a.set_ylim(0.0, 9.2)
ax2a.set_xlabel(r"Die aspect ratio $L / R$ ($-$)")
ax2a.set_ylabel(r"Total pressure drop $\Delta P$ ($\mathrm{MPa}$)")
ax2a.legend(loc="upper left", fontsize=7.3)
panel_label(ax2a, "(a)", "Multi-die Bagley lines")

r_melt_fine = np.logspace(0.5, 4.0, 250)
ax2b.loglog(
    rate_raw_10, eta_raw_10, "s", color=COLORS["crimson"], mfc="white", mew=1.3,
    label="Synthetic raw ($L/R=10$)"
)
ax2b.loglog(
    rate_app, eta_bag_only, "^", color=COLORS["cerulean"], mfc="white", mew=1.3,
    label="Bagley only (apparent rate)"
)
ax2b.loglog(
    rate_w_pkg, eta_full_corr, "o", color=COLORS["cobalt"], mfc="white", mew=1.4,
    label="Bagley + Rabinowitsch"
)
ax2b.loglog(
    r_melt_fine, models.viscosity("carreau", r_melt_fine, 3000.0, 0.0, 0.3, 0.3),
    "-", color=COLORS["ink"], lw=1.4, label="Generating Carreau truth"
)
ax2b.set_ylim(8.0, 5.0e3)
ax2b.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2b.set_ylabel(r"Shear viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax2b.legend(loc="lower left", fontsize=7.5)
panel_label(ax2b, "(b)", "Capillary viscosity recovery")

show_figure(fig2, "ch02_fig2_capillary_bagley")"""
    ),
    md(
        r"""
### How to Read Figure 2.2
- **Panel (a) — Multi-die Bagley lines (Tier 2 synthetic recovery):** Each color tracks a fixed apparent flow rate $\dot\gamma_a = 4Q / (\pi R^3)$ extruded through four dies of aspect ratio $L / R \in \{5, 10, 20, 32\}$. Two physical diagnostics jump out from the plot: first, all four dies fall cleanly on a straight line — confirming absence of severe pressure-dependent viscosity exponential curvature or viscous shear-heating droop at high $L / R$; second, every line intersects $L / R = 0$ at a strictly positive entrance pressure drop $\Delta P_{\mathrm{ends}}$ that climbs past $1.3\ \mathrm{MPa}$ at $\dot\gamma_a = 1585\ \mathrm{s^{-1}}$. As printed above, the Bagley end factor grows from $e \approx 3.5$ at low rates to $e \approx 7.3$ die radii at high rates as melt elasticity increases extensional entry dissipation. Notice how commercial twin-bore capillary rheometers exploit this exact intercept experimentally by placing a "zero-length" orifice die $(L / R \approx 0.2)$ in the second barrel to measure $\Delta P_{\mathrm{ends}}$ simultaneously.
- **Panel (b) — Step-by-step capillary viscosity recovery:** Compare the three marker sets against the solid dark Carreau ground truth. Raw single-die data at $L / R = 10$ (open crimson squares) sit $73\%$ to $105\%$ too high because $e / (L / R) \approx 0.35$ to $0.73$ of extra entrance pressure is falsely billed to wall shear, *plus* the points are plotted at $\dot\gamma_a < \dot\gamma_w$. Applying Bagley slopes alone (open cerulean triangles) shifts stress vertically down to $\tau_w$, reducing error to $\approx 19\%$ — why does a $+19\%$ positive viscosity offset remain? Because on a downward-sloping shear-thinning curve — $\eta \propto \dot\gamma^{n-1}$ with $n = 0.30$ — plotting $\tau_w / \dot\gamma_a$ at $\dot\gamma_a$ instead of $\tau_w / \dot\gamma_w$ at $\dot\gamma_w = 1.58\ \dot\gamma_a$ shifts points upward and leftward, inflating viscosity at a given shear rate by $((3n + 1)/(4n))^n - 1 = 1.583^{0.30} - 1 \approx +15\%$ to $+19\%$. Applying the Weissenberg–Rabinowitsch horizontal/vertical shift (open cobalt circles) collapses all twelve flow rates onto the generating Carreau curve within $2.2\%$.
"""
    ),
    code(
        r"""# Parallel-Plate Wall Slip & Mooney Analysis on Tier 2 dataset toothpaste_plates_slip.csv
paste = pd.read_csv(datasets.path("toothpaste_plates_slip.csv"), comment="#")
mooney_rows = []
for tau_val, grp in paste.groupby("shear_stress_Pa"):
    res_m = geometry.mooney(grp["gap_mm"] * 1.0e-3, grp["apparent_shear_rate_1_s"], kind="plates")
    us_true_mm_s = 4.0e-6 * tau_val * 1.0e3
    rate_true_hb = float(models.rate_from_stress("herschel_bulkley", tau_val, 120.0, 25.0, 0.45))
    slip_share_05 = (2.0 * (us_true_mm_s * 1.0e-3) / 0.5e-3) / float(
        grp.loc[grp["gap_mm"] == 0.5, "apparent_shear_rate_1_s"].iloc[0]
    )
    mooney_rows.append((tau_val, res_m["true_rate"], rate_true_hb, res_m["slip_velocity"] * 1.0e3, us_true_mm_s, slip_share_05))

mooney_df = pd.DataFrame(
    mooney_rows,
    columns=["tau_Pa", "mooney_rate_1_s", "true_bulk_rate_1_s", "mooney_us_mm_s", "true_us_mm_s", "slip_share_0.5mm"],
)
print(mooney_df.round(3).to_string(index=False))

# Below yield (tau < 120 Pa), slip accounts for ~100% of apparent motion and Mooney recovers u_s within 4%
sub_yield = mooney_df["tau_Pa"] < 120.0
assert np.max(np.abs(mooney_df.loc[sub_yield, "mooney_rate_1_s"])) < 0.06
assert np.max(np.abs(mooney_df.loc[sub_yield, "mooney_us_mm_s"] / mooney_df.loc[sub_yield, "true_us_mm_s"] - 1.0)) < 0.04

# Figure 2.3: Gap-Dependent Slip Flow Curves & Mooney Slip-Velocity Diagnostics
fig3, (ax3a, ax3b) = figure(1, 2, width=7.6, height=3.3)
gap_cols = palette(3)
for (gap_mm, grp), col, mk in zip(paste.groupby("gap_mm"), gap_cols, ("o", "s", "^")):
    ax3a.loglog(
        grp["apparent_shear_rate_1_s"], grp["shear_stress_Pa"],
        mk, ls="-", lw=1.1, color=col, mfc="white", mew=1.3,
        label=f"Smooth gap $h = {gap_mm:g}$ mm"
    )
rate_hb_grid = np.logspace(-2, 3, 250)
ax3a.loglog(
    rate_hb_grid, models.stress("herschel_bulkley", rate_hb_grid, 120.0, 25.0, 0.45),
    "-", color=COLORS["ink"], lw=1.6, label=r"True bulk HB ($\tau_y = 120$ Pa)"
)
ax3a.axhline(120.0, color=COLORS["muted"], ls=":", lw=1.0)
ax3a.set_xlim(8.0e-3, 1.8e3)
ax3a.set_ylim(50.0, 980.0)
ax3a.yaxis.set_major_locator(FixedLocator([60, 100, 200, 400, 600]))
ax3a.yaxis.set_major_formatter(ScalarFormatter())
ax3a.yaxis.set_minor_formatter(NullFormatter())
ax3a.set_xlabel(r"Apparent rim shear rate $\dot{\gamma}_a$ ($\mathrm{s^{-1}}$)")
ax3a.set_ylabel(r"Rim shear stress $\tau_R$ ($\mathrm{Pa}$)")
ax3a.legend(loc="upper left", fontsize=7.2)
panel_label(ax3a, "(a)", "Multi-gap wall-slip signature")

reliable = mooney_df["slip_share_0.5mm"] > 0.15
noisy = ~reliable
tau_line = np.linspace(50.0, 620.0, 100)
ax3b.plot(tau_line, 4.0e-6 * tau_line * 1.0e3, "-", color=COLORS["ink"], lw=1.4, label="Generating Navier slip law")
ax3b.plot(
    mooney_df.loc[reliable, "tau_Pa"], mooney_df.loc[reliable, "mooney_us_mm_s"],
    "o", color=COLORS["cobalt"], mfc="white", mew=1.4, label="Mooney fit (slip share > 15%)"
)
ax3b.plot(
    mooney_df.loc[noisy, "tau_Pa"], mooney_df.loc[noisy, "mooney_us_mm_s"],
    "s", color=COLORS["crimson"], mfc="white", mew=1.4, label="Mooney fit (noise-dominated)"
)
ax3b.axhline(0.0, color=COLORS["muted"], ls=":", lw=1.0)
ax3b.set_ylim(-2.2, 5.1)
ax3b.set_xlabel(r"Rim shear stress $\tau_R$ ($\mathrm{Pa}$)")
ax3b.set_ylabel(r"Recovered slip velocity $u_s$ ($\mathrm{mm\cdot s^{-1}}$)")
ax3b.legend(loc="lower left", fontsize=7.5)
panel_label(ax3b, "(b)", "Mooney slip identifiability")

show_figure(fig3, "ch02_fig3_mooney_slip")"""
    ),
    md(
        r"""
### How to Read Figure 2.3
- **Panel (a) — Multi-gap wall-slip signature (Tier 2 synthetic observations):** Look below the horizontal dotted yield threshold $\tau_y = 120\ \mathrm{Pa}$. True bulk toothpaste is completely unyielded $(\dot\gamma_{\mathrm{true}} = 0)$, so the dark Herschel–Bulkley curve approaches the $\tau_R = 120\ \mathrm{Pa}$ asymptote flatly on the left. Yet all three smooth-plate sweeps $(h = 0.5, 1.0, 2.0\ \mathrm{mm})$ continue downward to $60\ \mathrm{Pa}$ along parallel power-law-like branches of slope $1$ $(\tau_R \propto \dot\gamma_a)$, shifted horizontally by factors of $2$ because $\dot\gamma_a = 2 u_s(\tau_R) / h \propto 1 / h$. In quality-control testing, running only a single smooth-plate gap $(h = 1.0\ \mathrm{mm})$ regularly tricks operators into reporting either a false "two-step yield stress" or no yield stress at all. Above $\tau_R > 250\ \mathrm{Pa}$, bulk shear $\dot\gamma_{\mathrm{true}}$ grows much larger than $2 u_s / h$ and all three gap curves converge onto the true bulk flow curve.
- **Panel (b) — Identifiability window of Mooney differencing:** Compare the printed `slip_share_0.5mm` column against the recovered slip velocities in Panel (b). Below and just above yield (with $\tau_R \le 186\ \mathrm{Pa}$, open cobalt circles), wall slip contributes $21\%$ to $100\%$ of apparent motion at $h = 0.5\ \mathrm{mm}$, so ordinary least squares against $1 / h$ tracks the generating Navier slip line $u_s = 4 \times 10^{-3}\tau_R\ \mathrm{mm\cdot s^{-1}}$ within $4\%$. Once $\tau_R \ge 278\ \mathrm{Pa}$ (open crimson squares, where `true_bulk_rate_1_s` climbs from $49$ to $532\ \mathrm{s^{-1}}$ while `2 u_s / h` is only $4.4$ to $9.6\ \mathrm{s^{-1}}$, under $9\%$ of total motion), random $2\%$ scatter across three gaps produces $\pm 2\ \mathrm{mm\cdot s^{-1}}$ slope errors and unphysical negative slip velocities. Exercise 3 demonstrates how calibrating the slip coefficient $\beta_s = u_s / \tau_R$ in the clean sub-yield regime overcomes this high-stress conditioning barrier.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Industrial Limiting Cases
- **Narrow-gap Couette limit** $(s = R_i / R_o \to 1)$: Writing $s = 1 - \epsilon$ where $\epsilon = (R_o - R_i)/R_o \ll 1$, a Taylor expansion gives $1 - (1 - \epsilon)^{2/n'} = (2/n')\epsilon + O(\epsilon^2)$, so $n'$ cancels out of Eq. (2.2) at leading order: $\dot\gamma_b^{(1)} \to \Omega R_o / (R_o - R_i)$. Narrow concentric-cylinder gaps (with $s \ge 0.92$, ISO 3219 standard) suppress non-Newtonian conversion bias automatically — provided suspended particles satisfy $R_o - R_i \ge 10 d_{\mathrm{max}}$ and $\tau_c = s^2\tau_b > \tau_y$.
- **Long-die capillary limit** $(L / R \gg e)$: Using a very long die $(L / R \ge 60)$ reduces the relative entrance-loss error $e / (L / R)$ below $\sim 10\%$ without Bagley subtraction, but high upstream barrel pressure $\Delta P \propto L / R$ introduces two competing high-pressure artifacts: **viscous shear heating** when the Brinkman number $Br = \eta V^2 / (k_T \Delta T_{\mathrm{ref}}) \gtrsim 0.1$ — which thins the hot wall layer and bends the Bagley plot *downward* at large $L / R$ — and **piezoviscous thickening** $\eta(P) = \eta_0 \exp(\alpha_P P)$ — which bends the Bagley plot *upward* at large $L / R$, especially in polystyrene and polycarbonate above $50\ \mathrm{MPa}$.

### Key Takeaways for Industrial Practice
- **Verify** $h \ge 10 d_{\mathrm{max}}$ **and plot the instrument measurable window first:** Always overlay low-torque $(M_{\mathrm{min}})$ and sample-inertia — with $Re_{\mathrm{crit}}$ or $Ta_{\mathrm{crit}}$ — limits on $(\dot\gamma, \eta)$ plots before interpreting low-rate upturns as yield stresses or high-rate upturns as shear thickening.
- **Turn on non-Newtonian kinematic corrections:** Use Soskey–Winter (Eq. 2.1) for parallel plates, Krieger–Elrod (Eq. 2.2) for wide-gap Couette cells, and Bagley *followed by* Weissenberg–Rabinowitsch (Eqs. 2.4-2.5) for capillary extrusion.
- **Test concentrated dispersions at two gaps or on roughened surfaces:** Superposition of Soskey–Winter curves at two distinct gaps — with $h_1$ and $h_2 = 2 h_1$ — proves absence of wall slip; systematic rightward shift at smaller gap diagnoses wall slip immediately.

<details>
<summary><b>Self-Check Question 1:</b> During a high-rate steady-shear sweep of a $2.0\ \mathrm{mPa\cdot s}$ aqueous inkjet ink $(\rho = 1020\ \mathrm{kg\cdot m^{-3}})$ in a concentric-cylinder cell, apparent viscosity stays completely flat at $2.0\ \mathrm{mPa\cdot s}$ from $10$ to $180\ \mathrm{s^{-1}}$ and then rises smoothly to $3.8\ \mathrm{mPa\cdot s}$ at $800\ \mathrm{s^{-1}}$. Should you report shear thickening to the printhead design team?</summary>

No — verify the inertial Taylor-vortex threshold first. In a rotating inner-bob Couette cell, centrifugal acceleration destabilizes laminar circular flow into toroidal Taylor vortices once the Taylor number $Ta = \Omega^2 R_i (R_o - R_i)^3 / \nu^2 \gtrsim 1700$ — where $\nu = \mu / \rho \approx 1.96 \times 10^{-6}\ \mathrm{m^2\cdot s^{-1}}$. Advective momentum transport by the vortices adds extra torque above laminar shear, producing an **apparent shear-thickening upturn** that scales with gap width $(R_o - R_i)^{3/2}$. Re-running the ink in a narrow double-gap fixture (halving the gap) pushes genuine inertial onset nearly threefold higher in shear rate: if the upturn shifts to higher $\dot\gamma$, it was an inertial vortex artifact rather than constitutive dilatancy.
</details>

<details>
<summary><b>Self-Check Question 2:</b> Why do experimentalists check for wall slip using parallel plates at two gaps — with $h_1 = 0.6\ \mathrm{mm}$ and $h_2 = 1.2\ \mathrm{mm}$ — rather than running a single cone-and-plate test?</summary>

A cone-and-plate fixture has a fixed truncated apex setting a single local gap profile $h(r) = r\beta$. When wall slip $u_s(\tau)$ occurs in a cone-and-plate geometry, the apparent local shear rate becomes $\dot\gamma_{\mathrm{app}}(r) = \Omega / \beta = \dot\gamma_{\mathrm{true}}(r) + 2 u_s / (r\beta)$, which destroys spatial uniformity of shear rate and stress — slip dominates near the small-gap apex $r \to 0$ — while giving the operator no independent gap knob at fixed fixture angle. Parallel plates let you run two independent sweeps at $h_1$ and $h_2$ — both clearing $h \ge 10 d_{\mathrm{max}}$; by Eq. (2.6), slip reveals itself unambiguously as a $1 / h$-dependent separation at matched rim stress $\tau_R$.
</details>

<details>
<summary><b>Self-Check Question 3:</b> While inspecting a four-die Bagley plot — with $\Delta P$ versus $L / R$ at fixed $\dot\gamma_a = 2000\ \mathrm{s^{-1}}$ — for an injection-molding polypropylene grade, you notice that the points at $L / R = 5, 10, 20$ form a clean straight line, whereas the longest die — with $L / R = 40$, operating at $\Delta P = 45\ \mathrm{MPa}$ — droops $12\%$ *below* the linear trend. What physical mechanism causes downward Bagley curvature at high $L / R$, and how should you analyze the dataset?</summary>

Downward curvature of $\Delta P$ versus $L / R$ at high shear rate and large $L / R$ is the classic signature of **viscous shear heating** along the capillary wall (high Brinkman number $Br = \eta V^2 / (k_T \Delta T_{\mathrm{ref}})$ values). Because shear rate peaks right at the die wall while thermal conductivity $k_T \approx 0.15\ \mathrm{W\cdot m^{-1}\cdot K^{-1}}$ of polyolefins is low, longer residence distance $L$ allows the near-wall melt temperature to rise by $5$ to $15\ \mathrm{K}$, locally lowering wall viscosity and reducing pressure gradient $dP / dz$ toward the exit of the $L / R = 40$ die. Conversely, *upward* curvature indicates piezoviscous pressure thickening $(\eta \propto e^{\alpha_P P})$. When viscous heating bends the $L / R = 40$ point downward, evaluate the isothermal Bagley slope across the shorter linear window $L / R \in \{5, 10, 20\}$ (or apply a non-isothermal Nahme–Brinkman correction) rather than forcing a single straight line through $L / R = 40$, which would artificially flatten the slope $2\tau_w$ and inflate the intercept $\Delta P_{\mathrm{ends}}$.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify]** **Capillary Constitutive Parameter Distortion Audit:** Fit the four-parameter Carreau model (`fitting.fit_flow_curve(..., "carreau", p0=[3000, 0.0, 0.3, 0.3])`) to `polymer_melt_capillary.csv` three ways: (a) raw single-die data at $L/R = 10$, (b) Bagley-corrected wall stress paired with apparent rate $\dot\gamma_a$, and (c) full Bagley + Weissenberg–Rabinowitsch data $(\dot\gamma_w, \tau_w)$. Compare maximum relative viscosity prediction error over the measured rate domain $[15, 2500]\ \mathrm{s^{-1}}$ against the generating Carreau melt (where $\eta_0 = 3000\ \mathrm{Pa\cdot s}$, $\lambda = 0.30\ \mathrm{s}$, and $n = 0.30$ hold), and explain why capillary data starting at $\dot\gamma_w > 10\ \mathrm{s^{-1}}$ cannot uniquely identify $\eta_0$ without low-rate rotational data.
2. **[Diagnose]** **Taylor-Vortex Onset versus Low-Torque Window in Couette Cells:** In a concentric-cylinder cell (with $R_i = 12.5\ \mathrm{mm}$, $R_o = 13.6\ \mathrm{mm}$, immersed length $L = 37.5\ \mathrm{mm}$, and minimum torque $M_{\mathrm{min}} = 0.10\ \mathrm{\mu N\cdot m}$ spec), laminar azimuthal Couette flow destabilizes into Taylor vortices when $Ta = \Omega^2 R_i (R_o - R_i)^3 / \nu^2 \ge 1700$, where $\nu = \mu / \rho$. Compute the minimum valid shear rate (low-torque limit) and maximum valid shear rate (Taylor-vortex onset) for water (with $\mu = 1.0\ \mathrm{mPa\cdot s}$ and $\rho = 1000\ \mathrm{kg\cdot m^{-3}}$ properties) and for a $50\ \mathrm{wt\%}$ aqueous glycerol calibration oil (with $\mu = 6.0\ \mathrm{mPa\cdot s}$ and $\rho = 1126\ \mathrm{kg\cdot m^{-3}}$ properties).
3. **[Extend — Implement It Yourself]** **Weighted Mooney Regression & Sub-Yield Slip Recovery:** Write a standalone function `mooney_plates_manual(gaps_m, apparent_rates)` that fits Eq. (2.6) by ordinary linear least squares in $x = 1/h$ and returns `(true_rate, slip_velocity, r_squared)`. Verify exact agreement with `geometry.mooney(..., kind="plates")` across all stress levels in `toothpaste_plates_slip.csv`, and demonstrate how subtracting the recovered Navier slip coefficient $\beta_s = u_s / \tau_R$ evaluated from the sub-yield regime $(\tau_R < 120\ \mathrm{Pa})$ reconstructs the true bulk Herschel–Bulkley curve at $h = 0.5\ \mathrm{mm}$ above yield.
"""
    ),
]
