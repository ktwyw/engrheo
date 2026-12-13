"""Chapter 06: Thixotropy — Hysteresis Artifacts, Rest-Probe Step Tests, and Gel Strength."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(6)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

In Chapters 03 and 04, we treated shear-thinning and yield-stress fluids as *memoryless*: changing the imposed shear rate $\dot\gamma$ shifted viscosity or shear stress instantaneously along a single steady flow curve $\tau(\dot\gamma)$. In industrial practice, however, most concentrated particulate dispersions—architectural paints, oilfield drilling muds, Portland cement grouts, waxy crude oils, fumed-silica adhesives, and tomato or cocoa purees—possess fragile colloidal networks built by van der Waals attraction, hydrogen bonding, or depletion flocculation. Under high shear, hydrodynamic drag breaks flocs down over seconds to minutes; at rest, Brownian motion re-aggregates particles back into a space-spanning gel. This **isothermal, reversible, time-dependent decrease of viscosity (or yield strength) under shear and recovery at rest** is defined strictly as **thixotropy** (Barnes 1997; Mewis & Wagner 2009).

Balancing breakdown kinetics against rebuild kinetics sits at the heart of suspension formulation and hydraulic equipment sizing:

1. **Architectural coatings — the leveling vs. sag window:** When a painter applies latex wall paint by brush or airless spray [$\dot\gamma \sim 10^3$ to $10^4\ \mathrm{s^{-1}}$], rapid structural breakdown lowers viscosity below $0.1\ \mathrm{Pa\cdot s}$ so droplets atomize and spread cleanly. Immediately after deposition on a vertical wall, gravity imposes a tiny downward shear stress $\tau_{\mathrm{grav}} = \rho g h \approx 1$ to $3\ \mathrm{Pa}$ across a wet film thickness $h \approx 100$ to $250\ \mathrm{\mu m}$. If structural rebuild is *too fast* [$< 1\ \mathrm{s}$], surface tension cannot flatten brush ridges and unsightly brush marks freeze in place; if rebuild is *too slow* [$> 60\ \mathrm{s}$], the de-structured film slumps downward in tears and curtains before $\tau_{y,\mathrm{eff}}(t)$ climbs above $\rho g h$.
2. **Offshore drilling muds — cuttings suspension vs. pump surge pressure:** While rotary drilling circulates bentonite or invert-emulsion mud up a wellbore annulus, low viscosity minimizes parasitic friction pressure loss. The moment pumps stop to thread a new $9\ \mathrm{m}$ stand of drill pipe, the mud must rapidly gel to prevent dense barite weighting agent and rock cuttings from settling onto the drill bit—yet if quiescent gelation grows unchecked during an extended trip, the mud pump pressure required to break circulation can fracture a weak subterranean formation.
3. **Subsea waxy crude, mineral tailings, and grout pipelines:** During normal turbulent or high-shear pumping, flocculated wax crystals or cementitious hydrate bridges remain sheared apart. After an unplanned power outage lasting ten to sixty minutes, silent structural recovery transforms miles of liquid slurry into a continuous solid plug whose restart pressure drop $\Delta P_{\mathrm{start}}$ is governed by rebuilt static yield strength rather than steady flowing viscosity.

Because stress in a thixotropic fluid depends on its entire *prior shear history*, industrial quality-control sheets that report the enclosed area of a triangular up-and-down shear-rate ramp (**hysteresis loop**) routinely mislead engineers. As we demonstrate quantitatively in this chapter, hysteresis loop area mixes intrinsic material constants with arbitrary operator ramp duration $t_{\mathrm{ramp}}$, compresses key yield dynamics into a tiny low-rate corner of wide linear sweeps, and cannot distinguish thixotropy from viscoelastic lag without dedicated **rest-and-probe step protocols**.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate scalar structural-kinetics ODEs coupling network integrity $\lambda(t) \in [0, 1]$, latent static structural yield strength $\tau_{y,\mathrm{eff}}(t) = \lambda(t)\tau_y$, and active shear traction $\tau(\lambda, \dot\gamma)$ [which vanishes identically at rest where $\dot\gamma = 0$], explain why rapid structural scission produces non-monotonic Coussot-type equilibrium flow curves, derive pipeline static restart pressure $\Delta P_{\mathrm{start}} = 4 \tau_{y,\mathrm{eff}} L / D$ from axial equilibrium, and separate thixotropy from viscoelastic ramp-lag or rheopexy.
- **Algorithmic & Practical:** Implement exact piecewise-exponential structural integration in NumPy, diagnose why explicit forward Euler integration turns unstable under stiff high-shear breakdown, and mask zero-rate rest intervals during log-residual nonlinear least-squares regression.
- **Verification:** Perform an explicit SI hand calculation of quiescent gel rebuild and pipeline restart pressure, quantify why shear-only step protocols suffer $>100\%$ parameter collinearity whereas rest-probe protocols recover all five parameters within $\sim 2\%$ on `cement_paste_step_test.csv`, and prove the non-monotonic protocol dependence of hysteresis loop area.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Scalar Structural-Kinetics Constitutive Model

Following Moore (1959), Houska (1981), and Mewis & Wagner (2009), we condense the average bond connectivity of a flocculated colloidal network into a single dimensionless scalar **structure parameter** $\lambda(t) \in [0, 1]$:
- $\lambda = 1$ represents the fully percolated, space-spanning network reached after long quiescent rest;
- $\lambda = 0$ represents complete dispersion into isolated primary particles under intense shear.

At constant temperature, $\lambda(t)$ evolves through a first-order kinetic competition between Brownian/colloidal re-aggregation [proportional to the fraction of broken bonds $1 - \lambda$] and shear-induced bond scission [proportional to both the shear-rate magnitude $\lvert\dot\gamma(t)\rvert$ and the fraction of intact bonds $\lambda$]:

$$\frac{d\lambda}{dt} = k_b (1 - \lambda) - k_d \lvert\dot\gamma(t)\rvert \lambda \tag{6.1}$$

Examine the physical units and timescales of the two kinetic constants in Eq. (6.1):
- $k_b \ge 0$ in $\mathrm{s^{-1}}$ is the **quiescent rebuild rate constant**, defining the intrinsic rest recovery timescale $\tau_{\mathrm{build}} = 1 / k_b$ (in seconds).
- $k_d \ge 0$ [dimensionless, i.e., per unit shear strain $\mathrm{rad^{-1}}$] is the **shear breakdown constant**: multiplying $k_d$ by $\lvert\dot\gamma\rvert$ gives the breakdown rate $k_d \lvert\dot\gamma\rvert$ in $\mathrm{s^{-1}}$ and the shear-dependent breakdown timescale $\tau_{\mathrm{break}}(\dot\gamma) = 1 / (k_d \lvert\dot\gamma\rvert)$. Equivalently, $1/k_d$ is the characteristic accumulated shear strain $\gamma_{\mathrm{break}}$ required to rupture an intact floc when $k_d \lvert\dot\gamma\rvert \gg k_b$.
- Their dimensionless ratio $Th_{\dot\gamma} = k_d \lvert\dot\gamma\rvert / k_b = \tau_{\mathrm{build}} / \tau_{\mathrm{break}}(\dot\gamma)$ acts as a kinetic Péclet or Moore number comparing shear scission rate against Brownian rebuild rate.

To connect microstructure $\lambda(t)$ to measurable mechanical stress without physical contradiction at rest, we must distinguish two quantities carefully:
1. The **latent static structural yield strength** $\tau_{y,\mathrm{eff}}(\lambda) = \lambda \tau_y \ge 0$, which measures the maximum shear stress the current network *could* withstand before yielding—a material state property that exists and grows silently even while the sample sits motionless; and
2. The **active shear stress** $\tau(\lambda, \dot\gamma)$ actually transmitted across the rheometer plates under imposed shear rate $\dot\gamma$:

$$\tau_{y,\mathrm{eff}}(\lambda) = \lambda \tau_y, \qquad \tau(\lambda, \dot\gamma) = \begin{cases} \operatorname{sgn}(\dot\gamma) \lambda \tau_y + (\eta_{\infty} + \Delta\eta \lambda)\dot\gamma, & \dot\gamma \ne 0, \\ 0, & \dot\gamma = 0 \end{cases} \tag{6.2}$$

Here $\tau_y$ [in $\mathrm{Pa}$] is the fully structured yield stress at $\lambda = 1$, $\eta_{\infty}$ [in $\mathrm{Pa\cdot s}$] is the high-shear hydrodynamic viscosity of completely broken primary particles at $\lambda = 0$, and $\Delta\eta$ [in $\mathrm{Pa\cdot s}$] is the extra structural plastic viscosity contributed by intact flocs [$\eta_{\mathrm{str}}(\lambda) = \eta_{\infty} + \Delta\eta \lambda$]. Why must active shear stress equal zero when a controlled-rate rheometer holds $\dot\gamma = 0$ during a rest stage? Just like dry Coulomb friction on a horizontal table with zero pushing force, a yield threshold $\lvert\tau\rvert \le \tau_{y,\mathrm{eff}}$ is a *passive resistance ceiling*, not a motor: when zero deformation rate is imposed following stress relaxation, active traction vanishes [$\tau = 0\ \mathrm{Pa}$] while $\tau_{y,\mathrm{eff}}(t) = \lambda(t)\tau_y$ climbs unseen in the background, revealing itself as a sharp stress peak the instant a nonzero probe rate $\dot\gamma_{\mathrm{probe}} > 0$ starts.

### 2.2 Analytical Step Solution & Non-Monotonic Coussot-Type Equilibrium Flow Curves

On any time interval $[t_0, t]$ where $\lvert\dot\gamma\rvert$ is held constant, Eq. (6.1) rearranges into the standard linear constant-coefficient form $d\lambda/dt + (k_b + k_d \lvert\dot\gamma\rvert)\lambda = k_b$, with exact analytical solution:

$$\lambda_{\mathrm{eq}}(\lvert\dot\gamma\rvert) = \frac{k_b}{k_b + k_d \lvert\dot\gamma\rvert} = \frac{1}{1 + (k_d / k_b)\lvert\dot\gamma\rvert}, \qquad \lambda(t) = \lambda_{\mathrm{eq}} + \left(\lambda(t_0) - \lambda_{\mathrm{eq}}\right)\exp\left[-(k_b + k_d \lvert\dot\gamma\rvert)(t - t_0)\right] \tag{6.3a}$$

Notice the striking **kinetic asymmetry** built into Eq. (6.3a):
- **Stepping up to high shear (**$k_d \lvert\dot\gamma\rvert \gg k_b$**):** The exponential relaxation rate is $k_{\mathrm{eff}} = k_b + k_d \lvert\dot\gamma\rvert \approx k_d \lvert\dot\gamma\rvert$, so breakdown occurs in fractions of a second.
- **Stepping down to quiescent rest (**$\dot\gamma = 0$**):** Because $k_d \lvert\dot\gamma\rvert = 0$, the relaxation rate collapses to $k_{\mathrm{eff}} = k_b$ alone, giving $\lambda(t_{\mathrm{rest}}) = 1 - (1 - \lambda_0)\exp(-k_b t_{\mathrm{rest}})$. Breakdown is strain-driven and fast; quiescent rebuild is diffusion-driven and slow.

Substituting $\lambda_{\mathrm{eq}}(\dot\gamma)$ for $\dot\gamma > 0$ into Eq. (6.2) defines the steady-state **equilibrium flow curve**:

$$\tau_{\mathrm{eq}}(\dot\gamma) = \frac{\tau_y + \Delta\eta \dot\gamma}{1 + (k_d / k_b)\dot\gamma} + \eta_{\infty}\dot\gamma \tag{6.3b}$$

Differentiating Eq. (6.3b) with respect to $\dot\gamma$ reveals an essential physical phenomenon in thixotropic yield-stress pastes (Coussot 2005; Bonn et al. 2017):

$$\frac{d\tau_{\mathrm{eq}}}{d\dot\gamma} = \eta_{\infty} + \frac{\Delta\eta - (k_d / k_b)\tau_y}{\left[1 + (k_d / k_b)\dot\gamma\right]^2}, \qquad \left.\frac{d\tau_{\mathrm{eq}}}{d\dot\gamma}\right|_{\dot\gamma \to 0^+} = \eta_{\infty} + \Delta\eta - \frac{k_d}{k_b}\tau_y \tag{6.3c}$$

Whenever structural yield breakdown outpaces viscous drag at low shear rates—specifically when $(k_d / k_b)\tau_y > \eta_{\infty} + \Delta\eta$—the equilibrium curve $\tau_{\mathrm{eq}}(\dot\gamma)$ **dips downward initially** [$d\tau_{\mathrm{eq}}/d\dot\gamma < 0$] from $\tau_y$ at $\dot\gamma \to 0^+$ down to a local minimum stress $\tau_{\min} < \tau_y$ at a critical shear rate $\dot\gamma_{\mathrm{crit}}$, before turning upward with asymptotic slope $\eta_{\infty}$ at high shear rates. Physically, increasing $\dot\gamma$ slightly above zero destroys so many yield-bearing floc bridges that total steady stress *falls* even though hydrodynamic drag $\eta_{\infty}\dot\gamma$ is rising. In a controlled-stress pipe or Couette flow, no homogeneous steady state is mechanically stable on the negative-slope branch $0 < \dot\gamma < \dot\gamma_{\mathrm{crit}}$, causing the suspension to jump discontinuously from rest [$\dot\gamma = 0$] to fast flow [$\dot\gamma > \dot\gamma_{\mathrm{crit}}$]—known as **viscosity bifurcation**—or split into coexisting static and flowing **shear bands**.

### 2.3 Self-Contained Derivation of Pipeline Static Restart Pressure

Suppose a straight cylindrical pipeline of inner diameter $D$ and length $L$ circulates a thixotropic grout or waxy crude at wall shear rate $\dot\gamma_0$, maintaining steady broken structure $\lambda_0 = \lambda_{\mathrm{eq}}(\dot\gamma_0)$, until an emergency shutdown halts flow for duration $t_{\mathrm{rest}}$. During shutdown, Eq. (6.3a) with $\dot\gamma = 0$ rebuilds structure uniformly across the quiescent column to $\lambda(t_{\mathrm{rest}}) = 1 - (1 - \lambda_0)\exp(-k_b t_{\mathrm{rest}})$, raising static yield strength to $\tau_{y,\mathrm{eff}}(t_{\mathrm{rest}}) = \lambda(t_{\mathrm{rest}})\tau_y$.

Draw a cylindrical free-body control volume occupying the entire fluid plug of radius $R = D/2$ and length $L$ at the instant just prior to incipient yielding [$\dot\gamma = 0$, zero acceleration, horizontal pipe]:
- Upstream restart pump pressure acts across the circular cross-section $A_c = \pi D^2 / 4$, exerting axial driving force $F_{\mathrm{drive}} = \Delta P_{\mathrm{start}}(\pi D^2 / 4)$.
- Cohesive wall shear resistance acts across the cylindrical wetted perimeter $A_w = \pi D L$, opposing motion with maximum static force $F_{\mathrm{resist}} = \tau_{y,\mathrm{eff}}(t_{\mathrm{rest}})(\pi D L)$.

Equating driving and resisting forces yields the fundamental **static pipeline restart pressure** equation:

$$\Delta P_{\mathrm{start}}\left(\frac{\pi D^2}{4}\right) = \tau_{y,\mathrm{eff}}(t_{\mathrm{rest}})(\pi D L) \implies \Delta P_{\mathrm{start}}(t_{\mathrm{rest}}) = \frac{4 \tau_{y,\mathrm{eff}}(t_{\mathrm{rest}}) L}{D} = \frac{4 \lambda(t_{\mathrm{rest}}) \tau_y L}{D} \tag{6.4}$$

Notice how $\Delta P_{\mathrm{start}}$ scales linearly with $L / D$ (which easily exceeds $4000$ to $10^5$ in industrial transfer lines), converting a modest $25\ \mathrm{Pa}$ laboratory yield strength into multiple bars of required pump head.

### 2.4 Diagnostic Separation: Thixotropy vs. Viscoelastic Ramp-Lag vs. Rheopexy

Because operators frequently confuse three distinct time-dependent signatures on shear-rate ramps, keep the following diagnostic matrix on hand whenever auditing experimental curves:

| Observable / Protocol Signature | Thixotropic Breakdown | Viscoelastic Ramp-Lag Artifact | Anti-Thixotropy (Rheopexy) |
| :--- | :--- | :--- | :--- |
| **Triangular ramp loop orientation** | Clockwise (`up` curve above `down` curve) when $t_{\mathrm{ramp}} \sim \tau_{\mathrm{break}}$ | Counter-clockwise (`down` curve above `up` curve) when $t_{\mathrm{ramp}} \lesssim \tau_{\mathrm{ve}}$ because elastic stress lags $\dot\gamma(t)$ | Counter-clockwise (`down` above `up`) persisting even under slow stepped schedules |
| **Step-up in shear rate (**$\dot\gamma_1 \to \dot\gamma_2$**)** | Instantaneous viscous stress jump followed by monotonic decay over $(k_b + k_d \dot\gamma_2)^{-1}$ | Smooth exponential build-up over $\tau_{\mathrm{ve}}$ (plus transient overshoot at $Wi > 1$ before steady plateau) | Slow stress *growth* over tens to hundreds of seconds as gentle shear promotes orthokinetic collisions |
| **Quiescent rest + low-rate probe** | Active stress vanishes at rest; longer rest produces a *larger* startup yield peak $\lambda(t_{\mathrm{rest}})\tau_y$ | Stored elastic stress relaxes to zero over $\tau_{\mathrm{ve}}$; longer rest does *not* build static yield strength | Quiescent rest *relaxes* shear-induced aggregates back toward a softer baseline |

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $\lambda(t), \lambda_{\mathrm{eq}}$ | Instantaneous and steady-state dimensionless structure parameter $\in [0, 1]$ | $-$ |
| $\tau_y, \tau_{y,\mathrm{eff}}$ | Fully structured yield stress and instantaneous yield threshold $\lambda \tau_y$ | $\mathrm{Pa}$ |
| $\eta_{\infty}, \Delta\eta$ | Fully broken high-shear viscosity and structural viscosity increment | $\mathrm{Pa\cdot s}$ |
| $k_b, k_d$ | Quiescent rebuild rate constant and shear-strain breakdown constant | $\mathrm{s^{-1}},\ -$ |
| $\tau_{\mathrm{build}}, \tau_{\mathrm{break}}$ | Quiescent rebuild time $1/k_b$ and shear breakdown time $1/(k_d\lvert\dot\gamma\rvert)$ | $\mathrm{s}$ |
| $t_{\mathrm{ramp}}, t_{\mathrm{rest}}$ | Single-leg ramp duration and quiescent shutdown duration | $\mathrm{s}$ |
| $D, L, \Delta P_{\mathrm{start}}$ | Pipe inner diameter, pipe length, and static restart pressure drop | $\mathrm{m},\ \mathrm{m},\ \mathrm{Pa}$ |

### Worked Engineering Hand Calculation

Let us check a complete pipeline shutdown-and-restart scenario by hand for a $w/c = 0.45$ cementitious grout with parameters $\tau_y = 25.0\ \mathrm{Pa}$, $\eta_{\infty} = 0.10\ \mathrm{Pa\cdot s}$, $\Delta\eta = 1.50\ \mathrm{Pa\cdot s}$, $k_b = 0.010\ \mathrm{s^{-1}}$ [$\tau_{\mathrm{build}} = 100\ \mathrm{s}$], and $k_d = 0.020$, pumped through a grout line of inner diameter $D = 0.050\ \mathrm{m}$ and length $L = 200\ \mathrm{m}$:

1. **Steady circulating state at** $\dot\gamma_0 = 100\ \mathrm{s^{-1}}$: From Eq. (6.3a), the kinetic ratio is $(k_d / k_b)\dot\gamma_0 = (0.020 / 0.010)\times 100 = 200$, giving broken circulating structure
   $$\lambda_0 = \frac{0.010}{0.010 + 0.020 \times 100} = \frac{0.010}{2.010} = 0.004975$$
   While circulating at $100\ \mathrm{s^{-1}}$, active wall shear stress is $\tau = 0.004975(25.0) + [0.10 + 1.50(0.004975)]\times 100 = 0.124 + 10.746 = 10.87\ \mathrm{Pa}$, and latent yield strength is tiny [$\tau_{y,\mathrm{eff}} = 0.124\ \mathrm{Pa}$].
2. **Silent rebuild during a** $5\ \mathrm{min}$ **(**$t_{\mathrm{rest}} = 300\ \mathrm{s}$**) shutdown:** With $\dot\gamma = 0$, active shear stress drops to $\tau = 0\ \mathrm{Pa}$, while $k_b t_{\mathrm{rest}} = 0.010 \times 300 = 3.00$ rebuild time constants elapse [$\exp(-3.00) = 0.04979$]:
   $$\lambda(300\ \mathrm{s}) = 1 - (1 - 0.004975)\exp(-3.00) = 1 - 0.995025 \times 0.049787 = 0.9505$$
   Latent static yield strength climbs almost two hundredfold during the $5\ \mathrm{min}$ pause, reaching $\tau_{y,\mathrm{eff}}(300\ \mathrm{s}) = 0.9505 \times 25.0 = 23.76\ \mathrm{Pa}$ [$95\%$ of its saturated $25.0\ \mathrm{Pa}$ ceiling].
3. **Rheometer** $1\ \mathrm{s^{-1}}$ **startup probe stress vs.** $200\ \mathrm{m}$ **pipeline restart pressure:** If a laboratory vane rheometer steps to $\dot\gamma_{\mathrm{probe}} = 1.0\ \mathrm{s^{-1}}$ immediately after a $300\ \mathrm{s}$ rest from $\lambda \approx 0.95$, initial active stress jumps to $\tau(t_{\mathrm{probe}}^+) = 23.76 + (0.10 + 1.50 \times 0.9505)(1.0) = 25.29\ \mathrm{Pa}$. Meanwhile, in the $200\ \mathrm{m}$ grout line [$4 L / D = 4 \times 200 / 0.050 = 16000$], Eq. (6.4) requires static restart pressure
   $$\Delta P_{\mathrm{start}}(300\ \mathrm{s}) = 16000 \times 23.76\ \mathrm{Pa} = 3.802\times 10^5\ \mathrm{Pa} = 380.2\ \mathrm{kPa} = 3.80\ \mathrm{bar}$$
   compared with only $16000 \times 0.124\ \mathrm{Pa} = 1.99\ \mathrm{kPa}$ [$0.02\ \mathrm{bar}$] of yield threshold after an instantaneous $0\ \mathrm{s}$ hiccup.
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

How should we integrate Eq. (6.1) numerically across multi-stage step tests and continuous ramps? Consider a discrete schedule $(t_k, \dot\gamma_k)$ where shear rate is piecewise constant on each sampling interval $[t_k, t_{k+1})$ of width $\Delta t_k = t_{k+1} - t_k$. Applying the exact analytical exponential update Eq. (6.3a) across each cell gives:

$$\lambda_{k+1} = \lambda_{\mathrm{eq},k} + (\lambda_k - \lambda_{\mathrm{eq},k})\exp\left[-k_{\mathrm{eff},k} \Delta t_k\right], \qquad k_{\mathrm{eff},k} = k_b + k_d \lvert\dot\gamma_k\rvert, \qquad \lambda_{\mathrm{eq},k} = \frac{k_b}{k_{\mathrm{eff},k}} \tag{6.5}$$

[with $\lambda_{k+1} = \lambda_k$ in the degenerate limit $k_{\mathrm{eff},k} = 0$]. Compare Eq. (6.5) against naive explicit forward Euler stepping, $\lambda_{k+1} = \lambda_k + \Delta t_k [k_b(1 - \lambda_k) - k_d \lvert\dot\gamma_k\rvert \lambda_k] = (1 - k_{\mathrm{eff},k}\Delta t_k)\lambda_k + k_b \Delta t_k$:
- **Numerical stiffness at high shear rates:** During a $100\ \mathrm{s^{-1}}$ breakdown stage with $k_b = 0.01\ \mathrm{s^{-1}}$ and $k_d = 0.02$, we have $k_{\mathrm{eff}} = 2.01\ \mathrm{s^{-1}}$ [$\tau_{\mathrm{eff}} \approx 0.498\ \mathrm{s}$], whereas the total rest-probe experiment runs for $1200\ \mathrm{s}$—a $2400:1$ timescale ratio. If data are logged at a routine $1\ \mathrm{Hz}$ or $0.5\ \mathrm{Hz}$ rate [$\Delta t = 1.0$ to $2.0\ \mathrm{s}$], the explicit amplification factor $1 - k_{\mathrm{eff}}\Delta t$ turns negative once $\Delta t > 1/k_{\mathrm{eff}} \approx 0.50\ \mathrm{s}$ [violating physical positivity $\lambda \in [0, 1]$] and explodes in alternating oscillations once $\Delta t > 2/k_{\mathrm{eff}} \approx 0.995\ \mathrm{s}$.
- **Unconditional exactness & positivity of Eq. (6.5):** Because $\exp(-k_{\mathrm{eff},k}\Delta t_k) \in (0, 1]$ for all $\Delta t_k \ge 0$ and $\lambda_{\mathrm{eq},k} \in [0, 1]$, Eq. (6.5) forms a convex combination of $\lambda_k$ and $\lambda_{\mathrm{eq},k}$, guaranteeing $\lambda_{k+1} \in [0, 1]$ with zero truncation error on piecewise-constant schedules for any time step $\Delta t_k$. For continuously varying ramps $\dot\gamma(t)$ where $k_{\mathrm{eff}}(t)$ changes smoothly within each step, `engrheo.thixotropy.hysteresis_loop` integrates Eq. (6.1) with an L-stable implicit Radau IIA stiff ODE solver (`scipy.integrate.solve_ivp(..., method="Radau")`).

> **Numerical & Experimental Watch-Outs:**
> - **Zero active stress during rest (`rate == 0`):** Because $\tau(\lambda, 0) = 0$ identically throughout quiescent rest intervals in Eq. (6.2), evaluating relative residuals $(\tau_{\mathrm{fit}} - \tau_{\mathrm{obs}})/\tau_{\mathrm{obs}}$ or logarithmic residuals $\ln(\tau_{\mathrm{fit}} / \tau_{\mathrm{obs}})$ across unmasked arrays divides zero by zero (`NaN`), aborting `scipy.optimize.least_squares`. Always march the ODE state $\lambda(t)$ continuously *through* the entire rest window, then slice residuals exclusively at active shearing indices (`active = np.abs(rate) > 0`).
> - **Parameter collinearity in shear-only step tests:** Attempting to fit all five parameters $(\tau_y, \eta_{\infty}, \Delta\eta, k_b, k_d)$ to high-rate steps alone [such as $10 \to 100 \to 10\ \mathrm{s^{-1}}$] leaves $k_b$ and $\tau_y$ practically unidentifiable: whenever $k_d \dot\gamma \gg k_b$, steady structure obeys $\lambda_{\mathrm{eq}} \approx (k_b / k_d) / \dot\gamma$, so yield stress enters $\tau$ only as the lumped product $(k_b / k_d)\tau_y / \dot\gamma$. Including a zero-rate rest window followed by a low-rate probe [$\dot\gamma_{\mathrm{probe}} \sim 0.5$ to $1\ \mathrm{s^{-1}}$] breaks that degeneracy cleanly.
> - **Wall slip and phase migration in smooth geometries:** Smooth concentric cylinders or plates form thin particle-depleted solvent layers that slip at stresses well below true $\tau_{y,\mathrm{eff}}$ upon restart; always specify a four- or six-bladed **vane-in-cup** or serrated geometry for rest-probe characterization of pastes, grouts, and drilling muds.
> - **Reversible thixotropy vs. irreversible chemical curing:** In Portland cement or two-part adhesives, verify reversibility by repeating the high-shear pre-conditioning step at the end of the protocol; if the final high-shear plateau exceeds the initial plateau, chemical hydration is adding irreversible bonds alongside physical flocculation.

### Computational Roadmap

Our self-verifying computational study unfolds in three cells:
1. **Cell 1 (`Inside the Algorithm`):** Codes `simulate_thixotropy_scratch` directly from Eqs. (6.2) and (6.5) and verifies machine-precision agreement [$10^{-13}$] against `engrheo.thixotropy.simulate` across positive shear, zero-rate rest [confirming $\tau = 0$ while $\tau_{y,\mathrm{eff}} > 0$], and reverse negative shear.
2. **Cell 2 (`Case Study 1 — Paint Hysteresis Loop Artifact`):** Analyzes `paint_hysteresis_loop.csv`, zooming Figure 6.1(a) onto the low-to-moderate shear window where the upward yield overshoot peak, enclosed hysteresis loop, and non-monotonic Coussot-type equilibrium dip occur, while sweeping $t_{\mathrm{ramp}}$ over nearly seven decades in Figure 6.1(b) to prove loop area varies by almost two orders of magnitude for one fixed fluid.
3. **Cell 3 (`Case Study 2 — Cement Paste Rest-Probe Design & Pipeline Restart`):** Contrasts covariance parameter uncertainties on `cement_paste_step_test.csv` with and without the quiescent rest-probe stages, computes pipeline restart pressures across $10\ \mathrm{s}$ to $1\ \mathrm{h}$ shutdowns, and visualizes active stress versus silent yield rebuild in Figure 6.2.
"""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, thixotropy as th"]),
    code(
        r"""# Inside the Algorithm: exact piecewise-exponential structural integrator from scratch
def simulate_thixotropy_scratch(prm: th.Params, t: np.ndarray, rate: np.ndarray, lam0: float = 1.0) -> dict:
    # Exact interval solution of d(lam)/dt = k_b(1 - lam) - k_d |rate| lam with rest-aware stress
    lam = np.empty_like(t, dtype=float)
    lam[0] = lam0
    for i in range(t.size - 1):
        k_eff = prm.k_build + prm.k_break * abs(float(rate[i]))
        lam_eq = prm.k_build / k_eff if k_eff > 0.0 else lam[i]
        lam[i + 1] = lam_eq + (lam[i] - lam_eq) * np.exp(-k_eff * (t[i + 1] - t[i]))
    tau_y_eff = lam * prm.tau_y
    tau_active = np.where(
        rate == 0.0,
        0.0,
        np.sign(rate) * tau_y_eff + (prm.eta_inf + prm.d_eta * lam) * rate,
    )
    return {"structure": lam, "yield_stress": tau_y_eff, "stress": tau_active}


# Test across positive shear, zero-rate rest, and negative (reverse) shear
p_demo = th.Params(tau_y=25.0, eta_inf=0.1, d_eta=1.5, k_build=0.01, k_break=0.02)
t_demo = np.linspace(0.0, 40.0, 41)
rate_demo = np.where(t_demo < 10.0, 20.0, np.where(t_demo < 30.0, 0.0, -5.0))

out_scratch = simulate_thixotropy_scratch(p_demo, t_demo, rate_demo, lam0=1.0)
out_lib = th.simulate(p_demo, t_demo, rate_demo, lam0=1.0)

assert np.allclose(out_scratch["structure"], out_lib["structure"], rtol=1e-13, atol=1e-13)
assert np.allclose(out_scratch["yield_stress"], out_lib["yield_stress"], rtol=1e-13, atol=1e-13)
assert np.allclose(out_scratch["stress"], out_lib["stress"], rtol=1e-13, atol=1e-13)
assert np.all(out_lib["stress"][(t_demo >= 10.0) & (t_demo < 30.0)] == 0.0)
assert np.all(out_lib["yield_stress"][(t_demo >= 10.0) & (t_demo < 30.0)] > 0.0)
print("Exact interval integrator matches engrheo.thixotropy.simulate across +rate, rest (0), and -rate.")
"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Case Study 1: Why Hysteresis Loop Area Is Not a Material Property (Tier 2 — Synthetic Teaching Dataset)

We first examine `paint_hysteresis_loop.csv`, a **Tier 2 synthetic teaching dataset** representing an architectural water-borne latex paint tested under a linear triangular shear-rate ramp $0 \to 200 \to 0\ \mathrm{s^{-1}}$ with $t_{\mathrm{ramp}} = 60\ \mathrm{s}$ per leg and $1\%$ multiplicative noise, generated from ground-truth parameters $\tau_y = 3.0\ \mathrm{Pa}$, $\eta_{\infty} = 0.08\ \mathrm{Pa\cdot s}$, $\Delta\eta = 0.40\ \mathrm{Pa\cdot s}$, $k_b = 0.02\ \mathrm{s^{-1}}$ [$\tau_{\mathrm{build}} = 50\ \mathrm{s}$], and $k_d = 0.08$. Notice that across $90\%$ of the full $0$ to $200\ \mathrm{s^{-1}}$ sweep [above $\dot\gamma \approx 25\ \mathrm{s^{-1}}$], structure is already smashed below $\lambda < 0.01$ so both upward and downward legs collapse onto the featureless high-shear viscous asymptote $\eta_{\infty}\dot\gamma$. In Figure 6.1(a) we therefore zoom the axes onto $0 \le \dot\gamma \le 55\ \mathrm{s^{-1}}$—while still computing full-sweep enclosed areas across $0 \le \dot\gamma \le 200\ \mathrm{s^{-1}}$—so the upward yield overshoot peak, clockwise hysteresis loop, and non-monotonic equilibrium dip are completely resolved.
"""
    ),
    code(
        r"""paint_df = pd.read_csv(datasets.path("paint_hysteresis_loop.csv"), comment="#")
up_df = paint_df[paint_df["direction"] == "up"]
dn_df = paint_df[paint_df["direction"] == "down"]

# Polygon enclosed area via shoelace formula on full time-ordered (rate, stress) vertices (0 -> 200 -> 0 1/s)
r_poly = paint_df["shear_rate_1_s"].to_numpy()
s_poly = paint_df["shear_stress_Pa"].to_numpy()
area_obs = 0.5 * float(abs(np.dot(r_poly, np.roll(s_poly, -1)) - np.dot(s_poly, np.roll(r_poly, -1))))

p_paint = th.Params(tau_y=3.0, eta_inf=0.08, d_eta=0.40, k_build=0.02, k_break=0.08)
loop_60 = th.hysteresis_loop(p_paint, rate_max=200.0, t_ramp=60.0, n=1200)
rates_eq = np.linspace(0.01, 200.0, 1500)
tau_eq = th.equilibrium_flow_curve(p_paint, rates_eq)
idx_eq_min = int(np.argmin(tau_eq))

ramp_grid = np.logspace(-2, 4.7, 52)
loop_areas = np.array([th.hysteresis_loop(p_paint, rate_max=200.0, t_ramp=float(tr))["area"] for tr in ramp_grid])
tau_break_top = 1.0 / (p_paint.k_break * 200.0)
tau_build_paint = 1.0 / p_paint.k_build

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

ord_dn = np.argsort(loop_60["rate_down"])
s_dn_on_up = np.interp(loop_60["rate_up"], loop_60["rate_down"][ord_dn], loop_60["stress_down"][ord_dn])
ax1.fill_between(
    loop_60["rate_up"],
    s_dn_on_up,
    loop_60["stress_up"],
    color=COLORS["ice"],
    alpha=0.72,
)
ax1.plot(
    up_df["shear_rate_1_s"],
    up_df["shear_stress_Pa"],
    "o",
    ms=4.0,
    mfc="none",
    mec=COLORS["cobalt"],
    mew=1.1,
    label="Observations (up-ramp)",
)
ax1.plot(
    dn_df["shear_rate_1_s"],
    dn_df["shear_stress_Pa"],
    "s",
    ms=3.8,
    mfc="none",
    mec=COLORS["crimson"],
    mew=1.1,
    label="Observations (down-ramp)",
)
ax1.plot(loop_60["rate_up"], loop_60["stress_up"], "-", color=COLORS["cobalt"], lw=1.6)
ax1.plot(loop_60["rate_down"], loop_60["stress_down"], "-", color=COLORS["crimson"], lw=1.6)
ax1.plot(rates_eq, tau_eq, "--", color=COLORS["ink"], lw=1.3, label=r"Equilibrium $\tau_{\mathrm{eq}}(\dot{\gamma})$")
ax1.text(
    0.97,
    0.06,
    r"Zoomed: $0$–$55$ of $0$–$200\ \mathrm{s^{-1}}$ sweep",
    transform=ax1.transAxes,
    ha="right",
    va="bottom",
    fontsize=7.0,
    color=COLORS["muted"],
)
ax1.set(
    xlabel=r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Shear stress $\tau$ (Pa)",
    xlim=(-1.5, 55.0),
    ylim=(-0.25, 6.5),
)
ax1.legend(loc="upper left", fontsize=7.5)
panel_label(ax1, "(a)", "Thixotropic hysteresis & yield peak")

ax2.semilogx(ramp_grid, loop_areas, "-", color=COLORS["cobalt"], lw=1.8, label="Model loop area")
ax2.semilogx([60.0], [area_obs], "o", mfc="none", mec=COLORS["crimson"], mew=1.4, ms=6.0, label="60 s protocol test")
ax2.axvline(tau_break_top, color=COLORS["cerulean"], ls=":", lw=1.1, label=r"$\tau_{\mathrm{break}}(\dot{\gamma}_{\max})$")
ax2.axvline(tau_build_paint, color=COLORS["carmine"], ls="--", lw=1.1, label=r"$\tau_{\mathrm{build}} = 1/k_b$")
ax2.set(
    xlabel=r"Single-leg ramp time $t_{\mathrm{ramp}}$ (s)",
    ylabel=r"Enclosed loop area $\Delta A$ ($\mathrm{Pa\cdot s^{-1}}$)",
    xlim=(8.0e-3, 9.0e4),
    ylim=(-120.0, 4100.0),
)
ax2.legend(loc="upper right", fontsize=7.1, handlelength=1.5)
panel_label(ax2, "(b)", "Protocol dependence of loop area")

show_figure(fig, "ch06_paint_hysteresis")

print(f"60 s ramp loop area (full 0..200 1/s): observations = {area_obs:.1f} Pa/s, Radau model = {loop_60['area']:.1f} Pa/s")
print(f"Non-monotonic equilibrium minimum: tau_eq,min = {tau_eq[idx_eq_min]:.3f} Pa at rate = {rates_eq[idx_eq_min]:.2f} 1/s (vs. tau_y = 3.000 Pa)")
print(f"Peak loop area across protocols = {loop_areas.max():.1f} Pa/s at t_ramp = {ramp_grid[np.argmax(loop_areas)]:.2f} s")
print(f"Area ratio (peak / 60 s protocol) = {loop_areas.max() / loop_60['area']:.1f}x")

assert abs(area_obs - loop_60["area"]) / loop_60["area"] < 0.12
assert tau_eq[idx_eq_min] < 0.25 * p_paint.tau_y
assert loop_areas.max() > 50.0 * loop_60["area"]
assert loop_areas[0] < 0.25 * loop_areas.max() and loop_areas[-1] < 0.02 * loop_areas.max()
"""
    ),
    md(
        r"""
### How to Read Figure 6.1

- **Panel (a) — Thixotropic hysteresis & yield peak (zoomed onto** $0 \le \dot\gamma \le 55\ \mathrm{s^{-1}}$**):** Starting from intact rest structure [$\lambda(0) = 1$], the upward sweep (solid cobalt curve and open circles) jumps to $\tau_y = 3.0\ \mathrm{Pa}$ at onset and climbs transiently toward an apparent yield overshoot peak near $\dot\gamma \approx 3.4\ \mathrm{s^{-1}}$ before rapid floc scission collapses the stress down into a shallow post-yield trough near $\dot\gamma \approx 15\ \mathrm{s^{-1}}$. Above $\dot\gamma \approx 25\ \mathrm{s^{-1}}$, virtually all flocs are broken [$\lambda < 0.01$], so the upward curve merges onto the de-structured return trajectory [solid crimson curve and open squares, slope $\eta_{\infty} = 0.08\ \mathrm{Pa\cdot s}$], enclosing the shaded ice-blue clockwise hysteresis loop. Look closely at the dashed black **equilibrium flow curve** $\tau_{\mathrm{eq}}(\dot\gamma)$: because $(k_d / k_b)\tau_y = 12.0\ \mathrm{Pa\cdot s}$ vastly exceeds $\eta_{\infty} + \Delta\eta = 0.48\ \mathrm{Pa\cdot s}$ in Eq. (6.3c), $\tau_{\mathrm{eq}}(\dot\gamma)$ plunges steeply from $3.00\ \mathrm{Pa}$ at $\dot\gamma \to 0^+$ to a Coussot-type minimum of $0.562\ \mathrm{Pa}$ at $\dot\gamma_{\mathrm{crit}} = 2.76\ \mathrm{s^{-1}}$ before rising linearly at higher shear rates. Neither the upward ramp (which has not yet finished breaking flocs) nor the downward ramp (which has not had $50\ \mathrm{s}$ per point to rebuild flocs) coincides with $\tau_{\mathrm{eq}}(\dot\gamma)$ at low shear rates.
- **Panel (b) — Protocol dependence of loop area:** Sweeping single-leg ramp duration $t_{\mathrm{ramp}}$ from $10^{-2}\ \mathrm{s}$ to $5.0\times 10^4\ \mathrm{s}$ for the **exact same paint** proves that enclosed loop area $\Delta A$ is a protocol artifact rather than a material constant:
  1. When $t_{\mathrm{ramp}} \ll \tau_{\mathrm{break}}(\dot\gamma_{\max}) = 0.0625\ \mathrm{s}$ (left of the dotted cerulean line), the entire up-and-down cycle finishes before total shear strain $\gamma_{\mathrm{tot}} = \dot\gamma_{\max} t_{\mathrm{ramp}}$ can break flocs, so both legs retrace the intact $\lambda \approx 1$ Bingham line and $\Delta A \to 0$.
  2. When $t_{\mathrm{ramp}} \gg \tau_{\mathrm{build}} = 50\ \mathrm{s}$ (far right of the dashed carmine line), microstructure equilibrates continuously on both legs along $\tau_{\mathrm{eq}}(\dot\gamma)$ and $\Delta A \to 0$.
  3. Between those timescales, $\Delta A$ peaks near $3592\ \mathrm{Pa\cdot s^{-1}}$ around $t_{\mathrm{ramp}} \approx 0.16\ \mathrm{s}$—nearly **90 times larger** than the $40.2\ \mathrm{Pa\cdot s^{-1}}$ model area [$44.1\ \mathrm{Pa\cdot s^{-1}}$ with noise] measured in the standard $60\ \mathrm{s}$ laboratory ramp. Never accept an unqualified "thixotropic loop area" on a supplier datasheet without constitutive kinetic parameters $(k_b, k_d)$.

### 4.2 Case Study 2: Silent Structural Rebuild at Rest & Step-Probe Identifiability (Tier 2 — Synthetic Teaching Dataset)

To separate $k_b$, $k_d$, and $\tau_y$ cleanly, we turn to `cement_paste_step_test.csv`, a **Tier 2 synthetic recovery benchmark** modeling a $w/c = 0.45$ Portland cement paste in a vane-in-cup rheometer with $1\%$ active-stress noise and ground-truth parameters $\tau_y = 25.0\ \mathrm{Pa}$, $\eta_{\infty} = 0.10\ \mathrm{Pa\cdot s}$, $\Delta\eta = 1.50\ \mathrm{Pa\cdot s}$, $k_b = 0.010\ \mathrm{s^{-1}}$, and $k_d = 0.020$. The $1200\ \mathrm{s}$ five-stage protocol is engineered so each stage isolates distinct physics:
1. **Pre-conditioning (**$0 \le t < 200\ \mathrm{s}$, $\dot\gamma = 10\ \mathrm{s^{-1}}$**):** Erases uncontrolled spatula-loading history to reach reproducible initial state $\lambda_{\mathrm{eq}}(10) \approx 0.0476$.
2. **High-shear breakdown (**$200 \le t < 400\ \mathrm{s}$, $\dot\gamma = 100\ \mathrm{s^{-1}}$**):** Drives $\lambda \to 0.0050$, anchoring $\eta_{\infty}$ and $k_d$.
3. **Dynamic shear recovery (**$400 \le t < 600\ \mathrm{s}$, $\dot\gamma = 10\ \mathrm{s^{-1}}$**):** Probes partial recovery under moderate shear.
4. **Quiescent rest (**$600 \le t < 900\ \mathrm{s}$, $\dot\gamma = 0\ \mathrm{s^{-1}}$**):** Holds the vane stationary for $300\ \mathrm{s}$ [$3 \tau_{\mathrm{build}}$]; active shear stress sits **identically at zero** while $\lambda(t)$ rebuilds toward $0.95$.
5. **Low-shear structural probe (**$900 \le t \le 1200\ \mathrm{s}$, $\dot\gamma = 1\ \mathrm{s^{-1}}$**):** Gently yields the rebuilt gel, exposing $\tau_{y,\mathrm{eff}}(900\ \mathrm{s})$ and slow subsequent breakdown at rate $k_b + k_d(1) = 0.030\ \mathrm{s^{-1}}$ [$\tau_{\mathrm{eff}} = 33.3\ \mathrm{s}$].
"""
    ),
    code(
        r"""cem_df = pd.read_csv(datasets.path("cement_paste_step_test.csv"), comment="#")
t_cem = cem_df["time_s"].to_numpy()
rate_cem = cem_df["shear_rate_1_s"].to_numpy()
tau_cem = cem_df["shear_stress_Pa"].to_numpy()

# Confirm identically zero active shear stress during the 300 s rest window (600 <= t < 900 s)
rest_mask = (t_cem >= 600.0) & (t_cem < 900.0)
assert np.all(rate_cem[rest_mask] == 0.0)
assert np.all(tau_cem[rest_mask] == 0.0)

param_names = ("tau_y", "eta_inf", "d_eta", "k_build", "k_break")
true_vec = np.array([25.0, 0.10, 1.50, 0.010, 0.020])


def predict_cement(p_vec: np.ndarray, n_pts: int) -> dict:
    prm_i = th.Params(*p_vec)
    lam0_i = th.equilibrium_structure(prm_i, rate_cem[0])
    return th.simulate(prm_i, t_cem[:n_pts], rate_cem[:n_pts], lam0=lam0_i)


def fit_protocol_window(n_pts: int) -> tuple[np.ndarray, np.ndarray]:
    active = rate_cem[:n_pts] > 0.0  # mask zero-rate rest window where active stress is identically zero
    res = optimize.least_squares(
        lambda p: np.log(predict_cement(p, n_pts)["stress"][active] / tau_cem[:n_pts][active]),
        x0=[12.0, 0.3, 1.0, 0.03, 0.03],
        bounds=(1.0e-6, np.inf),
        x_scale="jac",
    )
    dof = int(active.sum()) - 5
    cov = np.linalg.inv(res.jac.T @ res.jac) * float(np.sum(res.fun**2)) / dof
    rel_sd = np.sqrt(np.diag(cov)) / res.x
    return res.x, rel_sd


p_no_rest, sd_no_rest = fit_protocol_window(600)
p_full, sd_full = fit_protocol_window(t_cem.size)
prm_cem = th.Params(*p_full)
sim_full = predict_cement(p_full, t_cem.size)

for title, pv, sdv in (
    ("Shear steps only (0..600 s, no rest)", p_no_rest, sd_no_rest),
    ("Full rest-probe protocol (0..1200 s)", p_full, sd_full),
):
    summary = ", ".join(f"{nm}={val:.3g} (+/-{100*rs:.1f}%)" for nm, val, rs in zip(param_names, pv, sdv))
    print(f"{title}:\n  {summary}")

# Pipeline static restart pressure after circulating at 100 1/s (D = 0.05 m, L = 200 m)
D_pipe, L_pipe = 0.05, 200.0
lam_circ = th.equilibrium_structure(prm_cem, 100.0)
for t_rest_s in (10, 300, 600, 3600):
    lam_r = 1.0 - (1.0 - lam_circ) * np.exp(-prm_cem.k_build * t_rest_s)
    tau_start = th.yield_stress(prm_cem, lam_r)
    dP_kPa = (4.0 * tau_start * L_pipe / D_pipe) / 1000.0
    print(f"Shutdown {t_rest_s:4d} s: lambda = {lam_r:.3f}, tau_y,eff = {tau_start:5.2f} Pa, dP_start = {dP_kPa:6.1f} kPa")

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.4)

# Subsample dense 1 Hz markers every 12 s for clean visual legibility while plotting exact continuous curves
sub = np.arange(0, t_cem.size, 12)
ax1.axvspan(600.0, 900.0, color=COLORS["ice"], alpha=0.75, label=r"Rest ($\dot{\gamma}=0,\ \tau=0$)")
ax1.plot(
    t_cem[sub],
    tau_cem[sub],
    "o",
    ms=3.6,
    mfc="none",
    mec=COLORS["ink"],
    label="Synthetic observations",
)
ax1.plot(t_cem, sim_full["stress"], "-", color=COLORS["cobalt"], lw=1.6, label=r"Active shear stress $\tau(t)$")
ax1.plot(
    t_cem,
    sim_full["yield_stress"],
    "--",
    color=COLORS["crimson"],
    lw=1.5,
    label=r"Latent yield strength $\tau_{y,\mathrm{eff}}(t)$",
)
ax1.set(xlabel="Time $t$ (s)", ylabel="Stress / yield threshold (Pa)", ylim=(-1.5, 36.5))
ax1.legend(loc="upper left", fontsize=7.0)
panel_label(ax1, "(a)", "Active stress vs. latent yield")

ax2.axvspan(600.0, 900.0, color=COLORS["ice"], alpha=0.75, label="Quiescent rest window")
ax2.plot(t_cem, sim_full["structure"], "-", color=COLORS["cobalt"], lw=1.8, label=r"Structure $\lambda(t)$")
zone_labels = (
    (100.0, r"$10\ \mathrm{s^{-1}}$"),
    (300.0, r"$100\ \mathrm{s^{-1}}$"),
    (500.0, r"$10\ \mathrm{s^{-1}}$"),
    (750.0, "0 (rest)"),
    (1060.0, r"$1\ \mathrm{s^{-1}}$"),
)
for t_stage, txt in zone_labels:
    ax2.text(t_stage, 1.01, txt, ha="center", va="bottom", fontsize=7.4, color=COLORS["muted"])
ax2.set(xlabel="Time $t$ (s)", ylabel=r"Structure parameter $\lambda(t)$ ($-$)", ylim=(-0.03, 1.12))
ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.5)
panel_label(ax2, "(b)", "Microstructural evolution")

show_figure(fig, "ch06_cement_step_rest")

assert np.max(sd_no_rest) > 1.0, "Expected >100% parameter collinearity without rest-probe window"
assert np.max(sd_full) < 0.03
assert np.allclose(p_full, true_vec, rtol=0.04)
assert np.all(sim_full["stress"][rest_mask] == 0.0)
assert sim_full["yield_stress"][899] > 2.5 * sim_full["yield_stress"][600]
"""
    ),
    md(
        r"""
### How to Read Figure 6.2

- **Panel (a) — Active stress vs. latent yield:** Solid cobalt lines and subsampled open black circles show the active shear traction $\tau(t)$, while the dashed crimson curve tracks the latent static yield strength $\tau_{y,\mathrm{eff}}(t) = \lambda(t)\tau_y$. During the $10$ and $100\ \mathrm{s^{-1}}$ stages [$0 \le t < 600\ \mathrm{s}$], intense shear keeps $\lambda < 0.05$ so latent yield strength stays below $1.2\ \mathrm{Pa}$ while hydrodynamic drag $(\eta_{\infty} + \Delta\eta\lambda)\dot\gamma$ produces active stresses around $10.8\ \mathrm{Pa}$ at $100\ \mathrm{s^{-1}}$ and $2.9\ \mathrm{Pa}$ at $10\ \mathrm{s^{-1}}$. The moment the vane stops at $t = 600\ \mathrm{s}$ (shaded ice-blue rest band), active stress drops identically to $0\ \mathrm{Pa}$ while $\tau_{y,\mathrm{eff}}(t)$ climbs silently to $23.75\ \mathrm{Pa}$ by $t = 900\ \mathrm{s}$. Stepping to the gentle $1\ \mathrm{s^{-1}}$ probe at $t = 900\ \mathrm{s}$ converts that hidden network strength into an unmistakable $25.3\ \mathrm{Pa}$ startup stress peak followed by exponential relaxation toward its $1\ \mathrm{s^{-1}}$ equilibrium plateau of $8.9\ \mathrm{Pa}$.
- **Panel (b) — Microstructural evolution:** Plotting $\lambda(t)$ under the annotated stage shear rates [$10\ \mathrm{s^{-1}}$, $100\ \mathrm{s^{-1}}$, $10\ \mathrm{s^{-1}}$, `0 (rest)`, $1\ \mathrm{s^{-1}}$] makes the identifiability diagnostic in our printed output immediately transparent. Across $0 \le t < 600\ \mathrm{s}$, $\lambda(t)$ never rises above $0.05$, causing the shear-only regression (`0..600 s`) to suffer covariance standard errors exceeding $330\%$ on $\tau_y$, $\Delta\eta$, and $k_b$. Appending the $300\ \mathrm{s}$ rest and $300\ \mathrm{s}$ probe at $1\ \mathrm{s^{-1}}$ sweeps $\lambda(t)$ across almost its entire $[0.005, 0.95]$ dynamic range, collapsing all five relative parameter uncertainties below $0.8\%$ and verifying our hand-calculated $300\ \mathrm{s}$ pipeline restart pressure of $380.0\ \mathrm{kPa}$ [$3.80\ \mathrm{bar}$].
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

Examine two contrasting shutdown regimes of Eqs. (6.3a)–(6.4) in pipeline operations:
1. **Short outage linear-growth regime (**$k_b t_{\mathrm{rest}} \ll 1$**):** Immediately after high-shear pumping where $\lambda_0 \ll 1$, expanding $1 - \exp(-k_b t_{\mathrm{rest}}) \approx k_b t_{\mathrm{rest}}$ gives $\tau_{y,\mathrm{eff}}(t_{\mathrm{rest}}) \approx (\tau_y k_b) t_{\mathrm{rest}}$ and $\Delta P_{\mathrm{start}} \approx 4 (\tau_y k_b) t_{\mathrm{rest}} (L / D)$. In this early window (such as the $10\ \mathrm{s}$ drill-pipe connection test in drilling-fluid API RP 13B-1 "10-second gel"), restart pressure grows *linearly* with pause duration, controlled strictly by the initial gelation rate $\tau_y k_b$ in $\mathrm{Pa/s}$.
2. **Long outage asymptotic ceiling (**$k_b t_{\mathrm{rest}} \gg 1$**):** Once $t_{\mathrm{rest}} \gtrsim 4 / k_b$ (e.g., $400\ \mathrm{s}$ for our cement paste, or the API "10-minute / 30-minute gel"), reversible physical flocculation saturates at $\lambda \to 1$ and restart pressure plateaus at $\Delta P_{\max} = 4 \tau_y L / D$. If measured restart pressures instead continue climbing linearly over hours without plateauing ("progressive gel" vs. "flat gel" in drilling engineering), an additional slow colloidal rearrangement or irreversible chemical hydration reaction is active.

### Key Takeaways for Industrial Practice

- **Never use triangular hysteresis loop area as a design parameter:** Loop area varies by almost two orders of magnitude across ramp durations for a single material and vanishes in both ultra-fast and ultra-slow ramp limits.
- **Pair pre-shear with quiescent rest and a low-rate probe:** Pre-shearing erases sample loading history; quiescent rest isolates $k_b$ without shear scission; and a low-rate startup probe [$\sim 0.1$ to $1\ \mathrm{s^{-1}}$ in a vane geometry] measures rebuilt $\tau_{y,\mathrm{eff}}(t_{\mathrm{rest}})$ directly.
- **Separate active stress from latent yield strength in code and regression:** Enforce $\tau(\lambda, 0) = 0$ at rest while evolving $\lambda(t)$ continuously, and mask residual vectors to active shearing points (`np.abs(rate) > 0`).
- **Use exact exponential or implicit stiff integrators:** Avoid explicit forward Euler on structural-kinetics ODEs, where high-shear breakdown steps easily violate $\Delta t < 2 / (k_b + k_d \lvert\dot\gamma\rvert)$.
- **Watch for non-monotonic equilibrium flow curves:** When $(k_d / k_b)\tau_y > \eta_{\infty} + \Delta\eta$, $\tau_{\mathrm{eq}}(\dot\gamma)$ exhibits a negative-slope low-rate branch prone to controlled-stress viscosity bifurcation and shear banding.

<details>
<summary><b>Self-Check Question 1:</b> During the $600 \le t < 900\ \mathrm{s}$ rest window in Figure 6.2(a), why is the measured active shear stress zero even though the paste has rebuilt a $24\ \mathrm{Pa}$ yield strength, and what would happen if the operator instead commanded a constant sub-yield stress of $10\ \mathrm{Pa}$ on a stress-controlled rheometer during that window?</summary>

**Answer:** Yield strength $\tau_{y,\mathrm{eff}}(t)$ is an upper threshold inequality [$\lvert\tau\rvert \le \tau_{y,\mathrm{eff}}$ when $\dot\gamma = 0$], not an active stress source. When a strain-rate-controlled rheometer commands $\dot\gamma = 0$ after viscous stresses dissipate, zero torque is needed to hold the motionless paste stationary, so $\tau = 0\ \mathrm{Pa}$. If a stress-controlled rheometer instead held $\tau = 10\ \mathrm{Pa}$ once $\tau_{y,\mathrm{eff}}$ grew past $10\ \mathrm{Pa}$, the unyielded floc network would balance the $10\ \mathrm{Pa}$ load elastically at $\dot\gamma = 0$; however, holding a sub-yield stress tells you only the lower bound $\tau_{y,\mathrm{eff}} \ge 10\ \mathrm{Pa}$ without revealing whether true strength has reached $12\ \mathrm{Pa}$ or $25\ \mathrm{Pa}$ until a post-rest probe yields the structure.

</details>

<details>
<summary><b>Self-Check Question 2:</b> A laboratory technician runs a rapid $5\ \mathrm{s}$ triangular up-and-down shear-rate ramp on a particle-free concentrated polymer solution and observes the downward stress curve lying *above* the upward stress curve (a counter-clockwise loop). Should the polymer solution be reported as rheopectic (anti-thixotropic)?</summary>

**Answer:** **No.** In a viscoelastic polymer solution whose longest relaxation time $\tau_{\mathrm{ve}}$ is comparable to $t_{\mathrm{ramp}} = 5\ \mathrm{s}$, elastic dumbbell stretch lags behind the rapidly rising shear rate during the upward sweep (depressing upward stress below steady state) and remains partially stored during the early downward sweep (elevating downward stress above steady state), producing a counter-clockwise viscoelastic lag artifact. Running a step-up shear test or lengthening $t_{\mathrm{ramp}} \gg \tau_{\mathrm{ve}}$ collapses the counter-clockwise loop in a viscoelastic liquid, whereas genuine colloidal rheopexy involves slow shear-induced orthokinetic aggregation confirmed by step-and-rest tests.

</details>

<details>
<summary><b>Self-Check Question 3:</b> Returning to our architectural latex paint [$\tau_y = 3.0\ \mathrm{Pa}$, $k_b = 0.020\ \mathrm{s^{-1}}$, density $\rho = 1300\ \mathrm{kg/m^3}$], suppose spray atomization deposits a completely broken wet film [$\lambda_0 \approx 0$] onto a vertical wall where gravity imposes maximum wall shear stress $\tau_{\mathrm{wall}} = \rho g h$ at the substrate. How long must the paint rebuild after spraying before it can support a $h = 150\ \mathrm{\mu m}$ wet coat without yielding downward, and what is the thickest single coat that can *ever* hang without sagging even after infinite rest?</summary>

**Answer:** At $h = 1.50\times 10^{-4}\ \mathrm{m}$ with $g = 9.81\ \mathrm{m/s^2}$, the gravitational wall shear stress is $\tau_{\mathrm{wall}} = 1300 \times 9.81 \times 1.50\times 10^{-4} = 1.913\ \mathrm{Pa}$. Preventing plastic yielding requires $\tau_{y,\mathrm{eff}}(t) = \lambda(t)\tau_y \ge 1.913\ \mathrm{Pa}$, or $\lambda(t) \ge 1.913 / 3.0 = 0.6377$. Solving $1 - \exp(-0.020 t) = 0.6377 \implies \exp(-0.020 t) = 0.3623 \implies t = -\ln(0.3623)/0.020 = 50.8\ \mathrm{s}$: during those first $51\ \mathrm{s}$, slow creep allows brush/spray texture to level while limiting total vertical slump. Even at full recovery [$\lambda \to 1$, $\tau_{y,\mathrm{eff}} = 3.0\ \mathrm{Pa}$], the absolute maximum non-sagging wet film thickness is $h_{\max} = \tau_y / (\rho g) = 3.0 / (1300 \times 9.81) = 2.35\times 10^{-4}\ \mathrm{m} = 235\ \mathrm{\mu m}$; applying a $300\ \mathrm{\mu m}$ single pass guarantees continuous sagging regardless of how fast $k_b$ rebuilds.

</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Pipeline Shutdown & Restart Pressure Envelope:** Using the calibrated cement-paste parameters from Section 4.2 and a horizontal grout pipeline of inner diameter $D = 0.050\ \mathrm{m}$ and length $L = 200\ \mathrm{m}$ initially circulating at $\dot\gamma_0 = 100\ \mathrm{s^{-1}}$, compute $\lambda(t_{\mathrm{rest}})$, $\tau_{y,\mathrm{eff}}(t_{\mathrm{rest}})$, and $\Delta P_{\mathrm{start}}(t_{\mathrm{rest}})$ in $\mathrm{bar}$ from Eq. (6.4) across $t_{\mathrm{rest}} \in [0, 3600]\ \mathrm{s}$. Verify that $\Delta P_{\mathrm{start}}$ converges monotonically toward the asymptotic ceiling $4 \tau_y L / D$ and compare the $10\ \mathrm{min}$ and $60\ \mathrm{min}$ restart pressures.
2. **[Diagnose] Locating Maximum Hysteresis Loop Distortion:** For the architectural paint parameters `p_paint = th.Params(3.0, 0.08, 0.40, 0.02, 0.08)` with $\dot\gamma_{\max} = 200\ \mathrm{s^{-1}}$, determine the single-leg ramp duration $t_{\mathrm{ramp}}^{\ast}$ that maximizes enclosed loop area via `scipy.optimize.minimize_scalar`, and interpret the dimensionless ratios $t_{\mathrm{ramp}}^{\ast} / \tau_{\mathrm{break}}(\dot\gamma_{\max})$ and $t_{\mathrm{ramp}}^{\ast} / \tau_{\mathrm{build}}$.
3. **[Extend — Implement It Yourself] Stiffness & Stability of Explicit vs. Implicit Euler on Step Breakdown:** Implement both explicit forward Euler and unconditionally stable implicit backward Euler $\lambda_{k+1} = [\lambda_k + \Delta t k_b] / [1 + \Delta t(k_b + k_d \lvert\dot\gamma_k\rvert)]$ for Eq. (6.1) on the cement-paste step schedule with uniform steps $\Delta t \in \{0.25, 0.95, 1.05, 5.0\}\ \mathrm{s}$. Prove analytically from the stability threshold $\Delta t_{\mathrm{crit}} = 2 / (k_b + k_d \dot\gamma_{\max})$ and demonstrate numerically why explicit Euler diverges during the $100\ \mathrm{s^{-1}}$ stage for $\Delta t \ge 1.05\ \mathrm{s}$ whereas backward Euler remains bounded in $[0, 1]$ with $O(\Delta t)$ convergence to `th.simulate`.
"""
    ),
]
