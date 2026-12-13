"""Chapter 10: Nonlinear Viscoelasticity — Start-Up Overshoot, Normal Stresses, and Giesekus/PTT."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(10)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Linear viscoelasticity in Chapters 07 through 09 describes small perturbations around equilibrium where polymer coils remain nearly isotropic and doubling the imposed shear rate simply doubles every stress component. Real industrial processing equipment violates that small-strain assumption within milliseconds. Inside a single-screw extruder metering channel, a high-speed slot-die coating bead, an injection-molding runner gate, or a stirred solution-polymerization reactor, fluid elements accumulate hundreds of units of total shear strain $\gamma = \dot\gamma t$ while the dimensionless **Weissenberg number** $Wi = \lambda \dot\gamma$ routinely exceeds $1$ to $100$. Under rapid, large-strain deformation, entangled polymer melts and solutions exhibit three coupled nonlinear signatures that no linear Maxwell Prony series can ever produce:

1. **Steady Shear Thinning:** Apparent viscosity $\eta(\dot\gamma) = \tau_{xy}/\dot\gamma$ drops by one to three orders of magnitude once chains align along flow streamlines and disentangle faster than thermal Brownian motion restores entanglements.
2. **Start-Up Stress Overshoot:** When a pump, valve, or extruder screw starts abruptly from rest at $Wi > 1$, the transient shear viscosity $\eta^+(t, \dot\gamma) = \tau_{xy}(t)/\dot\gamma$ initially climbs along the linear viscoelastic envelope, overshoots to a sharp peak at an accumulated strain of roughly $\gamma_{\mathrm{peak}} \approx 2 - 7$, and then relaxes down to its thinned steady plateau—setting the peak breakaway torque that motor drives and gearboxes must withstand.
3. **First and Second Normal-Stress Differences** where $N_1 > 0$ and $N_2 \le 0$: Stretched polymer chains act like tensioned elastic bands aligned predominantly along the flow direction $x$, generating an extra tensile stress along streamlines relative to the velocity-gradient direction $y$, namely $N_1 = \tau_{xx} - \tau_{yy} > 0$, and a smaller compressive normal-stress difference between gradient and neutral vorticity directions, namely $N_2 = \tau_{yy} - \tau_{zz} \le 0$.

Far from being academic curiosities, normal-stress differences govern classic plant hazards and laboratory measurement limits. Positive $N_1$ creates circumferential hoop tension along curved streamlines: in an unbaffled stirred reactor, hoop tension squeezes fluid radially inward and forces the polymer solution to climb up the rotating impeller shaft (**Weissenberg rod climbing**), starving the vessel walls of mixing and fouling shaft seals. At an extrusion die exit, stored $N_1$ recovers elastically once wall confinement vanishes, causing **extrudate die swell** where the emerging profile expands $20 - 100\%$ wider than the die orifice. In a rotational cone-plate rheometer of radius $R$, radial hoop tension integrates to a downward axial separating force $F_z = \frac{1}{2}\pi R^2 N_1$ on the normal-force transducer. Meanwhile, a negative second normal-stress difference $N_2 < 0$ puts the air-liquid meniscus at the outer rim of a cone-plate or parallel-plate sample under radial compression against capillary surface tension, triggering **free-surface edge fracture** that indents the sample rim and corrupts torque readings long before inertial instabilities appear.

Differential viscoelastic constitutive models—most notably **upper-convected Maxwell (UCM)**, **Giesekus (1982)**, and **linear or exponential Phan-Thien-Tanner (PTT, 1977)**—extend the linear Prony spectrum $(g_k, \tau_k)$ calibrated in Chapter 09 into the nonlinear processing regime by introducing just **one physically interpretable nonlinear parameter** while automatically preserving exact linear SAOS behavior as $Wi \to 0$.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate frame-invariant upper-convected differential stress equations for multi-mode UCM, Giesekus, and linear/exponential PTT fluids, explain the physical mechanisms behind start-up stress overshoot, quadratic low-rate $N_1$ scaling, Weissenberg rod climbing, and $N_2$-driven cone-plate edge fracture, and identify physical admissibility bounds $0 \le \alpha \le 0.5$ and $\varepsilon \ge 0$.
- **Algorithmic & Practical:** Integrate the coupled componentwise start-up shear ODEs transparently in NumPy, calibrate a single nonlinear parameter against multi-rate start-up transient data while holding the SAOS Prony spectrum fixed, and compare steady shear viscosity and normal-stress predictions across Giesekus and linear/exponential PTT closures.
- **Verification:** Verify steady-state ODE integration to better than $10^{-8}$ relative error against the exact closed-form Bird-Armstrong-Hassager analytical Giesekus viscosity, verify odd/even sign parity across signed shear rates $\dot\gamma \in \{-5, 0, +5\}\ \mathrm{s}^{-1}$, and recover the generating mobility factor on `polymer_solution_startup.csv`."""
    ),
    md(
        r"""## 2. Physical Principles & Governing Equations

### 2.1 Kinematics, Stress Decomposition, and Frame Indifference

Consider homogeneous simple shear flow with velocity $v_x = \dot\gamma(t) y$ and $v_y = v_z = 0$, where $x$ is the flow direction, $y$ is the velocity-gradient direction, and $z$ is the neutral vorticity direction. Using the polymeric extra-stress sign convention of Macosko (1994) and Morrison (2001) where $\tau_{xy} > 0$ when $\dot\gamma > 0$, the rate-of-strain tensor $\dot{\boldsymbol{\gamma}} = \nabla\mathbf{v} + (\nabla\mathbf{v})^{\mathsf{T}}$ has non-zero components $\dot\gamma_{xy} = \dot\gamma_{yx} = \dot\gamma(t)$. Decomposing the total extra-stress tensor $\boldsymbol{\tau}(t)$ into an optional Newtonian solvent contribution of viscosity $\eta_s \ge 0$ plus $N$ polymeric modes $\boldsymbol{\tau}^{(k)}(t)$ with zero-shear mode viscosities $\eta_{p,k} = g_k \lambda_k$ and relaxation times $\lambda_k = \tau_k$ gives

$$
\boldsymbol{\tau}(t) = \eta_s \dot{\boldsymbol{\gamma}}(t) + \sum_{k=1}^{N} \boldsymbol{\tau}^{(k)}(t), \qquad N_1 = \tau_{xx} - \tau_{yy}, \qquad N_2 = \tau_{yy} - \tau_{zz}. \tag{10.1}
$$

Why can we not simply write an ordinary partial time derivative $\partial\boldsymbol{\tau}^{(k)}/\partial t$ inside a 3-D constitutive equation? If a stressed rubbery filament is rotated rigidly in space without further stretching, its internal principal tensions rotate with the material element; an ordinary time derivative in fixed laboratory coordinates fails to vanish under rigid rotation and therefore violates **material frame indifference (objectivity)**. Oldroyd's **upper-convected derivative** subtracts the convective rotation and affine stretching of contravariant stress vectors embedded in the deforming continuum (Bird, Armstrong & Hassager 1987, Ch. 7; Tanner 2000):

$$
\overset{\nabla}{\boldsymbol{\tau}}^{(k)} = \frac{\mathrm{D}\boldsymbol{\tau}^{(k)}}{\mathrm{D}t} - (\nabla\mathbf{v})^{\mathsf{T}} \cdot \boldsymbol{\tau}^{(k)} - \boldsymbol{\tau}^{(k)} \cdot (\nabla\mathbf{v}), \tag{10.2}
$$

using Bird-Armstrong-Hassager dyadic index ordering $\nabla_i v_j = \partial v_j / \partial x_i$, for which $\nabla_y v_x = \partial v_x / \partial y = \dot\gamma$ is the sole non-zero component in simple shear. Evaluating the convective terms $-(\nabla\mathbf{v})^{\mathsf{T}}\cdot\boldsymbol{\tau}^{(k)} - \boldsymbol{\tau}^{(k)}\cdot(\nabla\mathbf{v})$ in simple shear rotates existing shear stress $\tau_{xy,k}$ directly into streamwise normal tension via $-2\dot\gamma \tau_{xy,k}$ in the $(x,x)$ slot—the exact kinematic origin of $N_1 > 0$.

### 2.2 Unified UCM, Giesekus, and Affine PTT Differential Closures

The upper-convected Maxwell, Giesekus (1982), and affine Phan-Thien-Tanner (1977, with non-affine slip parameter $\xi = 0$ fixed) models all belong to one unified single-mode tensorial family:

$$
\lambda_k \overset{\nabla}{\boldsymbol{\tau}}^{(k)} + f_k\!\left(\operatorname{tr}\boldsymbol{\tau}^{(k)}\right) \boldsymbol{\tau}^{(k)} + \frac{\alpha_k \lambda_k}{\eta_{p,k}} \boldsymbol{\tau}^{(k)} \cdot \boldsymbol{\tau}^{(k)} = \eta_{p,k}\dot{\boldsymbol{\gamma}}. \tag{10.3}
$$

In the small-strain SAOS limit where $\|\boldsymbol{\tau}^{(k)}\| \ll g_k = \eta_{p,k}/\lambda_k$, both $f_k \to 1$ and the quadratic tensor product $\boldsymbol{\tau}^{(k)} \cdot \boldsymbol{\tau}^{(k)} = O(\dot\gamma^2)$ become negligible, so **every model in Eq. 10.3 collapses identically onto the linear Prony spectrum** $(g_k, \lambda_k)$. At finite Weissenberg number, the scalar relaxation-enhancement factor $f_k$ and anisotropic drag mobility $\alpha_k$ separate the three closures:

- **Upper-Convected Maxwell (UCM):** $f_k = 1$ and $\alpha_k = 0$. Models infinitely extensible Hookean dumbbells without chain-chain friction anisotropy. UCM predicts a constant, non-thinning steady shear viscosity $\eta(\dot\gamma) = \sum \eta_{p,k}$, purely quadratic first normal stress $N_1 = 2\sum \eta_{p,k}\lambda_k \dot\gamma^2$, identically zero second normal stress $N_2 = 0$, monotonic start-up without overshoot, and an unphysical extensional stress singularity at $\lambda_k \dot\varepsilon = 1/2$ (explored in Chapter 14).
- **Giesekus (1982) Anisotropic-Mobility Model:** $f_k = 1$ and $0 < \alpha_k \le 0.5$. Once chains align in flow, neighboring aligned chains offer less hydrodynamic resistance along the alignment axis than perpendicular to it. The quadratic coupling $\boldsymbol{\tau}^{(k)} \cdot \boldsymbol{\tau}^{(k)}$ captures this anisotropic molecular drag, simultaneously generating realistic shear thinning, start-up shear and normal-stress overshoots, bounded extensional viscosity, and a physically accurate negative second normal-stress difference $N_2 < 0$ with low-rate ratio $-N_2 / N_1 \to \alpha_k / 2$. Thermodynamic stability and strict monotonicity of steady shear stress where $\mathrm{d}\tau_{xy}/\mathrm{d}\dot\gamma > 0$ restrict $\alpha_k$ to $0 \le \alpha_k \le 0.5$.
- **Linear and Exponential Phan-Thien-Tanner (PTT) Network Models** with affine motion $\xi = 0$: $\alpha_k = 0$, while network strand junctions break and reform faster as the trace of polymeric tension $I_{1,k} = \tau_{xx,k} + \tau_{yy,k} + \tau_{zz,k}$ grows:

$$
f_{k,\mathrm{lin}} = 1 + \frac{\varepsilon_k \lambda_k}{\eta_{p,k}} I_{1,k}, \qquad f_{k,\mathrm{exp}} = \exp\left(\frac{\varepsilon_k \lambda_k}{\eta_{p,k}} I_{1,k}\right), \qquad \varepsilon_k \ge 0. \tag{10.4}
$$

  Linear PTT thins gently in shear and plateaus in extension, whereas exponential PTT accelerates relaxation much more strongly at high $Wi$, producing steeper shear thinning and a realistic maximum in extensional viscosity versus strain rate. Because $\alpha_k = 0$ and $\xi = 0$, both affine PTT variants predict $\tau_{yy,k} = \tau_{zz,k} = 0$ and therefore $N_2 \equiv 0$ in simple shear.

### 2.3 Componentwise Simple-Shear ODEs and Analytical Benchmarks

Starting from an isotropic rest state $\boldsymbol{\tau}^{(k)}(0) = \mathbf{0}$ and writing Cartesian components $\tau_{ij,k}$ of $\boldsymbol{\tau}^{(k)}$, the neutral vorticity stress remains $\tau_{zz,k}(t) \equiv 0$ for all $t \ge 0$, reducing Eq. (10.3) to three coupled ODEs per mode with trace $I_{1,k} = \tau_{xx,k} + \tau_{yy,k}$:

$$
\begin{aligned}
\lambda_k \frac{\mathrm{d}\tau_{xx,k}}{\mathrm{d}t} &= -f_k \tau_{xx,k} + 2\lambda_k \dot\gamma \tau_{xy,k} - \frac{\alpha_k \lambda_k}{\eta_{p,k}}\left(\tau_{xx,k}^2 + \tau_{xy,k}^2\right), \\
\lambda_k \frac{\mathrm{d}\tau_{yy,k}}{\mathrm{d}t} &= -f_k \tau_{yy,k} - \frac{\alpha_k \lambda_k}{\eta_{p,k}}\left(\tau_{xy,k}^2 + \tau_{yy,k}^2\right), \\
\lambda_k \frac{\mathrm{d}\tau_{xy,k}}{\mathrm{d}t} &= -f_k \tau_{xy,k} + \lambda_k \dot\gamma \tau_{yy,k} + \eta_{p,k}\dot\gamma - \frac{\alpha_k \lambda_k}{\eta_{p,k}}\tau_{xy,k}\left(\tau_{xx,k} + \tau_{yy,k}\right).
\end{aligned} \tag{10.5}
$$

Look closely at Eq. 10.5 to understand why start-up overshoot requires nonlinearity: when $\alpha_k = 0$ and $\tau_{yy,k}(0) = 0$, $\mathrm{d}\tau_{yy,k}/\mathrm{d}t = 0$ keeps $\tau_{yy,k}(t) \equiv 0$. In UCM where $f_k = 1$, $\tau_{xy,k}$ decouples from $\tau_{xx,k}$ and relaxes monotonically as $\eta_{p,k}\dot\gamma(1 - e^{-t/\lambda_k})$. When $\alpha_k > 0$ in Giesekus or $f_k(I_{1,k}) > 1$ in PTT, rapid initial growth of $\tau_{xx,k}$ and negative $\tau_{yy,k}$ feeds back negatively into $\mathrm{d}\tau_{xy,k}/\mathrm{d}t$ once total strain reaches $\dot\gamma t \approx 2 - 5$, pulling $\tau_{xy,k}$ back down after an overshoot peak.

For a single Giesekus mode in steady shear where $\mathrm{d}/\mathrm{d}t = 0$ at Weissenberg number $Wi = \lambda \dot\gamma$, Bird, Armstrong, and Hassager (1987, §7.3) solved the algebraic system of Eq. 10.5 in closed form:

$$
\frac{\eta(Wi)}{\eta_p} = \frac{(1 - f_{\mathrm{G}})^2}{1 + (1 - 2\alpha)f_{\mathrm{G}}}, \qquad f_{\mathrm{G}} = \frac{1 - \chi}{1 + (1 - 2\alpha)\chi}, \qquad \chi^2 = \frac{\sqrt{1 + 16\alpha(1-\alpha)Wi^2} - 1}{8\alpha(1-\alpha)Wi^2}. \tag{10.6}
$$

Finally, in a rotational cone-plate rheometer of outer radius $R$, small cone angle $\theta_0$ giving rim gap $h_{\mathrm{rim}} = R\tan\theta_0$, and sample air-liquid surface tension $\Gamma$, radial momentum balance links $N_1$ to total downward thrust $F_z$ on the axial load cell, while compressive $N_2 < 0$ drives free-surface edge fracture once $|N_2|$ exceeds the capillary rim stability threshold (Macosko 1994, Ch. 5; Tanner 2000):

$$
F_z = \frac{1}{2}\pi R^2 N_1, \qquad |N_2|_{\mathrm{crit}} \approx 2.5\ \frac{\Gamma}{h_{\mathrm{rim}}}. \tag{10.7}
$$

### Worked Engineering Hand Calculation

Let us check Eqs. 10.5 through 10.7 by hand for a single-mode Giesekus solution with $\eta_p = 20.0\ \mathrm{Pa\cdot s}$, $\lambda = 0.50\ \mathrm{s}$ giving mode modulus $g = \eta_p/\lambda = 40.0\ \mathrm{Pa}$, and $\alpha = 0.25$, sheared steadily at $\dot\gamma = 4.0\ \mathrm{s}^{-1}$ in a $50\ \mathrm{mm}$ diameter (radius $R = 0.025\ \mathrm{m}$ fixture), $2.0^{\circ}$ cone-plate fixture with surface tension $\Gamma = 0.035\ \mathrm{N/m}$:

1. **Weissenberg Number & Linear UCM Reference:**
   - $Wi = \lambda\dot\gamma = (0.50\ \mathrm{s})(4.0\ \mathrm{s}^{-1}) = 2.00$. Without thinning, UCM would predict $\eta = 20.0\ \mathrm{Pa\cdot s}$, $\tau_{xy} = 80.0\ \mathrm{Pa}$, and $N_1 = 2\eta_p\lambda\dot\gamma^2 = 2(20.0)(0.50)(16.0) = 320.0\ \mathrm{Pa}$.
2. **Exact Giesekus Steady Viscosity (Eq. 10.6):**
   - Evaluate $16\alpha(1 - \alpha)Wi^2 = 16(0.25)(0.75)(4.00) = 12.00$.
   - Using the cancellation-free form $\chi^2 = 2 / (1 + \sqrt{1 + 12.00}) = 2 / (1 + 3.60555) = 0.43426$ gives $\chi = 0.65898$.
   - Since $1 - 2\alpha = 0.50$, $f_{\mathrm{G}} = (1 - 0.65898) / [1 + 0.50(0.65898)] = 0.34102 / 1.32949 = 0.25650$.
   - Thus $\eta(Wi = 2)/\eta_p = (1 - 0.25650)^2 / [1 + 0.50(0.25650)] = 0.55279 / 1.12825 = 0.48995$, giving $\eta = 9.80\ \mathrm{Pa\cdot s}$ (a $51\%$ shear-thinning drop) and $\tau_{xy} = \eta\dot\gamma = 39.2\ \mathrm{Pa}$.
3. **Steady Normal Stresses & Rheometer Operating Checks (Eqs. 10.5 and 10.7):**
   - With $\alpha\lambda/\eta_p = 0.25 / 40.0 = 1/160\ \mathrm{Pa}^{-1}$, setting $\mathrm{d}\tau_{yy}/\mathrm{d}t = 0$ in Eq. 10.5 gives $\tau_{yy}^2 + 160\tau_{yy} + (39.2)^2 = 0 \implies \tau_{yy} = -80 + \sqrt{6400 - 1536.6} = -10.3\ \mathrm{Pa}$, so $N_2 = -10.3\ \mathrm{Pa}$.
   - Setting $\mathrm{d}\tau_{xx}/\mathrm{d}t = 0$ gives $\tau_{xx}^2 + 160\tau_{xx} - 160(2)(0.50)(4.0)(39.2) + (39.2)^2 = 0 \implies \tau_{xx} = -80 + \sqrt{6400 + 23551} = +93.1\ \mathrm{Pa}$, so $N_1 = \tau_{xx} - \tau_{yy} = 93.1 - (-10.3) = 103.3\ \mathrm{Pa}$ (three times lower than UCM's unthinned $320\ \mathrm{Pa}$ prediction).
   - Cone-plate axial thrust: $F_z = \frac{1}{2}\pi (0.025\ \mathrm{m})^2 (103.3\ \mathrm{Pa}) = 0.101\ \mathrm{N}$, well within standard $0.01 - 20\ \mathrm{N}$ transducer range.
   - Rim gap $h_{\mathrm{rim}} = (0.025\ \mathrm{m})\tan 2.0^{\circ} = 8.73 \times 10^{-4}\ \mathrm{m}$, yielding $|N_2|_{\mathrm{crit}} \approx 2.5(0.035\ \mathrm{N/m}) / (8.73 \times 10^{-4}\ \mathrm{m}) = 100\ \mathrm{Pa}$. Because $|N_2| = 10.3\ \mathrm{Pa} \ll 100\ \mathrm{Pa}$, the measurement at $4.0\ \mathrm{s}^{-1}$ is safe from edge fracture.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Typical Range |
| :--- | :--- | :--- | :--- |
| $\eta_{p,k} = g_k\lambda_k,\ \lambda_k$ | Mode polymer viscosity and relaxation time | $\mathrm{Pa\cdot s}$, $\mathrm{s}$ | $10^{-1} - 10^6\ \mathrm{Pa\cdot s}$, $10^{-3} - 10^2\ \mathrm{s}$ |
| $Wi = \lambda \dot\gamma$ | Weissenberg number in steady or start-up shear | $-$ | $0 - 10^3$ |
| $\eta^+(t, \dot\gamma) = \tau_{xy}/\dot\gamma$ | Start-up shear stress growth coefficient | $\mathrm{Pa\cdot s}$ | $10^{-2} - 10^6\ \mathrm{Pa\cdot s}$ |
| $N_1, N_2$ | First, $\tau_{xx} - \tau_{yy}$, and second, $\tau_{yy} - \tau_{zz}$, normal-stress differences | $\mathrm{Pa}$ | $N_1 \ge 0,\ N_2 \le 0$ |
| $\Psi_1 = N_1/\dot\gamma^2,\ \Psi_2 = N_2/\dot\gamma^2$ | First and second normal-stress coefficients | $\mathrm{Pa\cdot s^2}$ | $10^{-3} - 10^5\ \mathrm{Pa\cdot s^2}$ |
| $\alpha$ | Giesekus anisotropic mobility parameter | $-$ | $0 \le \alpha \le 0.5$ |
| $\varepsilon$ | Phan-Thien-Tanner extensibility / destruction parameter | $-$ | $0.01 - 0.5$ |"""
    ),
    md(
        r"""## 3. Inside the Algorithm

### 3.1 Multi-Mode Stiff ODE Integration and Removable Zero-Rate Limits

In `engrheo.constitutive`, an $N$-mode shear history is integrated simultaneously as a $3N$-component state vector $y = [\tau_{xx,1}, \tau_{yy,1}, \tau_{xy,1}, \dots, \tau_{xy,N}]^{\mathsf{T}}$ using `scipy.integrate.solve_ivp(..., method="LSODA", rtol=1e-10, atol=1e-12)`. `LSODA` monitors the local Jacobian spectral radius and switches automatically between non-stiff Adams-Bashforth-Moulton predictor-corrector steps during fast initial transients and implicit BDF steps once fast modes such as $\lambda_1 = 0.02\ \mathrm{s}$ equilibrate while slow modes such as $\lambda_3 = 2.0\ \mathrm{s}$ are still evolving.

Two subtle numerical details deserve explicit attention when coding constitutive evaluators:
1. **Cancellation-Free Algebraic Evaluation** as $Wi \to 0$: In Bird-Armstrong-Hassager's formula (Eq. 10.6), evaluating $(\sqrt{1 + c} - 1) / c$ directly in IEEE-754 floating-point arithmetic loses all $16$ significant digits when $c = 16\alpha(1-\alpha)Wi^2 \lesssim 10^{-16}$ and yields `NaN` at $Wi = 0$. Multiplying numerator and denominator by the conjugate $(\sqrt{1 + c} + 1)$ yields $\chi^2 = 2 / (1 + \sqrt{1 + c})$, which evaluates smoothly to $\chi = 1$, $f_{\mathrm{G}} = 0$, and $\eta(0) = \eta_p$ down to exact $Wi = 0.0$.
2. **Zero-Rate Continuity** of $\eta^+(t, \dot\gamma)$: Defining $\eta^+(t, \dot\gamma) = \tau_{xy}(t) / \dot\gamma$ naively divides zero by zero when $\dot\gamma = 0$. In the exact limit $\dot\gamma \to 0$, Eq. 10.5 linearizes to $\eta^+(t, 0) = \eta_s + \sum_{k=1}^{N} g_k \lambda_k (1 - e^{-t/\lambda_k})$, which `cm.startup_shear` evaluates analytically whenever $\dot\gamma = 0$.

### 3.2 Computational Roadmap

Our three computational cells proceed from exact verification to nonlinear calibration and model selection:
1. **Cell 1 — Tier 1 Analytical Verification & Signed-Rate Tensor Parity:** Implements rationalized Eq. 10.6 and a transparent fourth-order Runge-Kutta (`RK4`) start-up solver in NumPy, verifying `cm.steady_shear` to $< 10^{-8}$ relative $L_2$ error across $Wi \in [0, 25]$ and confirming exact odd shear parity $\tau_{xy}(-\dot\gamma) = -\tau_{xy}(+\dot\gamma)$ and even normal-stress parity $N_1(-\dot\gamma) = +N_1(+\dot\gamma)$, $N_2(-\dot\gamma) = +N_2(+\dot\gamma)$.
2. **Cell 2 — Single-Parameter Nonlinear Calibration & Zero-Parameter Normal-Stress Prediction (Figure 10.1):** Holds the 3-mode SAOS Prony spectrum strictly fixed and calibrates $\alpha$ solely against transient shear stress $\tau_{xy}(t)$ across four shear rates in `polymer_solution_startup.csv`, then tests zero-parameter forward prediction against the transient $N_1^+(t)$ measurements.
3. **Cell 3 — Constitutive Model Comparison & Cone-Plate Edge-Fracture Limit (Figure 10.2):** Contrasts steady $\eta(\dot\gamma)$, $N_1(\dot\gamma)$, and $-N_2(\dot\gamma)$ across UCM, Giesekus, linear PTT, and exponential PTT built on the identical Prony spectrum, and computes the shear-rate ceiling imposed by $N_2$-driven cone-plate edge fracture.

> **Numerical & Experimental Watch-Outs:**
> - **Stiffness Across Multi-Decade Prony Spectra:** Explicit time-stepping schemes (forward Euler or RK4) are stability-limited by the *shortest* mode $\Delta t \lesssim \lambda_{\mathrm{min}}$, whereas reaching steady state requires integrating past the *longest* mode $t_{\mathrm{end}} \gtrsim 10\ \lambda_{\mathrm{max}}$. Over a 6-decade melt spectrum, explicit integration requires $> 10^7$ time steps, making adaptive implicit/LSODA integrators essential.
> - **Giesekus Admissibility Bound** for $\alpha \le 0.5$: Setting $\alpha > 0.5$ produces a non-monotonic steady shear-stress curve where $\mathrm{d}\tau_{xy}/\mathrm{d}\dot\gamma < 0$ at high $Wi$, triggering physically spurious constitutive shear banding unless spatial stress diffusion is included. `cm.Mode` enforces $0 \le \alpha \le 0.5$ strictly.
> - **Separating Linear and Nonlinear Fitting:** Never float $(g_k, \tau_k, \alpha_k)$ simultaneously against nonlinear shear curves. Fit $(g_k, \tau_k)$ exclusively to linear SAOS data (Chapter 09), freeze them, and calibrate a single uniform $\alpha$ against nonlinear start-up or steady data to prevent severe parameter non-identifiability.
> - **Recognizing Edge Fracture vs. True Stress Overshoot Relaxation:** When experimental start-up curves exhibit a second slow downward drift after $15 - 40$ strain units at high $\dot\gamma$, inspect the sample rim visually: negative $N_2$ frequently indents the meniscus inward, shrinking the wetted radius $R_{\mathrm{eff}}$ (since torque scales with $R_{\mathrm{eff}}^3$ geometry) and mimicking exaggerated shear thinning."""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, constitutive as cm"]),
    code(
        r"""def giesekus_viscosity_exact(wi, eta_p, alpha):
    # Rationalized chi^2 avoids 0/0 catastrophic cancellation as Wi -> 0
    wi_arr = np.asarray(wi, dtype=float)
    c = 16.0 * alpha * (1.0 - alpha) * (wi_arr**2)
    chi = np.sqrt(2.0 / (1.0 + np.sqrt(1.0 + c)))
    f_g = (1.0 - chi) / (1.0 + (1.0 - 2.0 * alpha) * chi)
    return eta_p * ((1.0 - f_g) ** 2) / (1.0 + (1.0 - 2.0 * alpha) * f_g)


def rk4_single_giesekus_startup(eta_p, lam, alpha, rate, t_grid):
    y = np.zeros((t_grid.size, 3))  # columns: tau_xx, tau_yy, tau_xy
    a_fac = alpha * lam / eta_p

    def rhs(state):
        xx, yy, xy = state
        return np.array([
            (-xx + 2.0 * lam * rate * xy - a_fac * (xx * xx + xy * xy)) / lam,
            (-yy - a_fac * (xy * xy + yy * yy)) / lam,
            (-xy + lam * rate * yy + eta_p * rate - a_fac * xy * (xx + yy)) / lam,
        ])

    for i in range(t_grid.size - 1):
        dt = t_grid[i + 1] - t_grid[i]
        k1 = rhs(y[i])
        k2 = rhs(y[i] + 0.5 * dt * k1)
        k3 = rhs(y[i] + 0.5 * dt * k2)
        k4 = rhs(y[i] + dt * k3)
        y[i + 1] = y[i] + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return {"stress": y[:, 2], "N1": y[:, 0] - y[:, 1], "N2": y[:, 1]}


# 1. Tier-1 analytical verification against Bird-Armstrong-Hassager closed form
eta_p_1, lam_1, alpha_1 = 12.0, 0.25, 0.30
wi_check = np.array([0.0, 1e-3, 0.2, 1.0, 5.0, 25.0])
ode_steady = cm.steady_shear([cm.Mode(eta_p_1, lam_1, "giesekus", alpha=alpha_1)], wi_check / lam_1)
eta_exact = giesekus_viscosity_exact(wi_check, eta_p_1, alpha_1)
rel_l2_bah = float(np.linalg.norm(ode_steady["eta"] - eta_exact) / np.linalg.norm(eta_exact))
print(f"Tier-1 Bird-Armstrong-Hassager steady viscosity relative L2 error: {rel_l2_bah:.3e}")
assert rel_l2_bah < 1e-8

# 2. From-scratch RK4 verification and signed shear-rate parity check
t_rk = np.linspace(0.0, 2.5, 1001)
rk_pos = rk4_single_giesekus_startup(eta_p_1, lam_1, alpha_1, +5.0, t_rk)
lib_pos = cm.startup_shear([cm.Mode(eta_p_1, lam_1, "giesekus", alpha=alpha_1)], +5.0, t_rk)
lib_neg = cm.startup_shear([cm.Mode(eta_p_1, lam_1, "giesekus", alpha=alpha_1)], -5.0, t_rk)
lib_zero = cm.startup_shear([cm.Mode(eta_p_1, lam_1, "giesekus", alpha=alpha_1)], 0.0, t_rk)

assert np.allclose(rk_pos["stress"], lib_pos["stress"], rtol=1e-7, atol=1e-9)
assert np.allclose(lib_neg["stress"], -lib_pos["stress"], rtol=1e-11, atol=1e-12)
assert np.allclose(lib_neg["N1"], lib_pos["N1"], rtol=1e-11, atol=1e-12)
assert np.allclose(lib_neg["N2"], lib_pos["N2"], rtol=1e-11, atol=1e-12)
assert np.all(np.isfinite(lib_zero["eta_plus"])) and np.allclose(lib_zero["stress"], 0.0)
print("RK4 start-up trajectory and signed-rate odd/even tensor parity verified.")"""
    ),
    md(
        r"""## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Multi-Rate Start-Up Calibration and Predictive Normal-Stress Validation

We now calibrate the Giesekus mobility $\alpha$ on `polymer_solution_startup.csv`, a **Tier 2 — Synthetic Teaching Dataset** modeled after a semi-dilute polyacrylamide solution tested in cone-plate start-up shear at four decade-spaced shear rates $\dot\gamma \in \{0.1, 1, 10, 100\}\ \mathrm{s}^{-1}$. Its 3-mode linear viscoelastic Prony spectrum is already determined independently from SAOS: $g = [60, 25, 8]\ \mathrm{Pa}$ and $\tau = [0.02, 0.2, 2.0]\ \mathrm{s}$, which fixes the zero-shear viscosity $\eta_0 = \sum g_k \tau_k = 22.2\ \mathrm{Pa\cdot s}$ and zero-shear first normal-stress coefficient $\Psi_{1,0} = 2\sum g_k \tau_k^2 = 66.05\ \mathrm{Pa\cdot s^2}$. The generating dataset uses $\alpha_{\mathrm{true}} = 0.25$ with $1\%$ lognormal shear-stress scatter and $3\%$ $N_1$ scatter.

Observe the disciplined engineering calibration protocol below: $(g_k, \tau_k)$ remain frozen at their SAOS values, $\alpha$ is fitted by minimizing relative log-stress residuals on $\tau_{xy}(t)$ alone, and the transient normal-stress curves $N_1^+(t, \dot\gamma)$ in Panel (b) serve as an untouched **zero-parameter cross-validation test**."""
    ),
    code(
        r"""startup_df = pd.read_csv(datasets.path("polymer_solution_startup.csv"), comment="#")
g_spec = np.array([60.0, 25.0, 8.0])
tau_spec = np.array([0.02, 0.2, 2.0])
rate_groups = list(startup_df.groupby("shear_rate_1_s"))


def log_stress_mse(alpha_val: float) -> float:
    modes = cm.modes_from_spectrum(g_spec, tau_spec, "giesekus", alpha=float(alpha_val))
    sq_err = []
    for rate_val, grp in rate_groups:
        t_obs = grp["time_s"].to_numpy()
        sim = cm.startup_shear(modes, float(rate_val), np.r_[0.0, t_obs])
        sq_err.append(np.log(sim["stress"][1:] / grp["shear_stress_Pa"].to_numpy()) ** 2)
    return float(np.mean(np.concatenate(sq_err)))


opt_res = optimize.minimize_scalar(log_stress_mse, bounds=(0.01, 0.49), method="bounded", options={"xatol": 1e-5})
alpha_fit = float(opt_res.x)
rms_pct = 100.0 * np.sqrt(log_stress_mse(alpha_fit))
print(f"Calibrated Giesekus alpha = {alpha_fit:.4f} (generating truth 0.2500), log-stress RMS = {rms_pct:.2f}%")
assert abs(alpha_fit - 0.25) < 0.01
assert rms_pct < 2.0

gie_fit = cm.modes_from_spectrum(g_spec, tau_spec, "giesekus", alpha=alpha_fit)
ucm_modes = cm.modes_from_spectrum(g_spec, tau_spec, "ucm")

t_smooth = np.r_[0.0, np.logspace(-3, 1.35, 220)]
lve_envelope = cm.startup_shear(ucm_modes, 0.0, t_smooth)["eta_plus"]

cols = palette(len(rate_groups))
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)

ax1.loglog(
    t_smooth[1:], lve_envelope[1:], "--", color=COLORS["ink"], lw=1.45, zorder=5,
    label=r"LVE envelope $\eta^+(t, 0)$",
)
for (rate_val, grp), col in zip(rate_groups, cols):
    t_obs = grp["time_s"].to_numpy()
    eta_obs = grp["shear_stress_Pa"].to_numpy() / float(rate_val)
    n1_obs = grp["N1_Pa"].to_numpy()
    sim = cm.startup_shear(gie_fit, float(rate_val), t_smooth)
    rate_lbl = rf"$\dot{{\gamma}} = {rate_val:g}\ \mathrm{{s^{{-1}}}}$"

    ax1.loglog(t_obs[::2], eta_obs[::2], "o", ms=3.5, mfc="none", mec=col, mew=0.9, zorder=3)
    ax1.loglog(t_smooth[1:], sim["eta_plus"][1:], "-", color=col, lw=1.55, zorder=2, label=rate_lbl)

    ax2.loglog(t_obs[::2], n1_obs[::2], "o", ms=3.5, mfc="none", mec=col, mew=0.9)
    ax2.loglog(t_smooth[1:], sim["N1"][1:], "-", color=col, lw=1.55, label=rate_lbl)

ax1.set_xlabel(r"Time after shear onset, $t$ ($\mathrm{s}$)")
ax1.set_ylabel(r"Transient viscosity, $\eta^+(t, \dot{\gamma})$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="lower right", fontsize=7.2)
panel_label(ax1, "(a)", "Start-up shear viscosity")

ax2.set_xlabel(r"Time after shear onset, $t$ ($\mathrm{s}$)")
ax2.set_ylabel(r"First normal-stress difference, $N_1^+$ ($\mathrm{Pa}$)")
ax2.set_ylim(1.0e-7, 1.5e3)
ax2.legend(loc="lower right", fontsize=7.3)
panel_label(ax2, "(b)", "Start-up first normal stress")

show_figure(fig, "ch10_startup_overshoot_and_n1")"""
    ),
    md(
        r"""### How to Read Figure 10.1

- **Panel (a) — Universal Short-Time LVE Envelope, Strain-Controlled Overshoot, and Steady Thinning:** Open markers represent the synthetic experimental measurements and solid curves show the calibrated 3-mode Giesekus model with $\alpha = 0.2510$ and log-stress RMS $= 1.00\%$, matching the $1\%$ noise floor. At short times where accumulated strain $\gamma = \dot\gamma t < 1$, all four shear rates collapse directly onto the dashed black **linear viscoelastic envelope** $\eta^+(t, 0) = \sum g_k\tau_k(1 - e^{-t/\tau_k})$—an essential laboratory quality check confirming proper gap zeroing and absence of wall slip. At $\dot\gamma = 0.1\ \mathrm{s}^{-1}$, where longest-mode $Wi_3 = \tau_3\dot\gamma = 0.2 < 1$, the indigo curve tracks the dashed LVE envelope monotonically to $\eta_0 = 22.2\ \mathrm{Pa\cdot s}$. At $\dot\gamma = 10$ and $100\ \mathrm{s}^{-1}$, where $Wi_3 = 20$ and $200$, $\eta^+$ peels away from the LVE envelope after $t \sim 2 / \dot\gamma$, peaks in a clear overshoot exceeding the final steady viscosity by $40 - 65\%$, and settles onto a shear-thinned plateau near $1.1\ \mathrm{Pa\cdot s}$ at $100\ \mathrm{s}^{-1}$.
- **Panel (b) — Zero-Parameter Predictive Validation** on $N_1^+(t, \dot\gamma)$: Even though zero normal-force points were used when optimizing $\alpha$, the predicted solid $N_1^+(t)$ trajectories overlay the open circles across **nine orders of magnitude** in normal stress from $10^{-6}\ \mathrm{Pa}$ to $10^3\ \mathrm{Pa}$. Notice that $N_1^+$ grows quadratically with time at onset via $N_1^+ \propto \dot\gamma^2 t^2$—twice as steep on log-log axes as $\eta^+ \propto t^1$—and exhibits its own overshoot at a slightly later strain around $\gamma \approx 5 - 8$ than shear stress because normal tension depends quadratically on chain stretch.
- **Practical Lab Check:** If your measured short-time $\eta^+(t, \dot\gamma)$ curves fail to overlay the SAOS-predicted dashed LVE envelope $\eta^+(t, 0)$ at $t < 0.5 / \dot\gamma$, do **not** adjust $\alpha$: diagnose motor rise-time delay, sample under-filling, or wall slip first.

### 4.2 Comparing Giesekus vs. PTT Closures and Cone-Plate Edge-Fracture Limits

Suppose an engineer must select between **UCM**, **Giesekus** with $\alpha = 0.25$, **linear PTT** with $\varepsilon = 0.25$, and **exponential PTT** with $\varepsilon = 0.25$ built on the exact same 3-mode SAOS Prony table, while planning high-rate rotational verification in a $50\ \mathrm{mm}$, $4^{\circ}$ cone-plate fixture with $\Gamma = 0.035\ \mathrm{N/m}$. Below we compute all four steady shear responses over five decades of shear rate and evaluate Eq. 10.7 to locate the edge-fracture onset rate."""
    ),
    code(
        r"""ptt_lin = cm.modes_from_spectrum(g_spec, tau_spec, "ptt", eps=0.25, ptt_form="linear")
ptt_exp = cm.modes_from_spectrum(g_spec, tau_spec, "ptt", eps=0.25, ptt_form="exponential")

rates_grid = np.logspace(-2.5, 2.5, 35)
st_ucm = cm.steady_shear(ucm_modes, rates_grid)
st_gie = cm.steady_shear(gie_fit, rates_grid)
st_pttl = cm.steady_shear(ptt_lin, rates_grid)
st_ptte = cm.steady_shear(ptt_exp, rates_grid)

eta0_spec = float(np.sum(g_spec * tau_spec))
psi10_spec = float(2.0 * np.sum(g_spec * (tau_spec**2)))

# Low-rate asymptotic checks and constitutive signature checks
assert np.isclose(st_gie["eta"][0], eta0_spec, rtol=2e-3)
assert np.isclose(st_pttl["eta"][0], eta0_spec, rtol=2e-3)
assert np.isclose(st_ptte["eta"][0], eta0_spec, rtol=2e-3)
assert np.isclose(st_gie["N1"][0] / (rates_grid[0] ** 2), psi10_spec, rtol=1e-2)
# Exponential PTT thins more steeply at high Wi than linear PTT at equal eps; affine PTT has N2 == 0
assert st_ptte["eta"][-1] < st_pttl["eta"][-1] < st_ucm["eta"][-1]
assert np.allclose(st_pttl["N2"], 0.0, atol=1e-12) and np.all(st_gie["N2"] < 0.0)

# Cone-plate edge-fracture threshold estimate: |N2| >= 2.5 * Gamma / h_rim (50 mm, 4 deg cone, Gamma = 0.035 N/m)
R_cone, theta_rad, gamma_surf = 25.0e-3, np.deg2rad(4.0), 0.035
h_rim = R_cone * np.tan(theta_rad)
n2_crit = 2.5 * gamma_surf / h_rim
rate_ef = float(np.exp(np.interp(np.log(n2_crit), np.log(-st_gie["N2"]), np.log(rates_grid))))
print(
    f"Zero-shear benchmarks : eta0 = {eta0_spec:.2f} Pa s, Psi_1,0 = {psi10_spec:.2f} Pa s^2\n"
    f"Viscosity at 316 1/s  : Giesekus {st_gie['eta'][-1]:.3f}, linear PTT {st_pttl['eta'][-1]:.3f}, "
    f"exp PTT {st_ptte['eta'][-1]:.3f} Pa s\n"
    f"Cone-plate edge fracture (h_rim = {h_rim*1e3:.2f} mm, |N2|_crit = {n2_crit:.0f} Pa) "
    f"predicted near rate = {rate_ef:.1f} 1/s"
)

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)

ax1.loglog(rates_grid, st_ucm["eta"], ":", color=COLORS["muted"], lw=1.4, label="UCM (no thinning)")
ax1.loglog(rates_grid, st_gie["eta"], "-", color=COLORS["cobalt"], lw=1.7, label=rf"Giesekus ($\alpha = {alpha_fit:.2f}$)")
ax1.loglog(rates_grid, st_pttl["eta"], "--", color=COLORS["crimson"], lw=1.5, label=r"Linear PTT ($\varepsilon = 0.25$)")
ax1.loglog(rates_grid, st_ptte["eta"], "-.", color=COLORS["plum"], lw=1.5, label=r"Exp. PTT ($\varepsilon = 0.25$)")
ax1.set_xlabel(r"Steady shear rate, $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Steady shear viscosity, $\eta(\dot{\gamma})$ ($\mathrm{Pa\cdot s}$)")
ax1.set_ylim(0.1, 55.0)
ax1.legend(loc="lower left", fontsize=7.3)
panel_label(ax1, "(a)", "Steady shear viscosity")

ax2.loglog(rates_grid, st_gie["N1"], "-", color=COLORS["cobalt"], lw=1.7, label=r"Giesekus $N_1$")
ax2.loglog(rates_grid, -st_gie["N2"], "-", color=COLORS["cerulean"], lw=1.5, label=r"Giesekus $-N_2$")
ax2.loglog(rates_grid, st_pttl["N1"], "--", color=COLORS["crimson"], lw=1.4, label=r"Linear PTT $N_1$")
ax2.loglog(rates_grid, st_ptte["N1"], "-.", color=COLORS["plum"], lw=1.4, label=r"Exp. PTT $N_1$")
ax2.axhline(n2_crit, color=COLORS["carmine"], ls=":", lw=1.15, label=r"Edge-fracture $|N_2|_{\mathrm{crit}}$")
slope_triangle(ax2, 7.0e-3, 1.5e-2, slope=2.0, width_decades=0.55, label="slope 2", above=True)
ax2.set_xlabel(r"Steady shear rate, $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2.set_ylabel(r"Normal stresses, $N_1, -N_2$ ($\mathrm{Pa}$)")
ax2.legend(loc="lower right", fontsize=7.1)
panel_label(ax2, "(b)", "Steady normal-stress differences")

show_figure(fig, "ch10_steady_constitutive_comparison")"""
    ),
    md(
        r"""### How to Read Figure 10.2

- **Panel (a) — Identical Linear Plateau, Distinct High-Weissenberg Shear-Thinning Slopes:** Because all four models inherit the exact same SAOS spectrum $(g_k, \tau_k)$, all four converge to $\eta_0 = 22.20\ \mathrm{Pa\cdot s}$ below $\dot\gamma \approx 0.2\ \mathrm{s}^{-1}$ where the slowest mode remains at $Wi_3 = \tau_3\dot\gamma < 0.4$. Once $\dot\gamma > 1\ \mathrm{s}^{-1}$, UCM stays unphysically flat, linear PTT thins gently to $1.046\ \mathrm{Pa\cdot s}$ at $316\ \mathrm{s}^{-1}$ with high-$Wi$ asymptotic slope $\eta \propto \dot\gamma^{-2/3}$, whereas exponential PTT reaches $0.594\ \mathrm{Pa\cdot s}$ and Giesekus reaches $0.418\ \mathrm{Pa\cdot s}$ with asymptotic slope $\eta \propto \dot\gamma^{-1}$, capturing the strong shear thinning typical of entangled polymer solutions and melts.
- **Panel (b) — Universal Quadratic Normal-Stress Onset & Edge-Fracture Fixture Design:** In the slow-flow regime where $\dot\gamma < 0.2\ \mathrm{s}^{-1}$, every $N_1$ curve parallels the `slope 2` reference triangle along $N_1 \simeq \Psi_{1,0}\dot\gamma^2$ with $\Psi_{1,0} = 66.05\ \mathrm{Pa\cdot s^2}$. Only Giesekus generates a non-zero negative second normal-stress difference where $-N_2 > 0$ along the cerulean curve, maintaining $-N_2 / N_1 \approx \alpha / 2 = 0.125$ at low rates before curving toward saturation at high rates. For a wide-gap $50\ \mathrm{mm}$, $4^{\circ}$ cone where $h_{\mathrm{rim}} = 1.75\ \mathrm{mm}$, $-N_2$ crosses the dotted carmine threshold $N_{2,\mathrm{crit}} = 50\ \mathrm{Pa}$ at $\dot\gamma = 194.4\ \mathrm{s}^{-1}$.
- **Actionable Rheometry Fix:** Because Eq. 10.7 scales inversely with rim gap via $|N_2|_{\mathrm{crit}} \propto 1/h_{\mathrm{rim}}$, switching from a $50\ \mathrm{mm}$, $4^{\circ}$ cone with $h_{\mathrm{rim}} = 1.75\ \mathrm{mm}$ to a smaller $25\ \mathrm{mm}$, $1^{\circ}$ cone with $h_{\mathrm{rim}} = 0.22\ \mathrm{mm}$ raises $|N_2|_{\mathrm{crit}}$ eightfold to $401\ \mathrm{Pa}$—completely above the fluid's high-rate $-N_2$ plateau—extending clean rotational viscometry to higher shear rates before switching to a capillary rheometer.

---

## 5. Conceptual Exploration & Self-Check Questions

### Key Takeaways for Industrial Practice

- **Freeze Linear Prony Modes Before Nonlinear Calibration:** Always determine $(g_k, \tau_k)$ from SAOS first, then fit $\alpha$ in Giesekus or $\varepsilon$ in PTT against nonlinear start-up shear, steady viscosity, or extensional data.
- **Use the Short-Time LVE Start-Up Envelope as an Instrument Sanity Check:** Every valid start-up curve $\eta^+(t, \dot\gamma)$ must lie on $\eta^+(t, 0) = \sum g_k\tau_k(1 - e^{-t/\tau_k})$ for strains $\dot\gamma t \lesssim 0.5$.
- **Choose Giesekus or Non-Affine PTT Whenever Second Normal Stresses Matter:** Secondary recirculation vortices in non-circular profile extrusion dies and free-surface edge fracture depend directly on $N_2 \ne 0$; affine PTT with $\xi = 0$ sets $N_2 \equiv 0$ and misses both phenomena.
- **Respect the Mobility Bound and Stiff ODE Time-Stepping:** Never allow $\alpha > 0.5$ in homogeneous shear fits, and always integrate multi-mode differential stress equations with stiff-aware solvers (`LSODA`, `Radau`, or implicit BDF).
- **Mitigate Edge Fracture via Small-Angle, Small-Radius Cones or Partitioned-Plate Fixtures:** Shrinking $h_{\mathrm{rim}} = R\tan\theta_0$ directly raises the capillary threshold $|N_2|_{\mathrm{crit}} \approx 2.5\ \Gamma / h_{\mathrm{rim}}$.

<details>
<summary><b>Self-Check Question 1:</b> Why does reversing the rotation direction of a cone-plate rheometer from $+\dot\gamma$ to $-\dot\gamma$ reverse the torque sign from $+\tau_{xy}$ to $-\tau_{xy}$ while leaving the downward axial force $F_z = \frac{1}{2}\pi R^2 N_1$ unchanged in sign?</summary>

Reversing the velocity gradient flips the sign of off-diagonal shear components while leaving streamline tension $\tau_{xx}$ and gradient normal stress $\tau_{yy}$ invariant under $180^{\circ}$ reflection of the flow direction from $+x$ to $-x$. Mathematically, in Eq. 10.5 the production term $2\lambda_k \dot\gamma \tau_{xy,k}$ in the $\tau_{xx,k}$ equation is the product of two odd quantities, namely $\dot\gamma$ and $\tau_{xy,k}$, which is strictly **even** in $\dot\gamma$. Polymer chains stretched along curved streamlines pull radially inward via hoop tension regardless of whether the cone spins clockwise or counterclockwise.

</details>

<details>
<summary><b>Self-Check Question 2:</b> An engineer fits linear PTT with $\xi = 0$ to steady $\eta(\dot\gamma)$ and $N_1(\dot\gamma)$ data and uses it in a 3-D CFD simulation of a square-duct extrusion profile. What secondary flow phenomenon will this simulation miss completely, and why?</summary>

In non-circular straight ducts (square, rectangular, or keyhole profile dies), transverse secondary recirculation vortices in the cross-sectional plane (eight corner-directed vortices in a square channel) are driven specifically by spatial gradients of the **second normal-stress difference** $N_2$. Because affine PTT with $\xi = 0$ predicts $N_2 \equiv 0$ identically, cross-sectional normal-stress imbalances vanish and CFD predicts purely rectilinear axial flow with zero secondary cross-flow, missing weld-line distortion and corner layer redistribution. Capturing transverse die recirculation requires Giesekus with $\alpha > 0$, which predicts $N_2 < 0$, or non-affine Gordon-Schowalter PTT with $\xi > 0$.

</details>

<details>
<summary><b>Self-Check Question 3:</b> During an extrusion line start-up from rest to a nominal wall shear rate of $\dot\gamma_w = 50\ \mathrm{s}^{-1}$, a plant engineer sizes the drive breaker using only the steady shear viscosity $\eta(50\ \mathrm{s}^{-1})$ from a capillary flow curve. Why can the breaker trip during the first $0.1\ \mathrm{s}$ of screw start-up?</summary>

A steady flow curve reports only the post-overshoot asymptotic plateau $\eta(\dot\gamma) = \lim_{t \to \infty} \eta^+(t, \dot\gamma)$. At $Wi = \lambda_{\mathrm{max}}\dot\gamma_w \gg 1$, start-up from an entangled equilibrium rest state stretches intact entanglement strands coherently up to $\gamma_{\mathrm{peak}} \approx 3 - 6$ (occurring at $t_{\mathrm{peak}} = \gamma_{\mathrm{peak}} / \dot\gamma_w \approx 0.06 - 0.12\ \mathrm{s}$ clock time) before convective disentanglement reduces the stress. As seen in Figure 10.1a at $100\ \mathrm{s}^{-1}$, the transient peak shear stress $\tau_{\mathrm{peak}}$ easily exceeds the steady shear stress by $50 - 100\%$ (and even more in entangled melts), producing a brief transient torque spike that trips undersized drives.

</details>

---

## 6. Exercises

1. **[Verify] Zero-Shear Normal-Stress Coefficient** $\Psi_{1,0}$ **& Cone-Plate Axial Thrust Limit:** Prove numerically across Giesekus with $\alpha = 0.25$, linear PTT with $\varepsilon = 0.25$, and exponential PTT with $\varepsilon = 0.25$ on the 3-mode spectrum $g = [60, 25, 8]\ \mathrm{Pa}$, $\tau = [0.02, 0.2, 2.0]\ \mathrm{s}$ that $\lim_{\dot\gamma \to 0} N_1(\dot\gamma)/\dot\gamma^2 = 2\sum g_k\tau_k^2$. Compare against the `polymer_solution_startup.csv` datum at $\dot\gamma = 0.1\ \mathrm{s}^{-1}$, and calculate the shear rate at which axial thrust $F_z = \frac{1}{2}\pi R^2 N_1$ reaches a $2.0\ \mathrm{N}$ normal-force operating threshold on a commercial air-bearing rheometer equipped with a $50\ \mathrm{mm}$ cone.
2. **[Diagnose] Strain Scaling of Start-Up Stress Overshoot:** Evaluate both the coarse synthetic observations at $\dot\gamma \in \{10, 100\}\ \mathrm{s}^{-1}$ and fine-grid 3-mode Giesekus simulations across $\dot\gamma \in \{2, 5, 10, 25, 50, 100, 200\}\ \mathrm{s}^{-1}$. Compare the clock times $t_{\mathrm{peak}}$ of maximum shear stress against the corresponding shear strains $\gamma_{\mathrm{peak}} = \dot\gamma t_{\mathrm{peak}}$, explaining why $\gamma_{\mathrm{peak}}$ varies weakly across a narrow strain band while $t_{\mathrm{peak}}$ spans nearly two orders of magnitude.
3. **[Extend — Implement It Yourself] Explicit Euler Convergence & Stability Breakdown on Start-Up Shear:** Write a from-scratch explicit forward-Euler integrator for a single-mode Giesekus fluid with $\eta_p = 100\ \mathrm{Pa\cdot s}$, $\lambda = 0.5\ \mathrm{s}$, and $\alpha = 0.20$ at $\dot\gamma = 2.0\ \mathrm{s}^{-1}$ over $t \in [0, 3]\ \mathrm{s}$. Quantify the global relative $L_2$ error against `cm.startup_shear` across step sizes $\Delta t \in \{4\times 10^{-3}, 1\times 10^{-3}, 2.5\times 10^{-4}\}\ \mathrm{s}$ to confirm first-order $O(\Delta t^1)$ convergence, and demonstrate numerically why choosing $\Delta t > 2\lambda$ triggers oscillatory instability."""
    ),
]
