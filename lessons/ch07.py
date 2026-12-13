"""Chapter 07: Linear Viscoelasticity — Creep-Recovery Design and Interconversion."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(7)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Classical solid mechanics treats materials as Hookean springs whose stress depends solely on instantaneous strain [$\tau = G\gamma$], whereas classical fluid mechanics treats materials as Newtonian dashpots whose stress depends solely on instantaneous strain rate [$\tau = \eta\dot\gamma$]. Virtually all polymeric melts, elastomers, gels, adhesives, bitumens, and food doughs inhabit the middle ground of **viscoelasticity**—storing a portion of mechanical work elastically in stretched macromolecular conformations while dissipating the remainder viscously as chains slide and relax over finite material timescales.

Consider four engineering problems where separating reversible elastic recoil from irreversible viscous flow determines whether a product succeeds or fails:

1. **Bakery sheeting and proofing of wheat bread dough:** Exiting a pair of gap-reduction rollers, laminated dough snaps back elastically within seconds (increasing sheet thickness and shrinking cut biscuit diameters) while continuing to sag and spread viscously on a proofing conveyor over tens of minutes. Formulators adjusting gluten quality or water hydration must measure **instantaneous springback**, **delayed viscoelastic recoil**, and **permanent viscous flow** independently—something a single steady viscosity reading can never provide.
2. **Bolted chemical-plant flange gaskets (stress relaxation at fixed strain):** Tightening flange bolts compresses a fluoropolymer (PTFE) or fluoroelastomer gasket to a fixed compressive strain $\varepsilon_0$. Over weeks at service temperature, molecular rearrangements relax the sealing stress $\sigma(t) = \varepsilon_0 E(t)$; if the gasket lacks a nonzero equilibrium cross-link modulus [$G_e = 0$], sealing stress eventually decays below internal pipe pressure and the joint leaks.
3. **Pressurized thermoplastic piping & PSA shear-holding tape (creep at fixed stress):** Conversely, an internal gas pressure imposes a constant hoop stress $\sigma_0$ on a buried polyethylene pipe—or a hanging weight imposes a constant shear stress $\tau_0$ on a pressure-sensitive adhesive mounting strip—driving time-dependent creep strain $\gamma(t) = \tau_0 J(t)$.
4. **Extrudate die swell in profile extrusion:** When a molten polymer exits a rectangular or annular die lip, stored normal and shear stresses acquired inside the die land recoil elastically once wall confinement vanishes; first-order linear viscoelasticity links low-rate extrudate swell directly to the **steady-state recoverable shear compliance** $J_e^0$.

Whenever applied strains or stresses remain small enough that microstructural connectivity and entanglement density stay unperturbed, response amplitudes scale proportionally with excitation and satisfy **Boltzmann time-translation superposition**. In this **linear viscoelastic (LVE)** regime, a *single* hereditary kernel—either the **stress-relaxation modulus** $G(t)$ or the **creep compliance** $J(t)$—completely characterizes the material under arbitrary transient loading histories. Two practical competencies anchor industrial LVE work: designing **creep-recovery experiments** long enough to decouple delayed elasticity from terminal viscosity, and numerically **interconverting** $G(t)$ into $J(t)$ across nine or more decades of time without falling into the widespread algebraic error of assuming $J(t) = 1 / G(t)$.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate Boltzmann hereditary integrals from linearity, causality, and time-shift invariance, distinguish uncrosslinked viscoelastic liquids [$G_e = 0$] from cross-linked viscoelastic solids [$G_e > 0$], prove via Taylor expansion why creep without recovery confounds delayed Kelvin-Voigt compliance with terminal viscosity $\eta_1$, and derive the exact Volterra convolution identity linking $G(t)$ and $J(t)$.
- **Algorithmic & Practical:** Implement Hopkins-Hamming Volterra product integration from scratch in NumPy to compute $J(t)$ from $G(t)$ stably across multi-decade logarithmic grids, and fit step-stress creep-recovery histories via Boltzmann superposition.
- **Verification:** Execute an explicit SI hand calculation of Burgers creep-recovery strain decomposition, verify numerical $G(t) \to J(t)$ interconversion to $<10^{-5}$ relative error against closed-form Maxwell liquid and Zener Standard Linear Solid solutions, confirm the universal passivity bound $J(t) G(t) \le 1$, and demonstrate $>12\times$ parameter-uncertainty collapse when recovery data are included on `dough_creep_recovery.csv`.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Boltzmann Hereditary Superposition and Generalized Maxwell (Prony) Spectra

Three physical axioms define the linear viscoelastic regime (Ferry 1980, Ch. 1; Tschoegl 1989, Ch. 3):
1. **Causality:** Stress at present time $t$ can depend only on past and present deformations [$t' \le t$], never on future deformations [$t' > t$].
2. **Time-translation invariance (non-aging):** A step strain $\Delta\gamma$ applied at time $t'$ generates the same relaxing stress $\Delta\tau(t) = G(t - t')\Delta\gamma$ depending only on elapsed age $t - t' \ge 0$.
3. **Linearity (superposition):** Doubling a strain increment doubles its stress response, and the stress produced by a sequence of increments equals the sum of their individual responses.

Partitioning a smooth deformation history $\gamma(t')$ into differential increments $d\gamma(t') = \dot\gamma(t') dt'$ [or partitioning a stress history $\tau(t')$ into $d\tau(t') = \dot\tau(t') dt'$] and summing over all past times $-\infty < t' \le t$ yields the **Boltzmann hereditary integrals**:

$$\tau(t) = \int_{-\infty}^{t} G(t - t') \dot\gamma(t') dt', \qquad \gamma(t) = \int_{-\infty}^{t} J(t - t') \dot\tau(t') dt' \tag{7.1}$$

[where jump discontinuities $\Delta\gamma_m$ at discrete instants $t_m$ are included in the Stieltjes sense via Dirac impulses $\dot\gamma(t') = \sum_m \Delta\gamma_m \delta(t' - t_m)$, contributing $\sum_{t_m \le t} \Delta\gamma_m G(t - t_m)$].

Thermodynamic passivity (non-negative mechanical dissipation under arbitrary cyclic histories) requires $G(t)$ to be completely monotonic—represented in practice by a discrete **generalized Maxwell (Prony) relaxation spectrum** of $M$ parallel spring-dashpot arms with non-negative mode moduli $g_i \ge 0$, strictly positive relaxation times $\tau_i = \eta_i / g_i > 0$, and optional permanent network equilibrium modulus $G_e \ge 0$:

$$G(t) = G_e + \sum_{i=1}^{M} g_i \exp\left(-\frac{t}{\tau_i}\right), \qquad \eta_0 = \sum_{i=1}^{M} g_i \tau_i, \qquad J_e^0 = \frac{\sum_{i=1}^{M} g_i \tau_i^2}{\left(\sum_{i=1}^{M} g_i \tau_i\right)^2} \tag{7.2}$$

Examine how the spectral moments in Eq. (7.2) classify engineering materials at long times [$t \gg \tau_{\max}$]:
- **Viscoelastic solid (**$G_e > 0$**):** Chemical cross-links (vulcanized rubber, cured epoxy) prevent terminal flow. Stress under step strain relaxes to a permanent plateau $G(\infty) = G_e > 0$, and creep compliance under step stress saturates at $J(\infty) = 1 / G_e$.
- **Viscoelastic liquid (**$G_e = 0$**):** Uncrosslinked polymer melts, solutions, and unvulcanized doughs eventually relax $100\%$ of step-strain stress [$G(\infty) = 0$]. Integrating $G(t)$ from $0$ to $\infty$ under steady shear rate $\dot\gamma_0$ gives **zero-shear viscosity** $\eta_0 = \int_0^{\infty} G(u) du = \sum_i g_i \tau_i$ (the first spectral moment), while long-time creep approaches the linear asymptote $J(t) \sim J_e^0 + t / \eta_0$, where the **steady-state recoverable compliance** $J_e^0 = \eta_0^{-2} \int_0^{\infty} u G(u) du$ [controlled by the second spectral moment $\sum_i g_i \tau_i^2$] weights the *slowest* high-molar-mass modes quadratically.

To see immediately why **retardation times in creep differ from relaxation times in step strain**, inspect the three-parameter **Zener Standard Linear Solid (SLS)**—an equilibrium spring $G_e$ placed in parallel with a single Maxwell arm $(G_1, \tau_1)$:

$$G_{\mathrm{SLS}}(t) = G_e + G_1 \exp\left(-\frac{t}{\tau_1}\right), \qquad J_{\mathrm{SLS}}(t) = \frac{1}{G_e} - \frac{G_1}{G_e(G_e + G_1)}\exp\left(-\frac{t}{\tau_c}\right), \qquad \tau_c = \tau_1 \frac{G_e + G_1}{G_e} \tag{7.3}$$

At $t = 0^+$, the dashpot has not yet moved, so both springs act in parallel with glassy stiffness $G(0^+) = G_e + G_1$ and initial compliance $J(0^+) = 1 / (G_e + G_1)$. Under fixed strain, only the Maxwell spring $G_1$ discharges through the dashpot $\eta_1 = G_1 \tau_1$, relaxing with time constant $\tau_1 = \eta_1 / G_1$. Under fixed stress (or zero-stress unloading), however, extending or retracting the dashpot requires stretching the parallel equilibrium spring $G_e$ against the Maxwell spring, lengthening the **creep retardation time** to $\tau_c = \tau_1 (1 + G_1 / G_e) > \tau_1$. Whenever $G_1 \gg G_e$, creep and recovery take many times longer than step-strain stress relaxation.

### 2.2 Industrial Creep-Recovery Protocol Design & the Four-Parameter Burgers Liquid

What is the minimal mechanical circuit capable of reproducing all three signatures of an uncrosslinked structured fluid—instantaneous elastic jump, delayed exponential viscoelasticity, and permanent viscous drift? Placing a **Maxwell unit** [spring $G_1$ in series with dashpot $\eta_1$] in series with a **Kelvin-Voigt unit** [spring $G_2$ in parallel with dashpot $\eta_2$, having retardation time $\tau_2 = \eta_2 / G_2$] forms the four-parameter **Burgers liquid**. Because elements in series share the same applied shear stress $\tau_0$ while their strains add directly, the creep compliance $J(t)$ for $t \ge 0$ is:

$$J(t) = \underbrace{\frac{1}{G_1}}_{\text{instantaneous elastic}} + \underbrace{\frac{t}{\eta_1}}_{\text{irreversible viscous}} + \underbrace{\frac{1}{G_2}\left[1 - \exp\left(-\frac{t}{\tau_2}\right)\right]}_{\text{delayed Kelvin-Voigt}}, \qquad \tau_2 = \frac{\eta_2}{G_2} \tag{7.4a}$$

Notice that as $t \gg \tau_2$, $J(t) \to (1/G_1 + 1/G_2) + t/\eta_1$, identifying the Burgers steady-state recoverable compliance as $J_e^0 = 1/G_1 + 1/G_2$ and zero-shear viscosity as $\eta_0 = \eta_1$.

Now consider a **creep-recovery test** in which constant shear stress $\tau_0$ is applied at $t = 0$ and switched back to zero at unloading time $t = t_1$. By Boltzmann linearity Eq. (7.1), removing $\tau_0$ at $t = t_1$ is mathematically identical to leaving $+\tau_0$ active forever while superposing a negative step stress $-\tau_0$ starting at $t = t_1$:

$$\gamma(t) = \tau_0 J(t) - \tau_0 H(t - t_1) J(t - t_1) \tag{7.4b}$$

where $H(\cdot)$ is the Heaviside step function. Why is fitting **creep data alone** [$0 \le t \le t_1$] dangerously ill-conditioned whenever an impatient QC lab truncates $t_1$ to one or two multiples of $\tau_2$? Expand the delayed Kelvin-Voigt bracket in Eq. (7.4a) in a Taylor series for $t / \tau_2 \lesssim 1$:

$$\frac{1}{G_2}\left[1 - \exp\left(-\frac{t}{\tau_2}\right)\right] = \frac{1}{G_2}\left[\frac{t}{\tau_2} - \frac{1}{2}\left(\frac{t}{\tau_2}\right)^2 + \cdots\right] = \frac{t}{\eta_2} - \frac{t^2}{2\eta_2 \tau_2} + \cdots$$

Substituting this expansion back into Eq. (7.4a) shows that early creep grows linearly with combined slope $(1/\eta_1 + 1/\eta_2)t$: noisy short-time creep data can trade viscous fluidity $1/\eta_1$ against delayed Kelvin-Voigt fluidity $1/\eta_2$ almost arbitrarily without worsening the creep fit. Evaluating Eq. (7.4b) in the **recovery zone** [$t > t_1$], however, cancels the linear $t/\eta_1$ growth identically:

$$\gamma(t) = \underbrace{\frac{\tau_0 t_1}{\eta_1}}_{\text{permanent set }\gamma_{\infty}} + \underbrace{\frac{\tau_0}{G_2}\left[1 - \exp\left(-\frac{t_1}{\tau_2}\right)\right]\exp\left(-\frac{t - t_1}{\tau_2}\right)}_{\text{decaying delayed recoil}}, \qquad t > t_1 \tag{7.4c}$$

Recording recovery until $t - t_1 \gtrsim 4\tau_2$ isolates the permanent viscous offset $\gamma_{\infty} = \tau_0 t_1 / \eta_1$ directly on the strain axis, breaking parameter collinearity completely.

### 2.3 Exact Volterra Convolution Identity & Universal Inequality $J(t) G(t) \le 1$

Why does $J(t)$ *never* equal $1 / G(t)$ except in trivial limiting cases? Take one-sided Laplace transforms $\tilde f(s) = \int_0^{\infty} e^{-s t} f(t) dt$ of both causal Boltzmann integrals in Eq. (7.1) starting from rest at $t = 0$. Applying the convolution theorem [$\mathcal{L}\{f \ast g\} = \tilde f(s)\tilde g(s)$] and $\mathcal{L}\{\dot\gamma\} = s \tilde\gamma(s)$ gives:

$$\tilde\tau(s) = s \tilde G(s) \tilde\gamma(s), \qquad \tilde\gamma(s) = s \tilde J(s) \tilde\tau(s) \implies s^2 \tilde G(s) \tilde J(s) = 1$$

Notice that in the Laplace $s$-domain, $s \tilde J(s) = 1 / [s \tilde G(s)]$ *is* an exact algebraic reciprocal—which is precisely why $J(t)$ and $G(t)$ cannot be reciprocals in the physical time domain. Dividing by $s^2$ as $\tilde G(s)\tilde J(s) = 1 / s^2 = \mathcal{L}\{t\}$ [or writing $[s \tilde J(s)]\tilde G(s) = 1/s = \mathcal{L}\{1\}$ using $\mathcal{L}\{J(0)\delta(t) + J'(t)\} = s \tilde J(s)$] and inverting back to time $t \ge 0$ yields the exact **Volterra integral equation** and **thermodynamic passivity bound** (Ferry 1980, Ch. 3):

$$\int_0^t G(t - u) J(u) du = t \iff J(0) G(t) + \int_0^t G(t - u) J'(u) du = 1, \qquad J(t) G(t) \le 1 \tag{7.5}$$

Proving $J(t) G(t) \le 1$ from Eq. (7.5) takes just two lines: for any passive material, $G(u)$ is positive and monotonically *non-increasing* [$G(t - u) \ge G(t)$ for all $0 \le u \le t$], while $J(u)$ is positive and monotonically *non-decreasing* [$J'(u) \ge 0$]. Replacing $G(t - u)$ inside the second integral of Eq. (7.5) by its lower bound $G(t)$ gives:

$$1 = J(0) G(t) + \int_0^t G(t - u) J'(u) du \ge J(0) G(t) + G(t)\int_0^t J'(u) du = G(t)\left[J(0) + J(t) - J(0)\right] = G(t) J(t)$$

Thus $J(t) \le 1 / G(t)$ everywhere: replacing $J(t)$ with the naive reciprocal $1 / G(t)$ systematically *overpredicts* true creep compliance whenever relaxation modes are actively dispersing.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $G(t), G_e, g_i$ | Shear stress-relaxation modulus, equilibrium network modulus, and Prony mode strengths | $\mathrm{Pa}$ |
| $J(t), J_e^0$ | Shear creep compliance and steady-state recoverable compliance | $\mathrm{Pa^{-1}}$ |
| $\tau_i, \tau_c, \tau_2$ | Prony relaxation times and Zener SLS or Kelvin-Voigt retardation times | $\mathrm{s}$ |
| $\eta_0, \eta_1, \eta_2$ | Zero-shear viscosity, Burgers terminal viscosity, and Kelvin-Voigt dashpot viscosity | $\mathrm{Pa\cdot s}$ |
| $G_1, G_2$ | Burgers instantaneous Maxwell modulus and delayed Kelvin-Voigt modulus | $\mathrm{Pa}$ |
| $\tau_0, t_1, \gamma_{\infty}$ | Applied step creep stress, unloading time, and permanent viscous strain set | $\mathrm{Pa},\ \mathrm{s},\ -$ |

### Worked Engineering Hand Calculation

Before executing our Python solvers, let us check every strain milestone by hand for wheat bread dough modeled as a Burgers liquid with $G_1 = 5000\ \mathrm{Pa}$, $\eta_1 = 1.00\times 10^6\ \mathrm{Pa\cdot s}$, $G_2 = 2000\ \mathrm{Pa}$, and $\eta_2 = 5.00\times 10^4\ \mathrm{Pa\cdot s}$, subjected to shear stress $\tau_0 = 50.0\ \mathrm{Pa}$ for $t_1 = 120\ \mathrm{s}$ and then unloaded to zero stress until $t = 300\ \mathrm{s}$:

1. **Retardation time & instantaneous loading jump at** $t = 0^+$: The Kelvin-Voigt retardation time is $\tau_2 = \eta_2 / G_2 = (5.00\times 10^4) / 2000 = 25.0\ \mathrm{s}$. At $t = 0^+$, neither dashpot has moved, so instantaneous elastic strain jumps to $\gamma(0^+) = \tau_0 / G_1 = 50.0 / 5000 = 0.01000$ [$1.00\%$].
2. **Peak creep strain just prior to unloading (**$t = 120^-\ \mathrm{s}$**):** Over $t_1 = 120\ \mathrm{s} = 4.80 \tau_2$, we have $\exp(-4.80) = 0.008230$. Evaluating the three series contributions in Eq. (7.4a) multiplied by $\tau_0 = 50.0\ \mathrm{Pa}$ gives:
   - Instantaneous Maxwell spring: $\gamma_{\mathrm{inst}} = 50.0 / 5000 = 0.010000$;
   - Delayed Kelvin-Voigt unit: $\gamma_{\mathrm{KV}}(120^-) = (50.0 / 2000)(1 - 0.008230) = 0.025000 \times 0.991770 = 0.024794$;
   - Irreversible Maxwell dashpot: $\gamma_{\mathrm{visc}}(120) = (50.0 \times 120) / 1.00\times 10^6 = 0.006000$.
   Summing the three mechanisms gives peak strain $\gamma(120^-\ \mathrm{s}) = 0.010000 + 0.024794 + 0.006000 = 0.040794$ [$4.08\%$].
3. **Instantaneous springback at** $t = 120^+\ \mathrm{s}$ **& final pan-spread at** $t = 300\ \mathrm{s}$: Unloading $\tau_0 \to 0$ at $t = 120^+\ \mathrm{s}$ immediately recovers $\Delta\gamma_{\mathrm{inst}} = -0.010000$, dropping total strain to $\gamma(120^+\ \mathrm{s}) = 0.030794$. Over the ensuing $180\ \mathrm{s} = 7.20 \tau_2$ recovery phase [$\exp(-7.20) = 0.0007466$], Eq. (7.4c) predicts residual strain
   $$\gamma(300\ \mathrm{s}) = 0.006000 + 0.024794 \times 0.0007466 = 0.006019 \approx 0.00600$$
   Thus $85.3\%$ of peak deformation [$0.03479 / 0.04079$] was recoverable elasticity [$24.5\%$ instantaneous + $60.8\%$ delayed], while only $14.7\%$ [$0.00600$] represents irreversible viscous flow.
4. **Quick check of** $J(t) G(t) \le 1$ **on the Zener SLS:** For $G_e = 300\ \mathrm{Pa}$, $G_1 = 700\ \mathrm{Pa}$, and $\tau_1 = 1.0\ \mathrm{s}$ [$\tau_c = 1.0 \times 1000 / 300 = 3.333\ \mathrm{s}$], at $t = 1.0\ \mathrm{s}$ Eq. (7.3) gives $G_{\mathrm{SLS}}(1) = 300 + 700 e^{-1} = 557.52\ \mathrm{Pa}$ and $J_{\mathrm{SLS}}(1) = \frac{1}{300} - \frac{700}{3.0\times 10^5}e^{-0.3} = (3.333 - 1.729)\times 10^{-3} = 1.605\times 10^{-3}\ \mathrm{Pa^{-1}}$. Multiplying yields $J_{\mathrm{SLS}}(1) G_{\mathrm{SLS}}(1) = 0.8948 < 1$, confirming that naive $1 / G_{\mathrm{SLS}}(1) = 1.794\times 10^{-3}\ \mathrm{Pa^{-1}}$ overestimates compliance by $11.8\%$ even for a single relaxation mode.
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

How do we solve the Volterra integral equation Eq. (7.5) for $J(t_k)$ across a logarithmic grid $0 = t_0 < t_1 < \dots < t_N$ spanning nine decades [$10^{-6}\ \mathrm{s}$ to $10^3\ \mathrm{s}$] without requiring a billion uniform $10^{-6}\ \mathrm{s}$ steps?

Suppose we tried standard trapezoidal quadrature $\int_{t_{j-1}}^{t_j} G(t_k - u) J'(u) du \approx \frac{1}{2}[G(t_k - t_{j-1}) + G(t_k - t_j)](J_j - J_{j-1})$. Once the logarithmic grid reaches $t_k \sim 10\ \mathrm{s}$ with step width $\Delta t_k = t_k - t_{k-1} \sim 0.1\ \mathrm{s}$, fast glassy and Rouse modes [$\tau_i = 10^{-4}$ or $10^{-3}\ \mathrm{s}$] decay from $g_i$ at $u = t_k$ to zero at $u = t_{k-1}$ in less than $1\%$ of the cell width; trapezoidal endpoint evaluation overestimates their integral by orders of magnitude and destabilizes the march.

**Hopkins & Hamming (1957)** solved this multi-decade stiffness problem elegantly via **product integration**. Across each grid subinterval $[t_{j-1}, t_j]$, creep compliance varies smoothly enough to approximate its slope as piecewise constant, $J'(u) \approx (J_j - J_{j-1}) / (t_j - t_{j-1})$, while the rapidly decaying kernel $G(t_k - u)$ is integrated **analytically** using its exact cumulative integral $I(x) \equiv \int_0^x G(w) dw$:

$$\int_{t_{j-1}}^{t_j} G(t_k - u) du = \int_{t_k - t_j}^{t_k - t_{j-1}} G(w) dw = I(t_k - t_{j-1}) - I(t_k - t_j)$$

For a Prony spectrum Eq. (7.2), $I(x) = G_e x + \sum_{i=1}^{M} g_i \tau_i [1 - \exp(-x / \tau_i)]$ is known in exact closed form. Defining the exact cell-averaged modulus $G_{\mathrm{avg},k,j}$ and isolating the unknown $J_k$ from the $j = k$ diagonal cell of Eq. (7.5) yields an explicit lower-triangular march starting from $J_0 = 1 / G(0)$:

$$G_{\mathrm{avg},k,j} = \frac{I(t_k - t_{j-1}) - I(t_k - t_j)}{t_j - t_{j-1}}, \qquad J_k = J_{k-1} + \frac{1 - J_0 G(t_k) - \sum_{j=1}^{k-1} G_{\mathrm{avg},k,j}(J_j - J_{j-1})}{G_{\mathrm{avg},k,k}} \tag{7.6}$$

Inspect the denominator $G_{\mathrm{avg},k,k} = I(t_k - t_{k-1}) / (t_k - t_{k-1})$: because $G(w) > 0$ near $w = 0^+$, its cell average $G_{\mathrm{avg},k,k}$ is strictly positive for *every* positive step width $t_k - t_{k-1} > 0$, rendering Eq. (7.6) unconditionally stable, monotone-preserving, and globally second-order accurate $O(\Delta t^2)$ on smooth grids.

> **Numerical & Experimental Watch-Outs:**
> - **Never use the naive reciprocal** $J(t) \approx 1 / G(t)$: In dispersion transitions $1/G(t)$ can exceed true $J(t)$ by more than a factor of two, and in the terminal flow zone of any viscoelastic liquid $G(t) \propto \exp(-t/\tau_{\max})$ plunges exponentially to zero (making $1/G(t)$ blow up exponentially) whereas true $J(t) \sim J_e^0 + t/\eta_0$ grows linearly.
> - **Pre-tabulating** $I(x)$ **for black-box** $G(t)$ **functions:** When $G(t)$ is supplied as a callable function rather than explicit Prony arrays, `engrheo.viscoelastic.creep_from_relaxation` builds a high-density log-tabulated cumulative integral $I(x)$ extending two decades *below* the smallest grid increment $\Delta t_{\min}$ so fast short-time decay is never missed inside $G_{\mathrm{avg},k,k}$.
> - **Inertial creep ringing at short times (**$t < 0.2\ \mathrm{s}$**):** Applying a sudden step torque on a combined-motor-transducer (CMT) stress-controlled rheometer couples rotor moment of inertia $I$ with sample shear stiffness $G$, launching damped free oscillations ("creep ringing"). Never fit passive monotonic Prony modes blindly to ringing oscillations; either mask the first $0.1$ to $0.5\ \mathrm{s}$ or extract high-frequency $G', G''$ directly from the ringing frequency and logarithmic decrement.
> - **Verifying LVE linearity before creep interconversion:** Always run creep at two stress levels [e.g., $\tau_0 = 25\ \mathrm{Pa}$ and $50\ \mathrm{Pa}$] and verify that $J(t) = \gamma(t) / \tau_0$ overlays within experimental repeatability before applying linear Boltzmann superposition.

### Computational Roadmap

The code cells below execute three progressively practical verification stages:
1. **Cell 1 (`Inside the Algorithm — Tier 1 Verification`):** Implements `creep_volterra_scratch` in ten lines of NumPy directly from Eq. (7.6) and benchmarks it against exact analytical creep laws for both a Maxwell liquid [$L_2$ error $< 10^{-12}$, exact for linear creep] and a Zener Standard Linear Solid [$L_2$ and $L_{\infty}$ errors $< 10^{-5}$], plus `engrheo.viscoelastic.creep_from_spectrum`.
2. **Cell 2 (`Multi-Decade Polystyrene Interconversion`):** Interconverts the 7-mode polystyrene melt relaxation spectrum across nine decades [$10^{-6}$ to $10^3\ \mathrm{s}$], contrasting true Volterra $J(t)$ against the terminal asymptote $J_e^0 + t/\eta_0$ and the diverging naive reciprocal $1/G(t)$ in Figure 7.1, while verifying $J(t) G(t) \le 1$ pointwise.
3. **Cell 3 (`Case Study — Bread Dough Creep-Recovery Protocol Design`):** Fits the Burgers model Eq. (7.4b) to `dough_creep_recovery.csv` across a short $40\ \mathrm{s}$ creep window, the full $120\ \mathrm{s}$ creep window, and the joint $300\ \mathrm{s}$ creep-recovery history, decomposing elastic vs. viscous pan-spread mechanisms in Figure 7.2.
"""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets", "from engrheo import viscoelastic as ve"]),
    code(
        r"""# Inside the Algorithm (Tier 1 Verification): Hopkins-Hamming Volterra interconversion vs. exact Maxwell & Zener SLS
def creep_volterra_scratch(G_fn, I_fn, t: np.ndarray) -> np.ndarray:
    # Product-integration Volterra solver Eq. (7.6) given G(t) and I(x) = integral_0^x G(u) du
    J = np.empty_like(t, dtype=float)
    J[0] = 1.0 / float(G_fn(0.0))
    for k in range(1, t.size):
        a, b = t[:k], t[1 : k + 1]
        G_avg = (I_fn(t[k] - a) - I_fn(t[k] - b)) / (b - a)
        history_sum = J[0] * float(G_fn(t[k])) + float(np.sum(G_avg[:-1] * np.diff(J[:k])))
        J[k] = J[k - 1] + (1.0 - history_sum) / G_avg[-1]
    return J


t_ver = np.linspace(0.0, 10.0, 1001)

# Benchmark 1: Maxwell liquid (G = 1000 Pa, eta = 1500 Pa s -> tau = 1.5 s)
mx_mod = ve.maxwell(G=1000.0, eta=1500.0)
I_mx = lambda x: 1000.0 * 1.5 * (1.0 - np.exp(-np.asarray(x, float) / 1.5))
J_mx_exact = mx_mod["creep"](t_ver)
J_mx_scratch = creep_volterra_scratch(mx_mod["relaxation"], I_mx, t_ver)
J_mx_lib = ve.creep_from_spectrum([1000.0], [1.5], t_ver, Ge=0.0)

# Benchmark 2: Zener Standard Linear Solid (Ge = 300 Pa, G1 = 700 Pa, tau1 = 1.0 s -> tau_c = 10/3 s)
sls_mod = ve.standard_linear_solid(Ge=300.0, G1=700.0, tau1=1.0)
I_sls = lambda x: 300.0 * np.asarray(x, float) + 700.0 * 1.0 * (1.0 - np.exp(-np.asarray(x, float) / 1.0))
J_sls_exact = sls_mod["creep"](t_ver)
J_sls_scratch = creep_volterra_scratch(sls_mod["relaxation"], I_sls, t_ver)
J_sls_lib = ve.creep_from_spectrum([700.0], [1.0], t_ver, Ge=300.0)

rel_l2_mx = float(np.linalg.norm(J_mx_scratch - J_mx_exact) / np.linalg.norm(J_mx_exact))
rel_l2_sls = float(np.linalg.norm(J_sls_scratch - J_sls_exact) / np.linalg.norm(J_sls_exact))
rel_inf_sls = float(np.max(np.abs(J_sls_scratch - J_sls_exact)) / np.max(J_sls_exact))

print(f"Maxwell liquid full-domain relative L2 error:    {rel_l2_mx:.3e}")
print(f"Zener SLS full-domain relative L2 / Linf errors: {rel_l2_sls:.3e} / {rel_inf_sls:.3e}")

assert np.allclose(J_mx_scratch, J_mx_lib, rtol=1e-13, atol=1e-15)
assert np.allclose(J_sls_scratch, J_sls_lib, rtol=1e-13, atol=1e-15)
assert rel_l2_mx < 1.0e-12
assert rel_l2_sls < 5.0e-6 and rel_inf_sls < 1.0e-5
"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Tier 1 Verification: Canonical Mechanical Models & Multi-Decade Polystyrene Interconversion

Figure 7.1 benchmarks Volterra interconversion across two physical settings: Panel (a) tests black-box numerical quadrature (`ve.creep_from_relaxation`) against exact analytical creep laws for the Maxwell liquid and Zener Standard Linear Solid alongside a Kelvin-Voigt solid baseline, while Panel (b) interconverts the 7-mode $170\ ^{\circ}\mathrm{C}$ polystyrene melt Prony spectrum across nine logarithmic decades [$10^{-6}$ to $10^3\ \mathrm{s}$], checking convergence onto $J_e^0 + t/\eta_0$ and strict adherence to $J(t) G(t) \le 1$.
"""
    ),
    code(
        r"""t_lin = np.linspace(0.0, 8.0, 241)
t_markers = np.linspace(0.0, 8.0, 13)
kv_mod = ve.kelvin_voigt(G=300.0, eta=1000.0)

J_mx_num = ve.creep_from_relaxation(mx_mod["relaxation"], t_lin)
J_sls_num = ve.creep_from_relaxation(sls_mod["relaxation"], t_lin)

# 7-mode polystyrene melt Prony spectrum at 170 C
g_ps = np.array([2.70e6, 1.08e6, 6.30e5, 5.40e5, 4.95e5, 3.60e5, 1.35e5])
tau_ps = np.array([1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 5.0, 20.0])
G_ps_fn = lambda s: ve.relaxation_modulus(g_ps, tau_ps, s)

t_ps = np.r_[0.0, np.logspace(-6, 3, 1600)]
J_ps = ve.creep_from_spectrum(g_ps, tau_ps, t_ps)
eta0_ps = ve.zero_shear_viscosity(g_ps, tau_ps)
Je0_ps = ve.steady_state_compliance(g_ps, tau_ps)
product_JG = J_ps * G_ps_fn(t_ps)

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

ax1.plot(t_lin, mx_mod["creep"](t_lin) * 1e3, "-", color=COLORS["crimson"], label="Maxwell exact (liquid)")
ax1.plot(t_markers, J_mx_num[::20] * 1e3, "o", mfc="none", mec=COLORS["crimson"], ms=4.5, label="Maxwell Volterra")
ax1.plot(t_lin, sls_mod["creep"](t_lin) * 1e3, "-", color=COLORS["cobalt"], label="Zener SLS exact (solid)")
ax1.plot(t_markers, J_sls_num[::20] * 1e3, "s", mfc="none", mec=COLORS["cobalt"], ms=4.5, label="Zener SLS Volterra")
ax1.plot(t_lin, kv_mod["creep"](t_lin) * 1e3, "--", color=COLORS["cerulean"], label="Kelvin–Voigt exact")
ax1.set(xlabel="Time $t$ (s)", ylabel=r"Creep compliance $J(t)$ ($\mathrm{kPa^{-1}}$)", ylim=(0.0, 7.0))
ax1.legend(loc="upper left", fontsize=7.3)
panel_label(ax1, "(a)", "Canonical creep compliance")

ax2.loglog(t_ps[1:], J_ps[1:], "-", color=COLORS["cobalt"], lw=1.8, label=r"Volterra $J(t)$ from $G(t)$")
ax2.loglog(t_ps[1:], Je0_ps + t_ps[1:] / eta0_ps, "--", color=COLORS["crimson"], lw=1.4, label=r"Terminal $J_e^0 + t/\eta_0$")
ax2.loglog(t_ps[1:], 1.0 / G_ps_fn(t_ps[1:]), ":", color=COLORS["muted"], lw=1.3, label=r"Naive reciprocal $1/G(t)$")
ax2.set(xlabel="Time $t$ (s)", ylabel=r"Creep compliance $J(t)$ ($\mathrm{Pa^{-1}}$)", ylim=(1.0e-7, 4.0e-1))
ax2.legend(loc="upper left", fontsize=7.5)
panel_label(ax2, "(b)", "Polystyrene Volterra interconversion")

show_figure(fig, "ch07_models_interconversion")

long_rel_err = abs(J_ps[-1] - (Je0_ps + t_ps[-1] / eta0_ps)) / J_ps[-1]
print(f"Polystyrene melt moments: eta0 = {eta0_ps:.4e} Pa s, Je0 = {Je0_ps:.4e} 1/Pa")
print(f"Min / max of J(t)*G(t) across 0..10^3 s: {product_JG.min():.4e} / {product_JG.max():.6f}")
print(f"Long-time asymptote relative discrepancy at t = 1000 s: {long_rel_err:.3e}")

assert np.all(product_JG <= 1.0 + 1.0e-10)
assert np.min(product_JG) < 0.65
assert long_rel_err < 1.0e-4
"""
    ),
    md(
        r"""
### 4.2 Case Study: Wheat Bread Dough Creep-Recovery Design (Tier 2 — Synthetic Teaching Dataset)

We next analyze `dough_creep_recovery.csv`, a **Tier 2 synthetic recovery dataset** modeling sheeted wheat bread dough at $25\ ^{\circ}\mathrm{C}$ subjected to $\tau_0 = 50.0\ \mathrm{Pa}$ for $t_1 = 120\ \mathrm{s}$ followed by zero-stress recovery to $300\ \mathrm{s}$, with additive optical-encoder strain noise $\sigma_{\varepsilon} = 10^{-4}$ and ground-truth Burgers parameters matching our Section 2 hand calculation [$G_1 = 5000\ \mathrm{Pa}$, $\eta_1 = 1.0\times 10^6\ \mathrm{Pa\cdot s}$, $G_2 = 2000\ \mathrm{Pa}$, $\eta_2 = 5.0\times 10^4\ \mathrm{Pa\cdot s}$, $\tau_2 = 25.0\ \mathrm{s}$]. Below we fit Eq. (7.4b) across three protocol durations—a rushed $40\ \mathrm{s}$ QC creep window [$1.6 \tau_2$], the full $120\ \mathrm{s}$ creep window [$4.8 \tau_2$], and the complete $300\ \mathrm{s}$ joint creep-recovery history—to quantify how recovery sharpens terminal viscosity $\eta_1$ and permanent pan-spread predictions.
"""
    ),
    code(
        r"""dough_df = pd.read_csv(datasets.path("dough_creep_recovery.csv"), comment="#")
t_dough = dough_df["time_s"].to_numpy()
strain_dough = dough_df["strain"].to_numpy()
tau0_dough, t_unload = 50.0, 120.0
short_creep_mask = t_dough <= 40.0  # rapid 40 s QC creep window (1.6 * tau_2)
creep_only_mask = t_dough <= t_unload
burgers_names = ("G1", "eta1", "G2", "eta2")
burgers_true = np.array([5000.0, 1.0e6, 2000.0, 5.0e4])


def burgers_history(t_arr: np.ndarray, G1: float, eta1: float, G2: float, eta2: float) -> np.ndarray:
    J_eval = lambda s: np.where(s >= 0.0, ve.burgers_creep(np.maximum(s, 0.0), G1, eta1, G2, eta2), 0.0)
    return tau0_dough * (J_eval(t_arr) - np.where(t_arr > t_unload, J_eval(t_arr - t_unload), 0.0))


p_short, cov_short = optimize.curve_fit(
    lambda s, G1, eta1, G2, eta2: tau0_dough * ve.burgers_creep(s, G1, eta1, G2, eta2),
    t_dough[short_creep_mask],
    strain_dough[short_creep_mask],
    p0=[4.0e3, 5.0e5, 1.5e3, 2.0e4],
    bounds=(1.0, np.inf),
)
rel_sd_short = np.sqrt(np.diag(cov_short)) / p_short

p_creep_only, cov_creep = optimize.curve_fit(
    lambda s, G1, eta1, G2, eta2: tau0_dough * ve.burgers_creep(s, G1, eta1, G2, eta2),
    t_dough[creep_only_mask],
    strain_dough[creep_only_mask],
    p0=[4.0e3, 5.0e5, 1.5e3, 2.0e4],
    bounds=(1.0, np.inf),
)
rel_sd_creep = np.sqrt(np.diag(cov_creep)) / p_creep_only

p_joint, cov_joint = optimize.curve_fit(
    burgers_history,
    t_dough,
    strain_dough,
    p0=[4.0e3, 5.0e5, 1.5e3, 2.0e4],
    bounds=(1.0, np.inf),
)
rel_sd_joint = np.sqrt(np.diag(cov_joint)) / p_joint

for label, pv, rsd in (
    ("Short 40 s creep-only (1.6 * tau_2)", p_short, rel_sd_short),
    ("Full 120 s creep-only (4.8 * tau_2)", p_creep_only, rel_sd_creep),
    ("Joint creep + recovery (0..300 s)", p_joint, rel_sd_joint),
):
    items = ", ".join(f"{nm}={val:.4g} (+/-{100*sd:.2f}%)" for nm, val, sd in zip(burgers_names, pv, rsd))
    print(f"{label}:\n  {items}")

perm_pred_short = tau0_dough * t_unload / p_short[1]
perm_pred_joint = tau0_dough * t_unload / p_joint[1]
perm_true = tau0_dough * t_unload / burgers_true[1]
print(f"Permanent viscous strain: true = {perm_true:.5f}, 40 s creep fit = {perm_pred_short:.5f}, joint fit = {perm_pred_joint:.5f}")

# Mechanism decomposition using calibrated joint Burgers parameters
G1_f, eta1_f, G2_f, eta2_f = (float(x) for x in p_joint)
tau2_f = eta2_f / G2_f
gamma_inst = np.where(t_dough <= t_unload, tau0_dough / G1_f, 0.0)
gamma_visc = tau0_dough * np.minimum(t_dough, t_unload) / eta1_f
kv_fn = lambda s: (tau0_dough / G2_f) * (1.0 - np.exp(-np.maximum(s, 0.0) / tau2_f))
gamma_delayed = kv_fn(t_dough) - np.where(t_dough > t_unload, kv_fn(t_dough - t_unload), 0.0)

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

sub_d = np.arange(0, t_dough.size, 5)
ax1.axvline(t_unload, color=COLORS["muted"], ls=":", lw=1.0)
ax1.plot(t_dough[sub_d], strain_dough[sub_d], "o", ms=3.8, mfc="none", mec=COLORS["ink"], label="Observations")
ax1.plot(t_dough, burgers_history(t_dough, *p_short), "--", color=COLORS["crimson"], lw=1.5, label="40 s creep-only fit")
ax1.plot(t_dough, burgers_history(t_dough, *p_joint), "-", color=COLORS["cobalt"], lw=1.7, label="Joint creep–recovery")
ax1.set(xlabel="Time $t$ (s)", ylabel=r"Shear strain $\gamma(t)$ ($-$)", ylim=(0.004, 0.047))
ax1.legend(loc="upper right", fontsize=7.2)
panel_label(ax1, "(a)", "Creep-only vs. joint recovery fit")

ax2.axvline(t_unload, color=COLORS["muted"], ls=":", lw=1.0)
ax2.plot(t_dough, gamma_inst + gamma_delayed + gamma_visc, "-", color=COLORS["ink"], lw=1.5, label="Total Burgers strain")
ax2.plot(t_dough, gamma_delayed, "-", color=COLORS["cobalt"], lw=1.5, label="Delayed Kelvin–Voigt")
ax2.plot(t_dough, gamma_inst, "--", color=COLORS["cerulean"], lw=1.3, label="Instantaneous elastic")
ax2.plot(t_dough, gamma_visc, "-.", color=COLORS["crimson"], lw=1.5, label="Irreversible viscous")
ax2.set(xlabel="Time $t$ (s)", ylabel=r"Strain contribution ($-$)", ylim=(-0.002, 0.046))
ax2.legend(loc="upper right", fontsize=7.2)
panel_label(ax2, "(b)", "Burgers strain decomposition")

show_figure(fig, "ch07_dough_creep_recovery")

assert np.max(rel_sd_short) > 0.50, "Short creep-only window must exhibit severe collinearity"
assert rel_sd_creep[1] > 12.0 * rel_sd_joint[1], "Recovery phase sharpens eta1 precision by >12x even over 120 s creep"
assert np.max(rel_sd_joint) < 0.01
assert np.allclose(p_joint, burgers_true, rtol=0.02)
assert abs(perm_pred_joint - perm_true) / perm_true < 0.01
assert np.allclose(gamma_inst + gamma_delayed + gamma_visc, burgers_history(t_dough, *p_joint), atol=1e-12)
"""
    ),
    md(
        r"""
### How to Read Figures 7.1 and 7.2

- **Figure 7.1(a) — Canonical creep compliance (Tier 1 Numerical Verification):** Open crimson circles and open cobalt squares generated by `ve.creep_from_relaxation` land directly on the exact analytical trajectories of the **Maxwell liquid** [$J(t) = 1/G + t/\eta$, jumping instantaneously to $1.0\ \mathrm{kPa^{-1}}$ at $t = 0^+$ and drifting upward indefinitely at $1/\eta = 0.667\ \mathrm{kPa^{-1}\cdot s^{-1}}$] and the **Zener Standard Linear Solid** [jumping to $1/(G_e + G_1) = 1.0\ \mathrm{kPa^{-1}}$ at $t = 0^+$ and retarding exponentially with $\tau_c = 3.33\ \mathrm{s}$ toward the cross-linked solid plateau $1/G_e = 3.33\ \mathrm{kPa^{-1}}$]. The dashed cerulean **Kelvin-Voigt** curve starts from zero compliance at $t = 0^+$ (rigid dashpot lockup under step stress) and approaches $1/G = 3.33\ \mathrm{kPa^{-1}}$.
- **Figure 7.1(b) — Polystyrene Volterra interconversion:** Across nine decades of time [$10^{-6}$ to $10^3\ \mathrm{s}$], true Volterra compliance $J(t)$ (solid cobalt) transitions from the glassy plateau $1/G(0) \approx 1.68\times 10^{-7}\ \mathrm{Pa^{-1}}$ through the entanglement plateau [$J \sim 10^{-6}\ \mathrm{Pa^{-1}}$] and merges onto the dashed crimson terminal liquid asymptote $J_e^0 + t/\eta_0$ [$\eta_0 = 5.06\times 10^6\ \mathrm{Pa\cdot s}$, $J_e^0 = 2.48\times 10^{-6}\ \mathrm{Pa^{-1}}$] to within $6\times 10^{-7}$ relative accuracy by $t = 1000\ \mathrm{s}$. Look at the dotted gray curve $1/G(t)$: throughout the terminal transition [$t > 20\ \mathrm{s}$], $1/G(t)$ shoots vertically off the top of the chart because $G(t) \propto \exp(-t/20\ \mathrm{s})$ decays exponentially while true $J(t)$ grows only linearly. Meanwhile, the printed invariant check confirms $\max [J(t) G(t)] = 1.000000$ at $t = 0$ and $\min [J(t) G(t)] \to 0$ at long times.
- **Figure 7.2(a) — Creep-only vs. joint recovery fit:** Vertical dotted lines mark stress removal at $t_1 = 120\ \mathrm{s}$. Notice how the dashed crimson curve fitted exclusively to the first $40\ \mathrm{s}$ of creep tracks the early observations [$0 \le t \le 40\ \mathrm{s}$] smoothly by eye, yet misassigns delayed gluten recoil into viscous flow [$\eta_{1,\mathrm{fit}} = 6.78\times 10^5\ \mathrm{Pa\cdot s}$ biased down by $32\%$ with $\pm 79\%$ standard error], missing peak creep at $120\ \mathrm{s}$ and overpredicting permanent proofing spread at $300\ \mathrm{s}$ by $47.5\%$. Even fitting the full $120\ \mathrm{s}$ creep curve leaves $\eta_1$ uncertain by $\pm 2.81\%$, whereas including the zero-stress recovery trajectory (solid cobalt curve) collapses $\eta_1$ uncertainty to $\pm 0.19\%$—nearly a fifteenfold precision gain.
- **Figure 7.2(b) — Burgers strain decomposition:** Separating the calibrated dough response into its three physical mechanisms verifies every number from our Section 2 hand calculation: the dashed cerulean instantaneous spring [$0.0100$] vanishes abruptly at $t = 120^+\ \mathrm{s}$; the solid cobalt delayed Kelvin-Voigt gluten stretch climbs to $0.0248$ and recoils back to zero over $120 < t \le 300\ \mathrm{s}$; and the dash-dot crimson viscous dashpot ramps linearly from $0$ to $0.0060$ during loading and freezes horizontally at $\gamma_{\infty} = 0.0060$ the moment shear stress is removed.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

Trace the universal product $J(t) G(t)$ across the full viscoelastic timeline to solidify how compliance and relaxation mirror each other:
1. **Short-time glassy elasticity (**$t \to 0^+$**):** Every dashpot acts momentarily frozen, so the material responds as a pure Hookean spring of modulus $G_0 = G_e + \sum_i g_i$ and compliance $J_0 = 1/G_0$, satisfying $J(0^+) G(0^+) = 1$.
2. **Intermediate relaxation dispersion (**$0 < t \lesssim \tau_{\max}$**):** Modes whose $\tau_i < t$ have relaxed their stress while modes with $\tau_i > t$ still resist creep, depressing $J(t) G(t)$ strictly below unity (often down to $0.3$ to $0.7$ across broad molar-mass distributions).
3. **Long-time terminal fate (**$t \to \infty$**):** A cross-linked solid [$G_e > 0$] settles onto pure network elasticity with $G(\infty) = G_e$ and $J(\infty) = 1/G_e$, restoring $J(\infty) G(\infty) = 1$. An uncrosslinked liquid [$G_e = 0$] loses elastic memory exponentially [$G(t) \sim g_{\max} e^{-t/\tau_{\max}}$] while flowing algebraically [$J(t) \sim t/\eta_0$], driving $J(t) G(t) \to 0$.

### Key Takeaways for Industrial Practice

- **Always pair creep with zero-stress recovery:** Run both loading [$0 \le t \le t_1$] and unloading [$t_1 < t \le t_{\mathrm{end}}$] for at least $4$ to $5$ characteristic retardation times so permanent viscous drift $\tau_0 t_1 / \eta_0$ decouples cleanly from delayed elastic recoil.
- **Interconvert** $G(t) \leftrightarrow J(t)$ **via Volterra product integration, never** $1/G(t)$: Use Hopkins-Hamming exact-kernel cell averaging (`ve.creep_from_spectrum` or `ve.creep_from_relaxation`) so multi-decade logarithmic grids remain stable and second-order accurate.
- **Distinguish viscoelastic solids (**$G_e > 0$**) from high-viscosity liquids (**$G_e = 0$**):** A high-viscosity uncrosslinked polymer [$\eta_0 \sim 10^7\ \mathrm{Pa\cdot s}$] can mimic a solid over a one-minute test yet will creep inexorably and relax gasket bolt load to zero over weeks.
- **Remember** $J_e^0$ **weights high-molar-mass tails far more strongly than** $\eta_0$: Because $\eta_0 = \sum g_i \tau_i$ scales with the first moment of $\tau_i$ whereas $J_e^0 = (\sum g_i \tau_i^2)/\eta_0^2$ scales with the second moment, adding a small high-molar-mass tail barely shifts viscosity while dramatically increasing recoverable compliance and extrudate die swell.

<details>
<summary><b>Self-Check Question 1:</b> Suppose a busy bakery QC technician shortens the bread-dough creep test from $120\ \mathrm{s}$ loading + $180\ \mathrm{s}$ recovery down to $10\ \mathrm{s}$ loading + $20\ \mathrm{s}$ recovery [where $\tau_2 = 25\ \mathrm{s}$] and reads off "recoverable compliance" directly as $\Delta\gamma_{\mathrm{recov}} / \tau_0 = [\gamma(10^-) - \gamma(30)] / \tau_0$. By what percentage will their direct readout underestimate true $J_e^0 = 1/G_1 + 1/G_2$?</summary>

**Answer:** True steady-state recoverable compliance is $J_e^0 = 1/5000 + 1/2000 = 2.00\times 10^{-4} + 5.00\times 10^{-4} = 7.00\times 10^{-4}\ \mathrm{Pa^{-1}}$. After only $t_1 = 10\ \mathrm{s} = 0.40\tau_2$ of loading, the Kelvin-Voigt unit reaches just $1 - e^{-0.40} = 32.97\%$ of its equilibrium delayed compliance, and after only $20\ \mathrm{s} = 0.80\tau_2$ of recovery only $1 - e^{-0.80} = 55.07\%$ of that partially charged delayed strain recoils. Total recovered compliance read directly at $t = 30\ \mathrm{s}$ is therefore $2.00\times 10^{-4} + 5.00\times 10^{-4}(0.3297)(0.5507) = 2.908\times 10^{-4}\ \mathrm{Pa^{-1}}$—underestimating true $J_e^0$ by $58.5\%$. Either extend both stages past $4\tau_2 \approx 100\ \mathrm{s}$ or fit the transient Boltzmann equation Eq. (7.4b).

</details>

<details>
<summary><b>Self-Check Question 2:</b> In a Zener Standard Linear Solid elastomer mount with equilibrium modulus $G_e = 200\ \mathrm{Pa}$, relaxing Maxwell arm $G_1 = 1800\ \mathrm{Pa}$, and step-strain relaxation time $\tau_1 = 1.0\ \mathrm{s}$, how long is the step-stress creep retardation time $\tau_c$, and what physical mechanism makes creep ten times slower than stress relaxation?</summary>

**Answer:** By Eq. (7.3), $\tau_c = \tau_1 (G_e + G_1)/G_e = 1.0 \times (200 + 1800)/200 = 10.0\ \mathrm{s}$. Under fixed step strain, the outer boundary is locked, so the stiff spring $G_1 = 1800\ \mathrm{Pa}$ discharges directly through the dashpot $\eta_1 = G_1 \tau_1 = 1800\ \mathrm{Pa\cdot s}$ at fast rate $G_1 / \eta_1 = 1.0\ \mathrm{s^{-1}}$. Under fixed step stress (or zero-stress recoil), once the stiff spring transfers load onto the parallel network, the soft equilibrium spring $G_e = 200\ \mathrm{Pa}$ must pull that same $\eta_1 = 1800\ \mathrm{Pa\cdot s}$ dashpot across nine times larger displacement to reach final strain $\tau_0 / G_e$, slowing the characteristic time constant by $(G_e + G_1)/G_e = 10$.

</details>

<details>
<summary><b>Self-Check Question 3:</b> A plant maintenance engineer compares uncrosslinked virgin PTFE [$G_e = 0$] against peroxide-crosslinked fluoroelastomer [$G_e = 1.5\ \mathrm{MPa}$] for a bolted pipe flange gasket compressed to fixed strain $\varepsilon_0 = 10\%$. Both materials exhibit the same initial $1\ \mathrm{s}$ modulus of $6.0\ \mathrm{MPa}$ at service temperature. Which gasket maintains long-term bolt sealing pressure without retorquing, and why would plugging the measured stress-relaxation curve $E(t)$ into $\varepsilon_{\mathrm{creep}}(t) \approx \sigma_0 / E(t)$ mispredict constant-load creep?</summary>

**Answer:** Only the **cross-linked fluoroelastomer (**$G_e > 0$**)** maintains permanent bolt sealing stress without retorquing: its relaxation modulus levels off at its permanent network plateau [$E(\infty) \approx 3 G_e = 4.5\ \mathrm{MPa}$, retaining $75\%$ of initial sealing pressure indefinitely], whereas uncrosslinked PTFE [$G_e = 0$] relaxes stress slowly toward zero via chain slip ("cold flow"), requiring spring-loaded Belleville washers or periodic bolt retorquing. Furthermore, if the gasket were instead under constant bolt load $\sigma_0$ (spring-loaded flange), writing $\varepsilon(t) \approx \sigma_0 / E(t)$ commits the naive reciprocal fallacy $J(t) \approx 1/G(t)$, which violates Eq. (7.5) and systematically overestimates transient creep deformation throughout the relaxation zone.

</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Grid-Convergence Order of Hopkins-Hamming Volterra Interconversion:** On $t \in [0, 5.0]\ \mathrm{s}$ for the Zener Standard Linear Solid with $G_e = 300\ \mathrm{Pa}$, $G_1 = 700\ \mathrm{Pa}$, and $\tau_1 = 1.0\ \mathrm{s}$, run `ve.creep_from_spectrum([700.0], [1.0], t, Ge=300.0)` across uniform grids $N \in \{32, 64, 128, 256, 512\}$ intervals. Measure the full-domain relative $L_2$ and $L_{\infty}$ errors against exact $J_{\mathrm{SLS}}(t)$ in Eq. (7.3) and verify second-order $O(\Delta t^2)$ empirical convergence.
2. **[Diagnose] Creep-Duration Sensitivity & Permanent Pan-Spread Prediction:** Using the ground-truth Burgers bread-dough parameters $G_1 = 5000\ \mathrm{Pa}$, $\eta_1 = 10^6\ \mathrm{Pa\cdot s}$, $G_2 = 2000\ \mathrm{Pa}$, $\eta_2 = 5\times 10^4\ \mathrm{Pa\cdot s}$, $\tau_0 = 50\ \mathrm{Pa}$, and strain noise $\sigma_{\varepsilon} = 10^{-4}$, simulate synthetic tests across creep durations $t_1 \in \{15, 30, 60, 120, 240\}\ \mathrm{s}$ with and without a $180\ \mathrm{s}$ recovery phase. Quantify the relative parameter estimation error in $\eta_1$ as a function of $t_1 / \tau_2$.
3. **[Extend — Implement It Yourself] Multi-Step Boltzmann Stress Superposition & Stress Reversal:** Write a function `boltzmann_steps_exact(G_fn, step_times, step_deltas, t_eval)` evaluating $\tau(t) = \sum_m \Delta\gamma_m H(t - t_m) G(t - t_m)$ for a two-mode generalized Maxwell fluid with $g = [1200, 400]\ \mathrm{Pa}$ and $\tau = [0.4, 4.0]\ \mathrm{s}$ subjected to $\Delta\gamma = +0.08$ at $t = 0\ \mathrm{s}$, $+0.08$ at $t = 1.5\ \mathrm{s}$, and $-0.16$ (return to zero net strain) at $t = 3.0\ \mathrm{s}$. Verify agreement with finely sampled `ve.boltzmann_stress` and explain physically why shear stress becomes **negative** immediately after returning the sample to $\gamma = 0$ at $t = 3.0^+\ \mathrm{s}$.
"""
    ),
]
