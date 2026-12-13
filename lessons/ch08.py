"""Chapter 08: Oscillatory Rheology (SAOS) — LVE Limits, Gelation, and Cox-Merz."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(8)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Small-amplitude oscillatory shear (SAOS) is the workhorse nondestructive probe of modern industrial rheology laboratories. Why do formulators and polymer engineers run oscillatory sweeps far more often than steady rotational flow curves? In steady unidirectional shear, accumulated strain $\gamma(t) = \dot\gamma t$ grows without bound: fragile emulsion networks tear apart within seconds, and entangled polymer melts suffer **edge fracture** (free-surface meniscus roll-in driven by second normal stress differences) at shear rates as low as $1$ to $5\ \mathrm{s^{-1}}$ in cone-and-plate fixtures. By contrast, oscillating the upper plate sinusoidally at a tiny strain amplitude $\gamma(t) = \gamma_0 \sin(\omega t)$ [typically $\gamma_0 \sim 0.05\%$ to $1\%$] wiggles molecules and colloidal bonds gently around equilibrium without rupturing the microstructure.

Decomposing the resulting periodic shear stress into an **elastic storage modulus** $G'(\omega)$ (in phase with strain $\gamma$ units) and a **viscous loss modulus** $G''(\omega)$ (in phase with strain rate $\dot\gamma$ units) powers four essential plant and R&D workflows:

1. **Formulation stability & dispensing yield via amplitude sweeps:** Sweeping strain amplitude $\gamma_0$ at fixed angular frequency $\omega$ on a cosmetic skin cream, solder paste, or ceramic ink identifies both the nondestructive **linear viscoelastic plateau limit** $\gamma_{\mathrm{LVE}}$ [certifying shelf-storage network stiffness $G_0'$] and the **oscillatory yield / flow crossover** [$G' = G''$, quantifying the strain and stress needed to fluidize the product through a pump nozzle].
2. **Incoming resin lot qualification via frequency-sweep crossovers:** Inside the safe LVE strain limit [$\gamma_0 < \gamma_{\mathrm{LVE}}$], sweeping $\omega$ across an incoming batch of polyethylene or polystyrene locates the terminal-to-rubbery crossover point $(\omega_c, G_c)$: horizontal shifts in $\omega_c$ immediately flag lot-to-lot drift in weight-average molar mass $M_w$, while vertical shifts in $G_c$ flag changes in polydispersity [$M_w / M_n$].
3. **Precision curing & pot-life timing via Winter-Chambon gelation:** Monitoring an aerospace epoxy, silicone encapsulant, or dairy protein gel simultaneously across multiple frequencies pinpoints the exact percolation **gel time** $t_{\mathrm{gel}}$ where an infinite sample-spanning network forms—eliminating the multi-minute systematic bias of naive single-frequency $G' = G''$ crossover rules.
4. **High-rate extruder viscosity prediction via the Cox-Merz rule:** For homogeneous entangled melts and polymer solutions, evaluating complex dynamic viscosity $\lvert \eta^{\ast}(\omega)\rvert$ up to $\omega = 100$ to $500\ \mathrm{rad/s}$ predicts steady-shear extruder viscosity $\eta(\dot\gamma)$ at $\dot\gamma = \omega$ cleanly across rates where steady rotational rheometry fails by edge fracture.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Derive harmonic SAOS stress projections and per-cycle viscous energy dissipation $W_{\mathrm{cyc}} = \pi \gamma_0^2 G''$, diagnose combined-motor-transducer (CMT) rotor-inertia corruption when raw phase angles exceed $\delta_{\mathrm{raw}} > 175^{\circ}$ at high $\omega$, formulate the Winter-Chambon scale-free critical gel equations, and explain physically when the empirical Cox-Merz rule succeeds or fails.
- **Algorithmic & Practical:** Implement trigger-phase-invariant and DC-offset-invariant three-column linear least-squares waveform demodulation, plateau-averaged LVE limit interpolation, order-invariant log-log crossover detection, and multi-frequency Winter-Chambon gel-point inversion.
- **Verification:** Complete an explicit SI hand calculation of SAOS waveform moduli, cyclic dissipation, and Winter-Chambon loss tangent, recover exact $G'$, $G''$, and $\delta$ from noisy phase-shifted waveforms, verify $t_{\mathrm{gel}}, n, S$ recovery on `food_gel_time_sweep.csv` against `engrheo.oscillatory.winter_chambon`, and benchmark Cox-Merz correspondence on `polymer_solution_cox_merz.csv`.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Harmonic Stress Decomposition, Energy Dissipation, and Terminal Scaling

Impose a sinusoidal shear strain $\gamma(t) = \gamma_0 \sin(\omega t)$ at angular frequency $\omega = 2\pi f$ (in $\mathrm{rad/s}$, where $f$ is cyclic frequency in $\mathrm{Hz}$ units), so the instantaneous shear rate is $\dot\gamma(t) = d\gamma/dt = \gamma_0 \omega \cos(\omega t)$. Inside the linear viscoelastic regime, time-translation invariance guarantees that once initial startup transients decay, the steady-periodic shear stress oscillates purely at the *same* fundamental frequency $\omega$, shifted ahead in phase by angle $\delta(\omega) \in [0, \pi/2]$ (Ferry 1980, Ch. 2; Mezger 2020, Ch. 8). Expanding $\sin(\omega t + \delta) = \cos\delta \sin(\omega t) + \sin\delta \cos(\omega t)$ splits stress uniquely into an in-phase elastic wave and a quadrature [$90^{\circ}$-leading] viscous wave:

$$\tau(t) = \tau_0 \sin(\omega t + \delta) = \gamma_0 \left[G'(\omega)\sin(\omega t) + G''(\omega)\cos(\omega t)\right], \qquad \tan\delta(\omega) = \frac{G''(\omega)}{G'(\omega)} \tag{8.1}$$

where $G'(\omega) \equiv (\tau_0 / \gamma_0)\cos\delta$ is the **storage modulus** and $G''(\omega) \equiv (\tau_0 / \gamma_0)\sin\delta$ is the **loss modulus**. Two canonical benchmarks bound $\delta$:
- **Ideal Hookean solid (**$\tau = G\gamma$**):** Stress peaks simultaneously with peak strain [$\delta = 0^{\circ}$, $G' = G$, $G'' = 0$, $\tan\delta = 0$].
- **Ideal Newtonian liquid (**$\tau = \eta\dot\gamma = \eta\gamma_0\omega\cos(\omega t)$**):** Stress peaks simultaneously with peak strain rate—one-quarter cycle [$90^{\circ}$] ahead of peak strain [$\delta = 90^{\circ}$, $G' = 0$, $G'' = \eta\omega$, $\tan\delta \to \infty$].

Integrating mechanical power per unit volume $\tau(t)\dot\gamma(t)$ across one full period $T_p = 2\pi / \omega$ reveals why $G'$ and $G''$ carry the names *storage* and *loss*:

$$W_{\mathrm{cyc}} = \oint \tau d\gamma = \int_0^{2\pi/\omega} \gamma_0^2 \omega \left[G'\sin(\omega t)\cos(\omega t) + G''\cos^2(\omega t)\right] dt = 0 + \pi \gamma_0^2 G''(\omega) \tag{8.1b}$$

The $G'$ contribution stores elastic energy during quarter-cycles $1$ and $3$ and returns $100\%$ of it reversibly to the drive motor during quarter-cycles $2$ and $4$ (net cycle integral zero), whereas $G''$ measures the irreversible viscous heat dissipated per unit volume per cycle.

Pythagorean combination of $G'$ and $G''$ defines the **complex shear modulus magnitude** $\lvert G^{\ast}(\omega)\rvert$ [from $G^{\ast} = G' + i G''$] and **complex dynamic viscosity magnitude** $\lvert \eta^{\ast}(\omega)\rvert$ [from $\eta^{\ast} = G^{\ast} / (i\omega) = \eta' - i\eta''$ with $\eta' = G''/\omega$ and $\eta'' = G'/\omega$]:

$$\lvert G^{\ast}(\omega)\rvert = \sqrt{G'(\omega)^2 + G''(\omega)^2} = \frac{\tau_0}{\gamma_0}, \qquad \lvert \eta^{\ast}(\omega)\rvert = \frac{\lvert G^{\ast}(\omega)\rvert}{\omega} = \sqrt{\eta'(\omega)^2 + \eta''(\omega)^2} \tag{8.2}$$

Substituting the Prony relaxation kernel Eq. (7.2) with $G_e = 0$ into Boltzmann's integral Eq. (7.1) for $\dot\gamma(t') = \gamma_0\omega\cos(\omega t')$ yields the exact multi-mode dynamic moduli:

$$G'(\omega) = \sum_{i=1}^{M} g_i \frac{(\omega\tau_i)^2}{1 + (\omega\tau_i)^2}, \qquad G''(\omega) = \sum_{i=1}^{M} g_i \frac{\omega\tau_i}{1 + (\omega\tau_i)^2} \tag{8.2b}$$

Look at the low-frequency **terminal liquid limit** [$\omega \tau_{\max} \ll 1$], where oscillation is so slow that every molecular chain relaxes within a fraction of a cycle [$1 + (\omega\tau_i)^2 \approx 1$]:
- $G''(\omega) \sim \left(\sum_i g_i \tau_i\right)\omega = \eta_0 \omega \propto \omega^1$ [**log-log slope** $1$, giving $\lim_{\omega\to 0}\lvert\eta^{\ast}(\omega)\rvert = \eta_0$];
- $G'(\omega) \sim \left(\sum_i g_i \tau_i^2\right)\omega^2 = \eta_0^2 J_e^0 \omega^2 \propto \omega^2$ [**log-log slope** $2$].

Observing clean slopes of $2$ on $G'$ and $1$ on $G''$ in the lowest frequency decade certifies that a polymer melt has reached true terminal liquid relaxation without unmelted crystallites, gel particles, or yield stress.

### 2.2 High-Frequency Instrument-Inertia Ceiling in CMT Rheometers

Most modern industrial benchtop rheometers are single-head **combined motor-transducer (CMT)** stress-controlled instruments: one drag-cup or synchronous motor applies torque $M(t)$ at the top of the spindle while an optical encoder on that *same* shaft measures angular deflection $\theta(t)$. Applying Newton's rotational second law $M(t) - M_{\mathrm{sample}}(t) = I \ddot\theta(t)$ to a sinusoidal deflection $\theta(t) = \theta_0 \sin(\omega t)$—whose angular acceleration $\ddot\theta(t) = -\omega^2 \theta_0 \sin(\omega t)$ is **180 degrees out of phase** with displacement—subtracts an inertial $\omega^2$ term directly from the apparent elastic modulus (Ewoldt, Johnston & Caretta 2015):

$$G_{\mathrm{uncorr}}'(\omega) = G_{\mathrm{sample}}'(\omega) - I k_g \omega^2, \qquad \delta_{\mathrm{raw}}(\omega) = \operatorname{atan2}\left(G_{\mathrm{sample}}''(\omega),\ G_{\mathrm{sample}}'(\omega) - I k_g \omega^2\right) \tag{8.3}$$

where $I$ (in $\mathrm{kg\cdot m^2}$ units) is the combined motor-plus-tool moment of inertia and $k_g = F_{\gamma} / F_{\tau}$ (in $\mathrm{m^{-3}}$, e.g., $2 / (\pi R^3 h)$ for parallel plates or $3\alpha / (2\pi R^3)$ depending on tool factor convention; specifically $\tau / \gamma = k_g M / \theta$ units) converts rotational stiffness $M/\theta$ into shear modulus. Notice what happens when testing low-viscosity solutions, precursors, or soft gels at high $\omega$: once $I k_g \omega^2 > G_{\mathrm{sample}}'$, the net in-phase stiffness turns negative and the **raw uncorrected phase angle** $\delta_{\mathrm{raw}}$ crosses past $90^{\circ}$ toward $180^{\circ}$. Even though instrument firmware subtracts a pre-calibrated $I_{\mathrm{cal}} k_g \omega^2$, air-bearing temperature drift or sample clamping leaves a tiny residual error $\Delta(I k_g)$ of $0.2\%$ to $2\%$. Once $\delta_{\mathrm{raw}} > 175^{\circ}$, inertial torque exceeds viscous sample torque by more than $\cot(5^{\circ}) \approx 11.4\times$ and swamps $G_{\mathrm{sample}}'$ by orders of magnitude, causing firmware-corrected $G'$ to veer upward falsely as $\omega^2$ or plunge negative and vanish from log-log plots. Always audit $\delta_{\mathrm{raw}}$ and discard high-frequency points above $175^{\circ}$ (or $170^{\circ}$ for conservative QA).

### 2.3 Winter-Chambon Critical Gelation Scaling

Consider a liquid thermoset resin, silicone sealant, or globular protein solution undergoing progressive cross-linking over curing time $t$. Before percolation [$t < t_{\mathrm{gel}}$], finite branched clusters swim in a liquid **sol** with finite zero-shear viscosity $\eta_0$ and terminal behavior $G' \propto \omega^2$. Beyond percolation [$t > t_{\mathrm{gel}}$], a sample-spanning three-dimensional **gel** network carries a nonzero static equilibrium modulus $G_e > 0$ [$\lim_{\omega\to 0} G'(\omega) = G_e$].

**Winter & Chambon (1986)** discovered that *precisely at the percolation threshold* $t = t_{\mathrm{gel}}$, the incipient critical cluster is statistically self-similar across all length scales from monomer size up to the rheometer gap. Because no characteristic longest relaxation time $\tau_{\max}$ or finite network mesh size exists yet, stress relaxation obeys a scale-free **power law**:

$$G(t_{\mathrm{age}}; t_{\mathrm{gel}}) = S t_{\mathrm{age}}^{-n}, \qquad 0 < n < 1 \tag{8.4}$$

where $t_{\mathrm{age}}$ is relaxation lag time, $n \in (0, 1)$ is the **critical relaxation exponent** reflecting fractal cluster stiffness, and $S$ (in fractional SI units $\mathrm{Pa\cdot s^n}$ units) is the **critical gel strength**. Evaluating the Fourier integral of Eq. (8.4) via Euler's Gamma function $\Gamma(1 - n) = \int_0^{\infty} u^{-n} e^{-u} du$ yields exact power-law storage and loss moduli across all low-to-moderate frequencies at $t = t_{\mathrm{gel}}$:

$$G'(\omega, t_{\mathrm{gel}}) = \Gamma(1 - n)\cos\left(\frac{n\pi}{2}\right) S \omega^n, \qquad G''(\omega, t_{\mathrm{gel}}) = \Gamma(1 - n)\sin\left(\frac{n\pi}{2}\right) S \omega^n, \qquad \tan\delta(\omega, t_{\mathrm{gel}}) = \tan\left(\frac{n\pi}{2}\right) \tag{8.5}$$

Inspect the third equation in Eq. (8.5) carefully—it is one of the most actionable results in applied rheology:
1. **Frequency-invariant loss-tangent intersection:** Because $\omega^n$, $S$, and $\Gamma(1 - n)$ cancel completely in $G'' / G'$, at $t = t_{\mathrm{gel}}$ the loss tangent $\tan\delta(\omega, t_{\mathrm{gel}}) = \tan(n\pi/2)$ [and phase angle $\delta_{\mathrm{gel}} = n \times 90^{\circ}$] becomes **strictly independent of probe frequency** $\omega$. Plotting $\tan\delta(t, \omega_j)$ across three or four frequencies produces a sharp intersection point identifying both $t_{\mathrm{gel}}$ and $n = (2/\pi)\arctan[\tan\delta(t_{\mathrm{gel}})]$.
2. **Why single-frequency** $G' = G''$ **crossover is generally biased:** Many factory SOPs define "gel time" as the instant where $G'(t)$ crosses $G''(t)$ [$\tan\delta = 1$, $\delta = 45^{\circ}$] at a single frequency such as $1\ \mathrm{Hz}$ or $10\ \mathrm{rad/s}$. Equation (8.5) proves that $\tan\delta(t_{\mathrm{gel}}) = 1$ holds **if and only if** $n = 0.50$. Most physical protein gels, epoxies with excess curing agent, and lightly branched networks form open fractal structures with $0.5 < n < 1$, where $\tan\delta(t_{\mathrm{gel}}) > 1$ [$G'' > G'$ at percolation]. Waiting until $\tan\delta$ drops further to $1.0$ systematically **overestimates** $t_{\mathrm{gel}}$ by minutes to tens of minutes—and yields a different apparent "gel time" at every chosen frequency. Conversely, dense stiff networks with $0 < n < 0.5$ reach $G' = G''$ *before* true percolation.

### 2.4 The Empirical Cox-Merz Rule: Success Domain vs. Failure Modes

For homogeneous linear and moderately branched polymer melts and concentrated polymer solutions, **Cox & Merz (1958)** established a remarkably useful empirical correspondence between linear SAOS complex viscosity magnitude $\lvert \eta^{\ast}(\omega)\rvert$ (in $\mathrm{Pa\cdot s}$, measured at $\omega$ in $\mathrm{rad/s}$ units) and nonlinear steady-shear viscosity $\eta(\dot\gamma)$ (in $\mathrm{Pa\cdot s}$, measured at $\dot\gamma$ in $\mathrm{s^{-1}}$ units):

$$\eta(\dot\gamma) \approx \left.\lvert \eta^{\ast}(\omega)\rvert\right|_{\omega = \dot\gamma} \tag{8.6}$$

Notice the dimensional matching: $\mathrm{rad/s}$ and $\mathrm{s^{-1}}$ carry identical physical dimensions $T^{-1}$ (radians being dimensionless arc-length ratios). In homogeneous entangled polymers, convective tube renewal under steady shear rate $\dot\gamma$ truncates slow relaxation modes at roughly the same rate $1/\dot\gamma$ as oscillatory probing at angular frequency $\omega = \dot\gamma$, extending accessible extruder viscosity curves from the rotational edge-fracture limit [$\dot\gamma \sim 2\ \mathrm{s^{-1}}$] up to $500\ \mathrm{s^{-1}}$ seamlessly.

Equally important is knowing **where Cox-Merz fails**: in flocculated suspensions, cosmetic emulsions, hydrogels, associative thickeners, and liquid-crystalline polymers, small-strain SAOS [$\gamma_0 < \gamma_{\mathrm{LVE}}$] leaves inter-particle or associative bonds unbroken while large-strain steady shear [$\gamma = \dot\gamma t \to \infty$] ruptures the network, causing $\lvert \eta^{\ast}(\omega)\rvert \gg \eta(\dot\gamma)$ by one to three orders of magnitude.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $\gamma_0, \tau_0$ | Oscillatory shear-strain amplitude and shear-stress amplitude | $-,\ \mathrm{Pa}$ |
| $\omega, f$ | Angular excitation frequency $2\pi f$ and cyclic frequency | $\mathrm{rad/s},\ \mathrm{Hz}$ |
| $G', G'', \lvert G^{\ast}\rvert$ | Storage modulus, loss modulus, and complex shear modulus magnitude | $\mathrm{Pa}$ |
| $\lvert \eta^{\ast}\rvert$ | Complex dynamic viscosity magnitude $\lvert G^{\ast}\rvert / \omega$ | $\mathrm{Pa\cdot s}$ |
| $W_{\mathrm{cyc}}$ | Viscous energy dissipated as heat per unit volume per oscillation cycle | $\mathrm{J/m^3}$ [or $\mathrm{Pa}$] |
| $\delta, \delta_{\mathrm{raw}}$ | True sample viscoelastic phase angle and inertia-loaded raw CMT phase angle | $\mathrm{deg}$ or $\mathrm{rad}$ |
| $I, k_g$ | Combined spindle moment of inertia and geometry modulus factor | $\mathrm{kg\cdot m^2},\ \mathrm{m^{-3}}$ |
| $\gamma_{\mathrm{LVE}}, \gamma_f$ | Linear viscoelastic plateau strain limit and $G' = G''$ flow-point strain | $-$ |
| $t_{\mathrm{gel}}, n, S$ | Winter-Chambon gel time, critical relaxation exponent, and critical gel strength | $\mathrm{s}$ or $\mathrm{min},\ -,\ \mathrm{Pa\cdot s^n}$ |

### Worked Engineering Hand Calculation

Let us verify three routine SAOS calculations by pocket calculator before running our Python notebooks:

1. **Waveform demodulation & cyclic heat dissipation:** Suppose a $f = 1.00\ \mathrm{Hz}$ [$\omega = 2\pi = 6.2832\ \mathrm{rad/s}$] SAOS test at strain amplitude $\gamma_0 = 0.0100$ [$1.00\%$] on a polymer gel yields stress amplitude $\tau_0 = 8.732\ \mathrm{Pa}$ leading strain by phase angle $\delta = 23.63^{\circ}$ [$0.4124\ \mathrm{rad}$]:
   - Complex modulus: $\lvert G^{\ast}\rvert = \tau_0 / \gamma_0 = 8.732 / 0.0100 = 873.2\ \mathrm{Pa}$, and $\lvert \eta^{\ast}\rvert = 873.2 / 6.2832 = 139.0\ \mathrm{Pa\cdot s}$.
   - Storage & loss moduli: $G' = 873.2 \cos(23.63^{\circ}) = 873.2 \times 0.91615 = 800.0\ \mathrm{Pa}$, and $G'' = 873.2 \sin(23.63^{\circ}) = 873.2 \times 0.40083 = 350.0\ \mathrm{Pa}$ [$\tan\delta = 350 / 800 = 0.4375$].
   - Energy dissipated per cycle Eq. (8.1b): $W_{\mathrm{cyc}} = \pi (0.0100)^2 (350.0) = 0.1100\ \mathrm{J/m^3}$ per cycle (a gentle $0.11\ \mathrm{W/m^3}$ at $1\ \mathrm{Hz}$, guaranteeing zero viscous self-heating).
2. **Winter-Chambon critical gel moduli at** $t = t_{\mathrm{gel}}$: Consider a gelling protein network with critical exponent $n = 0.60$ and gel strength $S = 1.50\ \mathrm{Pa\cdot s^{0.60}}$ probed at $\omega = 10.0\ \mathrm{rad/s}$ [$\omega^{0.60} = 10^{0.60} = 3.9811$]. Using $\Gamma(1 - 0.60) = \Gamma(0.40) = 2.2182$ and $n\pi/2 = 0.30\pi\ \mathrm{rad} = 54.0^{\circ}$ [$\cos 54^{\circ} = 0.5878$, $\sin 54^{\circ} = 0.8090$], Eq. (8.5) gives:
   $$G'(10, t_{\mathrm{gel}}) = 2.2182 \times 0.5878 \times 1.50 \times 3.9811 = 7.79\ \mathrm{Pa}, \qquad G''(10, t_{\mathrm{gel}}) = 2.2182 \times 0.8090 \times 1.50 \times 3.9811 = 10.72\ \mathrm{Pa}$$
   Notice that at true percolation, $\tan\delta(t_{\mathrm{gel}}) = \tan 54^{\circ} = 1.376 > 1$, so $G''$ **(**$10.72\ \mathrm{Pa}$**) exceeds** $G'$ **(**$7.79\ \mathrm{Pa}$**) by** $38\%$—proving immediately why waiting for $G' = G''$ fires late.
3. **CMT high-frequency inertia check:** On a CMT spindle with $I k_g = 0.020\ \mathrm{Pa\cdot s^2}$ testing a soft gel with $G_{\mathrm{sample}}' = 5.0\ \mathrm{Pa}$ and $G_{\mathrm{sample}}'' = 3.0\ \mathrm{Pa}$ at $\omega = 50\ \mathrm{rad/s}$, inertial stiffness is $I k_g \omega^2 = 0.020 \times 2500 = 50.0\ \mathrm{Pa}$ [ten times larger than $G_{\mathrm{sample}}'$], giving $G_{\mathrm{uncorr}}' = 5.0 - 50.0 = -45.0\ \mathrm{Pa}$ and $\delta_{\mathrm{raw}} = \operatorname{atan2}(3.0, -45.0) = 176.2^{\circ} > 175^{\circ}$—firmly inside the inertia-dominated exclusion zone.
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

How does digital rheometer firmware extract $(G', G'')$ accurately from noisy raw encoder and torque time-series waveforms? Two experimental imperfections break textbook single-integral formulas like $\frac{\omega}{\pi \gamma_0}\int_0^{2\pi/\omega} \tau(t)\sin(\omega t) dt$:
1. Data acquisition rarely triggers at exact zero strain phase [$\phi_{\gamma} \ne 0$];
2. Force/torque transducers carry small static baseline drift [$c_{\tau} \ne 0$], and stored buffers may span a non-integer number of cycles (e.g., $2.35$ periods) where sine and cosine columns are not strictly orthogonal under naive summation.

`engrheo.oscillatory.moduli_from_waveforms` eliminates all three errors simultaneously by projecting **both** sampled strain $\boldsymbol{\gamma}$ and sampled stress $\boldsymbol{\tau}$ onto the three-column harmonic design matrix $\mathbf{X} = [\sin(\omega \mathbf{t}),\ \cos(\omega \mathbf{t}),\ \mathbf{1}] \in \mathbb{R}^{N \times 3}$ via QR/SVD linear least squares (`np.linalg.lstsq`):

$$\gamma(t) \approx a_{\gamma}\sin(\omega t) + b_{\gamma}\cos(\omega t) + c_{\gamma}, \qquad \tau(t) \approx a_{\tau}\sin(\omega t) + b_{\tau}\cos(\omega t) + c_{\tau} \tag{8.7}$$

Using the identity $a\sin(\omega t) + b\cos(\omega t) = A\sin(\omega t + \phi)$ with amplitude $A = \sqrt{a^2 + b^2}$ and phase $\phi = \operatorname{atan2}(b, a)$, subtracting the fitted strain phase $\phi_{\gamma}$ from the fitted stress phase $\phi_{\tau}$ cancels any arbitrary trigger lag $\phi_0$ identically:

$$\gamma_0 = \sqrt{a_{\gamma}^2 + b_{\gamma}^2}, \quad \tau_0 = \sqrt{a_{\tau}^2 + b_{\tau}^2}, \quad \delta = \operatorname{wrap}_{(-\pi,\pi]}\left[\operatorname{atan2}(b_{\tau}, a_{\tau}) - \operatorname{atan2}(b_{\gamma}, a_{\gamma})\right], \quad G' = \frac{\tau_0}{\gamma_0}\cos\delta, \quad G'' = \frac{\tau_0}{\gamma_0}\sin\delta \tag{8.8}$$

Three companion post-processing algorithms in `engrheo.oscillatory` follow equally transparent numerical logic:
- **Plateau-stabilized LVE limit (`oscillatory.lve_limit`):** Rather than anchoring the $5\%$ modulus-drop threshold [$0.95 G_0'$] to the very first amplitude point $\gamma_{0,0}$ (where ultra-tiny strain often suffers low-torque transducer noise), the algorithm averages the lowest `n_plateau = 3` points to form $G_0'$, locates the first index where $G_k' < (1 - \mathrm{tol})G_0'$, and interpolates $\gamma_{\mathrm{LVE}}$ linearly in $(\ln\gamma_0, \ln G')$ coordinates.
- **Log-log modulus crossover (`oscillatory.crossover`):** Sorts arrays by ascending independent variable $x$ [$\omega$, $\gamma_0$, or $t$], detects the sign change in $d_i = \ln G_i' - \ln G_i''$, and interpolates $(x_c, G_c)$ linearly in log-log space so power-law segments cross with zero curvature bias.
- **Multi-frequency Winter-Chambon gel finder (`oscillatory.winter_chambon`):** Verifies that low-frequency and high-frequency $\tan\delta(t, \omega)$ curves genuinely cross (returning `None` if no percolation occurs in the window), minimizes the across-frequency standard deviation $\sigma_{\omega}[\ln \tan\delta(t, \omega)]$ via parabolic/bounded interpolation to pinpoint $t_{\mathrm{gel}}$, sets $n = (2/\pi)\arctan[\tan\delta(t_{\mathrm{gel}})]$, and averages $S = G'(\omega_j, t_{\mathrm{gel}}) / [\Gamma(1 - n)\cos(n\pi/2)\omega_j^n]$ geometrically across all probe frequencies.

> **Numerical & Experimental Watch-Outs:**
> - **Always demodulate both strain and stress waveforms:** Assuming $\phi_{\gamma} = 0$ corrupts $G'$ and $G''$ completely whenever trigger delay or motor phase lag shifts $\gamma(t)$ by even a few degrees.
> - **Two-sided amplitude-sweep window:** At ultra-low strain [$\gamma_0 \le 10^{-4}$], torque $M \propto \gamma_0 \lvert G^{\ast}\rvert$ can drop below the $0.05$ to $0.5\ \mathrm{\mu N\cdot m}$ bearing-friction floor (causing noisy scatter), whereas above $\gamma_{\mathrm{LVE}}$ higher odd harmonics $(3\omega, 5\omega)$ invalidate linear $G', G''$ definitions (Chapter 11). Choose frequency-sweep strain amplitude at roughly $0.25$ to $0.50 \gamma_{\mathrm{LVE}}$ where torque SNR is high and response remains strictly linear.
> - **Strain destruction during Winter-Chambon gelation:** Near $t_{\mathrm{gel}}$, the nascent percolation cluster is extraordinarily fragile; keep multiwave or sequential frequency-sweep strain amplitudes small [$\gamma_0 \le 0.5\%$ to $1\%$] and ensure each frequency sweep completes in a small fraction of total cure time (or interpolate each frequency column onto common timestamps) so chemical drift during a single sweep does not skew $\tan\delta(\omega)$.
> - **Raw phase-angle CMT gate:** Reject high-frequency oscillatory points whenever exported $\delta_{\mathrm{raw}} > 175^{\circ}$, even if firmware-reported sample $\delta$ looks smooth.

### Computational Roadmap

Our verification sequence runs across four code cells:
1. **Cell 1 (`Inside the Algorithm`):** Implements `moduli_from_waveforms_scratch` from Eqs. (8.7)-(8.8) on a fractional $2.35$-cycle noisy waveform with $0.65\ \mathrm{rad}$ trigger offset and $1.20\ \mathrm{Pa}$ baseline drift, verifying machine-precision equivalence [$10^{-12}$] with `engrheo.oscillatory.moduli_from_waveforms` and $<1\%$ recovery of our hand-calculated $G' = 800\ \mathrm{Pa}, G'' = 350\ \mathrm{Pa}$ target.
2. **Cell 2 (`Waveform Decomposition & Cream Amplitude Sweep`):** Visualizes the in-phase elastic and quadrature viscous stress waves alongside `cream_amplitude_sweep.csv` in Figure 8.1, extracting both $\gamma_{\mathrm{LVE}}$ and the $G' = G''$ flow crossover.
3. **Cell 3 (`Winter-Chambon Gelation Inversion`):** Recovers $(t_{\mathrm{gel}}, n, S)$ from the four-frequency curing dataset `food_gel_time_sweep.csv` in Figure 8.2, quantifying the $+3.5\ \mathrm{min}$ late-trigger bias of single-frequency $G' = G''$ at $10\ \mathrm{rad/s}$.
4. **Cell 4 (`Master-Curve Crossover & Cox-Merz Audit`):** Extracts the terminal relaxation crossover and terminal slopes [$2$ and $1$] on the polystyrene master curve and benchmarks the Cox-Merz ratio $\eta(\dot\gamma)/\lvert\eta^{\ast}(\omega)\rvert$ on `polymer_solution_cox_merz.csv` in Figure 8.3.
"""
    ),
    setup_cell(
        [
            "from matplotlib.ticker import FormatStrFormatter, NullFormatter, ScalarFormatter",
            "from scipy import special",
            "from engrheo import datasets, oscillatory, tts",
        ]
    ),
    code(
        r"""# Inside the Algorithm: trigger-phase-invariant and DC-drift-invariant SAOS waveform demodulation
def moduli_from_waveforms_scratch(t: np.ndarray, strain: np.ndarray, stress: np.ndarray, omega: float) -> dict:
    # 3-column harmonic least-squares projection Eq. (8.7) invariant to trigger phase and DC offset
    X = np.column_stack([np.sin(omega * t), np.cos(omega * t), np.ones_like(t)])
    ce, _, _, _ = np.linalg.lstsq(X, strain, rcond=None)
    cs, _, _, _ = np.linalg.lstsq(X, stress, rcond=None)
    amp_e, phi_e = float(np.hypot(ce[0], ce[1])), float(np.arctan2(ce[1], ce[0]))
    amp_s, phi_s = float(np.hypot(cs[0], cs[1])), float(np.arctan2(cs[1], cs[0]))
    delta = float(np.angle(np.exp(1j * (phi_s - phi_e))))
    G_star = amp_s / amp_e
    return {
        "Gp": float(G_star * np.cos(delta)),
        "Gpp": float(G_star * np.sin(delta)),
        "delta_deg": float(np.degrees(delta)),
        "strain_amp": amp_e,
        "stress_amp": amp_s,
        "phi_e": phi_e,
        "dc_stress": float(cs[2]),
    }


# Test on a non-integer 2.35-cycle window with nonzero trigger phase phi0 = 0.65 rad and 1.2 Pa DC offset
rng = np.random.default_rng(8)
omega_w = 2.0 * np.pi * 1.0  # 1 Hz = 6.2832 rad/s
t_w = np.linspace(0.0, 2.35, 340)
phi0 = 0.65
gamma0_true, Gp_true, Gpp_true = 0.01, 800.0, 350.0

strain_w = gamma0_true * np.sin(omega_w * t_w + phi0) - 0.0004
stress_w = (
    gamma0_true * (Gp_true * np.sin(omega_w * t_w + phi0) + Gpp_true * np.cos(omega_w * t_w + phi0))
    + 1.20
    + rng.normal(0.0, 0.12, t_w.size)
)

demod_scratch = moduli_from_waveforms_scratch(t_w, strain_w, stress_w, omega_w)
demod_lib = oscillatory.moduli_from_waveforms(t_w, strain_w, stress_w, omega_w)

print(
    f"Recovered G' = {demod_scratch['Gp']:.2f} Pa (true 800.0), "
    f"G'' = {demod_scratch['Gpp']:.2f} Pa (true 350.0), delta = {demod_scratch['delta_deg']:.2f} deg"
)
assert np.isclose(demod_scratch["Gp"], demod_lib["Gp"], rtol=1e-12)
assert np.isclose(demod_scratch["Gpp"], demod_lib["Gpp"], rtol=1e-12)
assert np.isclose(demod_scratch["delta_deg"], demod_lib["delta_deg"], rtol=1e-12)
assert abs(demod_scratch["Gp"] - Gp_true) / Gp_true < 0.01
assert abs(demod_scratch["Gpp"] - Gpp_true) / Gpp_true < 0.01
"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Waveform Decomposition & Amplitude-Sweep LVE Limits (Tier 2 — Synthetic Teaching Dataset)

Figure 8.1 pairs our physical-unit stress waveform decomposition in Panel (a) with an industrial $1\ \mathrm{Hz}$ [$6.28\ \mathrm{rad/s}$] strain-amplitude sweep on an oil-in-water cosmetic cream (`cream_amplitude_sweep.csv`, **Tier 2 synthetic teaching dataset**, sandblasted parallel plates preventing wall slip, $1\%$ noise) in Panel (b), automatically extracting both the $5\%$-drop LVE boundary $\gamma_{\mathrm{LVE}}$ and the oscillatory yield/flow crossover $G' = G''$.
"""
    ),
    code(
        r"""cream_df = pd.read_csv(datasets.path("cream_amplitude_sweep.csv"), comment="#")
gamma_amp = cream_df["strain_amplitude"].to_numpy()
Gp_cream = cream_df["G_storage_Pa"].to_numpy()
Gpp_cream = cream_df["G_loss_Pa"].to_numpy()

gamma_lve = oscillatory.lve_limit(gamma_amp, Gp_cream, tolerance=0.05, n_plateau=3)
flow_pt = oscillatory.crossover(gamma_amp, Gp_cream, Gpp_cream)
assert gamma_lve is not None and flow_pt is not None

# Reconstruct physical-unit stress components (in Pa) for Figure 8.1(a)
t_fine = np.linspace(0.0, 2.0, 400)
ph_e = demod_scratch["phi_e"]
amp_e = demod_scratch["strain_amp"]
dc_s = demod_scratch["dc_stress"]
tau_elastic = amp_e * demod_scratch["Gp"] * np.sin(omega_w * t_fine + ph_e)
tau_viscous = amp_e * demod_scratch["Gpp"] * np.cos(omega_w * t_fine + ph_e)
tau_total_clean = tau_elastic + tau_viscous

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

sub_w = np.arange(0, t_w.size, 6)
m_win = t_w[sub_w] <= 2.0
ax1.plot(
    t_w[sub_w][m_win],
    stress_w[sub_w][m_win] - dc_s,
    "o",
    ms=3.5,
    mfc="none",
    mec=COLORS["ink"],
    label="observations",
)
ax1.plot(t_fine, tau_total_clean, "-", color=COLORS["cobalt"], lw=1.7, label=r"fundamental $\tau - c_{\tau}$")
ax1.plot(t_fine, tau_elastic, "--", color=COLORS["cerulean"], lw=1.3, label=r"elastic $\gamma_0 G'$")
ax1.plot(t_fine, tau_viscous, ":", color=COLORS["crimson"], lw=1.4, label=r"viscous $\gamma_0 G''$")
ax1.set(
    xlabel="Time $t$ (s)",
    ylabel=r"Centered shear stress $\tau - c_{\tau}$ (Pa)",
    xlim=(0.0, 2.0),
    ylim=(-11.5, 19.5),
)
ax1.legend(loc="upper center", ncol=2, fontsize=6.9, columnspacing=1.0, handletextpad=0.4)
panel_label(ax1, "(a)", "Harmonic stress decomposition")

ax2.loglog(gamma_amp * 100.0, Gp_cream, "o-", mfc="none", color=COLORS["cobalt"], ms=4.0, label=r"storage $G'$")
ax2.loglog(gamma_amp * 100.0, Gpp_cream, "s-", mfc="none", color=COLORS["crimson"], ms=4.0, label=r"loss $G''$")
ax2.axvline(gamma_lve * 100.0, color=COLORS["ink"], ls=":", lw=1.2, label=f"LVE ({gamma_lve*100:.2f} %)")
ax2.axvline(flow_pt[0] * 100.0, color=COLORS["carmine"], ls="--", lw=1.2, label=f"flow ({flow_pt[0]*100:.1f} %)")
ax2.set(
    xlabel=r"Strain amplitude $\gamma_0$ (%)",
    ylabel=r"Dynamic moduli $G',\ G''$ (Pa)",
    ylim=(1.5, 4.5e3),
)
ax2.legend(loc="lower left", fontsize=7.1)
panel_label(ax2, "(b)", "Cream SAOS amplitude sweep")

show_figure(fig, "ch08_waveforms_amplitude")

# True analytical 5% LVE drop of the cosmetic cream generator: 0.05 * (1/0.95 - 1)**(1/1.6) = 0.007918 (0.792%)
gamma_lve_true = 0.05 * (1.0 / 0.95 - 1.0) ** (1.0 / 1.6)
print(f"Cosmetic cream LVE limit (5% G' drop): {gamma_lve*100:.2f} % strain (noise-free analytical {gamma_lve_true*100:.2f} %)")
print(f"Oscillatory yield/flow crossover (G' = G''): gamma_f = {flow_pt[0]*100:.2f} %, G_f = {flow_pt[1]:.1f} Pa")
print(f"Peak G'' overshoot prior to full flow: {Gpp_cream.max():.1f} Pa vs. plateau {Gpp_cream[:4].mean():.1f} Pa")

assert 0.004 < gamma_lve < 0.012
assert 0.04 < flow_pt[0] < 0.07
assert Gpp_cream.max() > 2.4 * Gpp_cream[:4].mean()
"""
    ),
    md(
        r"""
### 4.2 Winter-Chambon Critical Gelation Characterization (Tier 2 — Synthetic Teaching Dataset)

We next analyze `food_gel_time_sweep.csv`, a **Tier 2 synthetic recovery dataset** tracking a heat-set globular protein formulation at $25\ ^{\circ}\mathrm{C}$ simultaneously across four logarithmically spaced frequencies $\omega \in \{1.0, 3.162, 10.0, 31.62\}\ \mathrm{rad/s}$ with ground truth $t_{\mathrm{gel}} = 23.40\ \mathrm{min}$ and critical relaxation exponent $n = 0.60$. Using `oscillatory.winter_chambon`, we recover $(t_{\mathrm{gel}}, n, S)$ and benchmark the error committed by a single-frequency $G' = G''$ rule at $\omega = 10\ \mathrm{rad/s}$.
"""
    ),
    code(
        r"""gel_df = pd.read_csv(datasets.path("food_gel_time_sweep.csv"), comment="#")
piv_gp = gel_df.pivot(index="time_min", columns="omega_rad_s", values="G_storage_Pa")
piv_gpp = gel_df.pivot(index="time_min", columns="omega_rad_s", values="G_loss_Pa")

times_min = piv_gp.index.to_numpy(dtype=float)
omegas_gel = piv_gp.columns.to_numpy(dtype=float)
Gp_mat = piv_gp.to_numpy(dtype=float)
Gpp_mat = piv_gpp.to_numpy(dtype=float)
tan_d_mat = Gpp_mat / Gp_mat

wc = oscillatory.winter_chambon(times_min, omegas_gel, Gp_mat, Gpp_mat)
assert wc is not None

# Compare against naive single-frequency G' = G'' crossover at omega = 10 rad/s (for t > 0)
j_10 = int(np.argmin(np.abs(omegas_gel - 10.0)))
pos_t = times_min > 0.0
cx_10 = oscillatory.crossover(times_min[pos_t], Gp_mat[pos_t, j_10], Gpp_mat[pos_t, j_10])
assert cx_10 is not None

# Interpolate G'(t_gel, omega) and G''(t_gel, omega) to verify power-law scaling Eq. (8.5)
Gp_at_tgel = np.array([np.exp(np.interp(wc["t_gel"], times_min, np.log(Gp_mat[:, j]))) for j in range(omegas_gel.size)])
Gpp_at_tgel = np.array([np.exp(np.interp(wc["t_gel"], times_min, np.log(Gpp_mat[:, j]))) for j in range(omegas_gel.size)])

w_dense = np.logspace(np.log10(omegas_gel.min()) - 0.15, np.log10(omegas_gel.max()) + 0.15, 100)
pref_gp = float(special.gamma(1.0 - wc["n"]) * np.cos(0.5 * np.pi * wc["n"]))
pref_gpp = float(special.gamma(1.0 - wc["n"]) * np.sin(0.5 * np.pi * wc["n"]))
Gp_wc_curve = pref_gp * wc["S"] * (w_dense ** wc["n"])
Gpp_wc_curve = pref_gpp * wc["S"] * (w_dense ** wc["n"])

cols4 = palette(omegas_gel.size)
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

for j, w_val in enumerate(omegas_gel):
    ax1.semilogy(times_min, tan_d_mat[:, j], "-", color=cols4[j], lw=1.5, label=f"{w_val:g} rad/s")
ax1.axvline(wc["t_gel"], color=COLORS["ink"], ls="--", lw=1.2, label=f"$t_{{\\mathrm{{gel}}}}={wc['t_gel']:.1f}$ min")
ax1.axvline(cx_10[0], color=COLORS["crimson"], ls=":", lw=1.2, label=f"$G'=G''$: {cx_10[0]:.1f} min")
ax1.axhline(1.0, color=COLORS["muted"], ls=":", lw=0.8)
ax1.set(
    xlabel="Curing time $t$ (min)",
    ylabel=r"Loss tangent $\tan\delta = G''/G'$ (-)",
    xlim=(-2.0, 62.0),
    ylim=(1.5e-2, 35.0),
)
ax1.legend(loc="lower left", fontsize=6.6, handlelength=1.4, handletextpad=0.35)
panel_label(ax1, "(a)", "Multi-frequency loss tangent")

ax2.loglog(omegas_gel, Gp_at_tgel, "o", mfc="none", mec=COLORS["cobalt"], mew=1.3, ms=5.5, label=r"interpolated $G'(t_{\mathrm{gel}})$")
ax2.loglog(omegas_gel, Gpp_at_tgel, "s", mfc="none", mec=COLORS["crimson"], mew=1.3, ms=5.5, label=r"interpolated $G''(t_{\mathrm{gel}})$")
ax2.loglog(w_dense, Gp_wc_curve, "-", color=COLORS["cobalt"], lw=1.5, label=r"Winter-Chambon $G' \propto \omega^n$")
ax2.loglog(w_dense, Gpp_wc_curve, "--", color=COLORS["crimson"], lw=1.5, label=r"Winter-Chambon $G'' \propto \omega^n$")
slope_triangle(ax2, 3.0, 1.15, slope=wc["n"], width_decades=0.5, label=f"$n = {wc['n']:.2f}$", above=False, color=COLORS["ink"])
ax2.set(
    xlabel=r"Angular frequency $\omega$ (rad/s)",
    ylabel=r"Critical gel moduli $G',\ G''$ (Pa)",
    ylim=(0.65, 24.0),
)
ax2.set_yticks([1, 2, 5, 10, 20])
ax2.yaxis.set_major_formatter(ScalarFormatter())
ax2.yaxis.set_minor_formatter(NullFormatter())
ax2.legend(loc="upper left", fontsize=7.2)
panel_label(ax2, "(b)", "Critical gel power-law moduli")

show_figure(fig, "ch08_gelation_winter_chambon")

print(
    f"Winter-Chambon critical gel: t_gel = {wc['t_gel']:.2f} min (true 23.40 min), "
    f"n = {wc['n']:.3f} (true 0.600), S = {wc['S']:.3f} Pa s^n"
)
print(f"Biased single-frequency G' = G'' crossover at 10 rad/s: {cx_10[0]:.2f} min (bias = {cx_10[0] - wc['t_gel']:+.2f} min)")

assert abs(wc["t_gel"] - 23.4) < 0.35
assert abs(wc["n"] - 0.60) < 0.025
assert wc["S"] > 0.0 and np.isfinite(wc["S"])
assert cx_10[0] > wc["t_gel"] + 2.0
assert np.allclose(Gp_at_tgel, pref_gp * wc["S"] * (omegas_gel ** wc["n"]), rtol=0.04)
"""
    ),
    md(
        r"""
### 4.3 Frequency-Sweep Crossover & Cox-Merz Verification (Tier 2 — Synthetic Teaching Datasets)

Finally, Figure 8.3(a) extracts the terminal relaxation crossover $(\omega_c, G_c)$ and lowest-decade terminal slopes from the $170\ ^{\circ}\mathrm{C}$ polystyrene master curve of Chapter 05, while Figure 8.3(b) tests the empirical Cox-Merz correspondence Eq. (8.6) on `polymer_solution_cox_merz.csv` (**Tier 2 synthetic teaching dataset**, aqueous $2\ \mathrm{wt\%}$ poly(ethylene oxide) solution at $25\ ^{\circ}\mathrm{C}$ with $2\%$ noise).
"""
    ),
    code(
        r"""melt_df = pd.read_csv(datasets.path("polystyrene_frequency_sweeps.csv"), comment="#")
curves_ps = {
    float(T_C) + 273.15: (g["omega_rad_s"].to_numpy(), g[["G_storage_Pa", "G_loss_Pa"]].to_numpy())
    for T_C, g in melt_df.groupby("temperature_C")
}
mc_ps = tts.master_curve(curves_ps, 443.15)
wr_ps = np.concatenate([mc_ps["omega_reduced"][T_K] for T_K in sorted(curves_ps)])
Y_ps = np.vstack([mc_ps["y"][T_K] for T_K in sorted(curves_ps)])
ord_ps = np.argsort(wr_ps)
wr_ps, Gp_ps, Gpp_ps = wr_ps[ord_ps], Y_ps[ord_ps, 0], Y_ps[ord_ps, 1]

cx_ps = oscillatory.crossover(wr_ps, Gp_ps, Gpp_ps)
assert cx_ps is not None
term_mask = wr_ps < wr_ps.min() * 10.0
slope_gp_term = float(np.polyfit(np.log(wr_ps[term_mask]), np.log(Gp_ps[term_mask]), 1)[0])
slope_gpp_term = float(np.polyfit(np.log(wr_ps[term_mask]), np.log(Gpp_ps[term_mask]), 1)[0])

# Cox-Merz dataset: aqueous PEO polymer solution
cm_df = pd.read_csv(datasets.path("polymer_solution_cox_merz.csv"), comment="#")
osc_cm = cm_df[cm_df["test"] == "oscillatory"]
std_cm = cm_df[cm_df["test"] == "steady"]

cm_ratio = oscillatory.cox_merz_ratio(
    std_cm["rate_or_frequency"].to_numpy(),
    std_cm["viscosity_Pa_s"].to_numpy(),
    osc_cm["rate_or_frequency"].to_numpy(),
    osc_cm["viscosity_Pa_s"].to_numpy(),
)
valid_cm = cm_ratio[np.isfinite(cm_ratio)]

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

ax1.loglog(wr_ps, Gp_ps, "o", mfc="none", mec=COLORS["cobalt"], ms=3.5, label=r"master $G'$")
ax1.loglog(wr_ps, Gpp_ps, "s", mfc="none", mec=COLORS["crimson"], ms=3.5, label=r"master $G''$")
ax1.loglog([cx_ps[0]], [cx_ps[1]], "*", color=COLORS["ink"], ms=10.0, label=f"crossover ({cx_ps[0]:.2f} rad/s)")
slope_triangle(ax1, 2.0e-4, 8.0e3, slope=1.0, width_decades=0.55, label="slope 1", above=True, color=COLORS["crimson"])
slope_triangle(ax1, 1.2e-3, 4.0, slope=2.0, width_decades=0.55, label="slope 2", above=False, color=COLORS["cobalt"])
ax1.set(
    xlabel=r"Reduced frequency $a_T \omega$ (rad/s) at $170\ ^{\circ}\mathrm{C}$",
    ylabel=r"Dynamic moduli $G',\ G''$ (Pa)",
    ylim=(4.0e-1, 2.0e7),
)
ax1.legend(loc="lower right", fontsize=7.4)
panel_label(ax1, "(a)", "Master-curve terminal crossover")

ax2.loglog(
    osc_cm["rate_or_frequency"],
    osc_cm["viscosity_Pa_s"],
    "o",
    mfc="none",
    mec=COLORS["cobalt"],
    mew=1.2,
    ms=5.0,
    label=r"SAOS $|\eta^{\ast}(\omega)|$",
)
ax2.loglog(
    std_cm["rate_or_frequency"],
    std_cm["viscosity_Pa_s"],
    "s",
    mfc="none",
    mec=COLORS["crimson"],
    mew=1.2,
    ms=5.0,
    label=r"steady shear $\eta(\dot{\gamma})$",
)
ax2.set(
    xlabel=r"Frequency $\omega$ (rad/s) or shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Viscosity $\eta,\ |\eta^{\ast}|$ (Pa$\cdot$s)",
    ylim=(0.08, 6.8),
)
ax2.set_yticks([0.1, 0.2, 0.5, 1, 2, 5])
ax2.yaxis.set_major_formatter(FormatStrFormatter("%g"))
ax2.yaxis.set_minor_formatter(NullFormatter())
ax2.legend(loc="lower left", fontsize=7.5)
panel_label(ax2, "(b)", "Cox-Merz viscosity overlay")

show_figure(fig, "ch08_master_cox_merz")

print(f"Polystyrene crossover: omega_c = {cx_ps[0]:.3f} rad/s (tau_c = {1.0/cx_ps[0]:.2f} s), G_c = {cx_ps[1]:.3e} Pa")
print(f"Terminal slopes (lowest decade): d ln G' / d ln w = {slope_gp_term:.2f}, d ln G'' / d ln w = {slope_gpp_term:.2f}")
print(f"Cox-Merz ratio eta / |eta*| across overlap: min = {valid_cm.min():.3f}, max = {valid_cm.max():.3f}, mean = {valid_cm.mean():.3f}")

assert abs(slope_gp_term - 2.0) < 0.12
assert abs(slope_gpp_term - 1.0) < 0.08
assert np.all((valid_cm > 0.90) & (valid_cm < 1.10))
"""
    ),
    md(
        r"""
### How to Read Figures 8.1, 8.2, and 8.3

- **Figure 8.1(a) — Harmonic stress decomposition:** Over two $1\ \mathrm{Hz}$ cycles [$0 \le t \le 2.0\ \mathrm{s}$], centered noisy stress observations $\tau(t) - c_{\tau}$ (open black circles) track the solid cobalt fundamental wave [$\tau_0 = 8.73\ \mathrm{Pa}$], which equals the linear sum of the dashed cerulean in-phase elastic wave [$\gamma_0 G' = 8.00\ \mathrm{Pa}$] and the dotted crimson quadrature viscous wave [$\gamma_0 G'' = 3.50\ \mathrm{Pa}$, peaking $0.25\ \mathrm{s}$ earlier at every strain zero-crossing]. Three-column least squares recovers $G' = 800\ \mathrm{Pa}$ and $G'' = 350\ \mathrm{Pa}$ to within $0.2\%$ despite the arbitrary $0.65\ \mathrm{rad}$ trigger offset, $+1.20\ \mathrm{Pa}$ transducer baseline shift, and non-integer $2.35$-cycle recording window.
- **Figure 8.1(b) — Cream SAOS amplitude sweep:** Below the vertical dotted black LVE boundary [$\gamma_{\mathrm{LVE}} \approx 0.69\%$ strain, $5\%$ drop below plateau $G_0' \approx 2000\ \mathrm{Pa}$], storage modulus dominates loss modulus [$G' \approx 5 G''$], confirming a solid-like emulsion gel at rest that prevents droplet creaming during shelf storage. Between $\gamma_{\mathrm{LVE}}$ and the vertical dashed carmine **flow point** [$\gamma_f \approx 5.2\%$ where $G' = G'' \approx 965\ \mathrm{Pa}$, corresponding to oscillatory yield stress $\tau_f = \sqrt{2}\gamma_f G_f \approx 71\ \mathrm{Pa}$], notice how $G''$ climbs from its $403\ \mathrm{Pa}$ plateau through a prominent peak of $1114\ \mathrm{Pa}$—known in soft-glass rheology as **Type III weak-strain overshoot** (Hyun et al. 2011), caused by frictional cage-breaking dissipation as emulsion droplets jam past neighbors just before macroscopic fluidization. Any subsequent linear frequency sweep on this cream must be run at $\gamma_0 \le 0.2\%$ to $0.3\%$.
- **Figure 8.2(a) — Multi-frequency loss tangent:** Notice the clean reversal in frequency ordering across the vertical dashed percolation line at $t_{\mathrm{gel}} = 23.38\ \mathrm{min}$: in the pre-gel sol [$t < t_{\mathrm{gel}}$], $\tan\delta$ increases with frequency across the probed window, whereas in the post-gel network [$t > t_{\mathrm{gel}}$], higher frequencies drop much faster into elastic behavior [$G' \gg G''$]. Precisely at $t_{\mathrm{gel}} = 23.38\ \mathrm{min}$, all four frequency curves intersect at $\tan\delta_{\mathrm{gel}} \approx 1.38$ [$n = 0.599 \approx 0.60$]. Waiting for the single-frequency $G' = G''$ crossover [$\tan\delta = 1.0$, dotted horizontal line] at $10\ \mathrm{rad/s}$ [vertical dotted crimson line at $26.9\ \mathrm{min}$] overestimates gelation time by $+3.54\ \mathrm{min}$—enough to freeze a fast resin inside a transfer manifold.
- **Figure 8.2(b) — Critical gel power-law moduli:** Interpolating $G'(t_{\mathrm{gel}}, \omega)$ and $G''(t_{\mathrm{gel}}, \omega)$ across the $1.5$-decade frequency span produces two strictly parallel straight lines on log-log axes with identical slope $n = 0.60$ and $G'' > G'$ everywhere, verifying Eq. (8.5) with critical gel strength $S = 0.904\ \mathrm{Pa\cdot s^{0.60}}$.
- **Figure 8.3(a) — Master-curve terminal crossover:** On the $170\ ^{\circ}\mathrm{C}$ polystyrene master curve, the black star marks the terminal-to-rubbery crossover $(\omega_c = 0.194\ \mathrm{rad/s},\ G_c = 3.15\times 10^5\ \mathrm{Pa})$, giving characteristic relaxation time $\tau_c = 1/\omega_c = 5.16\ \mathrm{s}$, while the lowest decade confirms textbook terminal liquid slopes of $1.99 \approx 2$ for $G'$ and $1.01 \approx 1$ for $G''$.
- **Figure 8.3(b) — Cox-Merz viscosity overlay:** For the homogeneous entangled PEO polymer solution, SAOS complex viscosity $\lvert \eta^{\ast}(\omega)\rvert$ (open cobalt circles) and steady-shear viscosity $\eta(\dot\gamma)$ (open crimson squares) overlay across three decades from the $5.3\ \mathrm{Pa\cdot s}$ Newtonian plateau down into power-law shear thinning near $0.10\ \mathrm{Pa\cdot s}$, with `oscillatory.cox_merz_ratio` holding within $0.975$ to $1.065$ [mean $1.011$] across the entire overlap.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

Consolidate two high-leverage diagnostic rules linking SAOS curves directly to molecular and network architecture:
1. **Predicting the sign of single-frequency** $G' = G''$ **gel-time error from** $n$: Because $\tan\delta(t)$ decreases monotonically with cross-link density during curing and equals $\tan(n\pi/2)$ at $t = t_{\mathrm{gel}}$:
   - *Soft / open critical gels (*$0.5 < n < 1$*):* $\tan\delta(t_{\mathrm{gel}}) > 1$, so $G' = G''$ occurs **after** true gelation [$t_{G'=G''} > t_{\mathrm{gel}}$, unsafe for pot-life limits].
   - *Balanced Stoichiometric Rouse-like critical gels (*$n = 0.5$*):* $\tan\delta(t_{\mathrm{gel}}) = 1$, the single special case where $G' = G''$ coincides with $t_{\mathrm{gel}}$.
   - *Stiff / densely branched critical gels (*$0 < n < 0.5$*):* $\tan\delta(t_{\mathrm{gel}}) < 1$, so $G' = G''$ occurs **before** true sample-spanning percolation [$t_{G'=G''} < t_{\mathrm{gel}}$].
2. **Reading resin molar mass (**$M_w$**) and polydispersity (**$M_w / M_n$**) from** $(\omega_c, G_c)$: In linear entangled homopolymers above entanglement molar mass $M_e$, plateau stiffness $G_N^0 = \rho R T / M_e$ depends only on backbone chemistry, whereas terminal relaxation time scales strongly with molar mass [$\tau_d \propto \eta_0 \propto M_w^{3.4}$]. Consequently, increasing $M_w$ at fixed polydispersity shifts $\omega_c \propto M_w^{-3.4}$ **horizontally left** (lower crossover frequency) at constant $G_c$; broadening the molar-mass distribution [$M_w / M_n$ increasing at fixed $M_w$] spreads relaxation across more decades and pushes $G_c$ **vertically downward**.

### Key Takeaways for Industrial Practice

- **Always run an amplitude sweep before a frequency sweep:** Set your frequency-sweep strain amplitude to $0.25$ to $0.50 \gamma_{\mathrm{LVE}}$ so every frequency probes intact linear microstructure above the low-torque noise floor.
- **Demodulate raw waveforms with 3-column harmonic least squares:** Project both $\gamma(t)$ and $\tau(t)$ onto $[\sin(\omega t), \cos(\omega t), 1]$ so trigger phase delay and transducer baseline offset cancel exactly.
- **Use multi-frequency Winter-Chambon** $\tan\delta$ **intersection for gelation:** Even two frequencies separated by $1$ to $1.5$ decades eliminate the multi-minute frequency drift of single-frequency $G' = G''$ rules.
- **Audit** $\delta_{\mathrm{raw}}$ **on CMT stress-controlled rheometers:** Discard high-frequency points where raw phase angle exceeds $175^{\circ}$, where rotor inertia $I k_g \omega^2$ overwhelms sample elasticity.
- **Restrict Cox-Merz viscosity predictions to homogeneous polymeric liquids:** Never substitute $\lvert \eta^{\ast}(\omega)\rvert$ for $\eta(\dot\gamma)$ on yield-stress emulsions, pastes, or particulate gels where SAOS leaves the network intact while steady shear fluidizes it.

<details>
<summary><b>Self-Check Question 1:</b> Why would applying the Cox-Merz rule Eq. (8.6) to the cosmetic cream of Figure 8.1(b) at $f = 1.0\ \mathrm{Hz}$ [$\omega = 6.28\ \mathrm{rad/s}$, $\gamma_0 = 0.1\% < \gamma_{\mathrm{LVE}}$] grossly mispredict its steady pipe-pumping viscosity at wall shear rate $\dot\gamma = 6.28\ \mathrm{s^{-1}}$?</summary>

**Answer:** At $\gamma_0 = 0.1\%$ inside the LVE plateau, SAOS probes the *unbroken* solid-like emulsion network where $G' \approx 2000\ \mathrm{Pa}$ and $G'' \approx 405\ \mathrm{Pa}$ [$\lvert G^{\ast}\rvert \approx 2041\ \mathrm{Pa}$], yielding complex viscosity $\lvert \eta^{\ast}(6.28\ \mathrm{rad/s})\rvert = 2041 / 6.28 \approx 325\ \mathrm{Pa\cdot s}$. Inside a pipe flowing steadily at $\dot\gamma = 6.28\ \mathrm{s^{-1}}$, shear strain exceeds the $5.2\%$ flow point within $8\ \mathrm{ms}$ and continuously shears apart droplet flocs; steady apparent viscosity $\tau(\dot\gamma)/\dot\gamma$ is typically $5\times$ to $20\times$ lower than $\lvert \eta^{\ast}\rvert$. Sizing a transfer line from $\lvert \eta^{\ast}\rvert$ on a yield-stress emulsion severely overestimates friction loss.
</details>

<details>
<summary><b>Self-Check Question 2:</b> During a frequency sweep on a low-viscosity $30\ \mathrm{mPa\cdot s}$ hydrogel precursor in a stress-controlled CMT rheometer, $G'(\omega)$ follows clean terminal slope $2$ up to $25\ \mathrm{rad/s}$ and then abruptly drops negative and disappears from the log-log plot at $40\ \mathrm{rad/s}$, where exported $\delta_{\mathrm{raw}} = 177.8^{\circ}$. Did the precursor chemically degrade during the sweep?</summary>

**Answer:** **No.** By Eq. (8.3), $G_{\mathrm{uncorr}}'(\omega) = G_{\mathrm{sample}}'(\omega) - I k_g \omega^2$. At $\delta_{\mathrm{raw}} = 177.8^{\circ}$ [$2.2^{\circ}$ shy of $180^{\circ}$], spindle inertial stiffness $I k_g \omega^2$ is more than $\cot(2.2^{\circ}) \approx 26$ times larger than viscous loss $G''$ and hundreds of times larger than the tiny elastic modulus $G_{\mathrm{sample}}'$. Even a sub-percent positive residual error in the instrument's air-bearing inertia calibration $\Delta(I k_g)\omega^2$ exceeds $G_{\mathrm{sample}}'$ above $30\ \mathrm{rad/s}$, driving firmware-reported $G'$ negative so Matplotlib omits those points on logarithmic axes. Truncate data where $\delta_{\mathrm{raw}} > 175^{\circ}$, switch to a lighter small-diameter acrylic/titanium tool, or run high-frequency sweeps on a separate-motor-transducer (SMT) rheometer where the lower torque transducer does not accelerate.
</details>

<details>
<summary><b>Self-Check Question 3:</b> Quality control compares $190\ ^{\circ}\mathrm{C}$ LVE frequency sweeps on two incoming lots of linear polypropylene homopolymer. Lot A exhibits crossover $(\omega_c = 12.0\ \mathrm{rad/s},\ G_c = 3.8\times 10^4\ \mathrm{Pa})$, whereas Lot B exhibits crossover $(\omega_c = 4.2\ \mathrm{rad/s},\ G_c = 2.4\times 10^4\ \mathrm{Pa})$. How does Lot B differ molecularly from Lot A, and how will Lot B behave differently on a film extrusion line?</summary>

**Answer:** Lot B shifted **left** to a $2.86\times$ lower crossover frequency [$\tau_c = 1/\omega_c$ increased from $0.083\ \mathrm{s}$ to $0.238\ \mathrm{s}$] *and* shifted **downward** in crossover modulus $G_c$ by $37\%$ [$24\ \mathrm{kPa}$ vs. $38\ \mathrm{kPa}$]. Because $\omega_c \propto M_w^{-3.4}$, the lower $\omega_c$ indicates that Lot B has a higher weight-average molar mass $M_w$ (by roughly $2.86^{1/3.4} \approx 1.36\times$, or $+36\%$ higher $M_w$ and $\sim 2.9\times$ higher zero-shear viscosity), while the depressed $G_c$ indicates a **broader molar-mass distribution** (higher polydispersity $M_w / M_n$, typically caused by a high-molar-mass tail). On the film extruder, Lot B will generate higher die head pressure at low rates, shear-thin earlier [at lower shear rates near $4\ \mathrm{s^{-1}}$], and exhibit substantially larger extrudate die swell and melt elasticity [$J_e^0 \propto 1/G_c$].
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Two-Frequency Winter-Chambon Robustness vs. Single-Frequency Crossover Bias:** On `food_gel_time_sweep.csv`, compare $t_{\mathrm{gel}}, n, S$ obtained by `oscillatory.winter_chambon` using all four frequencies $\{1.0, 3.162, 10.0, 31.62\}\ \mathrm{rad/s}$ against using only the widest pair $\{1.0, 31.62\}\ \mathrm{rad/s}$. Then compute the single-frequency $G' = G''$ crossover time at each of the four individual frequencies and verify that single-frequency crossover drifts systematically by several minutes across $\omega$.
2. **[Diagnose] Combined-Motor-Transducer Rotor-Inertia Artifact:** Model a soft Maxwell liquid with $G = 5.0\ \mathrm{Pa}$, $\tau = 0.080\ \mathrm{s}$, and $\eta_0 = 0.40\ \mathrm{Pa\cdot s}$ measured across $\omega \in [0.5, 120]\ \mathrm{rad/s}$ on a CMT spindle with total inertia parameter $I k_g = 0.020\ \mathrm{Pa\cdot s^2}$ and a $+4.0\%$ residual inertia under-subtraction $\Delta(I k_g) = 8.0\times 10^{-4}\ \mathrm{Pa\cdot s^2}$. Compute $\delta_{\mathrm{raw}}(\omega) = \operatorname{atan2}(G_{\mathrm{true}}'', G_{\mathrm{true}}' - I k_g \omega^2)$ in $[0^{\circ}, 180^{\circ}]$, identify the frequency $\omega_{175}$ where $\delta_{\mathrm{raw}}$ crosses $175^{\circ}$, and quantify the relative error in firmware-corrected $G_{\mathrm{corr}}'(\omega) = G_{\mathrm{true}}'(\omega) - \Delta(I k_g)\omega^2$ below and above $\omega_{175}$.
3. **[Extend — Implement It Yourself] Order-Invariant Log-Log Crossover & Unshifted Terminal Slope Audit:** Implement `crossover_loglog_scratch(omega, Gp, Gpp)` from scratch by sorting inputs by ascending $\omega$, locating the first sign change of $\ln G' - \ln G''$, and interpolating linearly in $(\ln\omega, \ln G)$, verifying exact invariance when array order is reversed and exact agreement with `oscillatory.crossover` across the $150, 170, 200, 220\ ^{\circ}\mathrm{C}$ sweeps of `polystyrene_frequency_sweeps.csv`. Also compute the lowest-decade slopes of $G'$ and $G''$ at $220\ ^{\circ}\mathrm{C}$ versus $150\ ^{\circ}\mathrm{C}$ and explain physically why only $220\ ^{\circ}\mathrm{C}$ approaches terminal slopes $2$ and $1$.
"""
    ),
]
