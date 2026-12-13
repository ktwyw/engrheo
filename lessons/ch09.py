"""Chapter 09: Discrete Relaxation Spectra — Ill-Posed Inversion and Robust Moments."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(9)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Small-amplitude oscillatory shear (SAOS) master curves constructed in Chapters 05 and 08 characterize a polymer melt, pressure-sensitive adhesive, or elastomer compound across six to ten decades of reduced angular frequency $a_T \omega$. Despite that experimental richness, almost no downstream engineering solver consumes raw $G'(\omega)$ and $G''(\omega)$ tables directly. Multi-mode viscoelastic finite-element packages for extrusion profile dies, blow-molding parison-sag simulators, injection-molding residual-stress codes, and transient differential constitutive equations such as Giesekus and Phan-Thien-Tanner in Chapter 10 all require a compact **discrete Prony (generalized Maxwell) spectrum** consisting of $N$ relaxation modes $(g_i, \tau_i)$ with non-negative moduli $g_i \ge 0$ and relaxation times $\tau_i > 0$.

Why is a discrete Prony representation the universal currency of computational rheology? First, an arbitrary processing flow in a plant—such as a polymer melt accelerating through a converging coat-hanger slit die, shearing briefly across the die land, and swelling freely into air—is non-periodic and cannot be evaluated from single-frequency steady-state sinusoids without time-domain memory kernels. Representing the linear relaxation modulus as a sum of exponentials $G(t) = \sum_{i=1}^{N} g_i \exp(-t / \tau_i)$ converts hereditary Boltzmann memory integrals into $N$ ordinary differential equations that require storing only the current mode stress tensors rather than the entire strain history of every fluid parcel. Second, once a thermodynamically passive mode table $(g_i, \tau_i)$ is calibrated, every linear viscoelastic material function—step-strain stress relaxation $G(t)$, creep compliance $J(t)$, start-up linear viscosity envelope $\eta^+(t, 0)$, zero-shear viscosity $\eta_0$, and steady-state recoverable compliance $J_e^0$—follows analytically without re-fitting new empirical curves.

Extracting the mode table $(g_i, \tau_i)$ from noisy dynamic moduli is, however, a classic **Hadamard ill-posed inverse problem** (Baumgaertel & Winter 1989; Honerkamp & Weese 1989). Each single-mode Maxwell storage kernel $(\omega\tau_i)^2 / [1 + (\omega\tau_i)^2]$ and loss kernel $\omega\tau_i / [1 + (\omega\tau_i)^2]$ is smooth and broad on a logarithmic frequency axis, transitioning over roughly two decades around $\omega \tau_i = 1$. In physical terms, the forward integral operator acts like a wide blurring lens: fine-scale oscillations or sharp spikes in the discrete mode distribution $g_i(\tau_i)$ average out when mapped forward into $G'(\omega)$ and $G''(\omega)$. Conversely, inverting that forward map acts like extreme sharpening: without regularization, non-negative least squares (NNLS) amplifies $1 - 3\%$ torque transducer noise into isolated spikes whose individual $\tau_i$ positions jump erratically from replicate to replicate and carry zero direct correspondence to discrete molecular species.

For an industrial engineer working independently with rheometer exports and process simulators, mastering discrete relaxation spectra means knowing **what cannot be trusted** alongside **what remains rock-solid**. Individual Prony mode amplitudes $g_i$ change substantially when you alter the candidate mode density per decade or adjust the smoothing penalty. By contrast, global **spectral moments**—most notably $\eta_0 = \sum g_i \tau_i$ and $J_e^0 = (\sum g_i \tau_i^2) / \eta_0^2$—and forward time-domain predictions $G(t)$ *inside* the reciprocal experimental window $[1/\omega_{\mathrm{max}}, 1/\omega_{\mathrm{min}}]$ remain tightly invariant across competing passive fits whenever terminal flow data are properly resolved.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate the generalized Maxwell forward map from a passive discrete spectrum $g_i \ge 0$ to $G(t)$, $G'(\omega)$, and $G''(\omega)$, explain why Fredholm-type kernel smoothing causes non-uniqueness in noisy SAOS inversion, and distinguish ill-conditioned individual mode amplitudes from well-conditioned integral moments $\eta_0$ and $J_e^0$ inside a finite frequency window.
- **Algorithmic & Practical:** Construct a relative-residual non-negative least-squares solver with second-derivative log-time Tikhonov regularization in NumPy and SciPy, calibrate mode density and regularization weight on a shifted polystyrene master curve, and interconvert fitted spectra into time-domain relaxation and creep functions.
- **Verification:** Verify your from-scratch regularized NNLS matrix assembly to machine precision against `engrheo.viscoelastic.fit_spectrum`, confirm moment invariance for $\eta_0$ and $J_e^0$ against the known generating 7-mode benchmark, and quantify time-domain $G(t)$ prediction accuracy inside versus outside the experimental window $[1/\omega_{\mathrm{max}}, 1/\omega_{\mathrm{min}}]$."""
    ),
    md(
        r"""## 2. Physical Principles & Governing Equations

### 2.1 Generalized Maxwell Mechanical Analog and Passivity

Picture $N$ parallel spring-dashpot Maxwell branches coupled across two rigid plates, where branch $i$ pairs a Hookean spring of shear modulus $g_i$ in series with a Newtonian dashpot of viscosity $\eta_i = g_i \tau_i$ and characteristic relaxation time $\tau_i = \eta_i / g_i$. For a permanently cross-linked elastomer or chemical gel, an additional dashpot-free spring of equilibrium modulus $G_e > 0$ acts in parallel; for an uncross-linked entangled polymer melt or solution, $G_e = 0$ because all chains eventually disentangle and flow. Imposing an instantaneous unit step strain at $t = 0$ stretches every spring simultaneously to initial stress $G(0) = G_e + \sum_{i=1}^{N} g_i$, after which each branch decays independently on its own clock $\tau_i$ (Ferry 1980, Ch. 4; Tschoegl 1989, Ch. 3):

$$
G(t) = G_e + \sum_{i=1}^{N} g_i \exp\left(-\frac{t}{\tau_i}\right), \qquad t \ge 0,\quad g_i \ge 0,\quad \tau_1 < \tau_2 < \dots < \tau_N. \tag{9.1}
$$

The sign constraints $g_i \ge 0$ and $G_e \ge 0$ are not merely convenient curve-fitting bounds; they enforce **second-law thermodynamic passivity**. Under any closed isothermal deformation cycle, the net mechanical work dissipated per unit volume must be non-negative, and the relaxation modulus $G(t)$ must be a completely monotone function satisfying $(-1)^m \mathrm{d}^m G / \mathrm{d}t^m \ge 0$ for all integers $m \ge 0$. If even one mode carries $g_i < 0$, a transient finite-element or start-up ODE solver can extract spurious mechanical energy from that mode and diverge exponentially.

### 2.2 Fourier-Laplace Forward Map to Dynamic Moduli

In small-amplitude oscillatory shear $\gamma(t) = \gamma_0 \sin(\omega t)$, substituting Eq. 9.1 into the Boltzmann superposition integral $\sigma(t) = \int_{-\infty}^{t} G(t - t')\dot\gamma(t')\ \mathrm{d}t'$ and integrating each exponential term yields the storage modulus $G'(\omega)$ (in-phase elastic stress per unit strain $\gamma_0$ amplitude) and loss modulus $G''(\omega)$ (quadrature viscous stress per unit strain $\gamma_0$ amplitude):

$$
G'(\omega) = G_e + \sum_{i=1}^{N} g_i \frac{(\omega\tau_i)^2}{1 + (\omega\tau_i)^2}, \qquad G''(\omega) = \sum_{i=1}^{N} g_i \frac{\omega\tau_i}{1 + (\omega\tau_i)^2}. \tag{9.2}
$$

Inspecting the dimensionless Deborah product $x_i = \omega\tau_i$ for a single branch clarifies how each mode contributes across the frequency spectrum:
- **Slow-deformation terminal limit** where $\omega\tau_i \ll 1$: the dashpot flows faster than the spring stores strain, so the mode contributes quadratically to storage via $g_i (\omega\tau_i)^2$ and linearly to loss via $g_i \omega\tau_i$.
- **Crossover resonance** at $\omega\tau_i = 1$: storage and loss contributions are equal at $g_i / 2$, where the loss kernel attains its maximum peak height.
- **Fast-deformation plateau limit** where $\omega\tau_i \gg 1$: the dashpot is effectively frozen over one oscillation period, so the spring stores its full modulus $g_i$ while its loss contribution decays as $g_i / (\omega\tau_i)$.

In the continuous limit where discrete modes pack densely along the logarithmic time axis, $\sum g_i (\cdot)$ approaches $\int_{-\infty}^{+\infty} H(\tau) (\cdot)\ \mathrm{d}\ln\tau$, where $H(\tau)$ is the continuous relaxation spectrum in $\mathrm{Pa}$. Thus each discrete weight $g_i$ approximates the area $H(\tau_i)\ \Delta\ln\tau_i$ integrated over one logarithmic grid interval $\Delta\ln\tau_i$. Whenever you refine a discrete grid by doubling the number of modes per decade, $\Delta\ln\tau_i$ halves and every individual $g_i$ drops by roughly a factor of two while the cumulative modulus sum $\sum g_i$ remains constant.

### 2.3 Relative-Residual Inversion and Log-Curvature Tikhonov Regularization

Across a shifted polymer-melt master curve, $G'(\omega)$ and $G''(\omega)$ span five to seven orders of magnitude between terminal reptation from $10^0$ to $10^2\ \mathrm{Pa}$ and the glassy transition from $10^6$ to $10^7\ \mathrm{Pa}$. Minimizing ordinary absolute residuals $\sum [G_{\mathrm{fit}}'(\omega_k) - G_{\mathrm{obs}}'(\omega_k)]^2$ would devote almost $100\%$ of the objective function to the stiff high-frequency points and completely ignore the low-frequency terminal zone that governs melt viscosity and die swell. Following Baumgaertel and Winter (1989) and Honerkamp and Weese (1989, 1993), we prescribe a logarithmically spaced grid of candidate relaxation times $\tau_1, \dots, \tau_N$ and minimize **relative residuals** subject to $g_i \ge 0$, stabilized by a Tikhonov penalty on the second difference of $g_i$ along $\ln\tau_i$:

$$
\min_{g_i \ge 0} \left\{ \sum_{k=1}^{M} \left[ \left(\frac{G_{\mathrm{fit}}'(\omega_k)}{G_{\mathrm{obs}}'(\omega_k)} - 1\right)^2 + \left(\frac{G_{\mathrm{fit}}''(\omega_k)}{G_{\mathrm{obs}}''(\omega_k)} - 1\right)^2 \right] + 2M\ \lambda_{\mathrm{reg}}^2 \left\lVert D_2 \frac{g}{G_{\mathrm{ref}}} \right\rVert_2^2 \right\}. \tag{9.3}
$$

Every scaling factor in Eq. 9.3 has a specific engineering role:
1. $M$ is the number of measured frequencies (giving $2M$ dynamic modulus observations across storage and loss channels). Multiplying the penalty term by $2M$ ensures that the optimal dimensionless regularization parameter $\lambda_{\mathrm{reg}} \ge 0$ does not drift artificially if a rheologist samples $20$ points per decade instead of $5$ points per decade.
2. $G_{\mathrm{ref}}$ is the sample median of $|G^{\ast}(\omega_k)| = \sqrt{[G_{\mathrm{obs}}'(\omega_k)]^2 + [G_{\mathrm{obs}}''(\omega_k)]^2}$ across $k = 1, \dots, M$. Normalizing $g$ by $G_{\mathrm{ref}}$ renders $\lambda_{\mathrm{reg}}$ transferable across soft hydrogels with $G_{\mathrm{ref}} \sim 10^2\ \mathrm{Pa}$ and stiff engineering thermoplastics with $G_{\mathrm{ref}} \sim 10^5\ \mathrm{Pa}$.
3. $D_2 \in \mathbb{R}^{(N-2)\times N}$ is the discrete second-derivative operator in $\ln\tau$ normalized by the squared median logarithmic grid step. Penalizing curvature rather than norm $\|g\|_2^2$ suppresses noise-induced saw-tooth spikes without biasing broad, flat plateau distributions downward toward zero.

### 2.4 Well-Conditioned Terminal Spectral Moments: $\eta_0$ and $J_e^0$

Although individual mode weights $g_i$ vary strongly with grid spacing and $\lambda_{\mathrm{reg}}$, the first two moments of a viscoelastic liquid spectrum with $G_e = 0$ correspond directly to low-frequency hydrodynamic asymptotes. Taking $\omega \to 0$ in Eq. 9.2 gives $G''(\omega) \simeq (\sum g_i \tau_i)\omega$ and $G'(\omega) \simeq (\sum g_i \tau_i^2)\omega^2$. Comparing those Taylor coefficients with Boltzmann time integrals establishes exact identities for the **zero-shear viscosity** $\eta_0$ and **steady-state recoverable compliance** $J_e^0$ (Ferry 1980, Ch. 3):

$$
\eta_0 = \int_{0}^{\infty} G(t)\ \mathrm{d}t = \lim_{\omega \to 0} \frac{G''(\omega)}{\omega} = \sum_{i=1}^{N} g_i \tau_i, \qquad J_e^0 = \frac{1}{\eta_0^2}\int_{0}^{\infty} t\ G(t)\ \mathrm{d}t = \lim_{\omega \to 0} \frac{G'(\omega)}{[G''(\omega)]^2} = \frac{\sum_{i=1}^{N} g_i \tau_i^2}{\left(\sum_{i=1}^{N} g_i \tau_i\right)^2}. \tag{9.4}
$$

Whenever the SAOS master curve extends low enough in reduced frequency to enter the terminal zone where $\omega \tau_{\mathrm{max}} \ll 1$, any passive Prony fit that matches $G'(\omega)$ and $G''(\omega)$ within $2\%$ automatically locks in $\sum g_i \tau_i$ and $\sum g_i \tau_i^2$, making $\eta_0$ and $J_e^0$ robust invariants of the material rather than artifacts of the discretization grid.

### Worked Engineering Hand Calculation

Before writing any Python code, let us verify Eqs. 9.2 and 9.4 on a pocket calculator for a simplified two-mode viscoelastic melt with $G_e = 0$, having a fast entanglement branch $g_1 = 2.00 \times 10^5\ \mathrm{Pa}, \tau_1 = 0.10\ \mathrm{s}$ and a slow terminal reptation branch $g_2 = 5.00 \times 10^4\ \mathrm{Pa}, \tau_2 = 4.00\ \mathrm{s}$:

1. **Dynamic Moduli** at $\omega = 1.00\ \mathrm{rad/s}$:
   - Branch 1 has $\omega\tau_1 = 0.10$, giving $(\omega\tau_1)^2 / [1 + (\omega\tau_1)^2] = 0.01 / 1.01 = 0.009901$ and $\omega\tau_1 / [1 + (\omega\tau_1)^2] = 0.10 / 1.01 = 0.09901$.
   - Branch 2 has $\omega\tau_2 = 4.00$, giving $(\omega\tau_2)^2 / [1 + (\omega\tau_2)^2] = 16 / 17 = 0.94118$ and $\omega\tau_2 / [1 + (\omega\tau_2)^2] = 4 / 17 = 0.23529$.
   - Summing Eq. 9.2 yields $G'(1.00) = (2.00\times 10^5)(0.009901) + (5.00\times 10^4)(0.94118) = 1.98\times 10^3 + 4.71\times 10^4 = 4.90 \times 10^4\ \mathrm{Pa}$ and $G''(1.00) = (2.00\times 10^5)(0.09901) + (5.00\times 10^4)(0.23529) = 1.98\times 10^4 + 1.18\times 10^4 = 3.16 \times 10^4\ \mathrm{Pa}$.
2. **Terminal Spectral Moments** $\eta_0$ and $J_e^0$:
   - First moment from Eq. 9.4: $\eta_0 = g_1\tau_1 + g_2\tau_2 = (2.00\times 10^5)(0.10) + (5.00\times 10^4)(4.00) = 2.00\times 10^4 + 2.00\times 10^5 = 2.20 \times 10^5\ \mathrm{Pa\cdot s}$. Notice that Branch 2 accounts for $90.9\%$ of the steady shear viscosity even though its modulus $g_2$ is four times smaller than $g_1$.
   - Second moment numerator: $\sum g_i\tau_i^2 = (2.00\times 10^5)(0.01) + (5.00\times 10^4)(16.00) = 2.00\times 10^3 + 8.00\times 10^5 = 8.02 \times 10^5\ \mathrm{Pa\cdot s^2}$. Here Branch 2 accounts for $99.75\%$ of the quadratic sum.
   - Steady-state recoverable compliance: $J_e^0 = (8.02 \times 10^5\ \mathrm{Pa\cdot s^2}) / (2.20 \times 10^5\ \mathrm{Pa\cdot s})^2 = 8.02\times 10^5 / 4.84\times 10^{10} = 1.66 \times 10^{-5}\ \mathrm{Pa}^{-1}$, confirming unit cancellation $(\mathrm{Pa\cdot s^2}) / (\mathrm{Pa^2\cdot s^2}) = \mathrm{Pa}^{-1}$. If an abbreviated frequency sweep missed Branch 2, $\eta_0$ would drop eleven-fold and $J_e^0$ would shift by a factor of three.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Typical Melt / Gel Range |
| :--- | :--- | :--- | :--- |
| $g_i, \tau_i$ | Discrete Prony mode strength and relaxation time | $\mathrm{Pa}$, $\mathrm{s}$ | $10^0 - 10^7\ \mathrm{Pa}$, $10^{-5} - 10^3\ \mathrm{s}$ |
| $G_e$ | Equilibrium network modulus, zero for viscoelastic liquids | $\mathrm{Pa}$ | $0$ or $10^2 - 10^6\ \mathrm{Pa}$ |
| $G'(\omega), G''(\omega)$ | Dynamic storage and loss moduli at frequency $\omega$ | $\mathrm{Pa}$ | $10^1 - 10^7\ \mathrm{Pa}$ |
| $a_T \omega$ | Time-temperature-shifted reduced angular frequency | $\mathrm{rad/s}$ | $10^{-3} - 10^4\ \mathrm{rad/s}$ |
| $\lambda_{\mathrm{reg}}$ | Dimensionless Tikhonov log-curvature penalty weight | $-$ | $0 - 0.5$ |
| $\eta_0$ | Zero-shear viscosity (first spectral moment) | $\mathrm{Pa\cdot s}$ | $10^1 - 10^7\ \mathrm{Pa\cdot s}$ |
| $J_e^0$ | Steady-state recoverable compliance | $\mathrm{Pa}^{-1}$ | $10^{-7} - 10^{-3}\ \mathrm{Pa}^{-1}$ |"""
    ),
    md(
        r"""## 3. Inside the Algorithm

### 3.1 Linear Design-Matrix Assembly and Lawson-Hanson Active-Set NNLS

Joint nonlinear optimization of *both* $(g_i, \tau_i)$ simultaneously is non-convex and prone to local minima and mode coalescence where two $\tau_i$ collapse onto the same value. Fixing a geometric ladder of candidate relaxation times $\tau_1 < \dots < \tau_N$ spanning slightly beyond $[1/\omega_{\mathrm{max}}, 1/\omega_{\mathrm{min}}]$ makes Eq. 9.2 **strictly linear** in the unknown modulus vector $g = [g_1, \dots, g_N]^{\mathsf{T}}$, making Eq. 9.3 a strictly convex quadratic program with a unique global minimum when $\lambda_{\mathrm{reg}} > 0$.

Defining the dimensionless frequency-time matrix $W_{ki} = \omega_k \tau_i$ and scaling the unknown vector as $y = g / G_{\mathrm{ref}}$, the stacked $2M \times N$ data design matrix $A_{\mathrm{data}}$ has entries

$$
A_{k,i} = G_{\mathrm{ref}} \frac{W_{ki}^2}{(1 + W_{ki}^2)\ G_{\mathrm{obs}}'(\omega_k)}, \qquad A_{M+k,i} = G_{\mathrm{ref}} \frac{W_{ki}}{(1 + W_{ki}^2)\ G_{\mathrm{obs}}''(\omega_k)}, \qquad k = 1, \dots, M, \tag{9.5}
$$

paired with the all-ones right-hand-side vector $b_{\mathrm{data}} = [1, \dots, 1]^{\mathsf{T}} \in \mathbb{R}^{2M}$ so each relative residual equals $\sum_{i=1}^{N} A_{k,i} y_i - 1$. On a uniform logarithmic grid where $\Delta \ln\tau_i = \text{const}$, normalizing the second-derivative finite-difference stencil by $(\Delta\ln\tau)^2$ reduces each row of $D_2 \in \mathbb{R}^{(N-2)\times N}$ to the dimensionless coefficients $[1, -2, 1]$ on consecutive triples $(i, i+1, i+2)$. Stacking $\sqrt{2M}\ \lambda_{\mathrm{reg}}\ D_2$ below $A_{\mathrm{data}}$ and $N - 2$ zeros below $b_{\mathrm{data}}$ casts Eq. 9.3 directly into canonical non-negative least-squares form:

$$
\min_{y \ge 0} \left\lVert \begin{bmatrix} A_{\mathrm{data}} \\ \sqrt{2M}\ \lambda_{\mathrm{reg}}\ D_2 \end{bmatrix} y - \begin{bmatrix} \mathbf{1}_{2M} \\ \mathbf{0}_{N-2} \end{bmatrix} \right\rVert_2^2, \qquad g = G_{\mathrm{ref}}\ y. \tag{9.6}
$$

We solve Eq. 9.6 with the Lawson-Hanson active-set algorithm (`scipy.optimize.nnls`), which partitions modes at every iteration into a passive set where $y_i > 0$ with zero gradient and an active bound set where $y_i = 0$ with positive Karush-Kuhn-Tucker gradient, converging in finitely many pivots without ad-hoc post-fit clipping of negative weights.

### 3.2 Computational Roadmap

The three executable code cells that follow carry out a progressive verification and engineering workflow:
1. **Cell 1 — From-Scratch NNLS Assembly & Machine-Precision Library Cross-Check:** Shifts multi-temperature polystyrene sweeps (`polystyrene_frequency_sweeps.csv`, spanning $150 - 220\ ^{\circ}\mathrm{C}$ temperatures) to a $170\ ^{\circ}\mathrm{C}$ master curve via `tts.master_curve`, assembles Eq. 9.6 line-by-line in NumPy, and verifies agreement to better than $10^{-11}$ relative tolerance against `engrheo.viscoelastic.fit_spectrum` at both $\lambda_{\mathrm{reg}} = 0$ and $\lambda_{\mathrm{reg}} = 0.05$.
2. **Cell 2 — Forward Indistinguishability vs. Inverse Non-Uniqueness (Figure 9.1):** Compares three practical Prony strategies—unregularized dense NNLS, Tikhonov-regularized dense NNLS, and a parsimonious 18-mode CFD grid—against the known 7-mode generating truth, printing a quantitative moment audit table and plotting forward SAOS overlays alongside the inverted mode distributions.
3. **Cell 3 — Regularization Plateau & Trusted Time-Domain Interconversion Window (Figure 9.2):** Scans $\lambda_{\mathrm{reg}}$ across $3.5$ orders of magnitude to locate the L-curve plateau where $\eta_0$ and $J_e^0$ remain invariant, then interconverts the fitted spectra into step-strain relaxation modulus $G(t)$ to prove why predictions are trustworthy inside $[1/\omega_{\mathrm{max}}, 50\ \mathrm{s}]$ and unreliable outside it.

> **Numerical & Experimental Watch-Outs:**
> - **Condition Number Explosion with Dense Grids:** Placing more than $5 - 6$ candidate modes per decade drives singular values of $A_{\mathrm{data}}$ toward machine epsilon because neighboring Maxwell kernels overlap by more than $90\%$. Unregularized NNLS with $\lambda_{\mathrm{reg}} = 0$ prunes redundant columns to zero via positivity, leaving $12 - 16$ sharp spikes whose exact $\tau_i$ positions jitter whenever experimental scatter changes.
> - **Boundary Extrapolation Beyond** $[1/\omega_{\mathrm{max}}, 1/\omega_{\mathrm{min}}]$: Candidate modes placed far outside the reciprocal frequency window—either $\tau_i \ll 1/\omega_{\mathrm{max}}$ or $\tau_i \gg 1/\omega_{\mathrm{min}}$—are poorly identifiable from SAOS alone: ultra-fast modes act like an unresolved solvent viscosity offset in $G''(\omega)/\omega$, whereas ultra-slow modes act like an apparent plateau $G_e$. Never extrapolate $G(t)$ to microsecond glassy times or multi-hour creep times without independent high-frequency TTS or long-time creep measurements.
> - **Thermodynamic Sign Discipline:** Unconstrained linear least squares (`np.linalg.lstsq`) or naive polynomial fits frequently generate alternating $+10^7\ \mathrm{Pa}$ and $-10^7\ \mathrm{Pa}$ modes that cancel in $G'(\omega)$ yet violate thermodynamic passivity and trigger exponential blow-up during transient CFD time-stepping."""
    ),
    setup_cell(["from scipy.optimize import nnls", "from engrheo import datasets, tts", "from engrheo import viscoelastic as ve"]),
    code(
        r"""# Tier 2 — Synthetic Teaching Dataset: polystyrene SAOS sweeps (150-220 degC, 7-mode Prony + WLF + 2% scatter)
melt_df = pd.read_csv(datasets.path("polystyrene_frequency_sweeps.csv"), comment="#")
curves = {
    float(T_C) + 273.15: (
        grp["omega_rad_s"].to_numpy(),
        grp[["G_storage_Pa", "G_loss_Pa"]].to_numpy(),
    )
    for T_C, grp in melt_df.groupby("temperature_C")
}
T_ref = 443.15  # 170 degC reference temperature
mc = tts.master_curve(curves, T_ref)

omega = np.concatenate([mc["omega_reduced"][T_K] for T_K in sorted(curves)])
Y_mod = np.vstack([mc["y"][T_K] for T_K in sorted(curves)])
order = np.argsort(omega)
omega, Gp_obs, Gpp_obs = omega[order], Y_mod[order, 0], Y_mod[order, 1]

# Known 7-mode generating spectrum at 170 degC for Tier-2 inverse recovery checks
g_true = np.array([2.70e6, 1.08e6, 6.30e5, 5.40e5, 4.95e5, 3.60e5, 1.35e5])
tau_true = np.array([1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 5.0, 20.0])


def fit_prony_nnls_hand(w_arr, gp_arr, gpp_arr, tau_grid, reg_weight=0.0):
    G_ref = float(np.median(np.hypot(gp_arr, gpp_arr)))
    wt = w_arr[:, None] * tau_grid[None, :]
    A_gp = G_ref * (wt**2 / (1.0 + wt**2)) / gp_arr[:, None]
    A_gpp = G_ref * (wt / (1.0 + wt**2)) / gpp_arr[:, None]
    A_mat = np.vstack([A_gp, A_gpp])
    b_vec = np.ones(2 * w_arr.size)

    if reg_weight > 0.0 and tau_grid.size > 2:
        # Uniform log-spaced grid: normalized second-difference matrix reduces to [1, -2, 1]
        n_m = tau_grid.size
        D2 = np.zeros((n_m - 2, n_m))
        for i in range(n_m - 2):
            D2[i, i : i + 3] = [1.0, -2.0, 1.0]
        scale = reg_weight * np.sqrt(2.0 * w_arr.size)
        A_mat = np.vstack([A_mat, scale * D2])
        b_vec = np.r_[b_vec, np.zeros(n_m - 2)]

    y_sol, _ = nnls(A_mat, b_vec, maxiter=100 * A_mat.shape[1])
    return y_sol * G_ref


tau_test = np.logspace(-5, 3, 25)
for reg in (0.0, 0.05):
    g_hand = fit_prony_nnls_hand(omega, Gp_obs, Gpp_obs, tau_test, reg_weight=reg)
    fit_lib = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, tau=tau_test, regularization=reg)
    assert np.allclose(g_hand, fit_lib.g, rtol=1e-11, atol=1e-6)
    print(
        f"reg = {reg:4.2f}: max |g_hand - g_lib| = {np.max(np.abs(g_hand - fit_lib.g)):.3e} Pa, "
        f"eta0 = {fit_lib.eta0:.5e} Pa s, active modes = {int(np.sum(fit_lib.g > 0))}/{tau_test.size}"
    )"""
    ),
    md(
        r"""## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Comparing Discretization and Regularization Strategies

We now apply `ve.fit_spectrum` across three representative discretization and regularization choices on the shifted **Tier 2 — Synthetic Teaching Dataset** (`polystyrene_frequency_sweeps.csv`, generated from the 7-mode Prony melt above at $T_{\mathrm{ref}} = 170\ ^{\circ}\mathrm{C}$ with $2\%$ lognormal scatter):

1. **Unregularized dense free grid** with $\lambda_{\mathrm{reg}} = 0$ and default $5$ candidate modes per decade: achieves the smallest raw SAOS misfit by concentrating weight onto isolated active spikes via Lawson-Hanson active-set selection.
2. **Tikhonov-regularized dense grid** with $\lambda_{\mathrm{reg}} = 0.05$ penalty: trades less than $0.8\%$ additional SAOS misfit for a smooth, physically continuous mode envelope that reflects the underlying relaxation distribution without spurious gaps.
3. **Parsimonious coarse grid** with $\lambda_{\mathrm{reg}} = 0$ and $18$ candidate modes total (roughly $2.0$ modes per decade): limits ill-conditioning by restricting degrees of freedom directly, as commonly required when a 3-D viscoelastic CFD solver budgets at most $8 - 12$ active stress transport equations."""
    ),
    code(
        r"""fit_unreg = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, regularization=0.0)
fit_tikh = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, regularization=0.05)
fit_coarse = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, n_modes=18, regularization=0.0)

eta0_true = ve.zero_shear_viscosity(g_true, tau_true)
Je0_true = ve.steady_state_compliance(g_true, tau_true)

summary_rows = []
for label, f_obj in (
    ("Unregularized dense (reg = 0)", fit_unreg),
    ("Tikhonov regularized (reg = 0.05)", fit_tikh),
    ("Parsimonious grid (18 modes)", fit_coarse),
):
    eta_err = 100.0 * (f_obj.eta0 / eta0_true - 1.0)
    je0_err = 100.0 * (f_obj.Je0 / Je0_true - 1.0)
    summary_rows.append(
        (label, int(np.sum(f_obj.g > 0)), 100.0 * f_obj.rel_rms, f_obj.eta0, eta_err, f_obj.Je0, je0_err)
    )
    assert f_obj.rel_rms < 0.035
    assert abs(f_obj.eta0 / eta0_true - 1.0) < 0.04
    assert abs(f_obj.Je0 / Je0_true - 1.0) < 0.12

summary_df = pd.DataFrame(
    summary_rows,
    columns=["Spectrum strategy", "Active modes", "RMS misfit (%)", "eta0 (Pa s)", "eta0 err (%)", "Je0 (1/Pa)", "Je0 err (%)"],
)
print(f"Generating 7-mode truth: eta0 = {eta0_true:.4e} Pa s, Je0 = {Je0_true:.4e} 1/Pa\n")
print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

w_fine = np.logspace(np.log10(omega.min()), np.log10(omega.max()), 300)
gp_unreg, gpp_unreg = fit_unreg.moduli(w_fine)
gp_tikh, gpp_tikh = fit_tikh.moduli(w_fine)

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)

ax1.loglog(
    omega, Gp_obs, "o", ms=3.8, mfc="none", mec=COLORS["cobalt"], mew=0.9,
    label=r"$G'$ synthetic obs.",
)
ax1.loglog(
    omega, Gpp_obs, "s", ms=3.6, mfc="none", mec=COLORS["crimson"], mew=0.9,
    label=r"$G''$ synthetic obs.",
)
ax1.loglog(w_fine, gp_tikh, "-", color=COLORS["ink"], lw=1.55, label=r"Tikhonov $G'$ ($\lambda_{\mathrm{reg}} = 0.05$)")
ax1.loglog(w_fine, gpp_tikh, "--", color=COLORS["ink"], lw=1.45, label=r"Tikhonov $G''$ ($\lambda_{\mathrm{reg}} = 0.05$)")
ax1.loglog(w_fine, gp_unreg, ":", color=COLORS["cerulean"], lw=1.35, label=r"Unregularized $G', G''$ ($\lambda_{\mathrm{reg}} = 0$)")
ax1.loglog(w_fine, gpp_unreg, ":", color=COLORS["coral"], lw=1.35)
ax1.set_xlabel(r"Reduced frequency, $a_T \omega$ ($\mathrm{rad/s}$)")
ax1.set_ylabel(r"Dynamic moduli, $G', G''$ ($\mathrm{Pa}$)")
ax1.set_ylim(5.0, 1.2e7)
ax1.legend(loc="lower right", fontsize=7.0)
panel_label(ax1, "(a)", "Shifted SAOS master curve")

m_u = fit_unreg.g > 0
m_t = fit_tikh.g > 0
m_c = fit_coarse.g > 0
ax2.loglog(
    tau_true, g_true, "D", ms=5.5, mfc="none", mec=COLORS["ink"], mew=1.3,
    label="Generating 7-mode truth",
)
ax2.loglog(
    fit_unreg.tau[m_u], fit_unreg.g[m_u], "v--", ms=4.2, lw=1.0, color=COLORS["crimson"],
    label=r"Unregularized ($\lambda_{\mathrm{reg}} = 0$)",
)
ax2.loglog(
    fit_tikh.tau[m_t], fit_tikh.g[m_t], "o-", ms=3.1, lw=1.5, color=COLORS["cobalt"],
    label=r"Tikhonov ($\lambda_{\mathrm{reg}} = 0.05$)",
)
ax2.loglog(
    fit_coarse.tau[m_c], fit_coarse.g[m_c], "^-", ms=4.2, lw=1.2, color=COLORS["plum"],
    label="Parsimonious (18 modes)",
)
ax2.set_xlabel(r"Relaxation time, $\tau_i$ ($\mathrm{s}$)")
ax2.set_ylabel(r"Discrete modulus, $g_i$ ($\mathrm{Pa}$)")
ax2.set_xlim(5.0e-6, 2.0e2)
ax2.set_ylim(3.0e3, 1.5e7)
ax2.legend(loc="lower left", fontsize=7.2)
panel_label(ax2, "(b)", "Inverted discrete Prony spectra")

show_figure(fig, "ch09_master_and_illposed_spectra")"""
    ),
    md(
        r"""### How to Read Figure 9.1

- **Panel (a) — Indistinguishable Forward SAOS Curves Across Competing Spectra:** Open cobalt circles for $G'$ and open crimson squares for $G''$ display the WLF-shifted **Tier 2 synthetic observations** (`polystyrene_frequency_sweeps.csv` referenced to $T_{\mathrm{ref}} = 170\ ^{\circ}\mathrm{C}$ master temperature) spanning eight decades of reduced frequency $a_T\omega$. Notice two physical crossovers characteristic of an entangled linear melt: at low frequency near $a_T\omega \approx 0.25\ \mathrm{rad/s}$, $G'' > G'$ transitions into the rubbery entanglement plateau where $G' > G''$; at high frequency above $a_T\omega \approx 10^3\ \mathrm{rad/s}$, segmental Rouse motion lifts both moduli toward the glassy zone. Both the Tikhonov fit (solid black line for $G'$ and dashed black line for $G''$ moduli) and the unregularized NNLS fit (dotted curves) overlay one another visually across every decade, achieving relative RMS misfits of $2.05\%$ and $2.77\%$ near the $2.0\%$ synthetic measurement noise floor.
- **Panel (b) — Severe Non-Uniqueness of Individual Prony Mode Tables:** Despite producing indistinguishable forward curves in Panel (a), the three inverted mode distributions $(\tau_i, g_i)$ look completely different. Unregularized dense NNLS collapses onto $16$ irregular spikes (crimson downward triangles) separated by zeroed candidate modes; Tikhonov regularization distributes modulus smoothly across $35$ active modes (cobalt circles); and the parsimonious 18-mode grid activates $11$ modes (plum upward triangles) that bracket the $7$ generating truth modes (open black diamonds). Note that the cobalt Tikhonov curve sits roughly $0.6$ decades lower vertically than the black diamonds because $35$ closely spaced modes partition the same total modulus $\sum g_i$ across roughly five times more bins per decade than one mode per decade.
- **Practical Engineering Decision from the Printed Audit Table:** Look at the printed moment columns above Figure 9.1. Even though active mode counts jump from $11$ to $35$, all three strategies recover $\eta_0 \approx 4.96\times 10^6 - 5.00\times 10^6\ \mathrm{Pa\cdot s}$ within $1.9\%$ of the generating truth $5.06 \times 10^6\ \mathrm{Pa\cdot s}$ and $J_e^0 \approx 2.54\times 10^{-6} - 2.58\times 10^{-6}\ \mathrm{Pa}^{-1}$ within $3.8\%$ of $2.48 \times 10^{-6}\ \mathrm{Pa}^{-1}$. Never judge a vendor's or colleague's Prony table by comparing individual $(g_i, \tau_i)$ rows directly; compare their forward $G', G''$ residuals, their moments $(\eta_0, J_e^0)$, and their mode count against your solver's memory budget.

### 4.2 Regularization Selection and Time-Domain Interconversion Limits

How large should $\lambda_{\mathrm{reg}}$ be on an unfamiliar melt dataset, and over what time span can we trust the interconverted step-strain relaxation modulus $G(t)$? Next, we sweep $\lambda_{\mathrm{reg}}$ across $3.5$ orders of magnitude from $10^{-3.5}$ to $1.0$ to map the regularization trade-off plateau, then evaluate $G(t) = \sum g_i \exp(-t / \tau_i)$ from $10^{-6}\ \mathrm{s}$ to $400\ \mathrm{s}$ and compare inside versus outside the experimentally supported time window."""
    ),
    code(
        r"""reg_grid = np.logspace(-3.5, 0.0, 22)
rms_list, eta_ratio, je0_ratio = [], [], []
for reg_val in reg_grid:
    f_scan = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, regularization=float(reg_val))
    rms_list.append(100.0 * f_scan.rel_rms)
    eta_ratio.append(f_scan.eta0 / eta0_true)
    je0_ratio.append(f_scan.Je0 / Je0_true)

rms_arr = np.asarray(rms_list)
eta_ratio_arr = np.asarray(eta_ratio)
je0_ratio_arr = np.asarray(je0_ratio)

# Over the well-calibrated plateau reg <= 0.1, both moments remain stable
plateau_mask = reg_grid <= 0.1
assert np.max(np.abs(eta_ratio_arr[plateau_mask] - 1.0)) < 0.04
assert np.max(np.abs(je0_ratio_arr[plateau_mask] - 1.0)) < 0.12

t_eval = np.logspace(-6, 2.6, 300)
t_min_win = 1.0 / omega.max()
# In step-strain relaxation, G(t) decays exponentially as exp(-t / tau_max), so signal remains
# observable above the terminal decay floor up to ~2.5 * tau_max (~50 s)
t_max_obs = 50.0
inside_win = (t_eval >= t_min_win) & (t_eval <= t_max_obs)

G_true_t = ve.relaxation_modulus(g_true, tau_true, t_eval)
G_unreg_t = fit_unreg.relaxation(t_eval)
G_tikh_t = fit_tikh.relaxation(t_eval)

max_rel_err_inside_tikh = float(np.max(np.abs(G_tikh_t[inside_win] / G_true_t[inside_win] - 1.0)))
max_rel_err_inside_unreg = float(np.max(np.abs(G_unreg_t[inside_win] / G_true_t[inside_win] - 1.0)))
max_rel_err_outside = float(np.max(np.abs(G_tikh_t[~inside_win] / G_true_t[~inside_win] - 1.0)))

print(
    f"Observable relaxation window [1/w_max, 50 s] = [{t_min_win:.2e}, {t_max_obs:.2e}] s\n"
    f"Max |G_fit(t)/G_true(t) - 1| inside window : {100*max_rel_err_inside_tikh:.2f}% (Tikhonov), "
    f"{100*max_rel_err_inside_unreg:.2f}% (unregularized)\n"
    f"Max |G_fit(t)/G_true(t) - 1| outside window: {100*max_rel_err_outside:.1f}%"
)
assert max_rel_err_inside_unreg < 0.08
assert max_rel_err_inside_tikh < 0.13
assert max_rel_err_outside > 5.0 * max_rel_err_inside_tikh

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)

ax1.semilogx(reg_grid, eta_ratio_arr, "o-", ms=3.5, color=COLORS["cobalt"], label=r"$\eta_0 / \eta_{0,\mathrm{true}}$")
ax1.semilogx(reg_grid, je0_ratio_arr, "s-", ms=3.5, color=COLORS["crimson"], label=r"$J_e^0 / J_{e,\mathrm{true}}^0$")
ax1.semilogx(reg_grid, rms_arr / 2.0, "^--", ms=3.5, color=COLORS["plum"], label="Misfit / (2% noise)")
ax1.axhline(1.0, color=COLORS["muted"], ls=":", lw=1.0)
ax1.axvline(0.05, color=COLORS["ink"], ls="--", lw=1.0, label=r"Selected $\lambda_{\mathrm{reg}} = 0.05$")
ax1.set_xlabel(r"Regularization weight, $\lambda_{\mathrm{reg}}$ ($-$)")
ax1.set_ylabel(r"Normalized moment or misfit ratio ($-$)")
ax1.set_ylim(0.55, 2.38)
ax1.legend(loc="upper left", fontsize=7.2)
panel_label(ax1, "(a)", "Spectral moment invariance")

ax2.axvspan(t_min_win, t_max_obs, color=COLORS["ice"], alpha=0.85, label="Observable window")
ax2.loglog(t_eval, G_true_t, "-", color=COLORS["ink"], lw=1.6, label=r"Generating $G_{\mathrm{true}}(t)$")
ax2.loglog(t_eval, G_tikh_t, "--", color=COLORS["cobalt"], lw=1.5, label=r"Tikhonov ($\lambda_{\mathrm{reg}} = 0.05$)")
ax2.loglog(t_eval, G_unreg_t, ":", color=COLORS["crimson"], lw=1.4, label=r"Unregularized ($\lambda_{\mathrm{reg}} = 0$)")
ax2.set_xlabel(r"Relaxation time, $t$ ($\mathrm{s}$)")
ax2.set_ylabel(r"Relaxation modulus, $G(t)$ ($\mathrm{Pa}$)")
ax2.set_ylim(1e1, 2e7)
ax2.legend(loc="lower left", bbox_to_anchor=(0.17, 0.04), fontsize=7.2)
panel_label(ax2, "(b)", "Time-domain relaxation modulus")

show_figure(fig, "ch09_moment_invariance_and_interconversion")"""
    ),
    md(
        r"""### How to Read Figure 9.2

- **Panel (a) — Selecting** $\lambda_{\mathrm{reg}}$ **Across the Moment-Invariance Plateau:** Across three orders of magnitude in regularization weight from $3\times 10^{-4}$ up to $1.0$, both normalized moments $\eta_0 / \eta_{0,\mathrm{true}}$ (cobalt circles) and $J_e^0 / J_{e,\mathrm{true}}^0$ (crimson squares) stay locked within $2 - 5\%$ of unity, while the normalized misfit ratio `rel_rms / (2% noise)` (plum triangles) transitions gently upward as smoothing suppresses noise fitting. Choosing $\lambda_{\mathrm{reg}} = 0.05$ (vertical dashed black line) achieves a smooth continuous relaxation distribution while holding relative SAOS misfit below $2.8\%$.
- **Panel (b) — Trusted Window vs. Extrapolation Failure in Step-Strain Interconversion:** Inside the pale-ice shaded band $t \in [1/\omega_{\mathrm{max}}, 50\ \mathrm{s}] = [6.86 \times 10^{-5}\ \mathrm{s}, 50\ \mathrm{s}]$, both the Tikhonov dashed blue curve with $11.3\%$ max pointwise deviation and the unregularized dotted red curve with $4.8\%$ max pointwise deviation track the generating relaxation modulus $G_{\mathrm{true}}(t)$ (solid black curve) across five orders of magnitude in modulus. Outside that window, predictions diverge severely: at $t < 6.86 \times 10^{-5}\ \mathrm{s}$, SAOS contains no frequencies fast enough to constrain glassy microsecond modes; at $t > 50\ \mathrm{s} \approx 2.5\ \tau_{\mathrm{max}}$, the true melt signal $\exp(-t / 20\ \mathrm{s})$ has already decayed by more than $92\%$ and trace noise fitted onto candidate modes at $\tau_i > 50\ \mathrm{s}$ creates an artificial tail.
- **Laboratory Rule of Thumb:** Whenever you interconvert SAOS data to predict stress relaxation after injection molding or creep sag during blow molding, verify that your process residence time $t_{\mathrm{proc}}$ lies strictly inside $[1/\omega_{\mathrm{max}}, 1/\omega_{\mathrm{min}}]$ and below roughly $2.5\ \tau_{\mathrm{max}}$ for step relaxation. If $t_{\mathrm{proc}}$ is longer than $1/\omega_{\mathrm{min}}$, run a supplementary low-stress creep test rather than extrapolating a SAOS Prony table.

---

## 5. Conceptual Exploration & Self-Check Questions

### Key Takeaways for Industrial Practice

- **Enforce Passivity Unconditionally** with $g_i \ge 0$: Always fit Prony weights via non-negative least squares (`scipy.optimize.nnls` or `ve.fit_spectrum`), never unconstrained linear regression. Negative weights violate the second law of thermodynamics and destabilize viscoelastic CFD solvers.
- **Minimize Relative Residuals, Never Unweighted Absolute Pascals:** Dynamic moduli span four to seven decades across a master curve; unweighted Pascal residuals ignore the terminal flow region and corrupt $\eta_0$ and $J_e^0$.
- **Match Mode Strategy to Downstream Use:** Use Tikhonov smoothing with $\lambda_{\mathrm{reg}} \approx 0.02 - 0.08$ on $4 - 5$ modes per decade when inspecting continuous molecular relaxation distributions $H(\tau) \approx g_i / \Delta\ln\tau$, and use a parsimonious grid of $1.5 - 2$ modes per decade (typically $8 - 12$ active modes) when exporting parameters to a 3-D multi-mode finite-element solver.
- **Audit Terminal Convergence Before Trusting Moments** $\eta_0$ and $J_e^0$: Confirm that the low-frequency end of your master curve approaches $G'' \propto \omega^1$ and $G' \propto \omega^2$, where $\tan\delta = G''/G' \gg 3$. Missing terminal data biases $J_e^0$ much more severely than $\eta_0$.
- **Respect the Reciprocal Time Window:** Forward interconversion from $G'(\omega), G''(\omega)$ to $G(t)$ or $J(t)$ is reliable strictly within $t \in [1/\omega_{\mathrm{max}}, 1/\omega_{\mathrm{min}}]$.

Test your physical and numerical understanding with the three self-check questions below before tackling the graded exercises.

<details>
<summary><b>Self-Check Question 1:</b> Why do the blue circles for $g_i$ of the 35-mode Tikhonov spectrum in Figure 9.1b sit systematically lower on the vertical axis than the 7 generating black diamonds, even though both give nearly the exact same $G'(\omega)$, $G''(\omega)$, and $\eta_0$?</summary>

A discrete Prony weight $g_i$ approximates the integral of the continuous relaxation spectrum $H(\tau)$ over one logarithmic grid bin $\Delta \ln\tau$: $g_i \approx H(\tau_i)\ \Delta\ln\tau$. Doubling the number of grid modes per decade halves $\Delta\ln\tau$, so each individual weight $g_i$ drops by roughly a factor of two while sums over intervals—such as $G(0) = \sum g_i$ and $\eta_0 = \sum g_i \tau_i$—remain invariant. Comparing raw $g_i$ heights between grids with different mode spacings without dividing by $\Delta\ln\tau$ is therefore a dimensional category error.

</details>

<details>
<summary><b>Self-Check Question 2:</b> Why is steady-state recoverable compliance $J_e^0$ far more sensitive to missing low-frequency terminal SAOS data than zero-shear viscosity $\eta_0$?</summary>

From Eq. 9.4, $\eta_0 = \sum g_i \tau_i$ weights mode strengths linearly in $\tau_i$, whereas the numerator of $J_e^0 = (\sum g_i \tau_i^2) / \eta_0^2$ weights mode strengths **quadratically** in $\tau_i^2$. As shown in our Worked Engineering Hand Calculation, a slow high-molar-mass tail with $\tau_{\mathrm{slow}} = 20\ \mathrm{s}$ and modest $g_{\mathrm{slow}}$ contributes moderately to $\eta_0$ but dominates $\sum g_i \tau_i^2$. If an abbreviated frequency sweep stops at $\omega_{\mathrm{min}} = 1\ \mathrm{rad/s}$ before entering the terminal $G' \propto \omega^2$ zone, $\tau_{\mathrm{slow}}$ loses leverage and $J_e^0$ (along with extrudate die-swell predictions) is severely underestimated.

</details>

<details>
<summary><b>Self-Check Question 3:</b> An engineer fits an unconstrained 14-mode Prony series in a spreadsheet using ordinary linear regression and obtains $0.4\%$ SAOS error, with two modes equal to $g_8 = +4.2 \times 10^6\ \mathrm{Pa}$ at $\tau_8 = 0.10\ \mathrm{s}$ and $g_9 = -4.0 \times 10^6\ \mathrm{Pa}$ at $\tau_9 = 0.12\ \mathrm{s}$. What happens if this table is loaded into a transient extrusion CFD simulation?</summary>

Because $\tau_8$ and $\tau_9$ differ by only $20\%$, their frequency-domain kernels $(\omega\tau)^2 / [1 + (\omega\tau)^2]$ nearly cancel across measured SAOS frequencies, hiding the ill-conditioned dipole inside a tiny $0.4\%$ frequency-domain residual. In a transient differential viscoelastic solver, however, mode $9$ integrates $\tau_9 \overset{\nabla}{\boldsymbol{\tau}}^{(9)} + \boldsymbol{\tau}^{(9)} = g_9 \tau_9 \dot{\boldsymbol{\gamma}}$ with **negative effective viscosity** $\eta_{p,9} = g_9 \tau_9 = -4.8 \times 10^5\ \mathrm{Pa\cdot s}$. Instead of dissipating mechanical energy, mode $9$ pumps energy into short-wavelength velocity perturbations whenever local shear rates change or nonlinear advection separates the two modes, causing rapid numerical blow-up. Enforcing $g_i \ge 0$ via NNLS eliminates cancelling dipoles completely.

</details>

---

## 6. Exercises

1. **[Verify] Terminal-Zone Truncation Bias** in $\eta_0$ and $J_e^0$: Remove all reduced-frequency points below $a_T\omega = 1.0\ \mathrm{rad/s}$ from the polystyrene master curve and refit the spectrum using `ve.fit_spectrum(..., regularization=0.0)`. Quantify the percentage bias in $\eta_0$ and $J_e^0$ relative to the full-window fit and the generating 7-mode truth, confirming mathematically why the $\tau_i^2$-weighted moment $J_e^0$ degrades more than two-and-a-half times as severely as $\eta_0$.
2. **[Diagnose] Mode Density Sweep and Active-Set Sparsity:** Fit unregularized spectra with $\lambda_{\mathrm{reg}} = 0$ and regularized spectra with $\lambda_{\mathrm{reg}} = 0.03$ across candidate densities of $0.75, 1.5, 3, 5,$ and $10$ modes per decade on the polystyrene master curve. Track both `rel_rms` and the number of strictly positive modes (`g > 0`), identifying the mode density at which `rel_rms` saturates at the $2\%$ noise floor and active-set NNLS stops activating additional modes.
3. **[Extend — Implement It Yourself] Volterra Creep Interconversion & Long-Time Terminal Asymptote:** Starting from the regularized polystyrene spectrum with $\lambda_{\mathrm{reg}} = 0.05$, compute $\eta_0$ and $J_e^0$ directly from Eq. 9.4 and evaluate the time-domain creep compliance $J(t)$ from $t = 0$ to $40\ \tau_{\mathrm{max}}$ via `ve.creep_from_spectrum`. Verify by linear regression on the late-time trajectory that $J(t) \to J_e^0 + t/\eta_0$ and that the recoverable creep compliance $J_r(t) = J(t) - t/\eta_0$ plateaus quantitatively to $J_e^0$."""
    ),
]
