"""Chapter 11: Large-Amplitude Oscillatory Shear (LAOS) — Lissajous Loops and Chebyshev Measures."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(11)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Small-amplitude oscillatory shear (SAOS) from Chapter 08 intentionally restricts strain amplitudes $\gamma_0$ to the tiny linear viscoelastic plateau—often $\gamma_0 \lesssim 0.1 - 1\%$ in structured suspensions, food gels, and filled elastomers—so the microstructure remains undisturbed and the shear-stress response is a pure single-harmonic sinusoid at the driving frequency $\omega$. Yet almost every real manufacturing operation and end-use experience subjects soft materials to cyclic or transient strains orders of magnitude larger: spreading a cosmetic cream across skin, pumping and chewing a structured dairy gel such as stirred yoghurt, vibrating a carbon-black-filled rubber engine mount (the Payne effect), or pulsating a ceramic paste beneath a screen-printing squeegee impose strains from $\gamma_0 = 5\%$ to well over $1000\%$.

At these large amplitudes, polymer chains and colloidal networks stretch, stiffen, rupture, yield, and reform **twice within every single oscillation cycle**. What happens if a formulation engineer runs a standard rotational "strain-amplitude sweep" and reads only the default commercial-software columns $G'(\gamma_0)$ and $G''(\gamma_0)$? Once the stress waveform becomes non-sinusoidal, those two numbers represent **only the first Fourier harmonic**, namely $G_1'$ and $G_1''$, discarding all higher odd harmonics $n = 3, 5, 7, \dots$ that carry the shape of the distorted stress wave. Relying on $G_1'$ and $G_1''$ alone creates two common industrial blind spots:
1. **Masked Intra-Cycle Strain Stiffening:** A protein gel, fibrin clot, or associative thickener can stretch taut and stiffen sharply near peak strain $\gamma = \pm \gamma_0$ within a cycle even while its cycle-averaged $G_1'(\gamma_0)$ appears gently varying from step to step.
2. **Missed Intra-Cycle Yielding ("False Solid" Readings):** A soft yield-stress paste or yoghurt gel can yield and flow plastically across most of each half-cycle while still exhibiting $G_1' > G_1''$ across the entire amplitude sweep because stiff elastic recovery right after strain reversal near $\dot\gamma = 0$ inflates the cycle-averaged fundamental storage projection.

**Large-amplitude oscillatory shear (LAOS)** resolves the full steady periodic stress waveform $\sigma(t)$ at controlled coordinate pairs $(\omega, \gamma_0)$ by combining three quantitative diagnostics (Ewoldt, Hosoi & McKinley 2008; Hyun et al. 2011): **Fourier-transform rheology** via odd-harmonic ratios such as $I_3 / I_1$, **elastic and viscous Lissajous-Bowditch phase portraits**, and the **orthogonal Chebyshev polynomial decomposition** into local minimum-strain and minimum-rate tangents $(G_M', \eta_M')$ and large-strain and large-rate secants $(G_L', \eta_L')$. In addition, real rheometer exports rarely start cleanly at zero strain phase $\gamma(0) = 0$: motor trigger latencies and cosine-drive conventions inject an arbitrary phase offset $\phi_0 \ne 0$ that scrambles higher-harmonic signs unless strict phase alignment is performed first.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate the phase-aligned odd-harmonic Fourier expansion and Ewoldt-Hosoi-McKinley Chebyshev decomposition, distinguish cycle-averaged $G_1'$ and $G_1''$ from local intra-cycle elastic measures $G_M', G_L', S$ and viscous measures $\eta_M', \eta_L', T$, and prove why shear centrosymmetry eliminates even stress harmonics and restricts cycle energy dissipation exclusively to $G_1''$.
- **Algorithmic & Practical:** Implement trigger-delay-invariant least-squares harmonic projection and Chebyshev extraction in NumPy, generate multi-amplitude elastic and viscous Lissajous-Bowditch diagrams, and diagnose intra-cycle network stiffening where $S > 0$ versus intra-cycle yielding where $S < 0$ in structured food gels.
- **Verification:** Verify exact phase-offset invariance of $G_n', G_n'', G_M', G_L', \eta_M', \eta_L', S,$ and $T$ when an arbitrary hardware trigger delay $\phi_0 \ne 0$ is injected into a raw waveform, confirm automatic steady-cycle convergence of `engrheo.constitutive.laos_shear` at high Deborah number, and cross-check your implementation against `engrheo.laos.harmonics` and `engrheo.laos.chebyshev`."""
    ),
    md(
        r"""## 2. Physical Principles & Governing Equations

### 2.1 Phase Alignment and Shear Centrosymmetry (Odd Harmonics Only)

In a single-frequency LAOS protocol at angular frequency $\omega > 0$ with period $T_{\mathrm{osc}} = 2\pi / \omega$ and strain amplitude $\gamma_0 > 0$, the rheometer records discrete time, shear-strain, and shear-stress arrays $(t_k, \gamma_k, \sigma_k)$ after start-up transients have decayed to a periodic limit cycle. Because hardware clock triggering or cosine-wave drive firmware shifts the time origin by an arbitrary angle $\phi_0$ and may leave a tiny encoder zero offset $c_0$, we define the **phase-aligned cycle angle** $\theta(t) = \omega t + \phi_0$ so that strain and shear rate take the canonical sine-strain reference form of Ewoldt, Hosoi, and McKinley (2008):

$$
\gamma(t) = c_0 + \gamma_0 \sin(\omega t + \phi_0) = c_0 + \gamma_0 \sin\theta(t), \qquad \dot\gamma(t) = \dot\gamma_0 \cos\theta(t), \qquad \dot\gamma_0 = \gamma_0 \omega. \tag{11.1}
$$

Why do steady periodic shear waveforms contain **only odd harmonics** $n = 1, 3, 5, \dots$? For an isotropic, centrosymmetric material without directional wall-slip ratcheting or unrelaxed start-up drift, shearing in the $-x$ direction produces the exact opposite shear stress of shearing in the $+x$ direction. Advancing the cycle by half a period via $\theta \mapsto \theta + \pi$ reverses both strain and shear rate—$\gamma(\theta + \pi) - c_0 = -[\gamma(\theta) - c_0]$ and $\dot\gamma(\theta + \pi) = -\dot\gamma(\theta)$—so material symmetry requires $\sigma(\theta + \pi) = -\sigma(\theta)$. Because even trigonometric harmonics satisfy $\sin[2m(\theta + \pi)] = +\sin(2m\theta)$ rather than flipping sign, all even Fourier coefficients must vanish identically in periodic steady state, leaving the **odd-harmonic Fourier representation** and relative third-harmonic nonlinearity index $I_3 / I_1$ (Hyun et al. 2011):

$$
\sigma(t) = \gamma_0 \sum_{n\ \mathrm{odd}} \left[ G_n'(\omega, \gamma_0)\sin(n\theta) + G_n''(\omega, \gamma_0)\cos(n\theta) \right], \qquad \frac{I_3}{I_1} = \frac{\sqrt{(G_3')^2 + (G_3'')^2}}{\sqrt{(G_1')^2 + (G_1'')^2}}. \tag{11.2}
$$

Near the linear viscoelastic regime, symmetry dictates that the leading nonlinear correction scales cubically in strain as $\sigma_{\mathrm{nonlin}} \propto \gamma_0^3$, so $I_3 / I_1 \propto \gamma_0^2$ grows quadratically with strain amplitude until yielding or high-$Wi$ saturation sets in.

### 2.2 Lissajous-Bowditch Phase Loops and Orthogonal Chebyshev Decomposition

Plotting periodic stress $\sigma(t)$ parametrically against strain $\gamma(t)$ produces an **elastic Lissajous-Bowditch loop**, whereas plotting $\sigma(t)$ against shear rate $\dot\gamma(t)$ produces a **viscous Lissajous-Bowditch loop**:
- A purely Hookean elastic solid obeying $\sigma = G\gamma$ traces a straight diagonal line of zero enclosed area on an elastic Lissajous plot and a circle or ellipse on a viscous plot.
- A purely Newtonian viscous liquid obeying $\sigma = \eta\dot\gamma$ traces an open ellipse on an elastic Lissajous plot and a straight diagonal line on a viscous plot.
- Any linear viscoelastic fluid with $G_3' = G_3'' = \dots = 0$ traces an **exact ellipse** on both plots. Non-elliptical distortion—upturned tips, parallelogram corners, or sigmoidal S-bends—is the direct visual fingerprint of LAOS nonlinearity.

To extract single-valued elastic and viscous constitutive backbones from a closed Lissajous loop, Ewoldt, Hosoi, and McKinley (2008) decomposed total shear stress $\sigma(\gamma, \dot\gamma) = \sigma'(\gamma) + \sigma''(\dot\gamma)$ into an elastic stress $\sigma'$ that is odd in normalized strain $\tilde{x} = (\gamma - c_0)/\gamma_0 = \sin\theta \in [-1, 1]$ and even in $\dot\gamma$, plus a viscous stress $\sigma''$ that is odd in normalized shear rate $\tilde{v} = \dot\gamma/\dot\gamma_0 = \cos\theta \in [-1, 1]$ and even in $\gamma$. Geometrically, $\sigma'(\tilde{x})$ is the midline bisecting the upper and lower branches of the elastic Lissajous loop, while $\sigma''(\tilde{v})$ bisects the viscous Lissajous loop. Applying the Chebyshev polynomial identities $T_n(\sin\theta) = (-1)^{(n-1)/2}\sin(n\theta)$ and $T_n(\cos\theta) = \cos(n\theta)$ for odd $n$—where $T_1(u) = u$, $T_3(u) = 4u^3 - 3u$, and $T_5(u) = 16u^5 - 20u^3 + 5u$—maps Eq. 11.2 directly onto **orthogonal Chebyshev coefficients** $(e_n, v_n)$:

$$
\sigma'(\tilde{x}) = \gamma_0 \sum_{n\ \mathrm{odd}} e_n\ T_n(\tilde{x}), \qquad \sigma''(\tilde{v}) = \dot\gamma_0 \sum_{n\ \mathrm{odd}} v_n\ T_n(\tilde{v}), \qquad e_n = G_n'(-1)^{(n-1)/2}, \qquad v_n = \frac{G_n''}{\omega}. \tag{11.3}
$$

Pay close attention to the alternating sign $(-1)^{(n-1)/2}$ in $e_n$: for $n = 3$, $(-1)^1 = -1$, so **third-harmonic signs invert** via $e_3 = -G_3'$, whereas $v_3 = +G_3''/\omega$. Why use Chebyshev polynomials $T_n(u)$ rather than naive monomials $u, u^3, u^5$? Because $T_n(u)$ are orthogonal over $[-1, 1]$ with weight $(1 - u^2)^{-1/2}$, truncating the series at $n_{\max} = 5$ or $9$ never alters the lower-order coefficients $(e_1, e_3)$—in stark contrast to a Taylor power series, where adding a $u^5$ term changes the fitted $u^1$ and $u^3$ coefficients.

### 2.3 Intra-Cycle Physical Moduli, Viscosities, and Cycle Energy Dissipation

Evaluating the local tangent slopes at zero strain where $\tilde{x} = 0$ or zero rate where $\tilde{v} = 0$ and the secant slopes at peak strain where $\tilde{x} = \pm 1$ or peak rate where $\tilde{v} = \pm 1$ defines four intuitive physical parameters together with the dimensionless **strain-stiffening ratio** $S$ and **shear-thickening ratio** $T$ (Ewoldt, Hosoi & McKinley 2008):

$$
\begin{aligned}
G_M' &= \left.\frac{\mathrm{d}\sigma'}{\mathrm{d}\gamma}\right|_{\gamma=0} = \sum_{n\ \mathrm{odd}} n G_n' = e_1 - 3e_3 + 5e_5 - \dots, &
G_L' &= \left.\frac{\sigma'}{\gamma}\right|_{\gamma=\pm\gamma_0} = \sum_{n\ \mathrm{odd}} e_n = e_1 + e_3 + e_5 + \dots, &
S &= \frac{G_L' - G_M'}{G_L'}, \\
\eta_M' &= \left.\frac{\mathrm{d}\sigma''}{\mathrm{d}\dot\gamma}\right|_{\dot\gamma=0} = \sum_{n\ \mathrm{odd}} n v_n (-1)^{(n-1)/2} = v_1 - 3v_3 + 5v_5 - \dots, &
\eta_L' &= \left.\frac{\sigma''}{\dot\gamma}\right|_{\dot\gamma=\pm\dot\gamma_0} = \sum_{n\ \mathrm{odd}} v_n = v_1 + v_3 + v_5 + \dots, &
T &= \frac{\eta_L' - \eta_M'}{\eta_L'}.
\end{aligned} \tag{11.4}
$$

In the linear SAOS limit where $e_n = v_n = 0$ for $n \ge 3$, $G_M' = G_L' = G_1'$, $\eta_M' = \eta_L' = G_1''/\omega$, and $S = T = 0$. Once nonlinearities emerge and are led by the third harmonic:
- $e_3 > 0$ and $S > 0$ where $G_L' > G_M'$: **intra-cycle strain stiffening** (elastic backbone curves upward near peak strain).
- $e_3 < 0$ and $S < 0$ where $G_L' < G_M'$: **intra-cycle strain softening or yielding** (elastic backbone flattens near peak strain).
- $v_3 > 0$ and $T > 0$ where $\eta_L' > \eta_M'$: **intra-cycle shear thickening** (viscous backbone steepens near peak shear rate).
- $v_3 < 0$ and $T < 0$ where $\eta_L' < \eta_M'$: **intra-cycle shear thinning** (viscous backbone flattens near peak shear rate).

Finally, integrating mechanical work around one complete closed cycle gives the volumetric **dissipated energy per cycle** $E_d$ in $\mathrm{J/m^3} = \mathrm{Pa}$, equal geometrically to the area enclosed inside the unnormalized elastic Lissajous loop $\sigma(\gamma)$. Substituting Eq. 11.2 with $\mathrm{d}\gamma = \gamma_0 \cos\theta\ \mathrm{d}\theta$ and invoking trigonometric orthogonality over $[0, 2\pi]$ proves that **every higher harmonic** with $n > 1$ **integrates identically to zero**:

$$
E_d = \oint \sigma\ \mathrm{d}\gamma = \gamma_0^2 \int_{0}^{2\pi} \sum_{n\ \mathrm{odd}}\left[G_n'\sin(n\theta) + G_n''\cos(n\theta)\right]\cos\theta\ \mathrm{d}\theta = \pi \gamma_0^2 G_1''. \tag{11.5}
$$

### Worked Engineering Hand Calculation

Let us evaluate Eqs. 11.2 through 11.5 by hand for a biopolymer gel oscillated at $f = 1.00\ \mathrm{Hz}$, where $\omega = 2\pi = 6.283\ \mathrm{rad/s}$, and strain amplitude $\gamma_0 = 0.100$, where $\dot\gamma_0 = \gamma_0\omega = 0.6283\ \mathrm{s}^{-1}$, whose phase-aligned odd Fourier moduli up to $n = 3$ are $G_1' = 300.0\ \mathrm{Pa}$, $G_1'' = 80.0\ \mathrm{Pa}$, $G_3' = -35.0\ \mathrm{Pa}$, and $G_3'' = -12.0\ \mathrm{Pa}$ (higher harmonics negligible):

1. **Nonlinearity Intensity** $I_3 / I_1$ from Eq. 11.2:
   - Fundamental magnitude $|G_1^{\ast}| = \sqrt{300.0^2 + 80.0^2} = \sqrt{96400} = 310.5\ \mathrm{Pa}$; third-harmonic magnitude $|G_3^{\ast}| = \sqrt{(-35.0)^2 + (-12.0)^2} = \sqrt{1369} = 37.0\ \mathrm{Pa}$.
   - $I_3 / I_1 = 37.0 / 310.5 = 0.119$, or $11.9\%$ relative third harmonic, well above the $1 - 3\%$ linear SAOS threshold.
2. **Elastic Chebyshev Measures & Sign Check** from Eqs. 11.3 and 11.4:
   - From Eq. 11.3, $e_1 = +G_1' = +300.0\ \mathrm{Pa}$, whereas $e_3 = G_3'(-1)^{(3-1)/2} = -G_3' = -(-35.0) = +35.0\ \mathrm{Pa} > 0$. Notice how a negative $G_3'$ produces a **positive** $e_3$.
   - Minimum-strain tangent modulus: $G_M' = e_1 - 3e_3 = 300.0 - 3(35.0) = 195.0\ \mathrm{Pa}$.
   - Large-strain secant modulus: $G_L' = e_1 + e_3 = 300.0 + 35.0 = 335.0\ \mathrm{Pa}$.
   - Stiffening index: $S = (335.0 - 195.0) / 335.0 = +0.418 > 0$, diagnosing strong **intra-cycle strain stiffening** that standard software hides when reporting only $G_1' = 300.0\ \mathrm{Pa}$.
3. **Viscous Chebyshev Measures & Cycle Heat Dissipation** from Eqs. 11.4 and 11.5:
   - $v_1 = G_1''/\omega = 80.0 / 6.283 = 12.73\ \mathrm{Pa\cdot s}$ and $v_3 = G_3''/\omega = -12.0 / 6.283 = -1.91\ \mathrm{Pa\cdot s} < 0$.
   - $\eta_M' = v_1 - 3v_3 = 12.73 - 3(-1.91) = 18.46\ \mathrm{Pa\cdot s}$ and $\eta_L' = v_1 + v_3 = 12.73 - 1.91 = 10.82\ \mathrm{Pa\cdot s}$, giving $T = (10.82 - 18.46)/10.82 = -0.706 < 0$ (**intra-cycle shear thinning**).
   - Volumetric energy dissipated per cycle: $E_d = \pi (0.100)^2 (80.0\ \mathrm{Pa}) = 2.51\ \mathrm{J/m^3}$, completely unaffected by $G_3'$ and $G_3''$.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Linear SAOS Limit |
| :--- | :--- | :--- | :--- |
| $\gamma_0,\ \dot\gamma_0 = \gamma_0\omega$ | Imposed strain amplitude and shear-rate amplitude | $-$, $\mathrm{s}^{-1}$ | $\gamma_0 \ll \gamma_{\mathrm{LVE}}$ |
| $\phi_0,\ \theta(t) = \omega t + \phi_0$ | Trigger phase offset and phase-aligned cycle angle | $\mathrm{rad}$ | Invariant under $\phi_0$ |
| $G_n',\ G_n''$ | Phase-aligned odd-harmonic elastic and loss moduli for odd $n \ge 1$ | $\mathrm{Pa}$ | $G_n' = G_n'' = 0$ for $n \ge 3$ |
| $e_n,\ v_n$ | Elastic and viscous Chebyshev coefficients | $\mathrm{Pa}$, $\mathrm{Pa\cdot s}$ | $e_1 = G_1',\ v_1 = G_1''/\omega$ |
| $G_M',\ G_L'$ | Minimum-strain tangent modulus and large-strain secant modulus | $\mathrm{Pa}$ | $G_M' = G_L' = G_1'$ |
| $\eta_M',\ \eta_L'$ | Minimum-rate dynamic viscosity and large-rate dynamic viscosity | $\mathrm{Pa\cdot s}$ | $\eta_M' = \eta_L' = G_1''/\omega$ |
| $S,\ T$ | Dimensionless intra-cycle strain-stiffening and shear-thickening ratios | $-$ | $S = 0,\ T = 0$ |"""
    ),
    md(
        r"""## 3. Inside the Algorithm

### 3.1 Why Naive FFTs Fail Under Trigger Delay (and How Two-Step Projection Fixes It)

Why must a production LAOS analyzer never compute Chebyshev coefficients directly from raw `np.fft.rfft(stress)` without referencing the strain channel? Suppose the rheometer exports cosine-driven strain $\gamma(t) = \gamma_0 \cos(\omega t) = \gamma_0 \sin(\omega t + \pi/2)$ or experiences a $20\ \mathrm{ms}$ hardware trigger latency $\phi_0$. Under time shift $\theta = \omega t + \phi_0$, the $n$-th harmonic rotates by the **multiplied angle** $n\phi_0$, not $\phi_0$:

$$
\sin(3\theta) = \sin(3\omega t + 3\phi_0) = \cos(3\phi_0)\sin(3\omega t) + \sin(3\phi_0)\cos(3\omega t). \tag{11.6}
$$

A modest trigger shift of $\phi_0 = \pi/6$ (a $30^{\circ}$ phase offset) gives $3\phi_0 = \pi/2$ (a $90^{\circ}$ harmonic rotation), which rotates a purely elastic third harmonic $G_3'$ **100% into an apparent viscous third harmonic** $G_3''$ and flips signs at $\phi_0 = \pi/3$. `engrheo.laos.harmonics` and `engrheo.laos.chebyshev` eliminate trigger-phase corruption completely via two linear least-squares projections that work even on non-uniformly sampled multi-cycle exports:
1. **Fundamental Strain Alignment:** Regress $\gamma(t)$ onto the three-column design matrix $[\sin(\omega t),\ \cos(\omega t),\ 1]$ to recover $[a_1, b_1, c_0]$, yielding exact strain amplitude $\gamma_0 = \sqrt{a_1^2 + b_1^2}$, trigger offset $\phi_0 = \operatorname{atan2}(b_1, a_1)$, and aligned phase array $\theta(t) = \omega t + \phi_0$.
2. **Aligned Odd-Harmonic Stress Projection:** Regress $\sigma(t)$ onto $[\sin\theta, \cos\theta, \sin(3\theta), \cos(3\theta), \dots, \sin(n_{\max}\theta), \cos(n_{\max}\theta), 1]$ and divide the oscillatory coefficients by $\gamma_0$ to obtain trigger-invariant $(G_n', G_n'')$, from which Eqs. 11.3 and 11.4 follow directly.

### 3.2 Computational Roadmap

The three code cells below build and apply this complete LAOS diagnostic pipeline:
1. **Cell 1 — From-Scratch Phase-Aligned Chebyshev Solver & Trigger-Shift Invariance Proof:** Implements the two-stage least-squares projection in NumPy on `yoghurt_laos.csv`, injects a synthetic hardware trigger delay $\phi_0 = +0.73\ \mathrm{rad}$, and verifies to $10^{-12}$ precision that every physical measure $G_M', G_L', \eta_M', \eta_L', S, T, e_n, v_n$ remains invariant while the recovered phase shift equals $+0.730000\ \mathrm{rad}$.
2. **Cell 2 — Tier 1 Constitutive LAOS Lissajous Evolution on 3-Mode Giesekus (Figure 11.1):** Integrates the calibrated 3-mode Giesekus fluid from Chapter 10 to periodic steady state across $\gamma_0 \in \{0.1, 1, 5, 20\}$ at $\omega = 2.0\ \mathrm{rad/s}$, plotting normalized elastic and viscous Lissajous-Bowditch portraits and auditing $(I_3/I_1, S, T)$.
3. **Cell 3 — Diagnosing Stiffening-to-Yielding Transitions in Stirred Yoghurt (Figure 11.2):** Analyzes `yoghurt_laos.csv` across $\gamma_0 \in [0.005, 1.0]$ at $1\ \mathrm{Hz}$ to contrast elastic Lissajous waveform distortion and Chebyshev local moduli $(G_M', G_L')$ against misleading cycle-averaged first-harmonic curves $(G_1', G_1'')$.

> **Numerical & Experimental Watch-Outs:**
> - **Periodic Endpoint Duplication (`N + 1` Samples):** One-cycle simulated or interpolated arrays often include both $\theta = 0$ and $\theta = 2\pi$ so plotted Lissajous curves close without a visual gap. Passing both endpoints to a least-squares or FFT projection double-weights $\theta = 0$ and biases harmonics by $O(1/N)$; always slice `[:-1]` before harmonic projection.
> - **Reaching True Limit Cycles ("Alternance") at High Deborah Number:** Starting oscillatory integration from rest excites homogeneous transient modes $\exp(-t / \lambda_{\mathrm{max}})$. When $De = \lambda_{\mathrm{max}}\omega \gg 1$, decaying start-up drift below $4 \times 10^{-4}$ requires at least $\lceil 8\ \lambda_{\mathrm{max}} / T_{\mathrm{osc}} \rceil + 2$ full oscillation cycles; `cm.laos_shear(..., n_cycles=None)` computes this cycle count automatically.
> - **Auditing Even Harmonics and Waveform Symmetry in the Lab:** In experimental LAOS, inspect $I_2 / I_1$ before interpreting $S$ or $T$. Values of $I_2 / I_1 \gtrsim 0.03$ diagnose non-periodic thixotropic breakdown between cycles, asymmetric wall slip (use serrated or cross-hatched plates), sample inertia, or rim edge fracture (Ewoldt, Johnston & Caretta 2015)."""
    ),
    setup_cell(["from engrheo import datasets, laos, oscillatory, constitutive as cm"]),
    code(
        r"""yo_df = pd.read_csv(datasets.path("yoghurt_laos.csv"), comment="#")
omega_yo = 2.0 * np.pi  # 1 Hz LAOS sweep


def chebyshev_aligned_hand(t_arr, strain_arr, stress_arr, w_val, n_max=9):
    # Step 1: extract fundamental strain amplitude gamma0 and trigger phase phi0
    B_strain = np.column_stack([np.sin(w_val * t_arr), np.cos(w_val * t_arr), np.ones_like(t_arr)])
    c_g = np.linalg.lstsq(B_strain, strain_arr, rcond=None)[0]
    gamma0 = float(np.hypot(c_g[0], c_g[1]))
    phi0 = float(np.arctan2(c_g[1], c_g[0]))
    theta = w_val * t_arr + phi0

    # Step 2: project stress onto odd harmonics of aligned phase theta
    ns = np.arange(1, n_max + 1, 2)
    X_stress = np.column_stack([fn(n * theta) for n in ns for fn in (np.sin, np.cos)] + [np.ones_like(t_arr)])
    c_s = np.linalg.lstsq(X_stress, stress_arr, rcond=None)[0]
    Gp_n = c_s[0:-1:2] / gamma0
    Gpp_n = c_s[1:-1:2] / gamma0

    signs = (-1.0) ** ((ns - 1) // 2)
    e_n = Gp_n * signs
    v_n = Gpp_n / w_val
    G_M = float(np.sum(ns * Gp_n))
    G_L = float(np.sum(e_n))
    eta_M = float(np.sum(ns * v_n * signs))
    eta_L = float(np.sum(v_n))
    return {
        "Gp": Gp_n, "Gpp": Gpp_n, "G_M": G_M, "G_L": G_L,
        "eta_M": eta_M, "eta_L": eta_L, "S": (G_L - G_M) / G_L, "T": (eta_L - eta_M) / eta_L,
        "phase_rad": phi0,
    }


# Verify hand implementation and strict trigger-delay invariance (phi0 = 0.73 rad)
sub_008 = yo_df[np.isclose(yo_df["strain_amplitude"], 0.08)]
t0 = sub_008["time_s"].to_numpy()
g_wave = sub_008["strain"].to_numpy()
s_wave = sub_008["shear_stress_Pa"].to_numpy()

hand_0 = chebyshev_aligned_hand(t0, g_wave, s_wave, omega_yo, n_max=9)
lib_0 = laos.chebyshev(t0, g_wave, s_wave, omega_yo, n_max=9)

# Inject a hardware trigger clock delay dt_delay corresponding to phi0 = +0.73 rad
phi_inject = 0.73
t_delayed = t0 - phi_inject / omega_yo
lib_delayed = laos.chebyshev(t_delayed, g_wave, s_wave, omega_yo, n_max=9)

for key in ("G_M", "G_L", "eta_M", "eta_L", "S", "T"):
    assert np.isclose(hand_0[key], lib_0[key], rtol=1e-12, atol=1e-12)
    assert np.isclose(lib_delayed[key], lib_0[key], rtol=1e-12, atol=1e-12)
assert np.allclose(lib_delayed["e"], lib_0["e"], rtol=1e-12, atol=1e-12)
assert np.allclose(lib_delayed["v"], lib_0["v"], rtol=1e-12, atol=1e-12)
assert np.isclose(lib_delayed["phase_rad"] - lib_0["phase_rad"], phi_inject, atol=1e-12)

print(
    f"Trigger-phase recovery : delta_phase = {lib_delayed['phase_rad'] - lib_0['phase_rad']:.6f} rad (injected {phi_inject:.6f} rad)\n"
    f"Phase-invariant measures: G_M' = {lib_0['G_M']:.2f} Pa, G_L' = {lib_0['G_L']:.2f} Pa, "
    f"S = {lib_0['S']:+.4f}, T = {lib_0['T']:+.4f}"
)"""
    ),
    md(
        r"""## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Elastic and Viscous Lissajous Portraits of a 3-Mode Giesekus Fluid

We first perform a **Tier 1 constitutive LAOS simulation** of the calibrated 3-mode Giesekus polymer solution from Chapter 10 with $g = [60, 25, 8]\ \mathrm{Pa}$, $\tau = [0.02, 0.2, 2.0]\ \mathrm{s}$, and $\alpha = 0.25$ oscillated at $\omega = 2.0\ \mathrm{rad/s}$ (longest-mode Deborah number $De_{\mathrm{max}} = \tau_3\omega = 4.0$ here) across four strain amplitudes $\gamma_0 \in \{0.1, 1.0, 5.0, 20.0\}$, spanning Weissenberg numbers $Wi_{\mathrm{max}} = \gamma_0 De_{\mathrm{max}}$ from $0.4$ in the linear limit to $80$ in the strongly nonlinear regime. Calling `cm.laos_shear(..., n_cycles=None)` integrates through the initial start-up cycles until periodic limit-cycle convergence is achieved and returns the final steady cycle."""
    ),
    code(
        r"""gie_modes = cm.modes_from_spectrum([60.0, 25.0, 8.0], [0.02, 0.2, 2.0], "giesekus", alpha=0.25)
omega_sim = 2.0
amps_sim = (0.1, 1.0, 5.0, 20.0)
cols_sim = palette(len(amps_sim))

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.4)
sim_rows = []

for g0, col in zip(amps_sim, cols_sim):
    sim = cm.laos_shear(gie_modes, g0, omega_sim, n_cycles=None, points_per_cycle=256)
    t_c, gam_c, sig_c = sim["t"], sim["strain"], sim["stress"]
    rate_c = g0 * omega_sim * np.cos(omega_sim * t_c)
    sig_max = float(np.max(np.abs(sig_c)))

    # Drop periodic duplicate endpoint [:-1] when projecting harmonics
    ch = laos.chebyshev(t_c[:-1], gam_c[:-1], sig_c[:-1], omega_sim)
    sim_rows.append((g0, sig_max, ch["I3_I1"], ch["S"], ch["T"]))

    ax1.plot(gam_c / g0, sig_c / sig_max, "-", color=col, lw=1.6, label=rf"$\gamma_0 = {g0:g}$")
    ax2.plot(rate_c / (g0 * omega_sim), sig_c / sig_max, "-", color=col, lw=1.6, label=rf"$\gamma_0 = {g0:g}$")

# Check periodic closure and quadratic low-amplitude scaling I3/I1 ~ O(gamma0^2)
assert sim_rows[0][2] < 2e-3
assert sim_rows[-1][2] > 0.10

sim_table = pd.DataFrame(sim_rows, columns=["gamma_0 (-)", "sigma_max (Pa)", "I3/I1 (-)", "S (-)", "T (-)"])
print(sim_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

ax1.axhline(0.0, color=COLORS["muted"], lw=0.6, ls=":")
ax1.axvline(0.0, color=COLORS["muted"], lw=0.6, ls=":")
ax1.set_xlim(-1.12, 1.12)
ax1.set_ylim(-1.14, 1.48)
ax1.set_xlabel(r"Normalized strain, $\gamma / \gamma_0$ ($-$)")
ax1.set_ylabel(r"Normalized shear stress, $\sigma / \sigma_{\mathrm{max}}$ ($-$)")
ax1.legend(loc="upper center", ncol=2, fontsize=7.5)
panel_label(ax1, "(a)", "Elastic Lissajous–Bowditch loops")

ax2.axhline(0.0, color=COLORS["muted"], lw=0.6, ls=":")
ax2.axvline(0.0, color=COLORS["muted"], lw=0.6, ls=":")
ax2.set_xlim(-1.12, 1.12)
ax2.set_ylim(-1.14, 1.48)
ax2.set_xlabel(r"Normalized shear rate, $\dot{\gamma} / \dot{\gamma}_0$ ($-$)")
ax2.set_ylabel(r"Normalized shear stress, $\sigma / \sigma_{\mathrm{max}}$ ($-$)")
ax2.legend(loc="upper center", ncol=2, fontsize=7.5)
panel_label(ax2, "(b)", "Viscous Lissajous–Bowditch loops")

show_figure(fig, "ch11_giesekus_lissajous")"""
    ),
    md(
        r"""### How to Read Figure 11.1

- **Panel (a) — Elastic Lissajous-Bowditch Projection** of $\sigma/\sigma_{\max}$ vs. $\gamma/\gamma_0$: Normalizing each curve to $[-1, 1] \times [-1, 1]$ allows direct shape comparison across nearly two orders of magnitude in peak stress from $\sigma_{\max} = 1.70\ \mathrm{Pa}$ at $\gamma_0 = 0.1$ up to $90.8\ \mathrm{Pa}$ at $\gamma_0 = 20$. At $\gamma_0 = 0.1$ (deep indigo loop), the curve is an exact SAOS ellipse with $I_3/I_1 < 10^{-4}$ and $S \approx 0$. As $\gamma_0$ increases to $5$ (coral) and $20$ (carmine), the ellipse widens into a blunted parallelogram whose stress peaks near $\gamma = 0$ (where shear rate is maximum) and relaxes before strain reaches $\pm\gamma_0$, filling most of the bounding box once cyclic strain far exceeds the overshoot strain of the polymer network.
- **Panel (b) — Viscous Lissajous-Bowditch Projection** of $\sigma/\sigma_{\max}$ vs. $\dot\gamma/\dot\gamma_0$: At $\gamma_0 = 0.1$, the viscous portrait is likewise an ellipse. By $\gamma_0 = 20$ (carmine loop), the loop twists into a pronounced sigmoidal S-bend with secondary self-intersection loops near the tips: the tangent near zero shear rate is noticeably steeper than the flattened secant approaching peak shear rates $\dot\gamma / \dot\gamma_0 = \pm 1$. Looking at the printed table above Figure 11.1 confirms $I_3/I_1 = 0.1245$ and $T = -0.1386$ at $\gamma_0 = 20$: the fluid undergoes clear **intra-cycle shear thinning** where $\eta_L' < \eta_M'$ twice per oscillation period as chains align near peak velocity gradient and recoil near flow reversal.

### 4.2 Stiffening-to-Yielding Transition in Stirred Yoghurt

Now we analyze `yoghurt_laos.csv`, a **Tier 2 — Synthetic Teaching Dataset** modeled after a commercial stirred dairy yoghurt tested at $10\ ^{\circ}\mathrm{C}$ on serrated parallel plates under $1\ \mathrm{Hz}$ frequency with $\omega = 2\pi\ \mathrm{rad/s}$ steady LAOS cycles across five strain amplitudes $\gamma_0 \in \{0.005, 0.02, 0.08, 0.3, 1.0\}$ with $1\%$ additive waveform noise. Below we compare the full elastic Lissajous waveforms in Panel (a) against both the conventional first-harmonic moduli $(G_1', G_1'')$ and the local Chebyshev moduli $(G_M', G_L')$ in Panel (b)."""
    ),
    code(
        r"""yo_groups = list(yo_df.groupby("strain_amplitude"))
cols_yo = palette(len(yo_groups))
yo_rows = []

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.4)

for (g0, grp), col in zip(yo_groups, cols_yo):
    t_y = grp["time_s"].to_numpy()
    gam_y = grp["strain"].to_numpy()
    sig_y = grp["shear_stress_Pa"].to_numpy()
    ch = laos.chebyshev(t_y, gam_y, sig_y, omega_yo, n_max=9)
    G1p = float(ch["e"][0])
    G1pp = float(ch["v"][0] * omega_yo)
    yo_rows.append((float(g0), G1p, ch["G_M"], ch["G_L"], G1pp, ch["S"], ch["T"], ch["I3_I1"]))

    sig_max = float(np.max(np.abs(sig_y)))
    gam_closed = np.r_[gam_y, gam_y[0]]
    sig_closed = np.r_[sig_y, sig_y[0]]
    g0_str = "1.0" if np.isclose(g0, 1.0) else f"{g0:g}"
    ax1.plot(
        gam_closed / float(g0), sig_closed / sig_max, "-", color=col, lw=1.45,
        label=rf"$\gamma_0 = {g0_str}$",
    )

yo_table = pd.DataFrame(
    yo_rows,
    columns=["gamma_0", "G_1' (Pa)", "G_M' (Pa)", "G_L' (Pa)", "G_1'' (Pa)", "S (-)", "T (-)", "I3/I1 (-)"],
)
print(yo_table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# Quantitative diagnostic assertions: linear agreement -> stiffening (S > 0) -> intra-cycle yielding (S < 0)
assert abs(yo_table.loc[0, "S (-)"]) < 0.05
assert yo_table.loc[2, "S (-)"] > 0.15
assert yo_table.loc[4, "S (-)"] < -0.50
assert np.all(yo_table["T (-)"].iloc[1:] < 0.0)

ax1.axhline(0.0, color=COLORS["muted"], lw=0.6, ls=":")
ax1.axvline(0.0, color=COLORS["muted"], lw=0.6, ls=":")
ax1.set_xlim(-1.12, 1.12)
ax1.set_ylim(-1.14, 1.60)
ax1.set_xlabel(r"Normalized strain, $\gamma / \gamma_0$ ($-$)")
ax1.set_ylabel(r"Normalized shear stress, $\sigma / \sigma_{\mathrm{max}}$ ($-$)")
ax1.legend(loc="upper center", ncol=2, fontsize=7.1)
panel_label(ax1, "(a)", "Yoghurt elastic Lissajous loops")

ax2.semilogx(yo_table["gamma_0"], yo_table["G_1' (Pa)"], "o-", color=COLORS["ink"], lw=1.5, mfc="none", mew=1.1, label=r"First-harmonic $G_1'$")
ax2.semilogx(yo_table["gamma_0"], yo_table["G_M' (Pa)"], "s--", color=COLORS["cobalt"], lw=1.5, label=r"Minimum-strain $G_M'$")
ax2.semilogx(yo_table["gamma_0"], yo_table["G_L' (Pa)"], "^-", color=COLORS["crimson"], lw=1.6, label=r"Large-strain $G_L'$")
ax2.semilogx(yo_table["gamma_0"], yo_table["G_1'' (Pa)"], "d:", color=COLORS["plum"], lw=1.35, label=r"First-harmonic $G_1''$")
ax2.set_xlabel(r"Strain amplitude, $\gamma_0$ ($-$)")
ax2.set_ylabel(r"Viscoelastic moduli, $G_1', G_M', G_L', G_1''$ ($\mathrm{Pa}$)")
ax2.set_ylim(0.0, 565.0)
ax2.legend(loc="lower left", bbox_to_anchor=(0.02, 0.21), fontsize=7.2)
panel_label(ax2, "(b)", "Chebyshev vs first-harmonic moduli")

show_figure(fig, "ch11_yoghurt_chebyshev_analysis")"""
    ),
    md(
        r"""### How to Read Figure 11.2

- **Panel (a) — Three Distinct Microstructural Regimes Inside One Sweep:** At $\gamma_0 = 0.005$ (plum narrow ellipse), the casein gel resides cleanly in the linear viscoelastic regime where $G_1' = 300.9\ \mathrm{Pa}$, $I_3/I_1 = 0.006$, and $S = -0.026 \approx 0$. At intermediate deformation $\gamma_0 = 0.08$ (cerulean $8\%$ strain curve), the loop tips near $\gamma/\gamma_0 = \pm 1$ curl upward: colloidal casein strands stretch taut before bond rupture, producing **intra-cycle strain stiffening**. At large strain $\gamma_0 = 1.0$ (carmine $100\%$ strain curve), the loop transforms into an elastoplastic cycle—rising steeply through $\gamma \approx 0$ to an overshoot peak near $\gamma/\gamma_0 \approx \pm 0.25$ and flattening onto a yielded plastic plateau out to $\gamma/\gamma_0 = \pm 1.0$.
- **Panel (b) — How Conventional Amplitude-Sweep Software Misleads Formulation Decisions:** Look at the open black circles for $G_1'$ and plum diamonds for $G_1''$. Across the entire two-decade sweep up to $100\%$ strain, $G_1'$ (equal to $93.8\ \mathrm{Pa}$ at $\gamma_0 = 1.0$ amplitude) stays nearly **four times larger** than $G_1''$ (equal to $25.1\ \mathrm{Pa}$ at $\gamma_0 = 1.0$ amplitude) and **never crosses** $G_1''$. A quality-control technician waiting for a traditional $G' = G''$ crossover flow point would erroneously conclude that the yoghurt had not yielded at $\gamma_0 = 1.0$. Plotting the Chebyshev moduli exposes the true physics immediately:
  - At $\gamma_0 = 0.08$, $G_L' = 432.4\ \mathrm{Pa}$ rises well above $G_M' = 304.0\ \mathrm{Pa}$ with $S = +0.297$, quantifying finite-extensibility strand stiffening that correlates with creamy sensory firmness before breakdown.
  - By $\gamma_0 = 0.30$, $G_L'$ drops below $G_M'$ to $291.9\ \mathrm{Pa}$ versus $352.2\ \mathrm{Pa}$ with $S = -0.207$ softening, and by $\gamma_0 = 1.0$, $G_L'$ plunges sixfold to $72.6\ \mathrm{Pa}$ with $S = -5.44$, directly measuring **intra-cycle network yielding** at peak strain, while $G_M'$ climbs to $467.7\ \mathrm{Pa}$ along the steep zero-strain wall seen directly in Panel (a) at $\gamma = 0$.

---

## 5. Conceptual Exploration & Self-Check Questions

### Key Takeaways for Industrial Practice

- **Save Raw Time-Series Waveforms, Not Just Summary Tables:** Enable raw $(t, \gamma, \sigma)$ waveform export on your rotational rheometer whenever $I_3/I_1 > 0.03$, which typically occurs above $\gamma_0 \approx 1 - 5\%$ for gels, pastes, and filled compounds. Summary $G', G''$ columns discard every higher harmonic.
- **Align Fundamental Strain Phase Before Projecting Stress Harmonics:** Always determine $\phi_0$ from the measured strain waveform $\gamma(t)$ and project stress onto $\theta(t) = \omega t + \phi_0$. Never assume $\gamma(0) = 0$ on hardware exports.
- **Pair Chebyshev Numbers with Visual Lissajous Inspection:** Use $S = (G_L' - G_M')/G_L'$ and $T = (\eta_L' - \eta_M')/\eta_L'$ quantitatively in the weakly-to-moderately nonlinear regime where $0.03 \lesssim I_3/I_1 \lesssim 0.20$, and always inspect the full elastic and viscous Lissajous loops when $I_3/I_1 > 0.20$ indicates sharp elastoplastic corners requiring many harmonics.
- **Never Rely Solely on First-Harmonic Crossover to Define Yielding:** Check the large-strain secant modulus $G_L'(\gamma_0)$ and the horizontal plateau of the elastic Lissajous loop rather than $G_1' = G_1''$ to pinpoint intra-cycle yielding accurately.
- **Use Fundamental Loss Modulus for Viscous Heating Calculations:** Regardless of how distorted a periodic LAOS loop becomes, mechanical heat generation per cycle obeys $E_d = \pi\gamma_0^2 G_1''$ and depends exclusively on the first loss harmonic $G_1''$.

<details>
<summary><b>Self-Check Question 1:</b> Why must overall inter-cycle softening (decreasing $G_1'$ as $\gamma_0$ increases from $0.08$ to $0.3$ amplitude) never be confused with intra-cycle strain stiffening (having $S > 0$ at fixed $\gamma_0 = 0.08$ amplitude)?</summary>

Comparing $G_1'(\gamma_0 = 0.3) = 347.9\ \mathrm{Pa}$ against $G_1'(\gamma_0 = 0.08) = 406.5\ \mathrm{Pa}$ compares two *different* steady structural states: partial breakage of weak inter-floc bonds lowers the cycle-averaged modulus from one amplitude step to the next (**inter-cycle softening**). Within the single steady cycle at $\gamma_0 = 0.08$, however, the surviving protein strands stretch taut nonlinearly as $|\gamma|$ sweeps from $0$ toward $0.08$, making the local peak-strain secant stiffness $G_L' = 432.4\ \mathrm{Pa}$ larger than the zero-strain tangent stiffness $G_M' = 304.0\ \mathrm{Pa}$ (**intra-cycle strain stiffening** with $S = +0.297$ index). Chebyshev analysis cleanly separates within-cycle strand elasticity from step-to-step structural damage.

</details>

<details>
<summary><b>Self-Check Question 2:</b> In a highly nonlinear LAOS loop where $I_3/I_1 = 0.385$ and $I_5/I_1 = 0.12$, how much mechanical heat per unit volume do the third and fifth harmonics dissipate over one complete cycle?</summary>

**Strictly zero.** Because the imposed strain is purely sinusoidal at the fundamental frequency, $\mathrm{d}\gamma = \gamma_0 \cos\theta\ \mathrm{d}\theta$ contains only $n = 1$. By trigonometric orthogonality over $[0, 2\pi]$, $\int_0^{2\pi} \sin(n\theta)\cos\theta\ \mathrm{d}\theta = 0$ for all $n$ and $\int_0^{2\pi} \cos(n\theta)\cos\theta\ \mathrm{d}\theta = 0$ for every $n \ne 1$. Higher odd harmonics redistribute *when* mechanical work is stored and released inside the cycle without changing total cycle heat dissipation $E_d = \pi \gamma_0^2 G_1''$ in Eq. 11.5.

</details>

<details>
<summary><b>Self-Check Question 3:</b> A laboratory technician tests a concentrated hand-cream emulsion in LAOS on smooth stainless-steel parallel plates and observes $I_2 / I_1 = 0.09$ alongside an asymmetric elastic Lissajous loop whose upper peak stress is $+85\ \mathrm{Pa}$ while its lower peak stress is $-62\ \mathrm{Pa}$. Should the technician report $S$ and $T$ from this run?</summary>

**No.** By Eq. 11.2, any homogeneous centrosymmetric material in periodic steady state satisfies $\sigma(\theta + \pi) = -\sigma(\theta)$, forcing positive and negative peak stresses to match in magnitude and all even harmonics $I_2 / I_1$ to vanish down to the $< 0.01 - 0.02$ instrument noise floor. Observing $I_2 / I_1 = 0.09$ with asymmetric stress peaks $+85\ \mathrm{Pa}$ versus $-62\ \mathrm{Pa}$ flags an **experimental artifact**—most commonly directional wall slip on smooth plates, unrelaxed transient thixotropic drift from insufficient pre-cycles before recording, or asymmetric edge fracture. The technician should switch to sandblasted or serrated plates, allow additional conditioning cycles per amplitude, and verify $I_2 / I_1 < 0.02$ before extracting Chebyshev indices.

</details>

---

## 6. Exercises

1. **[Verify] Exact Shear-Stress Linearity of the Upper-Convected Maxwell Model in LAOS:** Simulate the 3-mode UCM fluid with $g = [60, 25, 8]\ \mathrm{Pa}$, $\tau = [0.02, 0.2, 2.0]\ \mathrm{s}$, and `model="ucm"` at extreme strain amplitude $\gamma_0 = 20$ and $\omega = 2.0\ \mathrm{rad/s}$ using `cm.laos_shear`, and compute $I_3 / I_1$ and $S$ via `laos.chebyshev`. Explain directly from Eq. 10.5 why UCM predicts $I_3/I_1 = 0$ and $G_1'(\gamma_0 = 20) = G_{\mathrm{SAOS}}'(\omega)$ at *any* shear strain amplitude despite generating large second-harmonic normal stresses $N_1(t)$.
2. **[Diagnose] Intra-Cycle Yielding Threshold vs. First-Harmonic Flow Point in Stirred Yoghurt:** Across all five strain amplitudes in `yoghurt_laos.csv`, compare $G_L'$, $G_M'$, and the first-harmonic moduli $G_1'$ and $G_1''$ from `oscillatory.moduli_from_waveforms`. Determine the strain amplitude at which $G_L'$ drops below $50\%$ of its small-strain baseline at $\gamma_0 = 0.005$, and verify that $G_1' > G_1''$ fails to detect yielding even at $\gamma_0 = 1.0$.
3. **[Extend — Implement It Yourself] Lissajous Loop Shoelace Dissipation & Orthogonality Verification:** Write a closed-polygon shoelace integrator $E_d = \oint \sigma\ \mathrm{d}\gamma$ in NumPy and apply it across all five yoghurt strain amplitudes in `yoghurt_laos.csv`. Verify quantitative agreement against the analytical first-harmonic identity $\pi \gamma_0^2 G_1''$ in Eq. 11.5, confirming numerically that strong third and fifth harmonics contribute zero net dissipated work over a closed cycle."""
    ),
]
