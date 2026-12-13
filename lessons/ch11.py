"""Chapter 11: Large-Amplitude Oscillatory Shear (LAOS) — Lissajous Loops and Chebyshev Measures."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(11)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Small-amplitude oscillatory shear (SAOS) from Chapter 08 restricts strain amplitudes to the linear viscoelastic plateau where the material microstructure remains undisturbed and the shear-stress response is a pure sinusoid at the driving frequency $\omega$. Most real manufacturing and consumer deformations—spreading a cosmetic emulsion, pumping or chewing a structured dairy gel such as stirred yoghurt, masticating filled rubber compounds, or Doctor-blade coating—impose cyclic or transient strains from $10\%$ to over $1000\%$. At these large amplitudes, polymer networks stretch, yield, slip, and flow *within each oscillation cycle*. Reporting only the first-harmonic moduli $G_1'$ and $G_1''$ from commercial rheometer software averages out those intra-cycle transitions and frequently misleads formulation engineers—for example, reporting gradual apparent softening when a biopolymer network actually strain-stiffens near peak strain before yielding.

**Large-amplitude oscillatory shear (LAOS)** resolves the full distorted periodic stress waveform $\sigma(t)$ at fixed pair $(\omega, \gamma_0)$ using three complementary tools: **Fourier-transform rheology** via odd-harmonic intensities such as $I_3 / I_1$, **elastic and viscous Lissajous-Bowditch phase loops**, and the orthogonal **Chebyshev polynomial decomposition** of Ewoldt, Hosoi, and McKinley (2008). Furthermore, practical laboratory exports rarely begin cleanly at zero strain phase: motor trigger delays and cosine-convention exports introduce an arbitrary phase shift $\phi_0 \ne 0$ that scrambles higher-harmonic signs unless strict phase alignment is performed first.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate the phase-aligned odd-harmonic Fourier expansion and Ewoldt-Hosoi-McKinley Chebyshev decomposition, distinguish cycle-averaged $G_1'$ and $G_1''$ from local intra-cycle elastic measures $G_M'$, $G_L'$, $S$ and viscous measures $\eta_M'$, $\eta_L'$, $T$, and prove why shear centrosymmetry eliminates even stress harmonics in steady periodic shear.
- **Algorithmic & Practical:** Implement trigger-delay-invariant least-squares harmonic projection and Chebyshev extraction in NumPy, generate multi-amplitude elastic and viscous Lissajous-Bowditch diagrams with explicit physical units on every axis, and diagnose intra-cycle stiffening where $S > 0$ versus intra-cycle yielding where $S < 0$ in structured food gels.
- **Verification:** Verify exact phase-offset invariance of $G_n'$, $G_n''$, $G_M'$, $G_L'$, $\eta_M'$, $\eta_L'$, $S$, and $T$ when an arbitrary trigger delay $\phi_0 \ne 0$ is injected into a waveform, confirm automatic steady-cycle convergence of `engrheo.constitutive.laos_shear` at high Deborah number, and cross-check your implementation against `engrheo.laos.harmonics` and `engrheo.laos.chebyshev`."""
    ),
    md(
        r"""## 2. Physical Principles & Governing Equations

In a single-frequency LAOS experiment at angular frequency $\omega > 0$ and strain amplitude $\gamma_0 > 0$, a commercial rheometer records sampled time, strain, and shear-stress arrays over one or more steady periodic cycles. Because hardware triggering or cosine-wave conventions can shift the time origin by $\phi_0$ and leave a small DC transducer offset $c_0$, we first define the **phase-aligned angle** $\theta(t) = \omega t + \phi_0$ so that the oscillatory strain and shear rate take the canonical Ewoldt-Hosoi-McKinley reference form:

$$
\gamma(t) = c_0 + \gamma_0 \sin(\omega t + \phi_0) = c_0 + \gamma_0 \sin\theta(t), \qquad \dot\gamma(t) = \dot\gamma_0 \cos\theta(t), \qquad \dot\gamma_0 = \gamma_0 \omega. \tag{11.1}
$$

For a centrosymmetric isotropic fluid without wall slip asymmetries or unrelaxed transient drift, reversing flow direction flips stress sign: $\sigma[\theta + \pi] = -\sigma[\theta]$. All even Fourier harmonics therefore vanish identically in periodic steady state, leaving the **odd-harmonic Fourier expansion** and relative third-harmonic nonlinearity index $I_3 / I_1$:

$$
\sigma(t) = \gamma_0 \sum_{n\ \mathrm{odd}} \left[ G_n'(\omega, \gamma_0)\sin(n\theta) + G_n''(\omega, \gamma_0)\cos(n\theta) \right], \qquad \frac{I_3}{I_1} = \frac{\sqrt{(G_3')^2 + (G_3'')^2}}{\sqrt{(G_1')^2 + (G_1'')^2}}. \tag{11.2}
$$

To obtain single-valued physical stress-strain and stress-rate backbones inside the closed Lissajous loop, Cho et al. (2005) and Ewoldt, Hosoi, and McKinley (2008) split $\sigma(\gamma, \dot\gamma) = \sigma'(\gamma) + \sigma''(\dot\gamma)$ into an odd function of normalized strain $\tilde{x} = \gamma/\gamma_0 = \sin\theta \in [-1, 1]$ and an odd function of normalized shear rate $\tilde{v} = \dot\gamma/\dot\gamma_0 = \cos\theta \in [-1, 1]$. Using the trigonometric identities $T_n(\sin\theta) = (-1)^{(n-1)/2}\sin(n\theta)$ and $T_n(\cos\theta) = \cos(n\theta)$ for odd-order Chebyshev polynomials of the first kind, where $T_1(u) = u$, $T_3(u) = 4u^3 - 3u$, and $T_5(u) = 16u^5 - 20u^3 + 5u$, Eq. 11.2 maps directly onto orthogonal Chebyshev coefficients $(e_n, v_n)$:

$$
\sigma'(\tilde{x}) = \gamma_0 \sum_{n\ \mathrm{odd}} e_n\ T_n(\tilde{x}), \qquad \sigma''(\tilde{v}) = \dot\gamma_0 \sum_{n\ \mathrm{odd}} v_n\ T_n(\tilde{v}), \qquad e_n = G_n'(-1)^{(n-1)/2}, \qquad v_n = \frac{G_n''}{\omega}. \tag{11.3}
$$

Differentiating or evaluating $\sigma'(\tilde{x})$ and $\sigma''(\tilde{v})$ at zero and peak strain or rate yields four local physical material measures alongside the dimensionless intra-cycle stiffening index $S$ and thickening index $T$:

$$
\begin{aligned}
G_M' &= \left.\frac{\mathrm{d}\sigma'}{\mathrm{d}\gamma}\right|_{\gamma=0} = \sum_{n\ \mathrm{odd}} n G_n', &
G_L' &= \left.\frac{\sigma'}{\gamma}\right|_{\gamma=\pm\gamma_0} = \sum_{n\ \mathrm{odd}} G_n'(-1)^{(n-1)/2}, &
S &= \frac{G_L' - G_M'}{G_L'}, \\
\eta_M' &= \left.\frac{\mathrm{d}\sigma''}{\mathrm{d}\dot\gamma}\right|_{\dot\gamma=0} = \sum_{n\ \mathrm{odd}} n v_n (-1)^{(n-1)/2}, &
\eta_L' &= \left.\frac{\sigma''}{\dot\gamma}\right|_{\dot\gamma=\pm\dot\gamma_0} = \sum_{n\ \mathrm{odd}} v_n, &
T &= \frac{\eta_L' - \eta_M'}{\eta_L'}.
\end{aligned} \tag{11.4}
$$

In the linear SAOS limit where $e_3 = v_3 = \dots = 0$, we recover $G_M' = G_L' = G_1'$, $\eta_M' = \eta_L' = G_1''/\omega$, and $S = T = 0$. At large amplitude, $e_3 > 0$ and $S > 0$ signify **intra-cycle strain stiffening**, $e_3 < 0$ and $S < 0$ signify **intra-cycle strain softening / yielding**, $v_3 > 0$ and $T > 0$ signify **intra-cycle shear thickening**, and $v_3 < 0$ and $T < 0$ signify **intra-cycle shear thinning**. Finally, by orthogonality of $\sin(n\theta)$ and $\cos(n\theta)$ against $\mathrm{d}\gamma = \gamma_0\cos\theta\ \mathrm{d}\theta$, the area enclosed by an elastic Lissajous loop equals the dissipated mechanical energy per unit volume per cycle and depends *exclusively* on the first loss harmonic $G_1''$:

$$
E_d = \oint \sigma\ \mathrm{d}\gamma = \pi \gamma_0^2 G_1''. \tag{11.5}
$$

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Linear SAOS Limit |
| :--- | :--- | :--- | :--- |
| $\gamma_0,\ \dot\gamma_0 = \gamma_0\omega$ | Imposed strain amplitude and shear-rate amplitude | $-$, $\mathrm{s}^{-1}$ | $\gamma_0 \ll \gamma_{\mathrm{LVE}}$ |
| $\phi_0,\ \theta(t) = \omega t + \phi_0$ | Trigger phase offset and phase-aligned cycle angle | $\mathrm{rad}$ | Invariant under $\phi_0$ |
| $G_n',\ G_n''$ | Phase-aligned odd-harmonic elastic and loss moduli for odd $n \ge 1$ | $\mathrm{Pa}$ | $G_n' = G_n'' = 0$ for $n \ge 3$ |
| $e_n,\ v_n$ | Elastic in $\mathrm{Pa}$ and viscous in $\mathrm{Pa\cdot s}$ Chebyshev coefficients | $\mathrm{Pa}$, $\mathrm{Pa\cdot s}$ | $e_1 = G_1',\ v_1 = G_1''/\omega$ |
| $G_M',\ G_L'$ | Minimum-strain tangent modulus and large-strain secant modulus | $\mathrm{Pa}$ | $G_M' = G_L' = G_1'$ |
| $\eta_M',\ \eta_L'$ | Minimum-rate dynamic viscosity and large-rate dynamic viscosity | $\mathrm{Pa\cdot s}$ | $\eta_M' = \eta_L' = G_1''/\omega$ |
| $S,\ T$ | Dimensionless intra-cycle strain-stiffening and shear-thickening ratios | $-$ | $S = 0,\ T = 0$ |"""
    ),
    md(
        r"""## 3. Inside the Algorithm

Why is explicit phase alignment $\theta(t) = \omega t + \phi_0$ indispensable? Suppose the strain channel has a trigger delay $\phi_0$ so $\gamma(t) = \gamma_0 \sin(\omega t + \phi_0)$. Then the third Chebyshev polynomial evaluates to $\sin(3\omega t + 3\phi_0) = \cos(3\phi_0)\sin(3\omega t) + \sin(3\phi_0)\cos(3\omega t)$: a delay of just $\phi_0 = \pi / 6$ (or $30^{\circ}$ phase shift) rotates a purely elastic third harmonic $G_3'$ completely into an apparent viscous harmonic $G_3''$ if one naively projects onto $\sin(3\omega t)$ without aligning the strain phase first.

`engrheo.laos.harmonics` and `engrheo.laos.chebyshev` eliminate this pitfall in two linear least-squares steps:
1. Fit the measured strain $\gamma(t)$ onto $[\sin(\omega t),\ \cos(\omega t),\ 1]$ to extract $[a_1, b_1, c_0]$, giving $\gamma_0 = \sqrt{a_1^2 + b_1^2}$, trigger phase $\phi_0 = \operatorname{atan2}(b_1, a_1)$, and aligned phase $\theta(t) = \omega t + \phi_0$.
2. Fit the measured stress $\sigma(t)$ onto $[\sin(\theta), \cos(\theta), \sin(3\theta), \cos(3\theta), \dots, 1]$ and divide by $\gamma_0$ to obtain phase-invariant $G_n'$ and $G_n''$, from which Eqs. 11.3 and 11.4 follow directly.

> **Numerical & Experimental Watch-Outs:**
> - **Periodic Endpoint Duplication:** Simulated one-cycle arrays often include *both* $t = 0$ and $t = 2\pi/\omega$ (yielding $N + 1$ samples) so plotted Lissajous curves close cleanly. Passing both endpoints to a discrete Fourier or least-squares projection double-weights $\theta = 0$; always drop the duplicate final endpoint (`[:-1]`) when projecting onto periodic basis functions.
> - **Transient Start-Up Decay at High Deborah Number:** At $De = \lambda_{\mathrm{max}}\omega \gg 1$, transient start-up modes decay as $\exp(-t / \lambda_{\mathrm{max}})$, requiring at least $\lceil 8\ \lambda_{\mathrm{max}} / T_{\mathrm{osc}} \rceil + 2$ cycles to reach periodic limit cycles within $4 \times 10^{-4}$. `cm.laos_shear(..., n_cycles=None)` selects this steady cycle count automatically.
> - **Even Harmonics as an Experimental Fault Detector:** Non-negligible second-harmonic intensity $I_2 / I_1 \gtrsim 0.03$ in an experimental waveform warns of unrelaxed start-up drift, asymmetric wall slip, gravity sag, or edge fracture."""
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

We first examine a **Tier 1 constitutive LAOS simulation** of the 3-mode Giesekus polymer solution from Chapter 10 with $g = [60, 25, 8]\ \mathrm{Pa}$, $\tau = [0.02, 0.2, 2.0]\ \mathrm{s}$, and $\alpha = 0.25$ driven at $\omega = 2.0\ \mathrm{rad/s}$ (longest-mode Deborah number $De_{\mathrm{max}} = \tau_3\omega = 4.0$ here) across strain amplitudes $\gamma_0 \in \{0.1, 1.0, 5.0, 20.0\}$. Relying on `cm.laos_shear(..., n_cycles=None)` ensures automatic integration over enough cycles (at least $10$ cycles here) for start-up transients of the $2.0\ \mathrm{s}$ mode to decay below $4 \times 10^{-4}$."""
    ),
    code(
        r"""gie_modes = cm.modes_from_spectrum([60.0, 25.0, 8.0], [0.02, 0.2, 2.0], "giesekus", alpha=0.25)
omega_sim = 2.0
amps_sim = (0.1, 1.0, 5.0, 20.0)
cols_sim = palette(len(amps_sim))

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.1)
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
ax1.set_xlabel(r"Normalized strain, $\gamma / \gamma_0$ (-)")
ax1.set_ylabel(r"Normalized shear stress, $\sigma / \sigma_{\mathrm{max}}$ (-)")
ax1.legend(loc="upper left", fontsize=7.6)
panel_label(ax1, "(a)", x=0.96, y=0.05, ha="right", va="bottom")

ax2.axhline(0.0, color=COLORS["muted"], lw=0.6, ls=":")
ax2.axvline(0.0, color=COLORS["muted"], lw=0.6, ls=":")
ax2.set_xlabel(r"Normalized shear rate, $\dot\gamma / \dot\gamma_0$ (-)")
ax2.set_ylabel(r"Normalized shear stress, $\sigma / \sigma_{\mathrm{max}}$ (-)")
ax2.legend(loc="upper left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.96, y=0.05, ha="right", va="bottom")

show_figure(fig, "ch11_giesekus_lissajous")"""
    ),
    md(
        r"""### How to Read Figure 11.1

- **Panel (a) — Elastic Lissajous-Bowditch Loops** of $\sigma/\sigma_{\mathrm{max}}$ versus $\gamma/\gamma_0$: At $\gamma_0 = 0.1$ (deep indigo ellipse), the fluid resides in the linear SAOS regime with $I_3/I_1 = 0.0005$. As $\gamma_0$ increases to $5$ and $20$, the ellipse distorts into a tilted parallelogram: stress peaks before maximum strain and relaxes during the half-cycle as chains align under shear.
- **Panel (b) — Viscous Lissajous-Bowditch Loops** of $\sigma/\sigma_{\mathrm{max}}$ versus $\dot\gamma/\dot\gamma_0$: At $\gamma_0 = 0.1$, the viscous projection is likewise an ellipse. At $\gamma_0 = 20$ (carmine loop), the curve develops a sigmoid S-bend with noticeably flatter slope at the extreme shear rates $\dot\gamma / \dot\gamma_0 = \pm 1$ than near $\dot\gamma = 0$, directly visualizing **intra-cycle shear thinning** where $T < 0$ and $\eta_L' < \eta_M'$.

Now we analyze `yoghurt_laos.csv`, a **Tier 2 — Synthetic Teaching Dataset** modeled after stirred yoghurt at $10\ ^{\circ}\mathrm{C}$ on serrated parallel plates under $1\ \mathrm{Hz}$ frequency (with $\omega = 2\pi\ \mathrm{rad/s}$ angular frequency) steady LAOS cycles at five strain amplitudes $\gamma_0 \in \{0.005, 0.02, 0.08, 0.3, 1.0\}$ with $1\%$ additive waveform scatter."""
    ),
    code(
        r"""yo_groups = list(yo_df.groupby("strain_amplitude"))
cols_yo = palette(len(yo_groups))
yo_rows = []

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.1)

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
    ax1.plot(
        gam_closed / float(g0), sig_closed / sig_max, "-", color=col, lw=1.4,
        label=rf"$\gamma_0 = {g0:g}$ (synthetic obs.)",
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
ax1.set_xlabel(r"Normalized strain, $\gamma / \gamma_0$ (-)")
ax1.set_ylabel(r"Normalized shear stress, $\sigma / \sigma_{\mathrm{max}}$ (-)")
ax1.legend(loc="upper left", fontsize=7.0)
panel_label(ax1, "(a)", x=0.96, y=0.05, ha="right", va="bottom")

ax2.semilogx(yo_table["gamma_0"], yo_table["G_1' (Pa)"], "o-", color=COLORS["ink"], lw=1.5, mfc="none", mew=1.1, label=r"First-harmonic $G_1'$")
ax2.semilogx(yo_table["gamma_0"], yo_table["G_M' (Pa)"], "s--", color=COLORS["cobalt"], lw=1.5, label=r"Minimum-strain $G_M'$")
ax2.semilogx(yo_table["gamma_0"], yo_table["G_L' (Pa)"], "^-", color=COLORS["crimson"], lw=1.6, label=r"Large-strain $G_L'$")
ax2.semilogx(yo_table["gamma_0"], yo_table["G_1'' (Pa)"], "d:", color=COLORS["plum"], lw=1.3, label=r"First-harmonic $G_1''$")
ax2.set_xlabel(r"Strain amplitude, $\gamma_0$ (-)")
ax2.set_ylabel(r"Viscoelastic moduli, $G_1', G_M', G_L', G_1''$ (Pa)")
ax2.set_ylim(0.0, 515.0)
ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.42), fontsize=7.2)
panel_label(ax2, "(b)")

show_figure(fig, "ch11_yoghurt_chebyshev_analysis")"""
    ),
    md(
        r"""### How to Read Figure 11.2

- **Panel (a) — Evolution of Stirred-Yoghurt Elastic Lissajous Loops:** At $\gamma_0 = 0.005$, the synthetic observations trace a narrow linear ellipse with $G_1' \approx 301\ \mathrm{Pa}$ and $I_3/I_1 < 0.01$. At intermediate strain $\gamma_0 = 0.08$, the tips at $\gamma/\gamma_0 = \pm 1$ curl sharply upward, signaling **intra-cycle network strain stiffening** as casein strands stretch taut prior to rupture. By $\gamma_0 = 1.0$, the loop widens into a steep near-zero-strain wall followed by flat horizontal plateaus near $\gamma/\gamma_0 = \pm 1$ where the gel yields and flows twice per cycle.
- **Panel (b) — Why Cycle-Averaged** $G_1'$ **Masks Both Stiffening and Yielding:** Conventional SAOS software reports only $G_1'$ (open black circles) and $G_1''$ (plum diamonds), suggesting gentle non-monotonic variation without ever reaching a crossover since $G_1' > G_1''$ across the entire sweep. The Chebyshev moduli tell the true physical story: at $\gamma_0 = 0.08$, $G_L' = 432\ \mathrm{Pa} > G_M' = 304\ \mathrm{Pa}$ with $S = +0.30$ strain stiffening, whereas at $\gamma_0 = 1.0$, $G_L'$ collapses to $73\ \mathrm{Pa}$ while $G_M'$ rises to $468\ \mathrm{Pa}$, giving $S = -5.44$ and pronounced intra-cycle yielding.

---

## 5. Conceptual Exploration & Self-Check Questions

<details>
<summary><b>Self-Check Question 1:</b> Why must overall inter-cycle softening (decreasing $G_1'$ as $\gamma_0$ increases from $0.08$ to $0.3$ amplitude) never be confused with intra-cycle strain stiffening (having $S > 0$ at fixed $\gamma_0 = 0.08$ amplitude)?</summary>

Comparing $G_1'(\gamma_0 = 0.3)$ against $G_1'(\gamma_0 = 0.08)$ compares two *different* steady structural states: partial breakage of weak inter-floc bonds lowers the average modulus between cycles (**inter-cycle softening**). Within the single steady cycle at $\gamma_0 = 0.08$, however, intact protein strands stretch nonlinearly as $|\gamma|$ increases from $0$ toward $0.08$, making the local secant stiffness $G_L'$ larger than the zero-strain tangent stiffness $G_M'$ (**intra-cycle strain stiffening** with $S > 0$ locally). Chebyshev analysis separates within-cycle elasticity from cycle-to-cycle structural breakdown.
</details>

<details>
<summary><b>Self-Check Question 2:</b> In a highly nonlinear LAOS loop where $I_3/I_1 = 0.35$ and $I_5/I_1 = 0.12$, how much mechanical heat per unit volume do the third and fifth harmonics dissipate over one complete cycle?</summary>

**Strictly zero.** Because the imposed strain is purely sinusoidal, $\mathrm{d}\gamma = \gamma_0 \cos\theta\ \mathrm{d}\theta$ contains only the fundamental frequency $n = 1$. By Fourier orthogonality over $[0, 2\pi]$, $\int_0^{2\pi} \sin(n\theta)\cos\theta\ \mathrm{d}\theta = 0$ for all $n$ and $\int_0^{2\pi} \cos(n\theta)\cos\theta\ \mathrm{d}\theta = 0$ for every $n \ne 1$. Higher harmonics redistribute *when* energy is stored and released within the cycle without changing total cycle dissipation $E_d = \pi \gamma_0^2 G_1''$ in Eq. 11.5.
</details>

---

## 6. Exercises

1. **[Verify] Exact Shear-Stress Linearity of the Upper-Convected Maxwell Model in LAOS:** Simulate the 3-mode UCM fluid with $g = [60, 25, 8]\ \mathrm{Pa}$, $\tau = [0.02, 0.2, 2.0]\ \mathrm{s}$, and `model="ucm"` at extreme strain amplitude $\gamma_0 = 20$ and $\omega = 2.0\ \mathrm{rad/s}$ using `cm.laos_shear`, and compute $I_3 / I_1$ and $S$ via `laos.chebyshev`. Explain directly from Eq. 10.3 why UCM predicts $I_3/I_1 = 0$ and $G_1'(\gamma_0 = 20) = G_{\mathrm{SAOS}}'(\omega)$ at *any* shear strain amplitude despite generating large second-harmonic normal stresses $N_1(t)$.
2. **[Diagnose] Intra-Cycle Yielding Threshold vs. First-Harmonic Flow Point in Stirred Yoghurt:** Across all five strain amplitudes in `yoghurt_laos.csv`, compare $G_L'$, $G_M'$, and the first-harmonic moduli $G_1'$ and $G_1''$ from `oscillatory.moduli_from_waveforms`. Determine the strain amplitude at which $G_L'$ drops below $50\%$ of its small-strain baseline at $\gamma_0 = 0.005$, and verify that $G_1' > G_1''$ fails to detect yielding even at $\gamma_0 = 1.0$.
3. **[Extend — Implement It Yourself] Lissajous Loop Shoelace Dissipation & Orthogonality Verification:** Write a closed-polygon shoelace integrator $E_d = \oint \sigma\ \mathrm{d}\gamma$ in NumPy and apply it across all five yoghurt strain amplitudes in `yoghurt_laos.csv`. Verify quantitative agreement against the analytical first-harmonic identity $\pi \gamma_0^2 G_1''$ in Eq. 11.5, confirming numerically that strong third and fifth harmonics contribute zero net dissipated work over a closed cycle."""
    ),
]
