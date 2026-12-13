"""Worked Solutions for Chapter 11: Large-Amplitude Oscillatory Shear (LAOS)."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(11)
        + r"""

## Worked Solutions & Self-Study Tutor Guide

These self-verifying solutions correspond 1-to-1 with the three graded exercises in Chapter 11 (`Verify`, `Diagnose`, `Extend`), combining exact analytical constitutive identities on the 3-mode UCM and Giesekus models with practical waveform diagnostics on `yoghurt_laos.csv` (Tier 2 synthetic teaching dataset at $1\ \mathrm{Hz}$ frequency):

1. **Constitutive Shear Linearity vs. Normal-Stress Nonlinearity (Exercise 1):** Proving why the upper-convected Maxwell model produces zero higher shear harmonics where $I_3/I_1 = 0$ at *any* strain amplitude while Giesekus generates strong third harmonics.
2. **True Intra-Cycle Yielding vs. First-Harmonic Crossover (Exercise 2):** Quantifying why $G_L'(\gamma_0)$ detects yielding in structured food gels where $G_1' > G_1''$ fails completely.
3. **Geometric Loop Area & Fourier Orthogonality (Exercise 3):** Verifying that closed-polygon shoelace integration $\oint \sigma\ \mathrm{d}\gamma$ matches $\pi \gamma_0^2 G_1''$ across four orders of magnitude in dissipated energy regardless of higher-harmonic distortion."""
    ),
    setup_cell(["from engrheo import datasets, laos, oscillatory, constitutive as cm", "from engrheo import viscoelastic as ve"]),
    md(
        r"""## Exercise 1 — [Verify] Exact Shear-Stress Linearity of the Upper-Convected Maxwell Model in LAOS

### Engineering & Mathematical Strategy

Beginners often assume that because Oldroyd's upper-convected derivative $\overset{\nabla}{\boldsymbol{\tau}}^{(k)}$ contains nonlinear velocity-gradient products $-(\nabla\mathbf{v})^{\mathsf{T}}\cdot\boldsymbol{\tau}^{(k)} - \boldsymbol{\tau}^{(k)}\cdot(\nabla\mathbf{v})$, the Upper-Convected Maxwell (UCM) model must produce distorted shear-stress waveforms once $\gamma_0 \gg 1$. Let us inspect the exact componentwise simple-shear ODEs (Eq. 10.5) when we set $f_k \equiv 1$ and $\alpha_k \equiv 0$ (UCM):

$$
\lambda_k \frac{\mathrm{d}\tau_{xx,k}}{\mathrm{d}t} = -\tau_{xx,k} + 2\lambda_k \dot\gamma(t)\tau_{xy,k}, \qquad \lambda_k \frac{\mathrm{d}\tau_{yy,k}}{\mathrm{d}t} = -\tau_{yy,k}, \qquad \lambda_k \frac{\mathrm{d}\tau_{xy,k}}{\mathrm{d}t} = -\tau_{xy,k} + \lambda_k \dot\gamma(t)\tau_{yy,k} + \eta_{p,k}\dot\gamma(t).
$$

Follow the coupling cascade from an initially relaxed rest state $\boldsymbol{\tau}^{(k)}(0) = \mathbf{0}$:
1. The transverse normal stress obeys $\lambda_k \dot\tau_{yy,k} = -\tau_{yy,k}$ with zero forcing, so $\tau_{yy,k}(t) \equiv 0$ identically for all $t \ge 0$.
2. Substituting $\tau_{yy,k}(t) \equiv 0$ into the shear-stress equation eliminates the convective coupling term $\lambda_k \dot\gamma(t)\tau_{yy,k}$, leaving $\lambda_k \dot\tau_{xy,k} + \tau_{xy,k} = \eta_{p,k}\dot\gamma(t)$—an **exact linear ordinary differential equation** identical to infinitesimal SAOS.
3. Notice where the UCM nonlinearity actually goes: $\tau_{xx,k}$ is driven quadratically by $2\lambda_k \dot\gamma(t)\tau_{xy,k}(t)$, generating a positive mean plus a **second-harmonic normal stress** at frequency $2\omega$ where $N_1(t) = \tau_{xx}(t) \propto \gamma_0^2$, without ever feeding back into $\tau_{xy}(t)$ because $f_k = 1$ and $\alpha_k = 0$.

Consequently, even at an extreme $2000\%$ strain amplitude where $\gamma_0 = 20$ and $Wi_{\max} = 80$, UCM must return $I_3/I_1 = 0$, $S = 0$, and $G_1'(\omega) = G_{\mathrm{SAOS}}'(\omega)$ to within ODE integration tolerance, whereas turning on Giesekus drag with $\alpha = 0.25$ makes $\tau_{yy,k} < 0$ and couples $-(\alpha_k\lambda_k/\eta_{p,k})\tau_{xy,k}(\tau_{xx,k} + \tau_{yy,k})$ back into $\dot\tau_{xy,k}$, generating strong odd shear harmonics."""
    ),
    code(
        r"""g_spec = np.array([60.0, 25.0, 8.0])
tau_spec = np.array([0.02, 0.2, 2.0])
omega_val, gamma0_big = 2.0, 20.0

ucm_modes = cm.modes_from_spectrum(g_spec, tau_spec, "ucm")
gie_modes = cm.modes_from_spectrum(g_spec, tau_spec, "giesekus", alpha=0.25)

sim_ucm = cm.laos_shear(ucm_modes, gamma0_big, omega_val, n_cycles=None, points_per_cycle=256)
sim_gie = cm.laos_shear(gie_modes, gamma0_big, omega_val, n_cycles=None, points_per_cycle=256)

ch_ucm = laos.chebyshev(sim_ucm["t"][:-1], sim_ucm["strain"][:-1], sim_ucm["stress"][:-1], omega_val)
ch_gie = laos.chebyshev(sim_gie["t"][:-1], sim_gie["strain"][:-1], sim_gie["stress"][:-1], omega_val)
gp_saos, gpp_saos = ve.moduli(g_spec, tau_spec, omega_val)

print(f"SAOS analytical moduli at w = 2 rad/s : G' = {gp_saos:.4f} Pa, G'' = {gpp_saos:.4f} Pa")
print(f"UCM LAOS at gamma_0 = 20              : G_1' = {ch_ucm['e'][0]:.4f} Pa, I3/I1 = {ch_ucm['I3_I1']:.3e}, S = {ch_ucm['S']:.3e}")
print(f"Giesekus LAOS at gamma_0 = 20         : G_1' = {ch_gie['e'][0]:.4f} Pa, I3/I1 = {ch_gie['I3_I1']:.4f}, S = {ch_gie['S']:+.4f}")

assert ch_ucm["I3_I1"] < 1e-6
assert abs(ch_ucm["S"]) < 1e-6
assert np.isclose(ch_ucm["e"][0], gp_saos, rtol=5e-4)
assert ch_gie["I3_I1"] > 0.10"""
    ),
    md(
        r"""### Engineering Interpretation

- At $\gamma_0 = 20$ and $\omega = 2.0\ \mathrm{rad/s}$, the 3-mode UCM ODE solver reproduces the exact linear SAOS storage modulus $G' = 11.0735\ \mathrm{Pa}$ with $I_3/I_1 = 6.7 \times 10^{-9}$ and $|S| = 1.3 \times 10^{-7}$—confirming both the analytical decoupling theorem above and the limit-cycle convergence of `cm.laos_shear`.
- Under the exact same kinematics, Giesekus with $\alpha = 0.25$ softens the fundamental storage harmonic twenty-fold from $11.07\ \mathrm{Pa}$ down to $G_1' = 0.542\ \mathrm{Pa}$ while generating $I_3 / I_1 = 0.1245$, or $12.5\%$ third-harmonic distortion. This explains why UCM or Oldroyd-B models cannot be calibrated against shear-amplitude sweeps: any fluid exhibiting $G_1'(\gamma_0)$ softening or $I_3/I_1 > 0$ requires nonlinear relaxation or anisotropic drag physics (Giesekus, PTT, or FENE-P)."""
    ),
    md(
        r"""## Exercise 2 — [Diagnose] Intra-Cycle Yielding Threshold vs. First-Harmonic Flow Point in Stirred Yoghurt

### Engineering & Mathematical Strategy

Standard quality-control protocols for gels and pastes often run an oscillatory amplitude sweep and search for the "crossover flow point" where $G_1'(\gamma_0) = G_1''(\gamma_0)$. Why can that criterion fail completely on elastoplastic food and personal-care gels?

Consider a material that rebounds elastically through zero strain and then yields onto a plastic stress plateau over the remainder of each half-cycle. Projecting that waveform onto $\sin\theta$ and $\cos\theta$ still leaves a positive Fourier coefficient $G_1'$ that can remain several times larger than $G_1''$ even when the gel flows plastically across most of every cycle. By contrast, the Ewoldt-Hosoi-McKinley **large-strain secant modulus** $G_L' = \sigma'(\gamma_0) / \gamma_0 = \sum e_n$ measures the true elastic stress supported right at the turn-around peak $\gamma = \pm\gamma_0$. Defining an engineering intra-cycle yielding criterion where $G_L'(\gamma_0)$ drops below $50\%$ of its linear SAOS baseline $G_L'(\gamma_0 = 0.005)$ pinpoints structural failure unambiguously while we cross-check `oscillatory.moduli_from_waveforms` against `laos.harmonics`."""
    ),
    code(
        r"""yo_df = pd.read_csv(datasets.path("yoghurt_laos.csv"), comment="#")
omega_yo = 2.0 * np.pi

rows = []
for g0, grp in yo_df.groupby("strain_amplitude"):
    t_y = grp["time_s"].to_numpy()
    gam_y = grp["strain"].to_numpy()
    sig_y = grp["shear_stress_Pa"].to_numpy()
    ch = laos.chebyshev(t_y, gam_y, sig_y, omega_yo)
    m1 = oscillatory.moduli_from_waveforms(t_y, gam_y, sig_y, omega_yo)
    rows.append((float(g0), ch["G_M"], ch["G_L"], m1["Gp"], m1["Gpp"], ch["S"]))

comp_df = pd.DataFrame(rows, columns=["gamma_0", "G_M' (Pa)", "G_L' (Pa)", "G_1' (Pa)", "G_1'' (Pa)", "S (-)"])
print(comp_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

gl_linear = float(comp_df.loc[0, "G_L' (Pa)"])
yielded = comp_df[comp_df["G_L' (Pa)"] < 0.5 * gl_linear]
g0_yield = float(yielded["gamma_0"].iloc[0])
g1_always_solid = bool(np.all(comp_df["G_1' (Pa)"] > comp_df["G_1'' (Pa)"]))

print(f"\nG_L' falls below 50% of linear baseline ({0.5*gl_linear:.1f} Pa) at gamma_0 = {g0_yield:g}")
print(f"First-harmonic G_1' > G_1'' across all tested amplitudes: {g1_always_solid}")

assert g0_yield == 1.0
assert g1_always_solid
assert np.allclose(comp_df["G_1' (Pa)"], [laos.harmonics(
    grp["time_s"].to_numpy(), grp["strain"].to_numpy(), grp["shear_stress_Pa"].to_numpy(), omega_yo
)["Gp"][0] for _, grp in yo_df.groupby("strain_amplitude")], rtol=1e-10)"""
    ),
    md(
        r"""### Engineering Interpretation

- Starting from the small-strain baseline $G_L'(0.005) = 300.1\ \mathrm{Pa}$ (giving a $50\%$ threshold of $150.1\ \mathrm{Pa}$ modulus), the yoghurt network first **strain-stiffens** at $\gamma_0 = 0.08$ up to $G_L' = 432.4\ \mathrm{Pa}$, begins softening at $\gamma_0 = 0.30$ down to $G_L' = 291.9\ \mathrm{Pa}$ with $S = -0.21$, and collapses sharply to $G_L'(1.0) = 72.6\ \mathrm{Pa}$ (below $25\%$ of baseline, with $S = -5.44$ index) once the imposed strain exceeds the critical rupture stretch of the casein floc strands.
- Meanwhile, $G_1'$ at $\gamma_0 = 1.0$ is still $93.84\ \mathrm{Pa}$—nearly **3.7 times** $G_1'' = 25.13\ \mathrm{Pa}$ (`G_1' > G_1''` is `True` at every tested amplitude). Relying on $G_1' = G_1''$ misses yielding completely, whereas tracking $G_L'(\gamma_0)$ alongside $S(\gamma_0)$ resolves both the stiffening peak and the yielding drop."""
    ),
    md(
        r"""## Exercise 3 — [Extend — Implement It Yourself] Lissajous Loop Shoelace Dissipation & Orthogonality Verification

### Engineering & Mathematical Strategy

Over one complete steady LAOS cycle of period $T_{\mathrm{osc}} = 2\pi / \omega$, the mechanical energy dissipated as heat per unit volume is the closed line integral $E_d = \oint \sigma\ \mathrm{d}\gamma$, which carries SI units $\mathrm{Pa \cdot 1 = N/m^2 = J/m^3}$. When $(\gamma_k, \sigma_k)$ are sampled at $M$ ordered points $k = 0, 1, \dots, M - 1$ around a single closed loop (without repeating point $0$ at the end), Green's theorem in the plane gives the exact **polygon shoelace area formula**:

$$
E_{d,\mathrm{shoelace}} = \frac{1}{2}\left| \sum_{k=0}^{M-1} \left(\gamma_k \sigma_{k+1} - \gamma_{k+1} \sigma_k\right) \right|, \qquad (\gamma_M, \sigma_M) \equiv (\gamma_0, \sigma_0).
$$

In NumPy, cyclic indexing $(\gamma_{k+1}, \sigma_{k+1})$ maps cleanly to `np.roll(x, -1)` and `np.roll(y, -1)` with zero Python loops. How accurate is an $M$-gon chord approximation to a smooth loop of $256$ points? For the fundamental ellipse $\gamma = \gamma_0\sin\theta, \sigma = \gamma_0 G_1''\cos\theta$, each triangular sector subtends $\Delta\theta = 2\pi / M$, giving $\frac{1}{2}M \gamma_0^2 G_1'' \sin(2\pi/M) = \pi\gamma_0^2 G_1'' [1 - \frac{1}{6}(2\pi/M)^2 + \dots]$—a tiny chord-truncation difference of $\frac{2\pi^2}{3 M^2} \approx 1.00 \times 10^{-4}$, or $0.010\%$, at $M = 256$. Comparing `area_shoelace` directly against Eq. 11.5 via $\pi \gamma_0^2 G_1''$ across all five yoghurt amplitudes verifies numerically that even when $I_3 / I_1$ reaches $38.5\%$, higher odd harmonics contribute zero net work over a closed cycle."""
    ),
    code(
        r"""ed_rows = []
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)
cols_ed = palette(5)

for (g0, grp), col in zip(yo_df.groupby("strain_amplitude"), cols_ed):
    t_y = grp["time_s"].to_numpy()
    x = grp["strain"].to_numpy()
    y = grp["shear_stress_Pa"].to_numpy()
    area_shoelace = float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    h = laos.harmonics(t_y, x, y, omega_yo)
    gamma0_fit = h["strain_amplitude"]
    G1pp_fit = float(h["Gpp"][0])
    ed_fourier = float(np.pi * (gamma0_fit**2) * G1pp_fit)
    rel_diff = abs(area_shoelace / ed_fourier - 1.0)
    ed_rows.append((float(g0), area_shoelace, ed_fourier, 100.0 * rel_diff, h["I3_I1"]))
    assert rel_diff < 3e-3

    if np.any(np.isclose(float(g0), [0.02, 0.08, 0.3, 1.0])):
        x_closed = np.r_[x, x[0]]
        y_closed = np.r_[y, y[0]]
        g0_lbl = "1.0" if np.isclose(g0, 1.0) else f"{g0:g}"
        ax1.plot(x_closed, y_closed, "-", color=col, lw=1.45, label=rf"$\gamma_0 = {g0_lbl}$")

ed_df = pd.DataFrame(
    ed_rows,
    columns=["gamma_0", "Shoelace E_d (J/m^3)", "pi*gamma0^2*G_1'' (J/m^3)", "Rel. diff (%)", "I3/I1 (-)"],
)
print(ed_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

ax1.set_xlabel(r"Shear strain, $\gamma$ ($-$)")
ax1.set_ylabel(r"Shear stress, $\sigma$ ($\mathrm{Pa}$)")
ax1.set_ylim(-130.0, 165.0)
ax1.legend(loc="upper left", fontsize=7.5)
panel_label(ax1, "(a)", "Physical yoghurt Lissajous loops")

ax2.loglog(ed_df["gamma_0"], ed_df["pi*gamma0^2*G_1'' (J/m^3)"], "-", color=COLORS["ink"], lw=1.6, label=r"Analytical $\pi\gamma_0^2 G_1''$")
ax2.loglog(
    ed_df["gamma_0"], ed_df["Shoelace E_d (J/m^3)"], "o", ms=5.0,
    mfc="none", mec=COLORS["crimson"], mew=1.3, label="Shoelace loop integral",
)
slope_triangle(ax2, 0.03, 1.2e-2, slope=2.0, width_decades=0.55, label="slope 2", above=False)
ax2.set_ylim(1.5e-3, 220.0)
ax2.set_xlabel(r"Strain amplitude, $\gamma_0$ ($-$)")
ax2.set_ylabel(r"Dissipated energy per cycle, $E_d$ ($\mathrm{J/m^3}$)")
ax2.legend(loc="upper left", fontsize=7.5)
panel_label(ax2, "(b)", "Cycle dissipation vs amplitude")

show_figure(fig, "sol11_fig1")"""
    ),
    md(
        r"""### Engineering Interpretation & How to Read the Solution Figure

- **Exact Orthogonality Across Four Decades of Dissipation:** From $E_d = 8.41 \times 10^{-3}\ \mathrm{J/m^3}$ at $\gamma_0 = 0.005$ up to $E_d = 78.95\ \mathrm{J/m^3}$ at $\gamma_0 = 1.0$, the raw polygon shoelace integral and the first-harmonic analytical formula $\pi \gamma_0^2 G_1''$ agree to **0.010 percent**—matching our theoretical $256$-point chord discretization prediction $(2\pi^2)/(3 \times 256^2) = 0.0100\%$ even when third-harmonic distortion reaches $I_3/I_1 = 0.385$. Multiplying $E_d$ by oscillation frequency $f$ in $\mathrm{Hz}$ and dividing by volumetric heat capacity $\rho c_p$ (roughly $4.0 \times 10^6\ \mathrm{J/(m^3\cdot K)}$ for aqueous dairy gels) estimates adiabatic viscous temperature rise directly: at $\gamma_0 = 1.0$ and $1\ \mathrm{Hz}$, $\Delta T_{\mathrm{adiab}} / \Delta t = f E_d / (\rho c_p) \approx 2 \times 10^{-5}\ \mathrm{K/s}$ (negligible in yoghurt, whereas in a filled rubber engine mount with $G_1'' = 2\ \mathrm{MPa}$ at $\gamma_0 = 0.20$ and $30\ \mathrm{Hz}$, $f E_d \approx 7.5\ \mathrm{MW/m^3}$ drives rapid internal self-heating).
- **Panel (a) — Unnormalized Physical Lissajous Loops** plotting $\sigma$ in $\mathrm{Pa}$ vs. $\gamma$: Plotting physical rather than normalized coordinates complements Figure 11.2a by revealing true enclosed work areas. The small-amplitude loops at $\gamma_0 = 0.02$ and $0.08$ appear as thin, steep elastic ribbons near the origin whose tips reach $\pm 35\ \mathrm{Pa}$, whereas the yielded $\gamma_0 = 1.0$ carmine loop expands into a wide elastoplastic loop peaking near $\pm 112\ \mathrm{Pa}$ before settling around $\pm 65\ \mathrm{Pa}$, enclosing $78.9\ \mathrm{J/m^3}$ of broken-bond and viscous drag dissipation per cycle.
- **Panel (b) — Near-Quadratic Energy Scaling:** Because $G_1''(\gamma_0)$ declines gradually from $107\ \mathrm{Pa}$ to $25\ \mathrm{Pa}$ across the sweep, $E_d = \pi \gamma_0^2 G_1''$ climbs slightly less steeply than the `slope 2` constant-$G_1''$ reference triangle across four orders of magnitude, with open crimson shoelace circles centered directly on the solid black $\pi \gamma_0^2 G_1''$ trajectory."""
    ),
]
