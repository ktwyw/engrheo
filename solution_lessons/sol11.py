"""Worked Solutions for Chapter 11: Large-Amplitude Oscillatory Shear (LAOS)."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(11)
        + r"""

## Worked Solutions Overview

These self-verifying solutions correspond 1-to-1 with the three graded exercises in Chapter 11 (`Verify`, `Diagnose`, `Extend`), combining multi-mode UCM versus Giesekus LAOS simulations with waveform diagnostics on `yoghurt_laos.csv` (Tier 2 synthetic teaching dataset)."""
    ),
    setup_cell(["from engrheo import datasets, laos, oscillatory, constitutive as cm", "from engrheo import viscoelastic as ve"]),
    md(
        r"""## Exercise 1 — [Verify] Exact Shear-Stress Linearity of the Upper-Convected Maxwell Model in LAOS

**Engineering & Mathematical Strategy:**
Inspecting Eq. 10.3 with $f_k \equiv 1$ and $\alpha_k \equiv 0$ (UCM), the transverse normal stress obeys $\lambda_k \dot\tau_{yy,k} = -\tau_{yy,k}$, so starting from rest gives $\tau_{yy,k}(t) \equiv 0$ for all $t \ge 0$. Substituting $\tau_{yy,k} = 0$ into the shear-stress equation leaves $\lambda_k \dot\tau_{xy,k} + \tau_{xy,k} = \eta_{p,k}\dot\gamma(t)$—an **exact linear ordinary differential equation** independent of $\gamma_0$. Thus UCM generates zero higher shear harmonics with $I_3/I_1 = 0$ and $S = 0$ and reproduces the exact SAOS modulus $G'(\omega)$ even at $\gamma_0 = 20$, whereas Giesekus with $\alpha = 0.25$ couples $\tau_{xy,k}$ nonlinearly to $\tau_{xx,k} + \tau_{yy,k}$ and produces strong odd harmonics."""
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
        r"""## Exercise 2 — [Diagnose] Intra-Cycle Yielding Threshold vs. First-Harmonic Flow Point in Stirred Yoghurt

**Engineering & Mathematical Strategy:**
Cycle-averaged first-harmonic analysis (`oscillatory.moduli_from_waveforms`) weights the stiff unyielded elastic response near strain reversals where $\gamma \approx 0$ and $\dot\gamma = \pm \dot\gamma_0$ together with the yielded plastic plateau near peak strain where $\gamma = \pm \gamma_0$. Comparing the large-strain secant modulus $G_L'$ against half of its small-strain baseline $0.5\ G_L'(\gamma_0 = 0.005)$ pinpoints the amplitude where intra-cycle yielding dominates peak deformation even though $G_1' > G_1''$ persists throughout."""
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
        r"""## Exercise 3 — [Extend — Implement It Yourself] Lissajous Loop Shoelace Dissipation & Orthogonality Verification

**Engineering & Mathematical Strategy:**
For a discretely sampled closed cycle $(\gamma_k, \sigma_k)$ across $k = 0, \dots, M - 1$ over one full period, the polygon shoelace formula evaluates the enclosed loop area $E_d = \frac{1}{2}\left|\sum_{k=0}^{M-1} (\gamma_k \sigma_{k+1} - \gamma_{k+1}\sigma_k)\right|$ with cyclic wrap $(\gamma_M, \sigma_M) = (\gamma_0, \sigma_0)$. For $M = 256$ samples per cycle, the chord-discretization error of $\oint \cos^2\theta\ \mathrm{d}\theta$ is $1 - \sin(2\pi/M)/(2\pi/M) \approx (\pi/M)^2 \approx 1.5 \times 10^{-4}$, matching $\pi \gamma_0^2 G_1''$ within $0.2\%$ across five orders of magnitude in dissipated energy despite large third and fifth harmonics."""
    ),
    code(
        r"""ed_rows = []
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)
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
        ax1.plot(x_closed, y_closed, "-", color=col, lw=1.4, label=rf"$\gamma_0 = {g0:g}$")

ed_df = pd.DataFrame(
    ed_rows,
    columns=["gamma_0", "Shoelace E_d (J/m^3)", "pi*gamma0^2*G_1'' (J/m^3)", "Rel. diff (%)", "I3/I1 (-)"],
)
print(ed_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

ax1.set_xlabel(r"Shear strain, $\gamma$ (-)")
ax1.set_ylabel(r"Shear stress, $\sigma$ (Pa)")
ax1.legend(loc="upper left", fontsize=7.6)
panel_label(ax1, "(a)", x=0.96, y=0.05, ha="right", va="bottom")

ax2.loglog(ed_df["gamma_0"], ed_df["pi*gamma0^2*G_1'' (J/m^3)"], "-", color=COLORS["ink"], lw=1.6, label=r"Analytical $\pi\gamma_0^2 G_1''$")
ax2.loglog(
    ed_df["gamma_0"], ed_df["Shoelace E_d (J/m^3)"], "o", ms=5.0,
    mfc="none", mec=COLORS["crimson"], mew=1.3, label="Shoelace loop integral",
)
slope_triangle(ax2, 0.02, 8e-3, slope=2.0, width_decades=0.6, label="slope 2", above=False)
ax2.set_ylim(2.0e-3, 180.0)
ax2.set_xlabel(r"Strain amplitude, $\gamma_0$ (-)")
ax2.set_ylabel(r"Dissipated energy per cycle, $E_d$ ($\mathrm{J/m^3}$)")
ax2.legend(loc="upper left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.96, y=0.06, ha="right", va="bottom")

show_figure(fig, "sol11_fig1")"""
    ),
]
