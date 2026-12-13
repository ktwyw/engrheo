"""Worked Solutions — Chapter 14: Extensional Rheology: Trouton Ratio, Strain Hardening, and CaBER Thinning."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(14)
        + r"""

This notebook presents self-verifying worked solutions for all three graded exercises in Chapter 14, combining analytical Trouton-ratio verification, dimensionless inkjet drop-detachment diagnostics, and window-sensitivity auditing on CaBER capillary-thinning data.
"""
    ),
    setup_cell(["from engrheo import datasets, extensional as ex"]),
    md(
        r"""
## Exercise 1 — Viscocapillary Newtonian Breakup and Exact Trouton Recovery

**Engineering & Mathematical Strategy:**
In the Papageorgiou (1995) viscocapillary similarity regime, a Newtonian liquid bridge of initial mid-plane diameter $D_0$, viscosity $\eta$, and surface tension $\sigma$ thins linearly according to $D(t) = D_0 - C_{\mathrm{Newt}}(\sigma / \eta)t$ with $C_{\mathrm{Newt}} = 0.1418 = (2X_{\mathrm{Newt}} - 1) / 3$ and $X_{\mathrm{Newt}} = 0.7127$. Breakup where $D = 0$ occurs at $t_c = D_0\eta / (C_{\mathrm{Newt}}\sigma)$. Evaluating `ex.apparent_extensional_viscosity` with `regime="newtonian"` over $0 \le t < t_c$ must therefore yield $\eta_{E,\mathrm{app}} = (2X_{\mathrm{Newt}} - 1)\sigma / (C_{\mathrm{Newt}}\sigma / \eta) = [(2 \times 0.7127 - 1) / 0.1418]\eta = 3\eta$ [to the four significant digits connecting $X_{\mathrm{Newt}}$ and $C_{\mathrm{Newt}}$].
"""
    ),
    code(
        r"""D0_gly, eta_gly, sigma_gly = 3.0e-3, 1.0, 0.063
t_c_gly = D0_gly * eta_gly / (ex.C_NEWTONIAN * sigma_gly)

t_gly = np.linspace(0.0, 0.92 * t_c_gly, 80)
D_gly = ex.newtonian_thinning(t_gly, D0_gly, sigma_gly, eta_gly)
eta_E_gly = ex.apparent_extensional_viscosity(t_gly, D_gly, sigma_gly, regime="newtonian")
tr_gly = ex.trouton_ratio(eta_E_gly, eta_gly)

caber_df = pd.read_csv(datasets.path("polymer_solution_caber.csv"), comment="#")
t_peo = caber_df["time_s"].to_numpy()
D_peo = caber_df["diameter_m"].to_numpy()
t_break_peo = float(t_peo[np.nonzero(D_peo <= 0.0)[0][0]])

expected_tr = (2.0 * ex.X_NEWTONIAN - 1.0) / ex.C_NEWTONIAN
print(f"Glycerol (eta = 1.0 Pa s, D0 = 3.0 mm) breakup time t_c = {t_c_gly * 1e3:.1f} ms")
print(f"Dilute PEO solution (D0 = {D_peo[0]*1e3:.2f} mm) first breakup zero = {t_break_peo * 1e3:.1f} ms")
print(f"Recovered Newtonian Trouton ratio: mean = {np.mean(tr_gly):.6f} (ratio (2X-1)/C = {expected_tr:.6f})")

assert np.allclose(tr_gly, expected_tr, rtol=1e-12)
assert abs(float(np.mean(tr_gly)) - 3.0) < 2e-4
assert 0.30 < t_c_gly < 0.36"""
    ),
    md(
        r"""
Even though the glycerol bridge starts nearly nine times thicker [$D_0 = 3.0\ \mathrm{mm}$ vs. $0.35\ \mathrm{mm}$] and has a shear viscosity roughly three orders of magnitude higher than a dilute aqueous PEO ink, the dilute PEO filament survives for $202\ \mathrm{ms}$—well over half of glycerol's $336\ \mathrm{ms}$ lifetime—because stretched polymer chains sustain hundreds of $\mathrm{Pa\cdot s}$ in uniaxial extension.

---

## Exercise 2 — Inkjet Drop Detachment and the Intrinsic Deborah Number

**Engineering & Mathematical Strategy:**
At a microfluidic inkjet nozzle of radius $R_0 = 20\ \mu\mathrm{m}$, the balance between fluid inertia and capillary pinch-off defines the Rayleigh inertio-capillary time $t_{\mathrm{cap}} = \sqrt{\rho R_0^3 / \sigma}$. Comparing the viscous shear damping timescale and the polymer extensional relaxation time $\lambda_E$ against $t_{\mathrm{cap}}$ gives two orthogonal dimensionless groups (McKinley 2005):

$$Oh = \frac{\eta_0}{\sqrt{\rho\sigma R_0}}, \qquad De_0 = \frac{\lambda_E}{t_{\mathrm{cap}}} = \frac{\lambda_E}{\sqrt{\rho R_0^3 / \sigma}}$$

When $Oh \ll 1$ and $De_0 < 1$, capillary dispersion pinches the ligament rapidly; when $De_0 \gtrsim 1$, elasto-capillary stretching outlives $t_{\mathrm{cap}}$ by factor $\sim 3 De_0$, suppressing fine satellite mist when $De_0 \sim 1 - 5$ but creating persistent tethered filaments and beads-on-a-string failure when $De_0 \gg 10$.
"""
    ),
    code(
        r"""rho_ink, R0_nozzle, sigma_ink, eta0_ink = 1000.0, 20.0e-6, 0.062, 4.0e-3
t_cap = float(np.sqrt(rho_ink * (R0_nozzle**3) / sigma_ink))
Oh = float(eta0_ink / np.sqrt(rho_ink * sigma_ink * R0_nozzle))

lam_candidates_ms = np.array([0.002, 0.015, 0.050, 0.50, 12.0])
De_candidates = (lam_candidates_ms * 1e-3) / t_cap

print(f"Rayleigh capillary time t_cap = {t_cap * 1e6:.2f} us, Ohnesorge number Oh = {Oh:.3f}")
for lam_ms, de_val in zip(lam_candidates_ms, De_candidates):
    regime_note = (
        "inertio-capillary (satellite-prone)"
        if de_val < 0.5
        else ("controlled tail retraction (printable window)" if de_val <= 6.0 else "long elasto-capillary ligament / jetting failure")
    )
    print(f"  lambda_E = {lam_ms:6.3f} ms -> De_0 = {de_val:7.2f} : {regime_note}")

assert 11.0e-6 < t_cap < 12.0e-6
assert 0.10 < Oh < 0.13
assert De_candidates[-1] > 1000.0
assert De_candidates[0] < 0.5 < De_candidates[2] < 6.0"""
    ),
    md(
        r"""
Because $t_{\mathrm{cap}} \approx 11.36\ \mu\mathrm{s}$ at $R_0 = 20\ \mu\mathrm{m}$, an ink with $\lambda_E = 12\ \mathrm{ms}$ operates at $De_0 \approx 1056$. At typical $10\ \mathrm{kHz}$ printhead firing intervals [$100\ \mu\mathrm{s}$ between drops], a filament whose elasto-capillary e-folding time is $3\lambda_E = 36\ \mathrm{ms}$ cannot detach before hundreds of subsequent firing cycles, forcing formulators to use much lower molar-mass polymers [with $\lambda_E \approx 15 - 50\ \mu\mathrm{s}$ and $De_0 \approx 1.3 - 4.4$].

---

## Exercise 3 — Window-Cutoff Sensitivity of CaBER $\lambda_E$ Extraction

**Engineering & Mathematical Strategy:**
In Eq. (14.7), $\ln D(t)$ is strictly linear only while chains remain far below their finite-extensibility limit and $D(t)$ remains well above the optical sensor noise floor. Fixing $t_{\min} = 20\ \mathrm{ms}$ and sweeping $t_{\mathrm{max}} \in [70,\ 240]\ \mathrm{ms}$ across positive diameters (`D > 0`), we track both $\lambda_E(t_{\mathrm{max}})$ and $R^2$ of the log-linear regression, and visualize the dimensionless normalized filament decay $D(t)/D_0$ alongside the cutoff sensitivity curve.
"""
    ),
    code(
        r"""t_max_grid_ms = np.linspace(70.0, 240.0, 35)
lam_sweep_ms = []
r2_sweep = []

for tmax_ms in t_max_grid_ms:
    mask = (t_peo >= 0.020) & (t_peo <= tmax_ms * 1e-3) & (D_peo > 0.0)
    res = ex.fit_elastocapillary(t_peo[mask], D_peo[mask])
    lam_sweep_ms.append(res["lambda_E"] * 1e3)
    r2_sweep.append(res["r2_log"])

lam_sweep_ms = np.asarray(lam_sweep_ms)
r2_sweep = np.asarray(r2_sweep)

# Matched-D0 Newtonian comparison curve (D0 = D_peo[0], eta = 0.25 Pa s for visual timescale comparison)
t_comp = np.linspace(0.0, 0.22, 200)
D_newt_comp = ex.newtonian_thinning(t_comp, float(D_peo[0]), 0.062, 0.25)

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

# Panel (a): Normalized linear vs exponential thinning
pos = D_peo > 0.0
ax1.semilogy(
    t_peo[pos] * 1e3,
    D_peo[pos] / D_peo[0],
    "o",
    color=COLORS["cobalt"],
    mfc="none",
    ms=3.4,
    label="PEO CaBER (synthetic observations)",
)
ax1.semilogy(
    t_comp[D_newt_comp > 0] * 1e3,
    D_newt_comp[D_newt_comp > 0] / D_peo[0],
    "--",
    color=COLORS["crimson"],
    lw=1.6,
    label=r"Newtonian linear ($\eta = 0.25$ Pa$\cdot$s)",
)
ax1.axvspan(20.0, 150.0, color=COLORS["ice"], alpha=0.65, label="Clean EC window")
ax1.set(
    xlabel="Time $t$ (ms)",
    ylabel=r"Normalized diameter $D(t) / D_0$ (-)",
    xlim=(0.0, 245.0),
    ylim=(2e-4, 1.4),
)
ax1.legend(loc="lower left", fontsize=7.3)
panel_label(ax1, "(a)", x=0.96, y=0.95, ha="right")

# Panel (b): Extracted lambda_E sensitivity to upper window cutoff t_max
ax2.axvspan(70.0, 155.0, color=COLORS["ice"], alpha=0.65, label=r"Clean EC plateau ($R^2 \geq 0.996$)")
ax2.plot(t_max_grid_ms, lam_sweep_ms, "o-", color=COLORS["indigo"], mfc="none", ms=3.8, label=r"Fitted $\lambda_E(t_{\max})$")
ax2.axhline(12.0, color=COLORS["crimson"], ls="--", lw=1.2, label="True generating 12.0 ms")
ax2.set(
    xlabel=r"Upper fitting cutoff $t_{\max}$ (ms)",
    ylabel=r"Extracted relaxation time $\lambda_E$ (ms)",
    xlim=(66.0, 244.0),
    ylim=(11.2, 12.7),
)
ax2.legend(loc="lower left", fontsize=7.3)
panel_label(ax2, "(b)")

show_figure(fig, "sol14_fig1")

plateau_mask = (t_max_grid_ms >= 70.0) & (t_max_grid_ms <= 150.0)
plateau_spread = float(np.max(lam_sweep_ms[plateau_mask]) - np.min(lam_sweep_ms[plateau_mask]))
unexplained_var_jump = float((1.0 - r2_sweep[-1]) / (1.0 - np.min(r2_sweep[plateau_mask])))
print(f"Plateau spread across t_max in [70, 150] ms: {plateau_spread:.3f} ms (min R^2 = {np.min(r2_sweep[plateau_mask]):.4f})")
print(f"Past breakup (t_max = 240 ms): lambda_E = {lam_sweep_ms[-1]:.3f} ms, R^2 drops to {r2_sweep[-1]:.4f} ({unexplained_var_jump:.1f}x higher residual variance)")

assert plateau_spread < 0.35
assert np.min(r2_sweep[plateau_mask]) > 0.996
assert r2_sweep[-1] < 0.965
assert lam_sweep_ms[-1] < np.mean(lam_sweep_ms[plateau_mask]) - 0.35"""
    ),
    md(
        r"""
### Key Takeaway from Figure S14.1

On a semilogarithmic diameter plot (panel a), Newtonian thinning curves downward toward a finite-time vertical asymptote whereas elasto-capillary viscoelastic thinning forms a straight line down to $D / D_0 \sim 10^{-2}$. Over $t_{\mathrm{max}} \in [70,\ 150]\ \mathrm{ms}$ (panel b), the extracted $\lambda_E$ stays tightly bounded within $11.90 - 12.20\ \mathrm{ms}$ [with $R^2 \ge 0.9969$]. Extending $t_{\mathrm{max}}$ past $160\ \mathrm{ms}$ incorporates terminal breakup and sub-micrometer optical scatter, increasing unexplained log-variance $1 - R^2$ more than tenfold [down to $R^2 \to 0.959$] and pulling $\lambda_E$ down to $11.52\ \mathrm{ms}$.
"""
    ),
]
