"""Worked Solutions — Chapter 14: Extensional Rheology: Trouton Ratio, Strain Hardening, and CaBER Thinning."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(14)
        + r"""

This self-study tutor guide presents step-by-step worked solutions for all three graded exercises in Chapter 14, connecting analytical viscocapillary verification, microfluidic inkjet formulation scaling, and automated quality-control window auditing on CaBER filament-thinning data:

1. **Exercise 1 (`[Verify]`)** validates the exact algebraic link between Papageorgiou's similarity thinning speed $C_{\mathrm{Newt}} = 0.1418$, the Newtonian axial force factor $X_{\mathrm{Newt}} = 0.7127$, and Trouton's uniaxial ratio $Tr = 3$, while contrasting Newtonian viscocapillary breakup against dilute polymer filament survival.
2. **Exercise 2 (`[Diagnose]`)** translates benchtop CaBER relaxation times $\lambda_E$ into microfluidic printhead nozzle timescales using the Rayleigh capillary clock $t_{\mathrm{cap}}$, Ohnesorge number $Oh$, and intrinsic Deborah number $De_0$.
3. **Exercise 3 (`[Extend]`)** audits how log-linear CaBER regression degrades when the upper fitting cutoff $t_{\mathrm{max}}$ extends past the elasto-capillary regime into finite-extensibility pinch-off and micrometer optical noise.
"""
    ),
    setup_cell(["from engrheo import datasets, extensional as ex"]),
    md(
        r"""
## Exercise 1 — [Verify] Viscocapillary Newtonian Breakup and Exact Trouton Recovery

### Engineering & Mathematical Strategy

In a free-surface Newtonian liquid bridge of initial mid-plane diameter $D_0$, dynamic shear viscosity $\eta$, and surface tension $\sigma$ (with negligible inertia and gravity), radial capillary squeezing $2\sigma / D(t)$ balances axial viscous tensile stress $3\eta\dot\varepsilon$ across a self-similar hourglass neck. Papageorgiou's (1995) Stokes similarity solution (McKinley & Tripathi 2000) predicts linear mid-plane diameter decay:

$$D(t) = D_0 - C_{\mathrm{Newt}}\frac{\sigma}{\eta}t, \qquad C_{\mathrm{Newt}} = 0.1418, \qquad X_{\mathrm{Newt}} = 0.7127, \qquad t_c = \frac{D_0\ \eta}{C_{\mathrm{Newt}}\ \sigma}$$

Checking SI units explicitly confirms $[D_0\ \eta / \sigma] = (\mathrm{m})(\mathrm{Pa\cdot s}) / (\mathrm{N\cdot m^{-1}}) = \mathrm{s}$. For glycerol with $D_0 = 3.0 \times 10^{-3}\ \mathrm{m}$, $\eta = 1.0\ \mathrm{Pa\cdot s}$, and $\sigma = 0.063\ \mathrm{N\cdot m^{-1}}$, pocket-calculator evaluation gives $t_c = (3.0 \times 10^{-3} \times 1.0) / (0.1418 \times 0.063) = 0.3358\ \mathrm{s} = 335.8\ \mathrm{ms}$.

Because second-order central finite differences recover the exact slope $-dD/dt = C_{\mathrm{Newt}}\sigma / \eta$ at every grid point of a linear trajectory, evaluating `ex.apparent_extensional_viscosity(..., regime="newtonian")` over $0 \le t \le 0.92\ t_c$ must yield

$$\frac{\eta_{E,\mathrm{app}}}{\eta} = \frac{(2X_{\mathrm{Newt}} - 1)\sigma}{\eta (-dD/dt)} = \frac{2 \times 0.7127 - 1}{0.1418} = \frac{0.4254}{0.1418} = 3.000000$$

establishing exact uniaxial Trouton recovery to machine precision.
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
### Engineering Interpretation

1. **Exact uniaxial Trouton calibration:** Because $2 \times 0.7127 - 1 = 0.4254 = 3 \times 0.1418$ identically, `tr_gly` equals $3.000000$ across all $80$ time steps (`rtol=1e-12`). Testing a Newtonian glycerol or silicone-oil calibration standard on CaBER verifies micrometer calibration, axial plate alignment, and surface-tension input before testing polymer formulations.
2. **Why a watery PEO ink rivals pure glycerol in filament survival:** Pure glycerol starts at $D_0 = 3.00\ \mathrm{mm}$ with high shear viscosity $\eta = 1.0\ \mathrm{Pa\cdot s}$ and breaks at $t_c = 335.8\ \mathrm{ms}$. Had our aqueous ink [with $\eta_0 = 4.0\ \mathrm{mPa\cdot s}$, initial post-step diameter $D_0 = 0.35\ \mathrm{mm}$, and $\sigma = 0.062\ \mathrm{N\cdot m^{-1}}$] been Newtonian, it would have pinched off in $t_c = (0.35 \times 10^{-3} \times 0.004) / (0.1418 \times 0.062) = 0.16\ \mathrm{ms}$. Instead, stretched PEO chains build $> 100 - 400\ \mathrm{Pa\cdot s}$ of extensional resistance, prolonging survival by more than three orders of magnitude to $202.0\ \mathrm{ms}$.

---

## Exercise 2 — [Diagnose] Inkjet Drop Detachment and the Intrinsic Deborah Number

### Engineering & Mathematical Strategy

At a microfluidic inkjet nozzle of radius $R_0 = 20\ \mu\mathrm{m} = 2.0 \times 10^{-5}\ \mathrm{m}$ ejecting ink of density $\rho = 1000\ \mathrm{kg\cdot m^{-3}}$, surface tension $\sigma = 0.062\ \mathrm{N\cdot m^{-1}}$, and zero-shear viscosity $\eta_0 = 4.0 \times 10^{-3}\ \mathrm{Pa\cdot s}$, balancing fluid inertia $\sim \rho (R_0 / t_{\mathrm{cap}})^2$ against capillary pressure $\sim \sigma / R_0$ defines the Rayleigh capillary clock $t_{\mathrm{cap}}$, Ohnesorge number $Oh$, and intrinsic Deborah number $De_0$ (McKinley & Tripathi 2000; Anna & McKinley 2001):

$$t_{\mathrm{cap}} = \sqrt{\frac{\rho R_0^3}{\sigma}}, \qquad Oh = \frac{\eta_0}{\sqrt{\rho\sigma R_0}}, \qquad De_0 = \frac{\lambda_E}{t_{\mathrm{cap}}} = \frac{\lambda_E}{\sqrt{\rho R_0^3 / \sigma}}$$

Note the $R_0^{3/2}$ scale compression: shrinking from a $R_0 = 2\ \mathrm{mm}$ benchtop CaBER plate down to a $R_0 = 20\ \mu\mathrm{m}$ nozzle [$100\times$ smaller radius] compresses $t_{\mathrm{cap}}$ by $100^{3/2} = 1000\times$, down to $\approx 11.4\ \mu\mathrm{s}$. When $Oh \sim 0.1 < 1$ and $De_0 < 0.5$, capillary waves break the tail into fine satellite mist; when $De_0 \sim 1 - 5$, mild elastic stretching lets surface tension retract the tail cleanly into the main drop; when $De_0 \gg 10$, the elasto-capillary decay time $3\lambda_E$ vastly exceeds the $100\ \mu\mathrm{s}$ firing interval of a $10\ \mathrm{kHz}$ printhead.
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
### Engineering Interpretation

1. **Microfluidic Deborah amplification:** At $R_0 = 20\ \mu\mathrm{m}$, $Oh = 0.114$ and $t_{\mathrm{cap}} = 11.36\ \mu\mathrm{s}$. Consequently, the $\lambda_E = 12.0\ \mathrm{ms}$ formulation operates at $De_0 = 1056.4$ inside the nozzle: its elasto-capillary e-folding time $3\lambda_E = 36\ \mathrm{ms}$ spans $360$ consecutive drop-firing cycles at $10\ \mathrm{kHz}$, causing severe ligament tethering and beads-on-a-string jetting failure.
2. **Formulating inside the printable window:** Hitting $De_0 \in [1, 5]$ requires $\lambda_E \in [15, 50]\ \mu\mathrm{s}$ [giving $De_0 = 1.32$ to $4.40$]. Because dilute polymer relaxation times scale strongly with molar mass [roughly $\lambda_E \propto M_w^{1.5 - 1.8}$], formulators replace high-molar-mass $10^6\ \mathrm{g\cdot mol^{-1}}$ PEO with lower-molar-mass $5 \times 10^4 - 10^5\ \mathrm{g\cdot mol^{-1}}$ chains to suppress satellite misting while detaching cleanly within one firing period.

---

## Exercise 3 — [Extend] Window-Cutoff Sensitivity of CaBER $\lambda_E$ Extraction

### Engineering & Mathematical Strategy

Log-linear regression $\ln D(t) = \ln D_1 - t / (3\lambda_E)$ holds strictly while initial plate-halt ringing has damped out [for $t \ge t_{\min} = 20\ \mathrm{ms}$] and chains remain below finite contour extensibility well above the micrometer sensor noise floor [for $t \le 150\ \mathrm{ms}$]. Fixing $t_{\min} = 20\ \mathrm{ms}$, filtering positive diameters $D > 0$, and sweeping $t_{\mathrm{max}}$ across $35$ cutoffs in $[70, 240]\ \mathrm{ms}$, we track $\lambda_E(t_{\mathrm{max}})$ and log-space $R^2$ via `ex.fit_elastocapillary` and compare normalized thinning $D(t)/D_0$ against a matched-$D_0$ Newtonian decay curve.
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

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

# Panel (a): Normalized linear vs exponential thinning
pos = D_peo > 0.0
ax1.axvspan(20.0, 150.0, color=COLORS["ice"], alpha=0.65, label="Clean EC window")
ax1.semilogy(
    t_peo[pos] * 1e3,
    D_peo[pos] / D_peo[0],
    "o",
    color=COLORS["cobalt"],
    mfc="none",
    ms=3.4,
    label="PEO CaBER (synthetic)",
)
ax1.semilogy(
    t_comp[D_newt_comp > 0] * 1e3,
    D_newt_comp[D_newt_comp > 0] / D_peo[0],
    "--",
    color=COLORS["crimson"],
    lw=1.6,
    label=r"Newtonian (0.25 Pa$\cdot$s)",
)
ax1.set(
    xlabel="Time $t$ (ms)",
    ylabel=r"Normalized diameter $D(t) / D_0$ ($-$)",
    xlim=(0.0, 335.0),
    ylim=(2e-4, 1.8),
)
ax1.legend(loc="upper right", fontsize=6.9)
panel_label(ax1, "(a)", "Linear vs. exponential thinning")

# Panel (b): Extracted lambda_E sensitivity to upper window cutoff t_max
ax2.axvspan(70.0, 155.0, color=COLORS["ice"], alpha=0.65, label=r"EC plateau ($R^2 \geq 0.996$)")
ax2.plot(t_max_grid_ms, lam_sweep_ms, "o-", color=COLORS["indigo"], mfc="none", ms=3.8, label=r"Fitted $\lambda_E(t_{\max})$")
ax2.axhline(12.0, color=COLORS["crimson"], ls="--", lw=1.2, label="True 12.0 ms")
ax2.set(
    xlabel=r"Upper fitting cutoff $t_{\max}$ (ms)",
    ylabel=r"Extracted relaxation time $\lambda_E$ (ms)",
    xlim=(66.0, 255.0),
    ylim=(11.2, 13.05),
)
ax2.legend(loc="upper right", fontsize=6.9)
panel_label(ax2, "(b)", "Window-cutoff sensitivity")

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
### Engineering Interpretation

1. **Invariance inside the valid elasto-capillary plateau:** Across all $17$ upper cutoffs $t_{\mathrm{max}} \in [70, 150]\ \mathrm{ms}$, extracted $\lambda_E$ stays tightly clustered within a total spread of only $0.307\ \mathrm{ms}$ around the $12.00\ \mathrm{ms}$ ground truth while maintaining $R^2 \ge 0.9969$. That insensitivity to endpoint choice confirms genuine single-mode elasto-capillary self-similarity across more than a decade of diameter decay.
2. **Corruption beyond finite-extensibility breakup:** Pushing $t_{\mathrm{max}}$ out to $240\ \mathrm{ms}$ folds in both accelerated finite-extensibility terminal pinch-off [between $160$ and $202\ \mathrm{ms}$] and sub-micrometer positive optical noise glitches after breakup, inflating unexplained log-variance $1 - R^2$ by $13.0\times$ [down to $R^2 = 0.9591$] and biasing $\lambda_E$ downward to $11.523\ \mathrm{ms}$.

### How to Read the Solution Figure (`Figure S14.1`)

- **Panel (a) — Semilog Trajectory Contrast:** Anchored at $D(0) / D_0 = 1$, even a $60\times$ more viscous Newtonian comparison liquid [with $\eta = 0.25\ \mathrm{Pa\cdot s}$, dashed crimson curve] curves concave-downward on semilog axes into a vertical finite-time breakup asymptote near $10.0\ \mathrm{ms}$. By contrast, the dilute PEO ink (open cobalt circles) locks onto a straight exponential decay line across the shaded pale-ice window [$20 - 150\ \mathrm{ms}$] down to $D / D_0 \sim 1.5 \times 10^{-2}$ before breaking into micrometer optical floor scatter beyond $160\ \mathrm{ms}$.
- **Panel (b) — Window-Audit Diagnostic:** Open indigo circles stay centered on the dashed crimson $12.0\ \mathrm{ms}$ reference throughout the shaded plateau [$70 - 155\ \mathrm{ms}$], then drift and kink downward past $160\ \mathrm{ms}$ as non-exponential breakup and post-breakup noise spikes enter the `D > 0` mask. In automated laboratory batch-release pipelines, combining a physical minimum diameter floor [typically $D \ge 5 - 10\ \mu\mathrm{m}$, safely above micrometer sensor noise] with an $R^2 \ge 0.995$ quality gate prevents terminal-breakup bias automatically.
"""
    ),
]
