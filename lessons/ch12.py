"""Chapter 12: Polymer Melts and Solutions — Molar-Mass Scaling and Melt Flow Index Limits."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(12)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Every macroscopic viscoelastic curve measured on a polymer melt reflects three molecular variables controlled inside the polymerization reactor: **average chain length** quantified by weight-average molar mass $M_w$, **topological entanglement density** quantified by entanglement molar mass $M_e$ set by backbone flexibility and packing, and **molar-mass distribution breadth** quantified by polydispersity $M_w / M_n$ and long-chain branching. Above a critical entanglement threshold $M_c \approx 2 - 3\ M_e$, zero-shear viscosity climbs steeply as $\eta_0 \propto M_w^{3.4}$: a seemingly minor $20\%$ reactor drift in $M_w$ boosts $\eta_0$ by nearly $90\%$, altering extruder screw torque, die head pressure, and melt fracture onset.

On resin certificates of analysis, however, suppliers rarely report full $\eta(\dot\gamma)$ or $G'(\omega), G''(\omega)$ curves. Instead, procurement and plant specifications rely overwhelmingly on a single quality-control number: the **Melt Flow Index (MFI, or Melt Flow Rate MFR)** standardized under **ISO 1133** and **ASTM D1238**—the mass of polymer in grams pushed through a short capillary die in $10\ \mathrm{min}$ under a fixed deadweight load such as $2.16\ \mathrm{kg}$ at $190\ ^{\circ}\mathrm{C}$ for polyethylene. Because MFI samples only *one low-stress operating point* on the flow curve without entrance-pressure or shear-thinning corrections, a narrow-distribution injection-molding resin and a broad-distribution blown-film resin can exhibit the **exact same MFI** while differing several-fold in extrusion viscosity at $\dot\gamma \sim 500 - 1000\ \mathrm{s}^{-1}$.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate the piecewise Rouse scaling $\eta_0 \propto M_w^{1.0}$ and entangled reptation / contour-length-fluctuation scaling $\eta_0 \propto M_w^{3.4}$, relate rubbery plateau modulus $G_N^0$ to entanglement molar mass $M_e$ under both the **Ferry** formula $\rho R T / G_N^0$ and the **Doi-Edwards** formula $\frac{4}{5}\rho R T / G_N^0$, and derive nominal wall stress and apparent shear rate inside an ISO 1133 / ASTM D1238 melt indexer.
- **Algorithmic & Practical:** Fit the critical molar mass $M_c$ and entangled scaling exponent in log-log space in NumPy/SciPy, estimate $G_N^0$ at minimum loss tangent $\tan\delta$ from high-temperature SAOS data, and construct matched-MFI Carreau flow curves to quantify high-rate processing divergence between narrow-MWD and broad-MWD grades.
- **Verification:** Verify your from-scratch ISO 1133 / ASTM D1238 die-mechanics calculator to machine precision against `engrheo.polymers.mfi_conditions`, confirm the exact $4/5$ Doi-Edwards-to-Ferry ratio in `engrheo.polymers.entanglement_molar_mass`, and recover the generating $M_c$ and reptation exponent on `polyethylene_eta0_vs_mw.csv`."""
    ),
    md(
        r"""## 2. Physical Principles & Governing Equations

### 2.1 Zero-Shear Viscosity from Unentangled Rouse Chains to Entangled Tubes

For linear flexible homopolymers of weight-average molar mass $M_w$ at fixed temperature above $T_g$ or $T_m$, monomeric friction accumulates linearly along short chains until chains exceed a critical molar mass $M_c$ where topological tube constraints restrict lateral motion (Doi & Edwards 1986; Ferry 1980):

$$
\eta_0(M_w) = \begin{cases}
\eta_c \left(\dfrac{M_w}{M_c}\right), & M_w < M_c \quad \text{(unentangled Rouse regime, slope } 1.0\text{)}, \\[8pt]
\eta_c \left(\dfrac{M_w}{M_c}\right)^{a}, & M_w \ge M_c \quad \text{(entangled regime, } a \approx 3.4\text{)}.
\end{cases} \tag{12.1}
$$

Pure reptation along a fixed primitive tube predicts $\eta_0 \propto M_w^3$; contour-length fluctuations of chain ends and constraint release raise the observed exponent across commercial molar masses to $a \approx 3.4 \pm 0.1$.

### 2.2 Rubbery Plateau Modulus $G_N^0$ and Entanglement Molar Mass $M_e$

In the intermediate SAOS frequency window between terminal reptation where $\omega\tau_d \ll 1$ and local Rouse segment relaxation where $\omega\tau_e \gg 1$, entangled strands act as a temporary rubber network with rubbery plateau modulus $G_N^0$. Two textbook conventions exist in the polymer literature for converting $G_N^0$, melt mass density $\rho$, universal gas constant $R$, and absolute temperature $T$ into entanglement molar mass $M_e$:

$$
M_{e,\mathrm{Ferry}} = \frac{\rho R T}{G_N^0} \quad \text{(Ferry 1980)}, \qquad M_{e,\mathrm{DE}} = \frac{4}{5}\frac{\rho R T}{G_N^0} \quad \text{(Doi-Edwards 1986; Fetters et al. 1994)}. \tag{12.2}
$$

The factor $4/5$ in the Doi-Edwards tube model accounts for the $1/5$ stress relaxation that occurs rapidly by longitudinal Rouse equilibration along the tube axis immediately after a step strain. When comparing tabulated $M_e$ values across handbooks or molecular tube solvers, always verify which convention was adopted; `engrheo.polymers.entanglement_molar_mass` supports both `convention="ferry"` and `convention="doi_edwards"`. For polydisperse commercial melts lacking a flat plateau, a practical engineering estimate evaluates $G_N^0 \approx G'(\omega_{\min\delta})$ at the frequency where $\tan\delta = G'' / G'$ attains its local minimum, recognizing an inherent $15 - 25\%$ estimation uncertainty. Empirically, $M_c \approx 2 - 3\ M_e$.

### 2.3 ISO 1133 / ASTM D1238 Melt Flow Index Mechanics

An extrusion plastometer drives molten polymer of melt density $\rho_{\mathrm{melt}}$ from a heated barrel of bore radius $R_b = 9.550\ \mathrm{mm} / 2$ through a short tungsten-carbide capillary die of radius $R_d = 2.095\ \mathrm{mm} / 2$ and length $L_d = 8.000\ \mathrm{mm}$, giving aspect ratio $L_d / D_d = 3.82$, under a deadweight mass $M_{\mathrm{load}}$ (for example $2.16\ \mathrm{kg}$ or $21.6\ \mathrm{kg}$ load). Neglecting barrel friction and entrance pressure losses, the nominal piston pressure $\Delta P = M_{\mathrm{load}}\ g / (\pi R_b^2)$ produces nominal die-wall shear stress $\tau_w$, volumetric flow rate $Q$ from extrudate mass $\mathrm{MFI}$ collected per $t_0 = 600\ \mathrm{s}$, and Newtonian apparent wall shear rate $\dot\gamma_{\mathrm{app}}$:

$$
\tau_w = \frac{M_{\mathrm{load}}\ g}{\pi R_b^2}\ \frac{R_d}{2 L_d}, \qquad Q = \frac{\mathrm{MFI} \times 10^{-3}}{\rho_{\mathrm{melt}}\ t_0}, \qquad \dot\gamma_{\mathrm{app}} = \frac{4 Q}{\pi R_d^3}, \qquad \eta_{\mathrm{app}} = \frac{\tau_w}{\dot\gamma_{\mathrm{app}}}. \tag{12.3}
$$

Because $L_d / D_d = 3.82$ is very short, Bagley entrance pressure drops (often $20 - 50\%$ of $\Delta P$ in elastic melts) and Weissenberg-Rabinowitsch wall-rate corrections are both omitted by standard test design: MFI is strictly a **single-point index**, never a true constitutive viscosity.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Standard / Typical Value |
| :--- | :--- | :--- | :--- |
| $M_w,\ M_c,\ M_e$ | Weight-average, critical, and entanglement molar masses | $\mathrm{kg/mol}$ or $\mathrm{g/mol}$ | $M_e \approx 1 - 18\ \mathrm{kg/mol}$ |
| $\eta_0,\ \eta_c$ | Zero-shear viscosity and viscosity at $M_w = M_c$ | $\mathrm{Pa\cdot s}$ | $10^{-1} - 10^7\ \mathrm{Pa\cdot s}$ |
| $G_N^0$ | Rubbery plateau shear modulus | $\mathrm{Pa}$ | $10^5 - 3\times 10^6\ \mathrm{Pa}$ |
| $\rho,\ \rho_{\mathrm{melt}}$ | Polymer melt mass density at test temperature $T$ | $\mathrm{kg/m^3}$ | PE at $190\ ^{\circ}\mathrm{C}$: $\approx 740 - 765\ \mathrm{kg/m^3}$ |
| $\mathrm{MFI}$ | Melt Flow Index (mass extruded in $600\ \mathrm{s}$ interval) | $\mathrm{g / (10\ min)}$ | $0.1 - 50\ \mathrm{g / (10\ min)}$ |
| $R_b,\ R_d,\ L_d$ | ISO 1133 barrel radius, die radius, and die length | $\mathrm{m}$ | $4.775,\ 1.0475,\ 8.000\ \mathrm{mm}$ |
| $\tau_w,\ \dot\gamma_{\mathrm{app}},\ \eta_{\mathrm{app}}$ | Nominal MFI wall stress, apparent shear rate, and apparent viscosity | $\mathrm{Pa}$, $\mathrm{s}^{-1}$, $\mathrm{Pa\cdot s}$ | $\tau_w = 19.4\ \mathrm{kPa}$ at $2.16\ \mathrm{kg}$ |"""
    ),
    md(
        r"""## 3. Inside the Algorithm

Below we implement Eq. 12.3 and the log-residual piecewise power-law regression of Eq. 12.1 directly in NumPy and SciPy, verifying both against `engrheo.polymers`:
1. **ISO 1133 / ASTM D1238 Geometry Verification:** Notice from Eq. 12.3 that $\tau_w$ depends **only on the applied load** $M_{\mathrm{load}}$ **and fixed instrument dimensions**—at $2.16\ \mathrm{kg}$ load, every resin tested in an MFI barrel experiences $\tau_w = 19.41\ \mathrm{kPa}$ regardless of its MFI, while $\dot\gamma_{\mathrm{app}}$ scales linearly with $\mathrm{MFI} / \rho_{\mathrm{melt}}$.
2. **Log-Space Piecewise Molar-Mass Fit:** Because $\eta_0$ spans nearly eight orders of magnitude across $M_w \in [0.8, 400]\ \mathrm{kg/mol}$, parameter estimation minimizes residuals in $\log_{10}\eta_0$ parameterized by $\log_{10} M_c$, $\log_{10}\eta_c$, and $a$ so oligomeric Rouse waxes and high-$M_w$ pipe grades receive equal relative weight.

> **Numerical & Experimental Watch-Outs:**
> - **Melt Density vs. Solid Pellet Density in MFI Conversions:** Solid HDPE pellets at $23\ ^{\circ}\mathrm{C}$ have density $\approx 950\ \mathrm{kg/m^3}$, whereas molten polyethylene at $190\ ^{\circ}\mathrm{C}$ expands to $\rho_{\mathrm{melt}} \approx 740 - 760\ \mathrm{kg/m^3}$. Substituting solid room-temperature density into Eq. 12.3 underestimates $Q$ and $\dot\gamma_{\mathrm{app}}$ by $> 20\%$; for automatic volume-displacement MVR instruments, $\mathrm{MFI} = \rho_{\mathrm{melt}}\ \mathrm{MVR}$.
> - **Thermal Degradation & Hydrolysis During Melt Indexing:** Polyesters (PET, PLA, polycarbonate) and polyamides hydrolyze rapidly above $240\ ^{\circ}\mathrm{C}$ if pellets retain $> 50 - 200\ \mathrm{ppm}$ moisture; because $\eta_0 \propto M_w^{3.4}$, just a $10\%$ chain-scission drop in $M_w$ inflates measured MFI by $> 40\%$.
> - **Ferry vs. Doi-Edwards** $4/5$ **Prefactor:** Mixing Ferry's $M_e = \rho R T / G_N^0$ with Doi-Edwards tube formulas for reptation number $Z = M_w / M_e$ introduces a systematic $25\%$ offset in entanglement count per chain."""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, models, polymers"]),
    code(
        r"""def mfi_conditions_hand(mfi_g_10min: float, load_kg: float, rho_melt: float) -> dict:
    g_std = 9.80665
    R_barrel = 9.550e-3 / 2.0
    R_die = 2.095e-3 / 2.0
    L_die = 8.000e-3
    p_piston = load_kg * g_std / (np.pi * R_barrel**2)
    tau_w = p_piston * R_die / (2.0 * L_die)
    Q_m3_s = (mfi_g_10min * 1.0e-3) / (rho_melt * 600.0)
    rate_app = 4.0 * Q_m3_s / (np.pi * R_die**3)
    return {"tau_w": tau_w, "rate_apparent": rate_app, "eta_apparent": tau_w / rate_app}


for mfi_val in (0.3, 2.0, 20.0):
    h_cond = mfi_conditions_hand(mfi_val, 2.16, 740.0)
    l_cond = polymers.mfi_conditions(mfi_val, 2.16, 740.0)
    for k in ("tau_w", "rate_apparent", "eta_apparent"):
        assert np.isclose(h_cond[k], l_cond[k], rtol=1e-13)
    print(
        f"MFI = {mfi_val:4.1f} g/10 min (2.16 kg, 190 degC): tau_w = {l_cond['tau_w']/1e3:.2f} kPa, "
        f"rate_app = {l_cond['rate_apparent']:6.2f} 1/s, eta_app = {l_cond['eta_apparent']:7.0f} Pa s"
    )

# Verify exact 4/5 Doi-Edwards vs Ferry entanglement molar-mass convention
me_ferry_ref = polymers.entanglement_molar_mass(2.0e5, 950.0, 493.15, convention="ferry")
me_de_ref = polymers.entanglement_molar_mass(2.0e5, 950.0, 493.15, convention="doi_edwards")
assert np.isclose(me_de_ref / me_ferry_ref, 0.8, rtol=1e-14)
print(f"Entanglement convention check (G_N0 = 0.20 MPa): Ferry = {me_ferry_ref:.2f} kg/mol, Doi-Edwards = {me_de_ref:.2f} kg/mol")"""
    ),
    md(
        r"""## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Rouse-to-Entangled Crossover & Plateau Modulus Estimation

We first calibrate Eq. 12.1 on `polyethylene_eta0_vs_mw.csv`, a **Tier 2 — Synthetic Teaching Dataset** modeled after monodisperse linear polyethylene fractions at $190\ ^{\circ}\mathrm{C}$ spanning $M_w = 0.8\ \mathrm{kg/mol}$ to $400\ \mathrm{kg/mol}$ (generated with $M_{c,\mathrm{true}} = 4.0\ \mathrm{kg/mol}$, $\eta_{c,\mathrm{true}} = 0.80\ \mathrm{Pa\cdot s}$, Rouse slope $1.0$, entangled slope $3.4$, and $5\%$ scatter). In parallel, we extract an engineering estimate of the plateau modulus $G_N^0$ from the highest-temperature sweep at $220\ ^{\circ}\mathrm{C} = 493.15\ \mathrm{K}$ with $\rho \approx 950\ \mathrm{kg/m^3}$ of `polystyrene_frequency_sweeps.csv` at minimum $\tan\delta$ and compare $M_e$ under both the Ferry and Doi-Edwards conventions."""
    ),
    code(
        r"""pe_df = pd.read_csv(datasets.path("polyethylene_eta0_vs_mw.csv"), comment="#")
Mw_obs = pe_df["Mw_g_mol"].to_numpy()
eta0_obs = pe_df["eta0_Pa_s"].to_numpy()

fit_mw = optimize.least_squares(
    lambda p: np.log10(polymers.zero_shear_viscosity(Mw_obs, 10.0 ** p[0], 10.0 ** p[1], p[2])) - np.log10(eta0_obs),
    x0=[3.6, 0.0, 3.3],
)
Mc_fit = float(10.0 ** fit_mw.x[0])
etac_fit = float(10.0 ** fit_mw.x[1])
exp_fit = float(fit_mw.x[2])

assert abs(Mc_fit - 4000.0) / 4000.0 < 0.08
assert abs(exp_fit - 3.4) < 0.08

ps_df = pd.read_csv(datasets.path("polystyrene_frequency_sweeps.csv"), comment="#")
ps_220 = ps_df[ps_df["temperature_C"] == 220].sort_values("omega_rad_s")
w_ps = ps_220["omega_rad_s"].to_numpy()
gp_ps = ps_220["G_storage_Pa"].to_numpy()
gpp_ps = ps_220["G_loss_Pa"].to_numpy()
tan_d = gpp_ps / gp_ps
idx_min = int(np.argmin(tan_d))
G_N0_est = float(gp_ps[idx_min])
w_min_td = float(w_ps[idx_min])

Me_ferry = polymers.entanglement_molar_mass(G_N0_est, 950.0, 493.15, convention="ferry")
Me_de = polymers.entanglement_molar_mass(G_N0_est, 950.0, 493.15, convention="doi_edwards")
assert 10.0 < Me_de < Me_ferry < 30.0

print(
    f"PE molar-mass fit : M_c = {Mc_fit/1e3:.2f} kg/mol (truth 4.00), eta_c = {etac_fit:.3f} Pa s (truth 0.800), "
    f"entangled exponent a = {exp_fit:.2f} (truth 3.40)\n"
    f"20% Mw drift above M_c multiplies eta0 by 1.20^{exp_fit:.2f} = {1.20**exp_fit:.2f}x\n"
    f"PS 220 degC min(tan delta) = {tan_d[idx_min]:.3f} at w = {w_min_td:.2f} rad/s -> G_N0 ~ {G_N0_est/1e5:.2f}e5 Pa\n"
    f"Estimated PS M_e  : Ferry = {Me_ferry:.1f} kg/mol, Doi-Edwards (4/5) = {Me_de:.1f} kg/mol"
)

Mw_grid = np.logspace(2.75, 5.75, 300)
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.1)

ax1.loglog(
    Mw_obs, eta0_obs, "o", ms=4.8, mfc="none", mec=COLORS["cobalt"], mew=1.2,
    label="PE 190 degC (synthetic obs.)",
)
ax1.loglog(
    Mw_grid, polymers.zero_shear_viscosity(Mw_grid, Mc_fit, etac_fit, exp_fit),
    "-", color=COLORS["crimson"], lw=1.6,
    label=rf"Piecewise fit ($M_c = {Mc_fit/1e3:.1f}\ \mathrm{{kg/mol}}$)",
)
ax1.axvline(Mc_fit, color=COLORS["muted"], ls=":", lw=1.0)
slope_triangle(ax1, 1.0e3, 0.25, slope=1.0, width_decades=0.42, label="slope 1.0", above=True)
slope_triangle(ax1, 2.5e4, 3.0e2, slope=exp_fit, width_decades=0.45, label=f"slope {exp_fit:.2f}", above=False)
ax1.set_xlabel(r"Weight-average molar mass, $M_w$ (g/mol)")
ax1.set_ylabel(r"Zero-shear viscosity, $\eta_0$ (Pa s)")
ax1.legend(loc="lower right", fontsize=7.4)
panel_label(ax1, "(a)")

ax2.loglog(w_ps, gp_ps, "o-", ms=3.8, mfc="none", color=COLORS["cobalt"], lw=1.3, label=r"$G'(\omega)$ at 220 degC (obs.)")
ax2.loglog(w_ps, gpp_ps, "s--", ms=3.6, mfc="none", color=COLORS["crimson"], lw=1.2, label=r"$G''(\omega)$ at 220 degC (obs.)")
ax2.axhline(G_N0_est, color=COLORS["plum"], ls=":", lw=1.2, label=rf"$G_N^0 \approx {G_N0_est/1e5:.2f}\times 10^5\ \mathrm{{Pa}}$")
ax2.plot(w_min_td, G_N0_est, "D", ms=6.0, color=COLORS["plum"])
ax2.set_xlabel(r"Angular frequency, $\omega$ (rad/s)")
ax2.set_ylabel(r"Dynamic moduli, $G', G''$ (Pa)")
ax2.set_ylim(0.5, 9.0e5)
ax2.legend(loc="lower right", fontsize=7.3)
panel_label(ax2, "(b)")

show_figure(fig, "ch12_mw_scaling_and_plateau")"""
    ),
    md(
        r"""### How to Read Figure 12.1

- **Panel (a) — Abrupt Entanglement Kink** at $M_c \approx 4\ \mathrm{kg/mol}$: Below $M_c$ (vertical dotted line), short polyethylene chains relax via unentangled Rouse modes with unit slope where $\eta_0 \propto M_w^{1.0}$. Above $M_c$, topological tube confinement switches the scaling exponent to $a \approx 3.4$, spanning more than six decades of zero-shear viscosity across commercial resin grades.
- **Panel (b) — Estimating** $G_N^0$ **from Minimum** $\tan\delta$: At $220\ ^{\circ}\mathrm{C}$, the maximum separation between $G'$ (blue circles) and $G''$ (red squares) occurs at the plum diamond where $\omega \approx 100\ \mathrm{rad/s}$, yielding $G_N^0 \approx 2.1 \times 10^5\ \mathrm{Pa}$, which corresponds to $M_{e,\mathrm{Ferry}} \approx 18.6\ \mathrm{kg/mol}$ and $M_{e,\mathrm{DE}} \approx 14.9\ \mathrm{kg/mol}$—consistent with published polystyrene entanglement benchmarks of $13 - 18\ \mathrm{kg/mol}$.

### 4.2 Why Single-Point MFI Fails to Distinguish Narrow-MWD and Broad-MWD Resins

Consider two polyethylene grades certified with the **identical Melt Flow Index** $I_{2.16} = 2.0\ \mathrm{g / (10\ min)}$ at $190\ ^{\circ}\mathrm{C}$ and melt density $\rho_{\mathrm{melt}} = 740\ \mathrm{kg/m^3}$:
- **Grade A (Narrow MWD, metallocene injection/rotomolding resin):** late shear-thinning onset with $\lambda_A = 0.05\ \mathrm{s}$ and moderate power-law slope $n_A = 0.55$.
- **Grade B (Broad MWD, bimodal film / blow-molding resin):** long high-$M_w$ relaxation tail with $\lambda_B = 2.0\ \mathrm{s}$ giving high zero-shear sag resistance alongside strong shear thinning $n_B = 0.30$ for low extruder torque.

Below we match both Carreau flow curves to the exact ISO 1133 operating point $(\dot\gamma_{\mathrm{app}}, \eta_{\mathrm{app}})$ at $2.16\ \mathrm{kg}$ load and compare their high-rate extrusion viscosities and High-Load Melt Flow Index $I_{21.6}$ under a $21.6\ \mathrm{kg}$ load."""
    ),
    code(
        r"""cond_216 = polymers.mfi_conditions(2.0, 2.16, 740.0)
rate_mfi = cond_216["rate_apparent"]
eta_mfi = cond_216["eta_apparent"]
tau_216 = cond_216["tau_w"]
tau_2160 = polymers.mfi_conditions(2.0, 21.6, 740.0)["tau_w"]  # 10x load -> 10x wall stress

grades = {
    "Narrow-MWD grade (n=0.55, lam=0.05 s)": (0.55, 0.05, COLORS["cobalt"], "-"),
    "Broad-MWD film grade (n=0.30, lam=2.0 s)": (0.30, 2.00, COLORS["crimson"], "--"),
}

rate_axis = np.logspace(-2.2, 3.6, 300)
R_die = polymers.MFI_DIE_RADIUS
rho_pe = 740.0

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.1)
grade_metrics = {}

for label, (n_val, lam_val, col, ls) in grades.items():
    eta0_g = eta_mfi / float(models.viscosity("carreau", rate_mfi, 1.0, 0.0, lam_val, n_val))
    eta_curve = models.viscosity("carreau", rate_axis, eta0_g, 0.0, lam_val, n_val)
    tau_curve = models.stress("carreau", rate_axis, eta0_g, 0.0, lam_val, n_val)

    eta_extr = float(models.viscosity("carreau", 1000.0, eta0_g, 0.0, lam_val, n_val))
    rate_hlmi = float(models.rate_from_stress("carreau", tau_2160, eta0_g, 0.0, lam_val, n_val))
    Q_hlmi = 0.25 * np.pi * (R_die**3) * rate_hlmi
    hlmi_g_10min = Q_hlmi * rho_pe * 600.0 * 1.0e3
    frr = hlmi_g_10min / 2.0
    grade_metrics[label] = (eta0_g, eta_extr, hlmi_g_10min, frr)

    ax1.loglog(rate_axis, eta_curve, ls=ls, color=col, lw=1.7, label=label)
    ax2.loglog(rate_axis, tau_curve / 1e3, ls=ls, color=col, lw=1.7, label=label)

    # Verify exact match at the 2.16 kg MFI test point
    assert np.isclose(models.viscosity("carreau", rate_mfi, eta0_g, 0.0, lam_val, n_val), eta_mfi, rtol=1e-12)

for lbl, (e0, e1000, hlmi, frr) in grade_metrics.items():
    print(f"{lbl:<42}: eta0 = {e0:8.0f} Pa s, eta(1000 1/s) = {e1000:6.1f} Pa s, HLMI_21.6 = {hlmi:6.1f} g/10 min (FRR = {frr:5.1f})")

narrow_vals = list(grade_metrics.values())[0]
broad_vals = list(grade_metrics.values())[1]
assert broad_vals[0] > 4.0 * narrow_vals[0]      # broad grade has > 4x higher zero-shear sag viscosity
assert broad_vals[1] < 0.45 * narrow_vals[1]     # yet < 0.45x lower extrusion viscosity at 1000 1/s
assert broad_vals[3] > 2.5 * narrow_vals[3]      # two-load FRR clearly separates the two grades

ax1.axvspan(200.0, 2000.0, color=COLORS["peach"], alpha=0.75, label="Extrusion die window")
ax1.plot(rate_mfi, eta_mfi, "o", ms=6.5, mfc="none", mec=COLORS["ink"], mew=1.5, label="Shared 2.16 kg MFI point")
ax1.axvline(rate_mfi, color=COLORS["muted"], ls=":", lw=1.0)
ax1.set_xlabel(r"Apparent or true shear rate, $\dot\gamma$ (1/s)")
ax1.set_ylabel(r"Shear viscosity, $\eta(\dot\gamma)$ (Pa s)")
ax1.set_ylim(30.0, 5.5e4)
ax1.legend(loc="lower left", fontsize=6.9)
panel_label(ax1, "(a)")

ax2.axhline(tau_216 / 1e3, color=COLORS["muted"], ls=":", lw=1.1, label="2.16 kg MFI stress (19.4 kPa)")
ax2.axhline(tau_2160 / 1e3, color=COLORS["plum"], ls="-.", lw=1.2, label="21.6 kg HLMI stress (194 kPa)")
ax2.plot(rate_mfi, tau_216 / 1e3, "o", ms=6.5, mfc="none", mec=COLORS["ink"], mew=1.5)
ax2.set_xlabel(r"Shear rate, $\dot\gamma$ (1/s)")
ax2.set_ylabel(r"Shear stress, $\tau(\dot\gamma)$ (kPa)")
ax2.set_ylim(4.0e-3, 3.0e3)
ax2.legend(loc="lower right", fontsize=6.8)
panel_label(ax2, "(b)")

show_figure(fig, "ch12_mfi_blindspot")"""
    ),
    md(
        r"""### How to Read Figure 12.2

- **Panel (a) — The Single-Point MFI Blind Spot:** Both polyethylene grades pass directly through the open black circle at $\dot\gamma_{\mathrm{app}} = 4.99\ \mathrm{s}^{-1}$ and $\eta_{\mathrm{app}} = 3880\ \mathrm{Pa\cdot s}$, so both carry an identical certificate-of-analysis $I_{2.16} = 2.0\ \mathrm{g/(10\ min)}$. Yet to the left of that crossing as $\dot\gamma \to 0$ (governing parison sag and bubble stability), the broad-MWD film resin is **nearly five times more viscous**, whereas inside the peach extrusion window from $\dot\gamma \sim 200$ to $2000\ \mathrm{s}^{-1}$ it is **seven times less viscous**, giving $95\ \mathrm{Pa\cdot s}$ versus $676\ \mathrm{Pa\cdot s}$ at $1000\ \mathrm{s}^{-1}$, than the narrow-MWD grade. Substituting one grade for the other solely on matching MFI causes either severe die over-pressure or parison collapse.
- **Panel (b) — Resolving MWD Breadth via Two-Load Flow Rate Ratio (FRR):** At the $2.16\ \mathrm{kg}$ wall stress of $19.4\ \mathrm{kPa}$ (dotted line), the two stress curves intersect. Raising the deadweight load tenfold to $21.6\ \mathrm{kg}$ at $194\ \mathrm{kPa}$ (plum dash-dotted line) shifts the broad-MWD resin deep into its $n = 0.30$ power-law branch, raising its idealized two-load Flow Rate Ratio $\mathrm{FRR} = I_{21.6} / I_{2.16}$ dramatically compared with $\approx 21$ for the narrow-MWD grade.

---

## 5. Conceptual Exploration & Self-Check Questions

<details>
<summary><b>Self-Check Question 1:</b> Why is the critical molar mass for viscosity scaling, $M_c \approx 2 - 3\ M_e$, systematically larger than the entanglement molar mass $M_e$ deduced from the rubbery plateau modulus $G_N^0$?</summary>

A single entanglement contact along a chain where $M_w \approx M_e$ (about $Z \approx 1$ tube segment) is sufficient for an instantaneous high-frequency network strand to store elastic energy of order $k_{\mathrm{B}}T$ when neighboring chains surround it, contributing to $G_N^0$. However, for topological tube confinement to dominate *steady terminal flow* where $\eta_0 \propto M_w^{3.4}$, a chain needs roughly two to three entanglements per chain (at least $Z \gtrsim 2 - 3$ segments) so chain-end contour-length fluctuations do not release the entire tube instantaneously.
</details>

<details>
<summary><b>Self-Check Question 2:</b> If two batches of the *same* narrow-MWD linear polymer family (identical polydispersity and architecture) show $I_{\mathrm{batch\ 2}} = 2.8\ \mathrm{g/(10\ min)}$ versus $I_{\mathrm{batch\ 1}} = 2.0\ \mathrm{g/(10\ min)}$ in the Newtonian plateau regime, did $M_w$ increase or decrease, and by roughly what percentage?</summary>

Higher MFI at fixed wall stress $\tau_w$ means lower viscosity: $\eta_0$ dropped by a factor of $2.0 / 2.8 = 0.714$. Because $\eta_0 \propto M_w^{3.4}$ above $M_c$, $M_{w,2} / M_{w,1} \approx (0.714)^{1/3.4} \approx 0.906$—only a **9.4 percent decrease in weight-average molar mass**. Within a *single fixed MWD architecture*, MFI is actually a sensitive amplified detector of small reactor $M_w$ shifts; its blind spot occurs when comparing *different MWD breadths or branching architectures*.
</details>

---

## 6. Exercises

1. **[Verify] Power-Law Extrapolation Uncertainty & Ferry vs. Doi-Edwards Tube Count** $Z$: Using the fitted polyethylene parameters $(M_c, \eta_c, a)$ from `polyethylene_eta0_vs_mw.csv`, predict $\eta_0$ for a pipe-grade resin at $M_w = 150\ \mathrm{kg/mol}$ and quantify the multiplicative uncertainty factor when the exponent $a$ varies by $\pm 0.10$. In addition, for a polystyrene melt of $M_w = 250\ \mathrm{kg/mol}$ and $G_N^0 = 2.0 \times 10^5\ \mathrm{Pa}$ at $190\ ^{\circ}\mathrm{C}$ with $\rho = 965\ \mathrm{kg/m^3}$, compute the number of entanglements per chain $Z = M_w / M_e$ under both Ferry and Doi-Edwards conventions and verify $Z_{\mathrm{DE}} / Z_{\mathrm{Ferry}} = 5/4$.
2. **[Diagnose] Trading Melt Temperature Against Molar-Mass Drift in Extrusion:** Linear low-density polyethylene has a flow activation energy $E_a = 30\ \mathrm{kJ/mol}$ around $T_1 = 190\ ^{\circ}\mathrm{C}$ (or $463.15\ \mathrm{K}$ absolute). If an extruder operator raises melt temperature by $+20\ \mathrm{K}$ to $210\ ^{\circ}\mathrm{C}$, by what factor does $\eta_0$ fall via `tts.arrhenius`, and what maximum fractional increase in $M_w$ can that $+20\ \mathrm{K}$ window compensate before zero-shear viscosity exceeds its original $190\ ^{\circ}\mathrm{C}$ value?
3. **[Extend — Implement It Yourself] Two-Load Flow Rate Ratio** $\mathrm{FRR} = I_{21.6} / I_{2.16}$ **vs. Shear-Thinning Index:** Write a solver in NumPy using `polymers.mfi_conditions` and `models.rate_from_stress("carreau", ...)` that holds $I_{2.16} = 2.0\ \mathrm{g/(10\ min)}$ fixed with $\rho_{\mathrm{melt}} = 740\ \mathrm{kg/m^3}$ and $\lambda = 1.0\ \mathrm{s}$ while sweeping the Carreau power-law index $n \in [0.25, 0.85]$. Verify that a Newtonian melt with $n = 1$ gives $\mathrm{FRR} = 10.0$ identically, and quantify how strongly $\mathrm{FRR}$ increases as $n$ decreases for broad-MWD resins."""
    ),
]
