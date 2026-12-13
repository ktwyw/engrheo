"""Chapter 12: Polymer Melts and Solutions — Molar-Mass Scaling and Melt Flow Index Limits."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(12)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Every macroscopic viscoelastic curve measured on a molten thermoplastic or concentrated polymer solution originates from three molecular architecture parameters controlled inside the polymerization reactor (Ferry 1980, Ch. 10; Doi & Edwards 1986, Ch. 7; Dealy & Wang 2013):
1. **Average Chain Length** quantified by weight-average molar mass $M_w$, which sets how many monomeric friction centers and topological entanglements resist terminal chain diffusion.
2. **Backbone Entanglement Density** quantified by entanglement molar mass $M_e$, a chemical constant of the repeat unit set by chain flexibility and cross-sectional packing area (for example, thin, flexible polyethylene entangles densely around $M_e \approx 1.0 - 1.5\ \mathrm{kg/mol}$, whereas bulky, phenyl-ring-hindered polystyrene requires $M_e \approx 14 - 18\ \mathrm{kg/mol}$ molar mass).
3. **Molar-Mass Distribution (MWD) Breadth & Branching** quantified by polydispersity $M_w / M_n$ and long-chain branching, which govern how early and how steeply the melt shear-thins between zero-shear parison sag rates around $\dot\gamma \sim 10^{-2}\ \mathrm{s}^{-1}$ and high-speed extrusion die or injection gate shear rates around $\dot\gamma \sim 10^2 - 10^4\ \mathrm{s}^{-1}$.

Above a critical entanglement threshold $M_c \approx 2 - 3\ M_e$, zero-shear viscosity climbs steeply as $\eta_0 \propto M_w^{3.4}$ (Berry & Fox 1968). Because of that $3.4$-power lever arm, a seemingly modest $+20\%$ drift in reactor molar mass multiplies $\eta_0$ by $1.20^{3.4} \approx 1.86$—nearly doubling zero-shear melt viscosity and shifting extruder head pressure, motor amperage, and sharkskin melt-fracture onset.

When resin lots arrive at a film-extrusion, pipe, or injection-molding plant, however, commercial Certificates of Analysis (CoAs) almost never provide a Carreau-Yasuda flow curve or a Prony relaxation table. Instead, resin procurement and incoming quality control rely globally on a single standardized index: the **Melt Flow Index (MFI)**, also termed **Melt Flow Rate (MFR)** under **ISO 1133-1:2022** and **ASTM D1238-23**—the mass of polymer in grams extruded in $10\ \mathrm{min}$ through a short tungsten-carbide capillary die under a fixed deadweight piston load, such as $2.16\ \mathrm{kg}$ at $190\ ^{\circ}\mathrm{C}$ for polyethylene or $2.16\ \mathrm{kg}$ at $230\ ^{\circ}\mathrm{C}$ for polypropylene.

Understanding the fluid mechanics inside a melt indexer reveals why MFI is simultaneously **useful for within-grade batch tracking** and **dangerous for cross-grade resin substitution**. An MFI barrel imposes a single low nominal wall shear stress of $\tau_w = 19.36\ \mathrm{kPa}$ under a $2.16\ \mathrm{kg}$ load, typically corresponding to $\dot\gamma_{\mathrm{app}} \sim 1 - 20\ \mathrm{s}^{-1}$ through a very short $L_d / D_d = 3.82$ die without Bagley entrance-pressure or Weissenberg-Rabinowitsch shear-thinning corrections. Consequently, a narrow-MWD metallocene injection grade and a broad-MWD bimodal blown-film grade can cross at the **exact same standard MFI** under $2.16\ \mathrm{kg}$ load while differing five- to seven-fold in both zero-shear sag resistance and high-rate extruder viscosity.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate piecewise Rouse scaling $\eta_0 \propto M_w^{1.0}$ and entangled tube reptation / contour-length-fluctuation scaling $\eta_0 \propto M_w^{3.4}$, relate rubbery plateau modulus $G_N^0$ to entanglement molar mass $M_e$ under both the **Ferry** formula $\rho R T / G_N^0$ and the **Doi-Edwards** formula $\frac{4}{5}\rho R T / G_N^0$, and derive the nominal wall stress, apparent shear rate, and apparent viscosity inside an ISO 1133 / ASTM D1238 extrusion plastometer.
- **Algorithmic & Practical:** Fit the critical entanglement molar mass $M_c$ and reptation exponent in log-log space using NumPy and SciPy, estimate $G_N^0$ at the minimum of $\tan\delta = G''/G'$ on high-temperature SAOS data, and construct matched-MFI Carreau flow curves plus two-load Flow Rate Ratios $\mathrm{FRR} = I_{21.6}/I_{2.16}$ to diagnose MWD breadth.
- **Verification:** Verify your from-scratch ISO 1133 / ASTM D1238 die-mechanics calculator to machine precision against `engrheo.polymers.mfi_conditions`, confirm the exact $4/5$ Doi-Edwards-to-Ferry ratio in `engrheo.polymers.entanglement_molar_mass`, and recover the generating $M_c$ and entangled exponent on `polyethylene_eta0_vs_mw.csv`."""
    ),
    md(
        r"""## 2. Physical Principles & Governing Equations

### 2.1 Unentangled Rouse Chains vs. Entangled Tube Reptation

Consider a homologous series of linear flexible homopolymers of weight-average molar mass $M_w$ held at fixed temperature well above $T_g$ (and above $T_m$ for semi-crystalline polymers). Below a critical molar mass $M_c$, chains are too short to form persistent topological knots with their neighbors. Each chain moves through a viscous background of monomeric friction coefficients: total drag per chain scales as $M_w^1$, the longest Rouse relaxation time scales as $\tau_{\mathrm{R}} \propto M_w^2$, and the terminal modulus per unit volume scales as $\rho R T / M_w \propto M_w^{-1}$, yielding the linear **unentangled Rouse viscosity law** $\eta_0 \sim G \tau_{\mathrm{R}} \propto M_w^{1.0}$ (Ferry 1980, Ch. 10).

Once chain length exceeds $M_c$, surrounding chains confine each macromolecule laterally inside a virtual topological tube of diameter $a_{\mathrm{tube}}$ (Doi & Edwards 1986, Ch. 7). Because lateral motion across neighboring backbones is prohibited, the chain must slither curvilinearly out of its original tube like a snake (**reptation**). Curvilinear tube length grows as $L_{\mathrm{tube}} \propto M_w$, curvilinear Rouse diffusion along the tube drops as $D_{\mathrm{curv}} \propto M_w^{-1}$, so the tube disengagement time scales as $\tau_d \sim L_{\mathrm{tube}}^2 / D_{\mathrm{curv}} \propto M_w^3$ while the rubbery plateau modulus $G_N^0$ is independent of $M_w$. Pure fixed-tube reptation therefore predicts $\eta_0 \sim G_N^0 \tau_d \propto M_w^{3.0}$. In real melts of finite commercial chain length where $10 \lesssim M_w / M_e \lesssim 200$, rapid thermal breathing of chain ends (**contour-length fluctuations**) shortens the effective tube fraction more strongly for shorter chains than for very long chains, steepening the apparent power-law exponent across experimental windows to $a \approx 3.4 \pm 0.1$ (Berry & Fox 1968; Dealy & Wang 2013):

$$
\eta_0(M_w) = \begin{cases}
\eta_c \left(\dfrac{M_w}{M_c}\right), & M_w < M_c \quad \text{(unentangled Rouse regime, slope } 1.0\text{)}, \\[8pt]
\eta_c \left(\dfrac{M_w}{M_c}\right)^{a}, & M_w \ge M_c \quad \text{(entangled tube regime, } a \approx 3.4\text{)},
\end{cases} \tag{12.1}
$$

where $\eta_c = \eta_0(M_c)$ is the crossover zero-shear viscosity at $M_w = M_c$.

### 2.2 Rubbery Plateau Modulus $G_N^0$ and the Ferry vs. Doi-Edwards $4/5$ Factor

At intermediate SAOS frequencies higher than terminal reptation where $\omega\tau_d \gg 1$ yet slower than local sub-tube Rouse relaxation where $\omega\tau_e \ll 1$, topological entanglements act like temporary rubber cross-links of number density $\nu_e = \rho N_{\mathrm{A}} / M_e$ strands per unit volume, storing entropic spring energy of order $k_{\mathrm{B}}T$ per strand. Two distinct prefactor conventions appear throughout textbooks and commercial molecular-rheology packages when converting melt density $\rho$, universal gas constant $R = N_{\mathrm{A}}k_{\mathrm{B}}$, absolute temperature $T$, and rubbery plateau modulus $G_N^0$ into the **entanglement molar mass** $M_e$:

$$
M_{e,\mathrm{Ferry}} = \frac{\rho R T}{G_N^0} \quad \text{(Ferry 1980)}, \qquad M_{e,\mathrm{DE}} = \frac{4}{5}\frac{\rho R T}{G_N^0} \quad \text{(Doi and Edwards 1986; Fetters et al. 1994)}. \tag{12.2}
$$

Where does the factor $4/5$ come from? In classical rubber elasticity (Ferry 1980), network junctions are pinned permanently in 3-D space, giving $G_N^0 = \rho R T / M_e$. In the Doi-Edwards slip-link tube theory, chain segments can slide longitudinally along the primitive path immediately after a step strain to equalize tension between neighboring tube segments; this rapid one-dimensional equilibration relaxes exactly $1/5$ of the initial affine stress at $\tau_e$, leaving $G_N^0 = \frac{4}{5}\rho R T / M_e$. Both definitions are valid provided you never mix Ferry's $M_e$ into a Doi-Edwards tube solver, which skews entanglement count $Z = M_w / M_e$ by $25\%$. `engrheo.polymers.entanglement_molar_mass` supports both `convention="ferry"` and `convention="doi_edwards"` explicitly.

In polydisperse commercial resins, terminal reptation and glassy Rouse modes broaden and overlap so $G'(\omega)$ slopes gently rather than forming a flat horizontal shelf. A reproducible engineering estimate reads $G_N^0 \approx G'(\omega_{\min\delta})$ at the angular frequency $\omega_{\min\delta}$ where the loss tangent $\tan\delta = G''(\omega)/G'(\omega)$ reaches its local minimum between terminal and glassy zones (recognizing an inherent $15 - 25\%$ uncertainty relative to rigorous multi-temperature integration of $G''(\omega)$, especially if an isothermal sweep truncates near the onset of the plateau). Across linear flexible polymers, $M_c \approx 2 - 3\ M_e$.

### 2.3 Fluid Mechanics of the ISO 1133 / ASTM D1238 Melt Indexer

An extrusion plastometer heats polymer pellets inside a vertical steel barrel of standard radius $R_b = 9.550\ \mathrm{mm} / 2 = 4.775\ \mathrm{mm}$ and uses a deadweight piston of total mass $M_{\mathrm{load}}$ (commonly $2.16\ \mathrm{kg}$, $5.00\ \mathrm{kg}$, or $21.6\ \mathrm{kg}$ loads) to extrude melt of density $\rho_{\mathrm{melt}}$ at test temperature $T$ through a cylindrical capillary die of radius $R_d = 2.095\ \mathrm{mm} / 2 = 1.0475\ \mathrm{mm}$ and length $L_d = 8.000\ \mathrm{mm}$, giving aspect ratio $L_d / D_d = 3.819$. Neglecting piston-wall friction and entrance or exit pressure losses, force balance equates the nominal piston pressure $\Delta P = M_{\mathrm{load}}\ g / (\pi R_b^2)$ across the die cross-section $\pi R_d^2$ to wall shear traction $2\pi R_d L_d \tau_w$. Converting the reported mass flow rate $\mathrm{MFI}$ (grams extruded per $t_0 = 600\ \mathrm{s}$ interval) into volumetric throughput $Q$ yields the nominal wall shear stress $\tau_w$, Newtonian apparent wall shear rate $\dot\gamma_{\mathrm{app}}$, and single-point apparent viscosity $\eta_{\mathrm{app}}$ (Dealy & Wang 2013; ISO 1133-1:2022; ASTM D1238-23):

$$
\tau_w = \frac{M_{\mathrm{load}}\ g}{\pi R_b^2}\ \frac{R_d}{2 L_d}, \qquad Q = \frac{\mathrm{MFI} \times 10^{-3}}{\rho_{\mathrm{melt}}\ t_0}, \qquad \dot\gamma_{\mathrm{app}} = \frac{4 Q}{\pi R_d^3}, \qquad \eta_{\mathrm{app}} = \frac{\tau_w}{\dot\gamma_{\mathrm{app}}}. \tag{12.3}
$$

Two structural features of Eq. 12.3 explain why MFI cannot replace a rheological flow curve:
1. **Fixed-Stress Single-Point Sampling:** Because $R_b, R_d,$ and $L_d$ are fixed by international standard, $\tau_w$ depends **solely on deadweight mass** $M_{\mathrm{load}}$ (giving $\tau_w = 19.36\ \mathrm{kPa}$ for every $2.16\ \mathrm{kg}$ test, and $\tau_w = 193.6\ \mathrm{kPa}$ for every $21.6\ \mathrm{kg}$ High-Load MFI test). Two resins whose $\eta(\dot\gamma)$ curves cross at $\tau_w = 19.36\ \mathrm{kPa}$ yield the exact same $I_{2.16}$ regardless of their slopes.
2. **Uncompensated End Losses & Non-Parabolic Velocity Profiles:** At $L_d / D_d = 3.82$, Bagley entrance pressure drops (Chapter 02) consume $20 - 50\%$ of $\Delta P$ in elastic melts, and shear thinning blunts the velocity profile relative to $4Q/(\pi R_d^3)$. Standard MFI intentionally omits both corrections to keep shop-floor QC hardware simple. When full rheometry is unavailable on the plant floor, testing a *second* deadweight load of $21.6\ \mathrm{kg}$ alongside $2.16\ \mathrm{kg}$ to form the dimensionless **Flow Rate Ratio** $\mathrm{FRR} = I_{21.6} / I_{2.16}$ provides a practical two-point indicator of shear-thinning slope and MWD breadth.

### Worked Engineering Hand Calculation

Let us check Eqs. 12.1 through 12.3 by hand for linear polyethylene at $190\ ^{\circ}\mathrm{C}$ where $T = 463.15\ \mathrm{K}$, molten density $\rho_{\mathrm{melt}} = 740\ \mathrm{kg/m^3}$, and $G_N^0 = 1.90 \times 10^6\ \mathrm{Pa}$, tested at $I_{2.16} = 2.00\ \mathrm{g/(10\ min)}$ under a $2.16\ \mathrm{kg}$ load with $g = 9.80665\ \mathrm{m/s^2}$:

1. **Entanglement Molar Mass & Reactor Drift Amplification (Eqs. 12.1–12.2):**
   - Ferry convention: $M_{e,\mathrm{Ferry}} = (740\ \mathrm{kg/m^3})[8.3145\ \mathrm{J/(mol\cdot K)}](463.15\ \mathrm{K}) / (1.90 \times 10^6\ \mathrm{Pa}) = 1.50\ \mathrm{kg/mol}$; Doi-Edwards convention: $M_{e,\mathrm{DE}} = \frac{4}{5}(1.50) = 1.20\ \mathrm{kg/mol}$, consistent with $M_c \approx 4.0\ \mathrm{kg/mol} \approx 2.7\ M_{e,\mathrm{Ferry}}$.
   - If reactor $M_w$ drifts upward by $+15\%$ in the entangled zone where $a = 3.40$, zero-shear viscosity rises by $(1.15)^{3.40} = 1.61$ (a $+61\%$ increase).
2. **ISO 1133 Die Wall Stress, Apparent Rate, and Apparent Viscosity (Eq. 12.3):**
   - Barrel cross-sectional area: $A_b = \pi (4.775 \times 10^{-3}\ \mathrm{m})^2 = 7.163 \times 10^{-5}\ \mathrm{m^2}$, giving piston pressure $\Delta P = (2.16\ \mathrm{kg})(9.80665\ \mathrm{m/s^2}) / (7.163 \times 10^{-5}\ \mathrm{m^2}) = 2.957 \times 10^5\ \mathrm{Pa}$.
   - Nominal die wall stress: $\tau_w = (2.957 \times 10^5\ \mathrm{Pa})(1.0475 \times 10^{-3}\ \mathrm{m}) / [2(8.000 \times 10^{-3}\ \mathrm{m})] = 1.936 \times 10^4\ \mathrm{Pa} = 19.36\ \mathrm{kPa}$.
   - Volumetric flow rate for $2.00\ \mathrm{g}$ in $600\ \mathrm{s}$: $Q = (2.00 \times 10^{-3}\ \mathrm{kg}) / [(740\ \mathrm{kg/m^3})(600\ \mathrm{s})] = 4.505 \times 10^{-9}\ \mathrm{m^3/s}$.
   - Apparent wall shear rate: $\dot\gamma_{\mathrm{app}} = 4(4.505 \times 10^{-9}\ \mathrm{m^3/s}) / [\pi (1.0475 \times 10^{-3}\ \mathrm{m})^3] = 4.99\ \mathrm{s}^{-1}$, yielding $\eta_{\mathrm{app}} = 19360\ \mathrm{Pa} / 4.99\ \mathrm{s}^{-1} = 3880\ \mathrm{Pa\cdot s}$. Notice that $\dot\gamma_{\mathrm{app}} \approx 5\ \mathrm{s}^{-1}$ is **two orders of magnitude slower** than typical extrusion die shear rates of $200 - 2000\ \mathrm{s}^{-1}$.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Standard / Typical Value |
| :--- | :--- | :--- | :--- |
| $M_w,\ M_c,\ M_e$ | Weight-average, critical, and entanglement molar masses | $\mathrm{kg/mol}$ or $\mathrm{g/mol}$ | $M_e \approx 1 - 18\ \mathrm{kg/mol}$ |
| $\eta_0,\ \eta_c$ | Zero-shear viscosity and viscosity at $M_w = M_c$ | $\mathrm{Pa\cdot s}$ | $10^{-1} - 10^7\ \mathrm{Pa\cdot s}$ |
| $G_N^0$ | Rubbery plateau shear modulus | $\mathrm{Pa}$ | $10^5 - 3\times 10^6\ \mathrm{Pa}$ |
| $\rho,\ \rho_{\mathrm{melt}}$ | Polymer melt mass density at test temperature $T$ | $\mathrm{kg/m^3}$ | PE at $190\ ^{\circ}\mathrm{C}$: $\approx 740 - 765\ \mathrm{kg/m^3}$ |
| $\mathrm{MFI}$ | Melt Flow Index (mass extruded in $600\ \mathrm{s}$ interval) | $\mathrm{g / (10\ min)}$ | $0.1 - 50\ \mathrm{g / (10\ min)}$ |
| $R_b,\ R_d,\ L_d$ | ISO 1133 barrel radius, die radius, and die length | $\mathrm{m}$ | $4.775,\ 1.0475,\ 8.000\ \mathrm{mm}$ |
| $\tau_w,\ \dot\gamma_{\mathrm{app}},\ \eta_{\mathrm{app}}$ | Nominal MFI wall stress, apparent shear rate, and apparent viscosity | $\mathrm{Pa}$, $\mathrm{s}^{-1}$, $\mathrm{Pa\cdot s}$ | $\tau_w = 19.36\ \mathrm{kPa}$ at $2.16\ \mathrm{kg}$ |"""
    ),
    md(
        r"""## 3. Inside the Algorithm

### 3.1 Log-Space Piecewise Regression and Stress-Controlled Carreau Inversion

Two numerical patterns anchor polymer-melt property calculations in `engrheo.polymers` and `engrheo.models`:
1. **Log-Space Parameterization of Piecewise Scaling (Eq. 12.1):** Across oligomeric waxes where $M_w = 800\ \mathrm{g/mol}$ and $\eta_0 \approx 0.16\ \mathrm{Pa\cdot s}$ up to high-molar-mass pipe resins where $M_w = 400\ \mathrm{kg/mol}$ and $\eta_0 \approx 5 \times 10^6\ \mathrm{Pa\cdot s}$, viscosity spans more than seven orders of magnitude. Parameterizing the unknown vector as $p = [\log_{10} M_c,\ \log_{10} \eta_c,\ a]^{\mathsf{T}}$ and minimizing $\log_{10}\eta_{0,\mathrm{fit}}(M_{w,k}) - \log_{10}\eta_{0,\mathrm{obs},k}$ via `scipy.optimize.least_squares` guarantees strictly positive physical scales $M_c > 0$ and $\eta_c > 0$ and equal relative weighting across both the Rouse and reptation branches.
2. **Inverting Fixed-Stress MFI Loads via Monotone Root Finding:** Because an extrusion plastometer controls nominal wall shear stress $\tau_w$ rather than shear rate $\dot\gamma$, predicting High-Load MFI $I_{21.6}$ at $\tau_w = 193.6\ \mathrm{kPa}$ from a Carreau flow curve $\tau(\dot\gamma) = \eta_0 \dot\gamma [1 + (\lambda\dot\gamma)^2]^{(n-1)/2}$ requires solving the nonlinear scalar equation $\tau(\dot\gamma) = \tau_w$ for $\dot\gamma > 0$. `models.rate_from_stress` brackets and solves this strictly monotone equation in $\ln\dot\gamma$ via Brent's method (`scipy.optimize.brentq`) to machine accuracy.

### 3.2 Computational Roadmap

Our three computational cells verify and apply these melt-engineering tools step by step:
1. **Cell 1 — ISO 1133 Mechanics & Entanglement Convention Verification:** Codes Eq. 12.3 from scratch in NumPy, confirms exact $10^{-13}$ agreement with `polymers.mfi_conditions` across three orders of magnitude in MFI, and verifies the exact $4/5$ Doi-Edwards-to-Ferry ratio in `polymers.entanglement_molar_mass`.
2. **Cell 2 — Rouse-to-Reptation Crossover & Minimum Loss-Tangent Plateau Modulus (Figure 12.1):** Calibrates $(M_c, \eta_c, a)$ on `polyethylene_eta0_vs_mw.csv` at $190\ ^{\circ}\mathrm{C}$ and extracts $G_N^0$ and $M_e$ from the $220\ ^{\circ}\mathrm{C}$ sweep of `polystyrene_frequency_sweeps.csv`.
3. **Cell 3 — Matched-MFI Processing Blind Spot & Two-Load FRR Resolution (Figure 12.2):** Constructs two polyethylene Carreau grades (narrow-MWD injection resin vs. broad-MWD film resin) sharing the exact same $I_{2.16} = 2.0\ \mathrm{g/(10\ min)}$, quantifying their seven-fold divergence inside an extrusion die and demonstrating how two-load $\mathrm{FRR} = I_{21.6}/I_{2.16}$ separates them cleanly.

> **Numerical & Experimental Watch-Outs:**
> - **Melt Density vs. Room-Temperature Pellet Density:** Solid HDPE pellets at $23\ ^{\circ}\mathrm{C}$ have density $\rho_{\mathrm{solid}} \approx 945 - 965\ \mathrm{kg/m^3}$, whereas molten polyethylene at $190\ ^{\circ}\mathrm{C}$ expands thermally above crystalline melting to $\rho_{\mathrm{melt}} \approx 740 - 765\ \mathrm{kg/m^3}$. Substituting room-temperature solid density into Eq. 12.3 or into $\mathrm{MFR} = \rho_{\mathrm{melt}}\ \mathrm{MVR}$ introduces a systematic $22 - 28\%$ volumetric flow error.
> - **Hydrolytic Chain Scission During Melt Indexing:** Condensation polymers—PET, PBT, PLA, polycarbonate, and nylons—hydrolyze rapidly at melt-indexer temperatures of $240 - 285\ ^{\circ}\mathrm{C}$ if pellets are not vacuum-dried below $50 - 200\ \mathrm{ppm}$ moisture prior to testing. Because $\eta_0 \propto M_w^{3.4}$, a mere $10\%$ hydrolytic drop in $M_w$ inflates measured MFI by $(0.90)^{-3.4} - 1 \approx +43\%$, falsely failing good resin or masking drier malfunctions.
> - **Ferry vs. Doi-Edwards Prefactor Consistency:** Always state explicitly whether reported $M_e$ values use $\rho R T / G_N^0$ or $\frac{4}{5}\rho R T / G_N^0$ before computing entanglement counts $Z = M_w / M_e$."""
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

### 4.1 Rouse-to-Entangled Crossover & Rubbery Plateau Modulus Estimation

We first calibrate Eq. 12.1 on `polyethylene_eta0_vs_mw.csv`, a **Tier 2 — Synthetic Teaching Dataset** modeled after monodisperse linear polyethylene fractions at $190\ ^{\circ}\mathrm{C}$ spanning $M_w = 0.8\ \mathrm{kg/mol}$ to $400\ \mathrm{kg/mol}$ (generated with $M_{c,\mathrm{true}} = 4.0\ \mathrm{kg/mol}$, $\eta_{c,\mathrm{true}} = 0.80\ \mathrm{Pa\cdot s}$, Rouse slope $1.0$, entangled slope $3.4$, and $5\%$ lognormal scatter). In Panel (b), we extract an engineering estimate of the rubbery plateau modulus $G_N^0$ from the $220\ ^{\circ}\mathrm{C}$ sweep at $493.15\ \mathrm{K}$ with $\rho \approx 950\ \mathrm{kg/m^3}$ of `polystyrene_frequency_sweeps.csv` at minimum loss tangent $\tan\delta$ and compare $M_e$ under both the Ferry and Doi-Edwards conventions."""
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
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)

ax1.loglog(
    Mw_obs, eta0_obs, "o", ms=4.8, mfc="none", mec=COLORS["cobalt"], mew=1.2,
    label=r"PE $190\ ^{\circ}\mathrm{C}$ (synthetic obs.)",
)
ax1.loglog(
    Mw_grid, polymers.zero_shear_viscosity(Mw_grid, Mc_fit, etac_fit, exp_fit),
    "-", color=COLORS["crimson"], lw=1.65,
    label=rf"Piecewise fit ($M_c = {Mc_fit/1e3:.1f}\ \mathrm{{kg/mol}}$)",
)
ax1.axvline(Mc_fit, color=COLORS["muted"], ls=":", lw=1.0)
slope_triangle(ax1, 1.0e3, 0.625, slope=1.0, width_decades=0.42, label="slope 1.0", above=True)
slope_triangle(ax1, 2.5e4, 1.0e2, slope=exp_fit, width_decades=0.45, label=f"slope {exp_fit:.2f}", above=False)
ax1.set_xlabel(r"Weight-average molar mass, $M_w$ ($\mathrm{g/mol}$)")
ax1.set_ylabel(r"Zero-shear viscosity, $\eta_0$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="lower right", fontsize=7.3)
panel_label(ax1, "(a)", "Zero-shear viscosity vs molar mass")

ax2.loglog(
    w_ps, gp_ps, "o-", ms=3.8, mfc="none", color=COLORS["cobalt"], lw=1.3,
    label=r"$G'(\omega)$ at $220\ ^{\circ}\mathrm{C}$ (obs.)",
)
ax2.loglog(
    w_ps, gpp_ps, "s--", ms=3.6, mfc="none", color=COLORS["crimson"], lw=1.2,
    label=r"$G''(\omega)$ at $220\ ^{\circ}\mathrm{C}$ (obs.)",
)
ax2.axhline(G_N0_est, color=COLORS["plum"], ls=":", lw=1.25, label=rf"$G_N^0 \approx {G_N0_est/1e5:.2f}\times 10^5\ \mathrm{{Pa}}$")
ax2.plot(w_min_td, G_N0_est, "D", ms=6.0, color=COLORS["plum"])
ax2.set_xlabel(r"Angular frequency, $\omega$ ($\mathrm{rad/s}$)")
ax2.set_ylabel(r"Dynamic moduli, $G', G''$ ($\mathrm{Pa}$)")
ax2.set_xlim(0.08, 145.0)
ax2.set_ylim(0.6, 8.0e5)
ax2.legend(loc="lower right", fontsize=7.1)
panel_label(ax2, "(b)", "Rubbery plateau modulus")

show_figure(fig, "ch12_mw_scaling_and_plateau")"""
    ),
    md(
        r"""### How to Read Figure 12.1

- **Panel (a) — Sharp Topological Kink** at $M_c \approx 4.0\ \mathrm{kg/mol}$: Left of the vertical dotted crossover line where $M_w < 3960\ \mathrm{g/mol}$, low-molar-mass polyethylene waxes follow the unentangled Rouse `slope 1.0` trajectory where doubling chain length merely doubles viscosity from $0.16$ to $0.82\ \mathrm{Pa\cdot s}$. Right of $M_c$, tube confinement abruptly steepens the power-law slope to $a = 3.38$, catapulting $\eta_0$ across **more than six orders of magnitude** up to $4 \times 10^6\ \mathrm{Pa\cdot s}$ at $400\ \mathrm{kg/mol}$. As printed above the plot, a $+20\%$ reactor shift in $M_w$ above $M_c$ multiplies $\eta_0$ by $1.20^{3.38} = 1.85\times$, explaining why polymerization plants control chain-transfer agent (hydrogen) feed rates tightly.
- **Panel (b) — Estimating** $G_N^0$ **at Minimum Loss Tangent:** On the single isothermal $220\ ^{\circ}\mathrm{C}$ sweep spanning $\omega \in [0.1, 100]\ \mathrm{rad/s}$, the melt approaches terminal crossover from the viscous side and minimizes $\tan\delta = G''/G'$ at the top of the mechanical frequency window $\omega = 100\ \mathrm{rad/s}$ (marked by the solid plum diamond), giving an onset plateau estimate $G_N^0 \approx 2.20 \times 10^5\ \mathrm{Pa}$. Converting via Eq. 12.2 yields $M_{e,\mathrm{Ferry}} = 17.7\ \mathrm{kg/mol}$ and $M_{e,\mathrm{DE}} = 14.2\ \mathrm{kg/mol}$, matching classic polystyrene literature benchmarks of $13 - 18\ \mathrm{kg/mol}$ (Fetters et al. 1994) and illustrating why stiff aromatic polystyrene backbones require roughly ten times more molar mass to entangle than flexible polyethylene where $M_e \approx 1.2 - 1.5\ \mathrm{kg/mol}$.

### 4.2 Why Single-Point MFI Fails Across Narrow-MWD vs. Broad-MWD Resins

Consider two commercial polyethylene grades certified on their CoAs with the **identical Melt Flow Index** $I_{2.16} = 2.0\ \mathrm{g / (10\ min)}$ at $190\ ^{\circ}\mathrm{C}$ and $\rho_{\mathrm{melt}} = 740\ \mathrm{kg/m^3}$:
- **Grade A (Narrow-MWD metallocene injection/rotomolding grade):** Short characteristic relaxation time $\lambda_A = 0.05\ \mathrm{s}$ and moderate shear-thinning index $n_A = 0.55$.
- **Grade B (Broad-MWD bimodal blown-film / blow-molding grade):** High-$M_w$ relaxation tail $\lambda_B = 2.0\ \mathrm{s}$ engineered for zero-shear bubble and parison sag stability combined with steep shear thinning $n_B = 0.30$ for low screw torque.

Below we anchor both Carreau curves directly through the shared ISO 1133 operating point at $\dot\gamma_{\mathrm{app}} = 4.99\ \mathrm{s}^{-1}$, $\eta_{\mathrm{app}} = 3880\ \mathrm{Pa\cdot s}$, and $\tau_w = 19.36\ \mathrm{kPa}$, and compare their extrusion-die viscosities at $\dot\gamma = 1000\ \mathrm{s}^{-1}$ alongside their $21.6\ \mathrm{kg}$ High-Load MFI $I_{21.6}$ values."""
    ),
    code(
        r"""cond_216 = polymers.mfi_conditions(2.0, 2.16, 740.0)
rate_mfi = cond_216["rate_apparent"]
eta_mfi = cond_216["eta_apparent"]
tau_216 = cond_216["tau_w"]
tau_2160 = polymers.mfi_conditions(2.0, 21.6, 740.0)["tau_w"]  # 10x load -> 10x wall stress

grades = {
    r"Narrow MWD ($n = 0.55,\ \lambda = 0.05\ \mathrm{s}$)": ("Narrow-MWD grade", 0.55, 0.05, COLORS["cobalt"], "-"),
    r"Broad MWD ($n = 0.30,\ \lambda = 2.0\ \mathrm{s}$)": ("Broad-MWD film grade", 0.30, 2.00, COLORS["crimson"], "--"),
}

rate_axis = np.logspace(-2.2, 3.6, 300)
R_die = polymers.MFI_DIE_RADIUS
rho_pe = 740.0

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)
grade_metrics = {}

for plot_lbl, (txt_lbl, n_val, lam_val, col, ls) in grades.items():
    eta0_g = eta_mfi / float(models.viscosity("carreau", rate_mfi, 1.0, 0.0, lam_val, n_val))
    eta_curve = models.viscosity("carreau", rate_axis, eta0_g, 0.0, lam_val, n_val)
    tau_curve = models.stress("carreau", rate_axis, eta0_g, 0.0, lam_val, n_val)

    eta_extr = float(models.viscosity("carreau", 1000.0, eta0_g, 0.0, lam_val, n_val))
    rate_hlmi = float(models.rate_from_stress("carreau", tau_2160, eta0_g, 0.0, lam_val, n_val))
    Q_hlmi = 0.25 * np.pi * (R_die**3) * rate_hlmi
    hlmi_g_10min = Q_hlmi * rho_pe * 600.0 * 1.0e3
    frr = hlmi_g_10min / 2.0
    grade_metrics[txt_lbl] = (eta0_g, eta_extr, hlmi_g_10min, frr)

    ax1.loglog(rate_axis, eta_curve, ls=ls, color=col, lw=1.7, label=plot_lbl)
    ax2.loglog(rate_axis, tau_curve / 1e3, ls=ls, color=col, lw=1.7, label=plot_lbl)

    # Verify exact match at the 2.16 kg MFI test point
    assert np.isclose(models.viscosity("carreau", rate_mfi, eta0_g, 0.0, lam_val, n_val), eta_mfi, rtol=1e-12)

for lbl, (e0, e1000, hlmi, frr) in grade_metrics.items():
    print(f"{lbl:<22}: eta0 = {e0:7.0f} Pa s, eta(1000 1/s) = {e1000:5.1f} Pa s, HLMI_21.6 = {hlmi:6.1f} g/10 min (FRR = {frr:5.1f})")

narrow_vals = list(grade_metrics.values())[0]
broad_vals = list(grade_metrics.values())[1]
assert broad_vals[0] > 4.0 * narrow_vals[0]      # broad grade has > 4x higher zero-shear sag viscosity
assert broad_vals[1] < 0.45 * narrow_vals[1]     # yet < 0.45x lower extrusion viscosity at 1000 1/s
assert broad_vals[3] > 2.5 * narrow_vals[3]      # two-load FRR clearly separates the two grades

ax1.axvspan(200.0, 2000.0, color=COLORS["peach"], alpha=0.75, label="Extrusion die window")
ax1.plot(rate_mfi, eta_mfi, "o", ms=6.5, mfc="none", mec=COLORS["ink"], mew=1.5, label="Shared 2.16 kg MFI point")
ax1.set_xlabel(r"Apparent or true shear rate, $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Shear viscosity, $\eta(\dot{\gamma})$ ($\mathrm{Pa\cdot s}$)")
ax1.set_ylim(30.0, 5.5e4)
ax1.legend(loc="lower left", fontsize=6.9)
panel_label(ax1, "(a)", "Matched-MFI viscosity divergence")

ax2.axhline(tau_216 / 1e3, color=COLORS["muted"], ls=":", lw=1.1, label="2.16 kg stress (19.4 kPa)")
ax2.axhline(tau_2160 / 1e3, color=COLORS["plum"], ls="-.", lw=1.2, label="21.6 kg HLMI stress (194 kPa)")
ax2.plot(rate_mfi, tau_216 / 1e3, "o", ms=6.5, mfc="none", mec=COLORS["ink"], mew=1.5)
ax2.set_xlabel(r"Shear rate, $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2.set_ylabel(r"Shear stress, $\tau(\dot{\gamma})$ ($\mathrm{kPa}$)")
ax2.set_ylim(4.0e-3, 3.0e3)
ax2.legend(loc="lower right", fontsize=6.9)
panel_label(ax2, "(b)", "Two-load MFI wall-stress points")

show_figure(fig, "ch12_mfi_blindspot")"""
    ),
    md(
        r"""### How to Read Figure 12.2

- **Panel (a) — The Single-Point MFI Blind Spot Across Five Decades of Shear Rate:** Both curves pass directly through the open black circle at $\dot\gamma_{\mathrm{app}} = 4.99\ \mathrm{s}^{-1}$ and $\eta_{\mathrm{app}} = 3880\ \mathrm{Pa\cdot s}$, so incoming QC certifies both drums as $I_{2.16} = 2.0\ \mathrm{g/(10\ min)}$. Yet everywhere away from $5\ \mathrm{s}^{-1}$, the two melts behave as opposite materials:
  - At low shear rates where $\dot\gamma \lesssim 0.05\ \mathrm{s}^{-1}$ (governing blow-molding parison sag, thermoforming sheet sag, and rotomolding bubble dissolution), the broad-MWD resin has $\eta_0 = 19486\ \mathrm{Pa\cdot s}$—**4.95 times higher** than the narrow-MWD resin at $\eta_0 = 3933\ \mathrm{Pa\cdot s}$. Feeding the narrow-MWD resin into a large blow-molding parison causes rapid gravity drawdown before mold closure.
  - Inside the peach extrusion die window spanning $\dot\gamma = 200 - 2000\ \mathrm{s}^{-1}$, the curves invert: at $1000\ \mathrm{s}^{-1}$, the narrow-MWD resin remains **7.1 times more viscous**, reaching $676.3\ \mathrm{Pa\cdot s}$ versus $95.3\ \mathrm{Pa\cdot s}$. Feeding the narrow-MWD resin into a blown-film extruder tuned for the broad-MWD grade spikes die pressure and triggers sharkskin surface defects.
- **Panel (b) — Resolving MWD Breadth on the Shop Floor via Two-Load Flow Rate Ratio (FRR):** Plotting shear stress $\tau(\dot\gamma)$ shows why adding a second deadweight load breaks the degeneracy. At the $2.16\ \mathrm{kg}$ wall stress of $19.36\ \mathrm{kPa}$ (horizontal dotted grey line), both curves intersect at $4.99\ \mathrm{s}^{-1}$. Stepping up tenfold to the $21.6\ \mathrm{kg}$ High-Load MFI stress of $193.6\ \mathrm{kPa}$ (horizontal dash-dotted plum line) pushes the broad-MWD grade far to the right along its flat $n = 0.30$ stress slope to $I_{21.6} \approx 4259\ \mathrm{g/(10\ min)}$ and idealized Carreau $\mathrm{FRR} \approx 2130$, whereas the narrow-MWD grade advances modestly to $I_{21.6} \approx 41.8\ \mathrm{g/(10\ min)}$ and $\mathrm{FRR} = 20.9$. In industrial polyolefin specifications, pairing $I_{2.16}$ with $\mathrm{FRR} = I_{21.6}/I_{2.16}$ catches MWD mismatches before pellets ever reach the hopper.

---

## 5. Conceptual Exploration & Self-Check Questions

### Key Takeaways for Industrial Practice

- **Expect Steep Power-Law Amplification** via $\eta_0 \propto M_w^{3.4}$ above $M_c$: Small fractional changes in reactor molar mass or hydrolytic chain scission produce roughly $3.4\times$ larger fractional swings in zero-shear melt viscosity.
- **Never Substitute Resin Families on Single-Load MFI Alone:** MFI measures one uncorrected low-stress point at $\tau_w = 19.36\ \mathrm{kPa}$ under $2.16\ \mathrm{kg}$ load. Always require either a full SAOS or capillary viscosity curve or at minimum a two-load Flow Rate Ratio $\mathrm{FRR} = I_{21.6}/I_{2.16}$ alongside MFI.
- **Use Molten Density** $\rho_{\mathrm{melt}}(T)$, **Never Room-Temperature Solid Density** $\rho_{\mathrm{solid}}$: When converting MVR in $\mathrm{cm^3/10\ min}$ to MFR in $\mathrm{g/10\ min}$ or computing apparent die shear rate in Eq. 12.3, always use molten density at test temperature.
- **Document the Entanglement Prefactor Convention Explicitly:** State whether $M_e$ uses Ferry's formula $\rho R T / G_N^0$ or Doi-Edwards's formula $\frac{4}{5}\rho R T / G_N^0$ whenever reporting entanglement counts $Z = M_w / M_e$.

<details>
<summary><b>Self-Check Question 1:</b> Why is the critical molar mass for viscosity scaling, $M_c \approx 2 - 3\ M_e$, systematically larger than the entanglement molar mass $M_e$ deduced from the rubbery plateau modulus $G_N^0$?</summary>

A single entanglement strand of molar mass $M_e$ (about $Z \approx 1$ tube segment) is enough for an instantaneous high-frequency network junction to store entropic elastic energy of order $k_{\mathrm{B}}T$ before chain ends can diffuse, contributing to $G_N^0$. However, for topological tube confinement to govern *steady terminal flow* where $\eta_0 \propto M_w^{3.4}$, a chain requires roughly two to three entanglements along its contour (where $Z = M_w / M_e \gtrsim 2 - 3$ segments) so rapid contour-length fluctuations of the two free chain ends do not release the entire tube constraint right away.

</details>

<details>
<summary><b>Self-Check Question 2:</b> If two lots of the *same* narrow-MWD linear polymer grade (identical catalyst, polydispersity, and branching) show $I_{\mathrm{lot\ 2}} = 2.8\ \mathrm{g/(10\ min)}$ versus $I_{\mathrm{lot\ 1}} = 2.0\ \mathrm{g/(10\ min)}$ inside the near-Newtonian regime, did $M_w$ increase or decrease, and by roughly what percentage?</summary>

Higher MFI at identical wall stress $\tau_w = 19.36\ \mathrm{kPa}$ means lower viscosity: $\eta_{0,2}/\eta_{0,1} = 2.0 / 2.8 = 0.7143$. Inverting $\eta_0 \propto M_w^{3.4}$ gives $M_{w,2} / M_{w,1} \approx (0.7143)^{1/3.4} = 0.906$—only a **9.4 percent decrease in weight-average molar mass**. Within *one fixed catalyst and MWD architecture*, MFI acts as a sensitive $3.4$-power magnifier of small batch-to-batch $M_w$ drift; its blind spot occurs when comparing *different MWD breadths or branching architectures*.

</details>

<details>
<summary><b>Self-Check Question 3:</b> Quality control receives undried recycled PET pellets containing roughly $400\ \mathrm{ppm}$ moisture and runs an ISO 1133 test at $280\ ^{\circ}\mathrm{C}$ with a $5\ \mathrm{min}$ barrel preheat, recording $\mathrm{MFI} = 48\ \mathrm{g/(10\ min)}$ versus the dry virgin specification of $22\ \mathrm{g/(10\ min)}$. Does the incoming lot necessarily have lower initial $M_w$ than specification?</summary>

**No.** At $280\ ^{\circ}\mathrm{C}$, $400\ \mathrm{ppm}$ of retained water reacts rapidly with ester linkages inside the heated MFI barrel during the $5\ \mathrm{min}$ preheat (**hydrolytic chain scission**). Increasing MFI by $48 / 22 = 2.18\times$ corresponds to a viscosity drop of $0.458\times$, which requires only a $1 - (0.458)^{1/3.4} \approx 20\%$ scission reduction in $M_w$ inside the barrel. Re-testing after vacuum drying at $160\ ^{\circ}\mathrm{C}$ to $< 50\ \mathrm{ppm}$ moisture (and tracking MFI at $3\ \mathrm{min}$ versus $8\ \mathrm{min}$ preheat dwell time to check thermal stability) distinguishes wet pellets from degraded incoming resin.

</details>

---

## 6. Exercises

1. **[Verify] Power-Law Extrapolation Uncertainty & Ferry vs. Doi-Edwards Tube Count** $Z$: Using the fitted polyethylene parameters $(M_c, \eta_c, a)$ from `polyethylene_eta0_vs_mw.csv`, predict $\eta_0$ for a pipe-grade resin at $M_w = 150\ \mathrm{kg/mol}$ and quantify the multiplicative uncertainty factor when the exponent $a$ varies by $\pm 0.10$. In addition, for a polystyrene melt of $M_w = 250\ \mathrm{kg/mol}$ and $G_N^0 = 2.0 \times 10^5\ \mathrm{Pa}$ at $190\ ^{\circ}\mathrm{C}$ with $\rho = 965\ \mathrm{kg/m^3}$, compute the number of entanglements per chain $Z = M_w / M_e$ under both Ferry and Doi-Edwards conventions and verify $Z_{\mathrm{DE}} / Z_{\mathrm{Ferry}} = 5/4$.
2. **[Diagnose] Trading Melt Temperature Against Molar-Mass Drift in Extrusion:** Linear low-density polyethylene has a flow activation energy $E_a = 30\ \mathrm{kJ/mol}$ around $T_1 = 190\ ^{\circ}\mathrm{C}$ (or $463.15\ \mathrm{K}$ absolute). If an extruder operator raises melt temperature by $+20\ \mathrm{K}$ to $210\ ^{\circ}\mathrm{C}$, by what factor does $\eta_0$ fall via `tts.arrhenius`, and what maximum fractional increase in $M_w$ can that $+20\ \mathrm{K}$ window compensate before zero-shear viscosity exceeds its original $190\ ^{\circ}\mathrm{C}$ value?
3. **[Extend — Implement It Yourself] Two-Load Flow Rate Ratio** $\mathrm{FRR} = I_{21.6} / I_{2.16}$ **vs. Shear-Thinning Index:** Write a solver in NumPy using `polymers.mfi_conditions` and `models.rate_from_stress("carreau", ...)` that holds $I_{2.16} = 2.0\ \mathrm{g/(10\ min)}$ fixed with $\rho_{\mathrm{melt}} = 740\ \mathrm{kg/m^3}$ and $\lambda = 1.0\ \mathrm{s}$ while sweeping the Carreau power-law index $n \in [0.25, 0.85]$. Verify that a Newtonian melt with $n = 1$ gives $\mathrm{FRR} = 10.0$ identically, and quantify how strongly $\mathrm{FRR}$ increases as $n$ decreases for broad-MWD resins."""
    ),
]
