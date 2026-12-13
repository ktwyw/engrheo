"""Worked Solutions for Chapter 12: Polymer Melts and Solutions."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(12)
        + r"""

## Worked Solutions & Self-Study Tutor Guide

These self-verifying solutions correspond 1-to-1 with the three graded exercises in Chapter 12 (`Verify`, `Diagnose`, `Extend`). They guide an independent engineer through three practical polymer-melt design calculations:

1. **Molar-Mass Extrapolation Sensitivity & Tube Convention Bookkeeping (Exercise 1):** Quantifying how a $\pm 0.10$ uncertainty in the entangled reptation exponent $a \approx 3.4$ amplifies across high-$M_w$ pipe grades, and verifying the $5/4$ Doi-Edwards-to-Ferry ratio for entanglement count per chain $Z = M_w / M_e$.
2. **Iso-Viscous Extruder Temperature Compensation (Exercise 2):** Determining how much reactor molar-mass drift a $+20\ \mathrm{K}$ extruder barrel temperature adjustment can absorb before head pressure rises.
3. **Two-Load ISO 1133 Flow Rate Ratio Design Curves (Exercise 3):** Mapping shear-thinning index $n$ and relaxation time $\lambda$ onto shop-floor two-weight melt-indexer ratios $\mathrm{FRR} = I_{21.6} / I_{2.16}$."""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, models, polymers, tts"]),
    md(
        r"""## Exercise 1 — [Verify] Power-Law Extrapolation Uncertainty & Ferry vs. Doi-Edwards Tube Count $Z$

### Engineering & Mathematical Strategy

Above the critical entanglement molar mass $M_c$, Eq. 12.1 predicts $\eta_0(M_w; a) = \eta_c (M_w / M_c)^a$. Suppose a laboratory calibrates $(M_c, \eta_c, a)$ across intermediate wax and molding grades and extrapolates to a high-density polyethylene pipe grade at $M_w = 150\ \mathrm{kg/mol} = 1.50 \times 10^5\ \mathrm{g/mol}$, where $M_w / M_c \approx 38$. Perturbing the entangled scaling exponent by $\pm \Delta a$ multiplies the predicted zero-shear viscosity by an analytical leverage factor:

$$
\frac{\eta_0(M_w;\ a + \Delta a)}{\eta_0(M_w;\ a)} = \left(\frac{M_w}{M_c}\right)^{\Delta a}.
$$

Because $M_w / M_c \approx 38 \gg 1$, even a small literature uncertainty of $\Delta a = \pm 0.10$ produces a multiplicative swing of $38^{0.10} \approx 1.44$, or roughly $\pm 44\%$.

In the second half of the exercise, we compute the **number of entanglements per chain** $Z = M_w / M_e$ (dimensionless) for a polystyrene melt of $M_w = 250\ \mathrm{kg/mol}$ with rubbery plateau modulus $G_N^0 = 2.0 \times 10^5\ \mathrm{Pa}$ at $T = 190\ ^{\circ}\mathrm{C} = 463.15\ \mathrm{K}$ and melt density $\rho = 965\ \mathrm{kg/m^3}$. Check SI unit consistency in Eq. 12.2 before dividing into $M_w$:

$$
\frac{\rho R T}{G_N^0} = \frac{[\mathrm{kg/m^3}][\mathrm{J/(mol\cdot K)}][\mathrm{K}]}{[\mathrm{N/m^2}]} = \frac{\mathrm{kg\cdot N\cdot m / (m^3\cdot mol)}}{\mathrm{N/m^2}} = \mathrm{kg/mol}.
$$

`polymers.entanglement_molar_mass(2.0e5, 965.0, 463.15)` returns $M_e$ directly in $\mathrm{kg/mol}$, giving $18.58\ \mathrm{kg/mol}$ under Ferry and $14.86\ \mathrm{kg/mol}$ under Doi-Edwards, matching `Mw_ps_kg = 250.0` in $\mathrm{kg/mol}$. Because $M_{e,\mathrm{DE}} = \frac{4}{5} M_{e,\mathrm{Ferry}}$, the inferred tube segment count per chain obeys $Z_{\mathrm{DE}} / Z_{\mathrm{Ferry}} = (M_w / M_{e,\mathrm{DE}}) / (M_w / M_{e,\mathrm{Ferry}}) = 5/4 = 1.25$ identically."""
    ),
    code(
        r"""pe_df = pd.read_csv(datasets.path("polyethylene_eta0_vs_mw.csv"), comment="#")
Mw_obs = pe_df["Mw_g_mol"].to_numpy()
eta0_obs = pe_df["eta0_Pa_s"].to_numpy()

fit_mw = optimize.least_squares(
    lambda p: np.log10(polymers.zero_shear_viscosity(Mw_obs, 10.0 ** p[0], 10.0 ** p[1], p[2])) - np.log10(eta0_obs),
    x0=[3.6, 0.0, 3.3],
)
Mc_fit, etac_fit, a_fit = float(10.0 ** fit_mw.x[0]), float(10.0 ** fit_mw.x[1]), float(fit_mw.x[2])

Mw_target = 150.0e3
eta_nom = polymers.zero_shear_viscosity(Mw_target, Mc_fit, etac_fit, a_fit)
eta_lo = polymers.zero_shear_viscosity(Mw_target, Mc_fit, etac_fit, a_fit - 0.10)
eta_hi = polymers.zero_shear_viscosity(Mw_target, Mc_fit, etac_fit, a_fit + 0.10)
factor_hi = eta_hi / eta_nom

print(f"Predicted eta0 at 150 kg/mol: {eta_nom:.3e} Pa s (range [{eta_lo:.3e}, {eta_hi:.3e}] Pa s for da = +/-0.10, factor {factor_hi:.3f}x)")
assert np.isclose(factor_hi, (Mw_target / Mc_fit) ** 0.10, rtol=1e-12)
assert factor_hi > 1.35

Mw_ps_kg = 250.0
Me_ferry = polymers.entanglement_molar_mass(2.0e5, 965.0, 463.15, convention="ferry")
Me_de = polymers.entanglement_molar_mass(2.0e5, 965.0, 463.15, convention="doi_edwards")
Z_ferry = Mw_ps_kg / Me_ferry
Z_de = Mw_ps_kg / Me_de
print(f"PS 250 kg/mol entanglements per chain: Z_Ferry = {Z_ferry:.2f}, Z_DE = {Z_de:.2f} (ratio = {Z_de / Z_ferry:.4f})")
assert np.isclose(Z_de / Z_ferry, 1.25, rtol=1e-13)"""
    ),
    md(
        r"""### Engineering Interpretation

- At $M_w = 150\ \mathrm{kg/mol}$, the nominal predicted zero-shear viscosity is $\eta_0 = 1.785 \times 10^5\ \mathrm{Pa\cdot s}$, while a $\pm 0.10$ uncertainty in $a$ spans $[1.241 \times 10^5,\ 2.567 \times 10^5]\ \mathrm{Pa\cdot s}$ (a $1.438\times$ factor each way, or a $2.07\times$ total max/min bracket). Whenever sizing heavy-wall pipe dies for ultra-high-molar-mass grades, measure SAOS directly on the target grade rather than extrapolating power laws across two decades of $M_w$.
- For $250\ \mathrm{kg/mol}$ polystyrene at $190\ ^{\circ}\mathrm{C}$, Ferry's convention reports $Z_{\mathrm{Ferry}} = 13.46$ entanglements per chain whereas Doi-Edwards reports $Z_{\mathrm{DE}} = 16.82$ (exact $1.2500\times$ higher count). Because nonlinear tube-stretch relaxation times $\tau_{\mathrm{R}} = \tau_d / (3 Z)$ in molecular constitutive models (such as Rolie-Poly or Pom-Pom) scale explicitly with $Z$, substituting $Z_{\mathrm{Ferry}}$ into a Doi-Edwards code shifts the Rouse stretch Weissenberg threshold by $25\%$."""
    ),
    md(
        r"""## Exercise 2 — [Diagnose] Trading Melt Temperature Against Molar-Mass Drift in Extrusion

### Engineering & Mathematical Strategy

Semi-crystalline polyolefins tested far above their glass transition (where $T_g \approx -120\ ^{\circ}\mathrm{C}$ for polyethylene, tested at $190\ ^{\circ}\mathrm{C}$ melt temperature) obey Arrhenius temperature shifting (Chapter 05), where `tts.arrhenius(T2_K, Ea, T_ref=T1_K)` returns $\log_{10} a_T$:

$$
a_T(T_2;\ T_1) = \frac{\eta_0(M_w, T_2)}{\eta_0(M_w, T_1)} = \exp\left[\frac{E_a}{R}\left(\frac{1}{T_2} - \frac{1}{T_1}\right)\right],
$$

with $E_a = 30000\ \mathrm{J/mol}$ (always convert $\mathrm{kJ/mol}$ to $\mathrm{J/mol}$ to match $R = 8.3145\ \mathrm{J/(mol\cdot K)}$ gas-constant units), $T_1 = 463.15\ \mathrm{K}$, and $T_2 = 483.15\ \mathrm{K}$. Because $T_2 > T_1$, $a_T < 1$.

Now combine temperature thinning with entangled molar-mass thickening $\eta_0 \propto M_w^a$ at fixed iso-viscous target $\eta_0(M_{w,2}, T_2) = \eta_0(M_{w,1}, T_1)$:

$$
a_T \left(\frac{M_{w,2}}{M_c}\right)^a = \left(\frac{M_{w,1}}{M_c}\right)^a \implies \frac{M_{w,2}}{M_{w,1}} = a_T^{-1/a}.
$$

Because $a \approx 3.38$ sits in the denominator of the exponent $-1/a$, the compensable fractional increase in $M_w$ is compressed more than threefold relative to the thermal viscosity drop."""
    ),
    code(
        r"""Ea_pe = 30.0e3
T1_K = 190.0 + 273.15
T2_K = T1_K + 20.0

log10_aT = tts.arrhenius(T2_K, Ea=Ea_pe, T_ref=T1_K)
aT = 10.0**log10_aT
mw_ratio_max = aT ** (-1.0 / a_fit)

print(f"+20 K shift factor a_T(210 degC vs 190 degC) = {aT:.4f} ({100*(1 - aT):.1f}% viscosity reduction)")
print(f"Maximum compensable Mw increase at constant eta0: +{(mw_ratio_max - 1)*100:.2f}% (factor {mw_ratio_max:.4f}x)")

# Verify exact iso-viscous compensation at Mw1 = 100 kg/mol -> Mw2 = Mw1 * mw_ratio_max
eta_T1 = polymers.zero_shear_viscosity(100.0e3, Mc_fit, etac_fit, a_fit)
eta_T2_comp = aT * polymers.zero_shear_viscosity(100.0e3 * mw_ratio_max, Mc_fit, etac_fit, a_fit)
assert np.isclose(eta_T1, eta_T2_comp, rtol=1e-12)
assert 0.70 < aT < 0.76
assert 1.08 < mw_ratio_max < 1.12"""
    ),
    md(
        r"""### Engineering Interpretation

- Raising barrel and die zones by a full $+20\ \mathrm{K}$ from $190$ to $210\ ^{\circ}\mathrm{C}$ lowers LLDPE zero-shear viscosity by $27.6\%$ with $a_T = 0.7243$, which can compensate at most a **10.0 percent upward drift** in $M_w$ where $M_{w,2}/M_{w,1} = 1.1000$.
- **Plant Takeaway:** Linear polyethylenes have relatively low flow activation energy around $E_a \approx 28 - 32\ \mathrm{kJ/mol}$ (compared with $55 - 65\ \mathrm{kJ/mol}$ for long-chain-branched LDPE or $> 100\ \mathrm{kJ/mol}$ for amorphous polymers near $T_g$ transitions). Consequently, operators have very limited ability to "heat their way out" of an off-spec high-$M_w$ LLDPE or HDPE lot before hitting thermal oxidation, die drool, or film-bubble cooling bottlenecks."""
    ),
    md(
        r"""## Exercise 3 — [Extend — Implement It Yourself] Two-Load Flow Rate Ratio $\mathrm{FRR} = I_{21.6} / I_{2.16}$ vs. Shear-Thinning Index

### Engineering & Mathematical Strategy

From the ISO 1133 / ASTM D1238 mechanics in Eq. 12.3, increasing deadweight piston mass tenfold from $2.16\ \mathrm{kg}$ to $21.6\ \mathrm{kg}$ increases nominal wall shear stress by an exact factor of ten: $\tau_{w,21.6} = 10\ \tau_{w,2.16}$, stepping from $19.36\ \mathrm{kPa}$ up to $193.6\ \mathrm{kPa}$. Because extruded mass in $600\ \mathrm{s}$ at constant melt density $\rho_{\mathrm{melt}} = 740\ \mathrm{kg/m^3}$ is directly proportional to apparent wall shear rate $\dot\gamma_{\mathrm{app}}$, the two-load **Flow Rate Ratio** simplifies under a local constitutive model to

$$
\mathrm{FRR} = \frac{I_{21.6}}{I_{2.16}} = \frac{\dot\gamma(\tau_{w,21.6})}{\dot\gamma(\tau_{w,2.16})}.
$$

Two analytical bounds bracket every Carreau curve $\eta(\dot\gamma) = \eta_0 [1 + (\lambda\dot\gamma)^2]^{(n-1)/2}$ anchored through $I_{2.16} = 2.0\ \mathrm{g/(10\ min)}$ where $\dot\gamma_{\mathrm{lo}} = 4.99\ \mathrm{s}^{-1}$:
1. **Newtonian limit** where $n = 1$ or $\lambda \to 0$: Stress scales linearly with shear rate via $\tau = \eta_0\dot\gamma$, so multiplying stress by $10$ multiplies flow rate by $\mathrm{FRR} = 10.0$ identically.
2. **Asymptotic pure power-law ceiling** where $\lambda\dot\gamma_{\mathrm{lo}} \gg 1$: Stress scales as $\tau \propto \dot\gamma^n$, so multiplying stress by $10$ multiplies shear rate by $FRR_{\max}(n) = 10^{1/n}$ (for example, $10^{1/0.50} = 100$ at $n = 0.50$ index). At finite $\lambda$ (such as $\lambda = 1.0\ \mathrm{s}$ versus $\lambda = 0.1\ \mathrm{s}$ relaxation time), part of the $19.4 \to 194\ \mathrm{kPa}$ step is spent transitioning out of the Newtonian knee, keeping $\mathrm{FRR}(n, \lambda) < 10^{1/n}$."""
    ),
    code(
        r"""rho_pe = 740.0
mfi_base = 2.0
lam_fixed = 1.0
cond_lo = polymers.mfi_conditions(mfi_base, 2.16, rho_pe)
tau_lo = cond_lo["tau_w"]
rate_lo = cond_lo["rate_apparent"]
eta_lo_app = cond_lo["eta_apparent"]
tau_hi = polymers.mfi_conditions(mfi_base, 21.6, rho_pe)["tau_w"]


def simulate_frr(n_carreau: float, lam_val: float = lam_fixed) -> tuple[float, float]:
    eta0_matched = eta_lo_app / float(models.viscosity("carreau", rate_lo, 1.0, 0.0, lam_val, n_carreau))
    rate_hi = float(models.rate_from_stress("carreau", tau_hi, eta0_matched, 0.0, lam_val, n_carreau))
    mfi_hi = mfi_base * (rate_hi / rate_lo)
    return mfi_hi, mfi_hi / mfi_base


# 1. Exact Newtonian limit check (n = 1.0 -> FRR == 10.0)
_, frr_newt = simulate_frr(1.0)
assert np.isclose(frr_newt, 10.0, rtol=1e-12)

n_grid = np.linspace(0.25, 0.85, 25)
frr_lam1 = np.array([simulate_frr(float(nv), lam_val=1.0)[1] for nv in n_grid])
frr_lam01 = np.array([simulate_frr(float(nv), lam_val=0.1)[1] for nv in n_grid])
frr_powerlaw_limit = 10.0 ** (1.0 / n_grid)

# Monotonic decrease of FRR with increasing n, bounded above by pure power-law 10^(1/n)
assert np.all(np.diff(frr_lam1) < 0)
assert np.all(frr_lam1 <= frr_powerlaw_limit + 1e-9)
print(
    f"Newtonian FRR (n = 1.00) : {frr_newt:.2f}\n"
    f"Carreau FRR at n = 0.55  : {simulate_frr(0.55, 1.0)[1]:.1f} (lam = 1.0 s), {simulate_frr(0.55, 0.1)[1]:.1f} (lam = 0.1 s)\n"
    f"Carreau FRR at n = 0.30  : {simulate_frr(0.30, 1.0)[1]:.1f} (lam = 1.0 s), {simulate_frr(0.30, 0.1)[1]:.1f} (lam = 0.1 s)"
)

dT_grid = np.linspace(-20.0, 30.0, 100)
aT_curve = 10.0 ** tts.arrhenius(T1_K + dT_grid, Ea=Ea_pe, T_ref=T1_K)
mw_comp_pct = 100.0 * (aT_curve ** (-1.0 / a_fit) - 1.0)

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)

ax1.semilogy(n_grid, frr_powerlaw_limit, ":", color=COLORS["muted"], lw=1.3, label=r"Power-law ceiling $10^{1/n}$")
ax1.semilogy(n_grid, frr_lam1, "-", color=COLORS["crimson"], lw=1.7, label=r"Carreau ($\lambda = 1.0\ \mathrm{s}$, broad)")
ax1.semilogy(n_grid, frr_lam01, "--", color=COLORS["cobalt"], lw=1.6, label=r"Carreau ($\lambda = 0.1\ \mathrm{s}$, narrow)")
ax1.axhline(10.0, color=COLORS["ink"], ls="-.", lw=1.0, label="Newtonian baseline (10)")
ax1.set_xlabel(r"Carreau shear-thinning index, $n$ ($-$)")
ax1.set_ylabel(r"Flow Rate Ratio, $\mathrm{FRR}_{21.6/2.16}$ ($-$)")
ax1.set_ylim(7.0, 4.0e4)
ax1.legend(loc="upper right", fontsize=7.0)
panel_label(ax1, "(a)", "Flow Rate Ratio vs thinning index")

ax2.plot(dT_grid, mw_comp_pct, "-", color=COLORS["cobalt"], lw=1.7, label=r"Iso-viscous $M_w$ shift ($E_a = 30\ \mathrm{kJ/mol}$)")
ax2.axhline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
ax2.axvline(20.0, color=COLORS["crimson"], ls="--", lw=1.1, label=r"$+20\ \mathrm{K}$ extruder margin")
ax2.plot(20.0, 100.0 * (mw_ratio_max - 1.0), "o", ms=5.5, color=COLORS["crimson"])
ax2.set_xlabel(r"Melt temperature change, $T - 190\ ^{\circ}\mathrm{C}$ ($\mathrm{K}$)")
ax2.set_ylabel(r"Iso-viscous $M_w$ margin (%)")
ax2.set_ylim(-13.0, 18.0)
ax2.legend(loc="upper left", fontsize=7.1)
panel_label(ax2, "(b)", r"Arrhenius temperature vs $M_w$ margin")

show_figure(fig, "sol12_fig1")"""
    ),
    md(
        r"""### Engineering Interpretation & How to Read the Solution Figure

- **Panel (a) — Reading MWD Architecture from Two-Load FRR:** Every resin begins above the dash-dotted black Newtonian floor where $\mathrm{FRR} = 10.0$ and lies below the dotted grey pure power-law ceiling $10^{1/n}$. Notice how both parameters $(n, \lambda)$ shape $\mathrm{FRR} = I_{21.6}/I_{2.16}$: for a long-relaxation-tail resin with $\lambda = 1.0\ \mathrm{s}$ (solid crimson, where $\lambda\dot\gamma_{\mathrm{lo}} \approx 5.0$ already sits on the power-law slope at $2.16\ \mathrm{kg}$ load), $\mathrm{FRR}$ tracks $10^{1/n}$ closely, reaching $64.7$ at $n = 0.55$. For a short-relaxation-time metallocene resin with $\lambda = 0.1\ \mathrm{s}$ (dashed cobalt, where $\lambda\dot\gamma_{\mathrm{lo}} = 0.50$ still sits near the Newtonian plateau at $2.16\ \mathrm{kg}$ load), $\mathrm{FRR}$ is substantially lower, reaching $34.1$ at $n = 0.55$. Note that in real short-die $21.6\ \mathrm{kg}$ HLMI barrels, entrance pressure losses consume a larger share of $\Delta P$ at high rates, moderating experimental bimodal HDPE $\mathrm{FRR}$ values into the $60 - 150$ range versus $16 - 25$ for narrow metallocene grades.
- **Panel (b) — Narrow Thermal Operating Window for Molar-Mass Drift:** The nearly linear cobalt curve maps temperature adjustments $\Delta T \in [-20, +30]\ \mathrm{K}$ around $190\ ^{\circ}\mathrm{C}$ onto the maximum compensable percentage shift in weight-average molar mass $M_w$ at constant $\eta_0$. Even a $+30\ \mathrm{K}$ overheat to $220\ ^{\circ}\mathrm{C}$ absorbs only $+15\%$ upward drift in $M_w$, reinforcing why incoming MFI + FRR screening is far more effective than downstream extruder heater adjustments."""
    ),
]
