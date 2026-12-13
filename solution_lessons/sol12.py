"""Worked Solutions for Chapter 12: Polymer Melts and Solutions."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(12)
        + r"""

## Worked Solutions Overview

These self-verifying solutions correspond 1-to-1 with the three graded exercises in Chapter 12 (`Verify`, `Diagnose`, `Extend`), evaluating molar-mass extrapolation sensitivity, Arrhenius temperature-versus-$M_w$ compensation, and two-load ISO 1133 Flow Rate Ratio $\mathrm{FRR}$ diagnostics."""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, models, polymers, tts"]),
    md(
        r"""## Exercise 1 — [Verify] Power-Law Extrapolation Uncertainty & Ferry vs. Doi-Edwards Tube Count $Z$

**Engineering & Mathematical Strategy:**
Above $M_c$, $\eta_0(M_w; a) = \eta_c (M_w / M_c)^a$, so shifting the exponent by $\pm \Delta a$ multiplies the predicted zero-shear viscosity by $(M_w / M_c)^{\pm \Delta a}$. At $M_w = 150\ \mathrm{kg/mol} \approx 37.5\ M_c$, even $\Delta a = 0.10$ alters $\eta_0$ by $37.5^{0.10} \approx 1.44$, or about $\pm 44\%$ change. Meanwhile, because $M_{e,\mathrm{DE}} = \frac{4}{5}M_{e,\mathrm{Ferry}}$, the inferred entanglement count per chain $Z = M_w / M_e$ satisfies $Z_{\mathrm{DE}} / Z_{\mathrm{Ferry}} = 5/4 = 1.25$ identically."""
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
        r"""## Exercise 2 — [Diagnose] Trading Melt Temperature Against Molar-Mass Drift in Extrusion

**Engineering & Mathematical Strategy:**
For an Arrhenius melt above $T_m$, raising temperature from $T_1 = 463.15\ \mathrm{K}$ to $T_2 = 483.15\ \mathrm{K}$ scales zero-shear viscosity by $a_T = 10^{\log_{10} a_T} = \exp[(E_a / R)(1/T_2 - 1/T_1)] < 1$. Holding $\eta_0(M_{w,2}, T_2) = a_T\ \eta_0(M_{w,2}, T_1) = \eta_0(M_{w,1}, T_1)$ with $\eta_0 \propto M_w^{a}$ gives the maximum compensable molar-mass ratio $M_{w,2} / M_{w,1} = a_T^{-1/a}$."""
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
        r"""## Exercise 3 — [Extend — Implement It Yourself] Two-Load Flow Rate Ratio $\mathrm{FRR} = I_{21.6} / I_{2.16}$ vs. Shear-Thinning Index

**Engineering & Mathematical Strategy:**
Because nominal wall stress in Eq. 12.3 scales linearly with piston load, $\tau_{w,21.6} = 10\ \tau_{w,2.16}$, while MFI scales linearly with apparent wall shear rate $\dot\gamma_{\mathrm{app}}$ at fixed melt density $\rho_{\mathrm{melt}}$, the two-load Flow Rate Ratio reduces to $\mathrm{FRR} = I_{21.6} / I_{2.16} = \dot\gamma(\tau_{w,21.6}) / \dot\gamma(\tau_{w,2.16})$ under a local constitutive curve. For a Newtonian fluid where $n = 1$, $\dot\gamma \propto \tau_w$, yielding $\mathrm{FRR} = 10.0$ exactly; in the pure power-law limit where $\lambda\dot\gamma \gg 1$, $\dot\gamma \propto \tau_w^{1/n}$, approaching $\mathrm{FRR} \to 10^{1/n}$."""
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

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.15)

ax1.semilogy(n_grid, frr_powerlaw_limit, ":", color=COLORS["muted"], lw=1.3, label=r"Pure power-law ceiling $10^{1/n}$")
ax1.semilogy(n_grid, frr_lam1, "-", color=COLORS["crimson"], lw=1.7, label=r"Carreau ($\lambda = 1.0\ \mathrm{s}$, broad tail)")
ax1.semilogy(n_grid, frr_lam01, "--", color=COLORS["cobalt"], lw=1.6, label=r"Carreau ($\lambda = 0.1\ \mathrm{s}$, short tail)")
ax1.axhline(10.0, color=COLORS["ink"], ls="-.", lw=1.0, label="Newtonian baseline (FRR = 10)")
ax1.set_xlabel("Carreau shear-thinning index, $n$ (-)")
ax1.set_ylabel(r"Flow Rate Ratio, $\mathrm{FRR}_{21.6/2.16}$ (-)")
ax1.set_ylim(8.0, 2.2e4)
ax1.legend(loc="upper right", fontsize=7.2)
panel_label(ax1, "(a)", x=0.05, y=0.22)

ax2.plot(dT_grid, mw_comp_pct, "-", color=COLORS["cobalt"], lw=1.7, label=r"Iso-viscous $M_w$ shift ($E_a = 30\ \mathrm{kJ/mol}$)")
ax2.axhline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
ax2.axvline(20.0, color=COLORS["crimson"], ls="--", lw=1.1, label=r"$+20\ \mathrm{K}$ extruder margin")
ax2.plot(20.0, 100.0 * (mw_ratio_max - 1.0), "o", ms=5.5, color=COLORS["crimson"])
ax2.set_xlabel(r"Melt temperature change, $T - 190\ ^{\circ}\mathrm{C}$ (K)")
ax2.set_ylabel(r"Iso-viscous $M_w$ margin (%)")
ax2.legend(loc="lower right", fontsize=7.3)
panel_label(ax2, "(b)")

show_figure(fig, "sol12_fig1")"""
    ),
]
