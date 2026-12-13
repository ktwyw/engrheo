"""Worked Solutions for Chapter 05: Temperature Dependence and Time-Temperature Superposition."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(5)
        + r"""

## Exercise 1 — Reference-Temperature Invariance of WLF Constants (`Verify`)

**Engineering & Mathematical Strategy:**  
Starting from $\log_{10} a_T(T; T_{\mathrm{ref}}) = -C_1 (T - T_{\mathrm{ref}}) / (C_2 + T - T_{\mathrm{ref}})$, shifting the reference temperature to $T_{\mathrm{new}}$ divides every shift factor by $a_T(T_{\mathrm{new}}; T_{\mathrm{ref}})$, which subtracts $\log_{10} a_T(T_{\mathrm{new}}; T_{\mathrm{ref}})$ in base-10 logarithms. Combining the two rational fractions algebraically yields an identical WLF form with transformed constants:

$$C_{2,\mathrm{new}} = C_2 + T_{\mathrm{new}} - T_{\mathrm{ref}}, \qquad C_{1,\mathrm{new}} = \frac{C_1 C_2}{C_{2,\mathrm{new}}}$$

Thus $C_{1,\mathrm{new}} C_{2,\mathrm{new}} = C_1 C_2 = B / \ln 10$ and $T_{\mathrm{new}} - C_{2,\mathrm{new}} = T_{\mathrm{ref}} - C_2 = T_0$ remain exact material invariants.
"""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, oscillatory, tts", "from engrheo import viscoelastic as ve"]),
    code(
        r"""def wlf_shift_scratch(T, C1: float, C2: float, T_ref: float):
    dT = np.asarray(T, dtype=float) - T_ref
    return -C1 * dT / (C2 + dT)


def wlf_re_reference(C1: float, C2: float, T_ref: float, T_new: float) -> tuple[float, float]:
    C2_new = C2 + (T_new - T_ref)
    if C2_new <= 0.0:
        raise ValueError("New reference temperature lies at or below the Vogel singularity T0.")
    C1_new = C1 * C2 / C2_new
    return float(C1_new), float(C2_new)


C1_170, C2_170, T_ref_170 = 8.86, 101.6, 443.15
T_ref_200 = 473.15
C1_200, C2_200 = wlf_re_reference(C1_170, C2_170, T_ref_170, T_ref_200)

T_grid = np.linspace(423.15, 493.15, 71)  # 150 C to 220 C
la_via_diff = wlf_shift_scratch(T_grid, C1_170, C2_170, T_ref_170) - wlf_shift_scratch(T_ref_200, C1_170, C2_170, T_ref_170)
la_via_new = wlf_shift_scratch(T_grid, C1_200, C2_200, T_ref_200)
la_via_lib = tts.wlf(T_grid, C1_200, C2_200, T_ref_200)

max_diff = float(np.max(np.abs(la_via_diff - la_via_new)))
print(f"Transformed WLF constants at 200 C (473.15 K): C1_new = {C1_200:.4f}, C2_new = {C2_200:.2f} K")
print(f"Invariant product C1*C2: {C1_170 * C2_170:.4f} vs. {C1_200 * C2_200:.4f}")
print(f"Invariant Vogel temperature T0: {T_ref_170 - C2_170:.2f} K vs. {T_ref_200 - C2_200:.2f} K")
print(f"Max |log10 aT discrepancy| across 150..220 C: {max_diff:.3e}")

assert np.isclose(C1_170 * C2_170, C1_200 * C2_200, rtol=1e-14)
assert np.isclose(T_ref_170 - C2_170, T_ref_200 - C2_200, atol=1e-12)
assert max_diff < 1.0e-13
assert np.allclose(la_via_new, la_via_lib, rtol=1e-14, atol=1e-14)
"""
    ),
    md(
        r"""
## Exercise 2 — Hot-Range Arrhenius Extrapolation Bias & Mold-Cooling Sensitivity (`Diagnose`)

**Engineering & Mathematical Strategy:**  
We isolate the hot sub-window $T \ge 333.15\ \mathrm{K}$ spanning $60$ to $120\ ^{\circ}\mathrm{C}$ of `engine_oil_viscosity_temperature.csv`, regress $\ln\eta$ linearly against $1/T$, and extrapolate down to $273.15\ \mathrm{K}$ at $0\ ^{\circ}\mathrm{C}$ alongside the full-range VFT fit. For the polystyrene melt, we fit WLF constants to `polystyrene_frequency_sweeps.csv` at $T_{\mathrm{ref}} = 443.15\ \mathrm{K}$ and evaluate $\tau_{\max}(T) = 20.0 a_T(T)\ \mathrm{s}$ at $220\ ^{\circ}\mathrm{C}$ and $150\ ^{\circ}\mathrm{C}$.
"""
    ),
    code(
        r"""oil_df = pd.read_csv(datasets.path("engine_oil_viscosity_temperature.csv"), comment="#")
T_oil_K = oil_df["temperature_C"].to_numpy() + 273.15
eta_oil = oil_df["viscosity_Pa_s"].to_numpy()

hot_mask = T_oil_K >= 333.15
b_hot, lnA_hot = np.polyfit(1.0 / T_oil_K[hot_mask], np.log(eta_oil[hot_mask]), 1)
Ea_hot_kJ = b_hot * tts.R_GAS / 1000.0
eta0_arr_hot = float(np.exp(lnA_hot + b_hot / 273.15))

vft_p, _ = optimize.curve_fit(
    lambda T_, lnA, B, T0: lnA + B / (T_ - T0),
    T_oil_K,
    np.log(eta_oil),
    p0=[-10.0, 1000.0, 150.0],
    bounds=([-30.0, 10.0, 1.0], [10.0, 2.0e4, 272.0]),
)
eta0_vft = float(np.exp(vft_p[0] + vft_p[1] / (273.15 - vft_p[2])))
ratio_hot_to_actual = eta0_arr_hot / float(eta_oil[0])

# Polystyrene WLF relaxation sensitivity across a non-isothermal mold (220 C core vs. 150 C chilled skin)
melt_df = pd.read_csv(datasets.path("polystyrene_frequency_sweeps.csv"), comment="#")
curves_ps = {
    float(T_C) + 273.15: (g["omega_rad_s"].to_numpy(), g[["G_storage_Pa", "G_loss_Pa"]].to_numpy())
    for T_C, g in melt_df.groupby("temperature_C")
}
mc_ps = tts.master_curve(curves_ps, 443.15)
temps_ps = np.array(sorted(curves_ps))
wlf_ps = tts.fit_wlf(temps_ps, [mc_ps["log10_aT"][T_K] for T_K in temps_ps], 443.15)

aT_220 = 10.0 ** tts.wlf(220.0 + 273.15, wlf_ps["C1"], wlf_ps["C2"], 443.15)
aT_150 = 10.0 ** tts.wlf(150.0 + 273.15, wlf_ps["C1"], wlf_ps["C2"], 443.15)
tau_220, tau_150 = 20.0 * aT_220, 20.0 * aT_150
skin_to_core_ratio = tau_150 / tau_220

print(f"Hot-range Arrhenius (60..120 C): Ea = {Ea_hot_kJ:.1f} kJ/mol")
print(f"Cold-start 0 C viscosity: actual = {eta_oil[0]:.3f} Pa s, hot-Arrhenius = {eta0_arr_hot:.3f} Pa s (ratio = {ratio_hot_to_actual:.3f})")
print(f"Polystyrene longest relaxation time: {tau_220:.3e} s at 220 C vs. {tau_150:.1f} s at 150 C (ratio = {skin_to_core_ratio:.2e})")

assert ratio_hot_to_actual < 0.45, "Hot-range Arrhenius extrapolation severely underpredicts 0 C viscosity"
assert abs(eta0_vft - eta_oil[0]) / eta_oil[0] < 0.02
assert skin_to_core_ratio > 5.0e4
"""
    ),
    md(
        r"""
## Exercise 3 — Detecting Thermorheological Complexity on a van Gurp-Palmen Plot (`Extend`)

**Engineering & Mathematical Strategy:**  
For each mode $i \in \{1, 2\}$, we scale relaxation times independently by $\tau_i(T) = \tau_{i,\mathrm{ref}} \exp[(E_{a,i}/R)(1/T - 1/T_{\mathrm{ref}})]$ across $T \in \{150, 165, 180, 195, 210\}\ ^{\circ}\mathrm{C}$ and evaluate $G'(\omega, T), G''(\omega, T)$ via `ve.moduli`. Interpolating $\delta(\lvert G^{\ast}\rvert, T)$ at the common modulus level $\lvert G^{\ast}\rvert_{\mathrm{probe}} = 3.0\times 10^4\ \mathrm{Pa}$ yields near-zero spread $\Delta\delta \approx 0^{\circ}$ when $E_{a,1} = E_{a,2}$ and a large multi-degree bifurcation when $E_{a,1} \ne E_{a,2}$. Figure `sol05_fig1` summarizes both the cold-start Arrhenius extrapolation failure and the van Gurp-Palmen complexity gate.
"""
    ),
    code(
        r"""g_two = np.array([2.0e5, 4.0e4])
tau_ref_two = np.array([0.02, 2.0])
T_ref_two = 443.15
T_set_C = np.array([150.0, 165.0, 180.0, 195.0, 210.0])
T_set_K = T_set_C + 273.15
w_sweep = np.logspace(-2, 3, 180)
G_probe = 3.0e4


def simulate_vgp_family(Ea_pair_kJ: tuple[float, float]) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    curves_vgp = []
    deltas_at_probe = []
    for T_K in T_set_K:
        shifts = np.array([10.0 ** tts.arrhenius(T_K, Ea * 1000.0, T_ref_two) for Ea in Ea_pair_kJ])
        gp, gpp = ve.moduli(g_two, tau_ref_two * shifts, w_sweep)
        cq = oscillatory.complex_quantities(w_sweep, gp, gpp)
        Gs, d_deg = cq["G_star"], cq["delta_deg"]
        ord_g = np.argsort(Gs)
        curves_vgp.append((Gs[ord_g], d_deg[ord_g]))
        deltas_at_probe.append(float(np.interp(np.log10(G_probe), np.log10(Gs[ord_g]), d_deg[ord_g])))
    spread_deg = float(np.max(deltas_at_probe) - np.min(deltas_at_probe))
    return curves_vgp, spread_deg


vgp_simple, spread_simple = simulate_vgp_family((85.0, 85.0))
vgp_complex, spread_complex = simulate_vgp_family((45.0, 135.0))

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

T_fine_C = np.linspace(0.0, 120.0, 200)
T_fine_K = T_fine_C + 273.15
ax1.semilogy(T_oil_K - 273.15, eta_oil, "o", mfc="none", mec=COLORS["ink"], mew=1.2, label="synthetic observations")
ax1.semilogy(T_fine_C, np.exp(vft_p[0] + vft_p[1] / (T_fine_K - vft_p[2])), "-", color=COLORS["cobalt"], label="full VFT fit")
ax1.semilogy(T_fine_C, np.exp(lnA_hot + b_hot / T_fine_K), "--", color=COLORS["crimson"], label="hot Arrhenius (60-120 C)")
ax1.axvspan(60.0, 120.0, color=COLORS["ice"], alpha=0.65, label="calibration window")
ax1.set(xlabel=r"Temperature $T$ ($^{\circ}$C)", ylabel=r"Dynamic viscosity $\eta$ (Pa$\cdot$s)")
ax1.legend(loc="upper right", fontsize=7.4)
panel_label(ax1, "(a)", x=0.04, y=0.22)

cols5 = palette(len(T_set_C))
for idx, ((Gs_s, dd_s), (Gs_c, dd_c)) in enumerate(zip(vgp_simple, vgp_complex)):
    ax2.semilogx(Gs_s, dd_s, "-", color=COLORS["ink"], lw=1.6 if idx == 0 else 0.7, alpha=0.85 if idx == 0 else 0.3,
                 label="simple (85, 85 kJ/mol)" if idx == 0 else None)
    ax2.semilogx(Gs_c, dd_c, "--", color=cols5[idx], lw=1.4, label=f"complex {T_set_C[idx]:.0f}" + r"$^{\circ}$C")
ax2.axvline(G_probe, color=COLORS["muted"], ls=":", lw=1.0)
ax2.set(xlabel=r"Complex modulus $|G^{\ast}|$ (Pa)", ylabel=r"Phase angle $\delta$ (deg)", xlim=(5e2, 2.5e5), ylim=(5.0, 92.0))
ax2.legend(loc="lower left", fontsize=7.0, ncol=2)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "sol05_fig1")

print(f"Van Gurp-Palmen spread at |G*| = 30 kPa: simple = {spread_simple:.4f} deg, complex = {spread_complex:.2f} deg")
assert spread_simple < 0.05
assert spread_complex > 15.0
"""
    ),
]
