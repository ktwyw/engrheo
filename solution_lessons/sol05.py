"""Worked Solutions for Chapter 05: Temperature Dependence and Time-Temperature Superposition."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(5)
        + r"""

## Exercise 1 — Reference-Temperature Invariance of WLF Constants (`Verify`)

**Engineering & Mathematical Strategy:**  
Polymer handbooks and resin datasheets frequently tabulate Williams-Landel-Ferry (WLF) parameters $(C_1, C_2)$ referenced to the glass-transition temperature $T_g$, whereas process simulation packages require shift factors referenced to a melt processing temperature $T_{\mathrm{new}}$ such as $200\ ^{\circ}\mathrm{C}$. Re-fitting raw shift data is unnecessary when we transform $(C_1, C_2)$ analytically.

By definition of the horizontal shift factor $a_T(T; T_{\mathrm{ref}}) = \tau_i(T) / \tau_i(T_{\mathrm{ref}})$, changing the reference temperature from $T_{\mathrm{ref}}$ to $T_{\mathrm{new}}$ rescales every shift factor by a constant divisor:

$$a_T(T; T_{\mathrm{new}}) = \frac{\tau_i(T)}{\tau_i(T_{\mathrm{new}})} = \frac{a_T(T; T_{\mathrm{ref}})}{a_T(T_{\mathrm{new}}; T_{\mathrm{ref}})} \implies \log_{10} a_T(T; T_{\mathrm{new}}) = \log_{10} a_T(T; T_{\mathrm{ref}}) - \log_{10} a_T(T_{\mathrm{new}}; T_{\mathrm{ref}})$$

Let $\Delta T \equiv T - T_{\mathrm{ref}}$ and $\Delta T_0 \equiv T_{\mathrm{new}} - T_{\mathrm{ref}}$, so $T - T_{\mathrm{new}} = \Delta T - \Delta T_0$. Substituting Eq. (5.4) for both terms and placing the difference over a common denominator gives:

$$\log_{10} a_T(T; T_{\mathrm{new}}) = -\frac{C_1 \Delta T}{C_2 + \Delta T} + \frac{C_1 \Delta T_0}{C_2 + \Delta T_0} = \frac{-C_1 \Delta T(C_2 + \Delta T_0) + C_1 \Delta T_0(C_2 + \Delta T)}{(C_2 + \Delta T_0)(C_2 + \Delta T)} = -\frac{C_1 C_2 (\Delta T - \Delta T_0)}{(C_2 + \Delta T_0)\left[(C_2 + \Delta T_0) + (\Delta T - \Delta T_0)\right]}$$

Recognizing $\Delta T - \Delta T_0 = T - T_{\mathrm{new}}$, this expression has the exact functional form of Eq. (5.4) at $T_{\mathrm{new}}$ with transformed constants:

$$C_{2,\mathrm{new}} = C_2 + T_{\mathrm{new}} - T_{\mathrm{ref}}, \qquad C_{1,\mathrm{new}} = \frac{C_1 C_2}{C_{2,\mathrm{new}}}$$

Two immediate physical checks guard our implementation:
1. **Singularity guard:** Because $T_0 = T_{\mathrm{ref}} - C_2$, the condition $C_{2,\mathrm{new}} > 0$ is identical to $T_{\mathrm{new}} > T_0$; our function must raise `ValueError` if an analyst attempts to place $T_{\mathrm{new}}$ at or below the Vogel free-volume singularity.
2. **Exact algebraic invariants:** Multiplying the transformed parameters yields $C_{1,\mathrm{new}} C_{2,\mathrm{new}} = C_1 C_2 = B / \ln 10$ (in $\mathrm{K}$ units), and subtracting $C_{2,\mathrm{new}}$ from $T_{\mathrm{new}}$ yields $T_{\mathrm{new}} - C_{2,\mathrm{new}} = T_{\mathrm{ref}} - C_2 = T_0$ (in $\mathrm{K}$ units).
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
print(f"Invariant product C1*C2: {C1_170 * C2_170:.4f} K vs. {C1_200 * C2_200:.4f} K")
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
### Engineering Interpretation — Exercise 1

- **Physical meaning of shifted parameters:** Raising the reference temperature by $+30\ \mathrm{K}$ from $170\ ^{\circ}\mathrm{C}$ [$443.15\ \mathrm{K}$] to $200\ ^{\circ}\mathrm{C}$ [$473.15\ \mathrm{K}$] moves the reference state $30\ \mathrm{K}$ farther above the underlying Vogel singularity $T_0 = 341.55\ \mathrm{K}$, expanding $C_2$ from $101.60\ \mathrm{K}$ to $131.60\ \mathrm{K}$ while shrinking $C_1$ proportionally from $8.8600$ down to $6.8402$. Because $C_1 / C_2$ sets the local slope $-d(\log_{10} a_T)/dT|_{T_{\mathrm{ref}}} = C_1 / C_2$, increasing $C_2$ and decreasing $C_1$ reflects the gentler thermal sensitivity of the melt at $200\ ^{\circ}\mathrm{C}$ compared with $170\ ^{\circ}\mathrm{C}$.
- **Industrial audit tip:** Never copy "universal" WLF numbers [$C_1 \approx 17.44, C_2 \approx 51.6\ \mathrm{K}$, which apply *only* when $T_{\mathrm{ref}} \approx T_g$] directly into a melt-extrusion solver whose reference temperature is set to $200\ ^{\circ}\mathrm{C}$ without applying `wlf_re_reference`; doing so misplaces $T_0$ by roughly $100\ \mathrm{K}$ and overpredicts thermal sensitivity in the die by orders of magnitude.

---

## Exercise 2 — Hot-Range Arrhenius Extrapolation Bias & Mold-Cooling Sensitivity (`Diagnose`)

**Engineering & Mathematical Strategy:**  
This diagnostic exercise quantifies two high-consequence thermal non-idealities in industrial design:

1. **Cold-start viscosity bias of hot-window Arrhenius calibration:** Suppose an engineer tests `engine_oil_viscosity_temperature.csv` exclusively across the warm sump window $60\ ^{\circ}\mathrm{C} \le T \le 120\ ^{\circ}\mathrm{C}$ [$333.15\ \mathrm{K} \le T \le 393.15\ \mathrm{K}$]. Regressing $\ln\eta = \ln A_{\mathrm{hot}} + (E_{a,\mathrm{hot}}/R)(1/T)$ yields a straight line tangential to the shallow high-temperature portion of the VFT curve. Evaluating $\eta_{\mathrm{Arr,hot}}(273.15\ \mathrm{K})$ against the actual $0\ ^{\circ}\mathrm{C}$ observation (and the full-range pole-bounded VFT fit) measures the multiplicative underprediction factor $\eta_{\mathrm{Arr,hot}}(0\ ^{\circ}\mathrm{C}) / \eta_{\mathrm{obs}}(0\ ^{\circ}\mathrm{C})$.
2. **Non-isothermal injection-mold skin-to-core relaxation ratio:** During injection molding of polystyrene, hot core melt enters at $T_{\mathrm{core}} = 220\ ^{\circ}\mathrm{C}$ [$493.15\ \mathrm{K}$] while melt contacting chilled cavity steel cools rapidly through $T_{\mathrm{skin}} = 150\ ^{\circ}\mathrm{C}$ [$423.15\ \mathrm{K}$]. After constructing the master curve and fitting WLF parameters at $T_{\mathrm{ref}} = 443.15\ \mathrm{K}$, the longest terminal relaxation mode $\tau_{\max}(T) = a_T(T) \tau_{\max}(T_{\mathrm{ref}})$ [with $\tau_{\max}(443.15\ \mathrm{K}) = 20.0\ \mathrm{s}$] scales across the cavity thickness by the ratio $\tau_{\max}(150\ ^{\circ}\mathrm{C}) / \tau_{\max}(220\ ^{\circ}\mathrm{C}) = a_T(150\ ^{\circ}\mathrm{C}) / a_T(220\ ^{\circ}\mathrm{C})$.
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
### Engineering Interpretation — Exercise 2

- **Lubrication pump sizing consequence:** Fitting an Arrhenius slope across $60$ to $120\ ^{\circ}\mathrm{C}$ yields an apparent barrier of only $E_{a,\mathrm{hot}} \approx 29.2\ \mathrm{kJ/mol}$, predicting a $0\ ^{\circ}\mathrm{C}$ viscosity of $0.331\ \mathrm{Pa\cdot s}$ against the true $1.011\ \mathrm{Pa\cdot s}$—just $32.8\%$ **of actual resistance** (a $3.1\times$ underprediction). A gear pump or pipe suction line sized from hot-range Arrhenius extrapolation will stall or cavitate during winter startup, whereas the VFT fit tracks $0\ ^{\circ}\mathrm{C}$ viscosity within $1\%$.
- **Molded-part residual stress & birefringence:** Between the $220\ ^{\circ}\mathrm{C}$ melt core and the $150\ ^{\circ}\mathrm{C}$ chilled cavity skin, the longest relaxation mode stretches from $\tau_{\max}(220\ ^{\circ}\mathrm{C}) \approx 0.0244\ \mathrm{s}$ (which relaxes completely during a $1\ \mathrm{s}$ packing hold) to $\tau_{\max}(150\ ^{\circ}\mathrm{C}) \approx 2890\ \mathrm{s}$ (forty-eight minutes)—an amplification factor of $1.19\times 10^5$. Shear-stretched chains in the chilled skin cannot relax before vitrification, locking in frozen molecular orientation, optical birefringence, and anisotropic warpage near the gate.

---

## Exercise 3 — Detecting Thermorheological Complexity on a van Gurp-Palmen Plot (`Extend`)

**Engineering & Mathematical Strategy:**  
To design an automated quality-control gate that accepts or rejects time-temperature superposition *prior* to horizontal shifting, we synthesize a two-mode Maxwell liquid at reference temperature $T_{\mathrm{ref}} = 443.15\ \mathrm{K}$ [$170\ ^{\circ}\mathrm{C}$] with fast mode $(g_1 = 2.0\times 10^5\ \mathrm{Pa},\ \tau_{1,\mathrm{ref}} = 0.02\ \mathrm{s})$ and slow mode $(g_2 = 4.0\times 10^4\ \mathrm{Pa},\ \tau_{2,\mathrm{ref}} = 2.0\ \mathrm{s})$. At each temperature $T \in \{150, 165, 180, 195, 210\}\ ^{\circ}\mathrm{C}$, each mode shifts according to its own Arrhenius activation energy $E_{a,i}$:

$$\tau_i(T) = \tau_{i,\mathrm{ref}} \times 10^{\log_{10} a_{T,i}(T)}, \qquad \log_{10} a_{T,i}(T) = \frac{E_{a,i}}{R \ln 10}\left(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\right)$$

Why evaluate the transverse spread $\Delta\delta = \max_T \delta(\lvert G^{\ast}\rvert_{\mathrm{probe}}, T) - \min_T \delta(\lvert G^{\ast}\rvert_{\mathrm{probe}}, T)$ at $\lvert G^{\ast}\rvert_{\mathrm{probe}} = 3.0\times 10^4\ \mathrm{Pa}$? That modulus magnitude sits squarely in the inter-mode transition zone between $g_2 = 40\ \mathrm{kPa}$ and $g_1 + g_2 = 240\ \mathrm{kPa}$, where the spacing ratio $\tau_2(T)/\tau_1(T)$ directly controls the depth of the phase-angle valley:
- **Simple fluid (**$E_{a,1} = E_{a,2} = 85\ \mathrm{kJ/mol}$**):** The mode-separation ratio $\tau_2(T)/\tau_1(T) = 100$ is independent of $T$, so $\delta(\lvert G^{\ast}\rvert)$ collapses onto a single curve with $\Delta\delta = 0^{\circ}$ identically [up to tiny log-linear interpolation discretization $< 0.05^{\circ}$].
- **Complex fluid (**$E_{a,1} = 45\ \mathrm{kJ/mol},\ E_{a,2} = 135\ \mathrm{kJ/mol}$**):** Cooling widens $\tau_2(T)/\tau_1(T)$ while heating compresses the two modes together, causing the phase-angle valley to deepen at low temperatures and flatten at high temperatures, opening a multi-degree transverse spread $\Delta\delta > 15^{\circ}$ at $\lvert G^{\ast}\rvert = 30\ \mathrm{kPa}$. Because $\lvert G^{\ast}(\omega)\rvert$ increases monotonically with $\omega$ for any passive Prony spectrum, sorting by $\lvert G^{\ast}\rvert$ and interpolating $\delta$ linearly against $\log_{10}\lvert G^{\ast}\rvert$ yields a clean scalar acceptance metric.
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

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

T_fine_C = np.linspace(0.0, 120.0, 200)
T_fine_K = T_fine_C + 273.15
ax1.semilogy(T_oil_K - 273.15, eta_oil, "o", mfc="none", mec=COLORS["ink"], mew=1.2, label="synthetic observations")
ax1.semilogy(T_fine_C, np.exp(vft_p[0] + vft_p[1] / (T_fine_K - vft_p[2])), "-", color=COLORS["cobalt"], label="full VFT fit")
ax1.semilogy(
    T_fine_C,
    np.exp(lnA_hot + b_hot / T_fine_K),
    "--",
    color=COLORS["crimson"],
    label=r"hot Arrhenius (60-120 $^{\circ}\mathrm{C}$)",
)
ax1.axvspan(60.0, 120.0, color=COLORS["ice"], alpha=0.65, label="calibration window")
ax1.set(
    xlabel=r"Temperature $T$ ($^{\circ}$C)",
    ylabel=r"Dynamic viscosity $\eta$ (Pa$\cdot$s)",
    ylim=(4.0e-3, 2.2),
)
ax1.legend(loc="lower left", fontsize=7.4)
panel_label(ax1, "(a)", "Cold-start Arrhenius bias")

cols5 = palette(len(T_set_C))
for idx, ((Gs_s, dd_s), (Gs_c, dd_c)) in enumerate(zip(vgp_simple, vgp_complex)):
    ax2.semilogx(
        Gs_s,
        dd_s,
        "-",
        color=COLORS["ink"],
        lw=1.6 if idx == 0 else 0.7,
        alpha=0.85 if idx == 0 else 0.3,
        label="simple (85, 85 kJ/mol)" if idx == 0 else None,
    )
    ax2.semilogx(Gs_c, dd_c, "--", color=cols5[idx], lw=1.4, label=f"complex {T_set_C[idx]:.0f}" + r"$^{\circ}$C")
ax2.axvline(G_probe, color=COLORS["muted"], ls=":", lw=1.0)
ax2.set(
    xlabel=r"Complex modulus $|G^{\ast}|$ (Pa)",
    ylabel=r"Phase angle $\delta$ (deg)",
    xlim=(3.0e2, 2.5e5),
    ylim=(5.0, 94.0),
)
ax2.legend(loc="lower left", fontsize=7.1, ncol=1)
panel_label(ax2, "(b)", "Van Gurp-Palmen complexity gate")

show_figure(fig, "sol05_fig1")

print(f"Van Gurp-Palmen spread at |G*| = 30 kPa: simple = {spread_simple:.4f} deg, complex = {spread_complex:.2f} deg")
assert spread_simple < 0.05
assert spread_complex > 15.0
"""
    ),
    md(
        r"""
### Engineering Interpretation — Exercise 3

- **Quantitative TTS acceptance rule:** In the thermorheologically simple system [$85, 85\ \mathrm{kJ/mol}$], the five isothermal phase-angle curves superpose with a numerical interpolation spread of only $\Delta\delta = 0.0084^{\circ}$, whereas assigning distinct activation energies [$45\ \mathrm{kJ/mol}$ fast backbone vs. $135\ \mathrm{kJ/mol}$ slow branched/network mode] opens a $23.37^{\circ}$ **transverse gap** at $\lvert G^{\ast}\rvert = 30\ \mathrm{kPa}$. In automated laboratory pipelines (such as Chapter 17), enforcing a threshold of $\Delta\delta \le 1.5^{\circ}$ to $2.0^{\circ}$ across overlapping $\lvert G^{\ast}\rvert / b_T$ bins reliably flags long-chain branching, phase separation, or thermal cross-linking drift before an invalid master curve reaches downstream process design.

### How to Read the Solution Figure (`sol05_fig1`)

- **Panel (a) — Cold-start Arrhenius bias:** Dynamic viscosity is plotted directly against Celsius temperature from $0\ ^{\circ}\mathrm{C}$ to $120\ ^{\circ}\mathrm{C}$. Inside the shaded ice-blue calibration window [$60$ to $120\ ^{\circ}\mathrm{C}$], the dashed crimson hot-range Arrhenius curve and the solid cobalt VFT curve are virtually indistinguishable. Below $50\ ^{\circ}\mathrm{C}$, however, cooperative free-volume contraction bends the true observations (open black circles) and VFT curve sharply upward, leaving the dashed Arrhenius extrapolation nearly a factor of three too low at $0\ ^{\circ}\mathrm{C}$.
- **Panel (b) — Van Gurp-Palmen complexity gate:** All five temperatures of the thermorheologically simple fluid collapse onto the single solid black reference trajectory with a fixed intermediate plateau minimum near $\lvert G^{\ast}\rvert \approx 4\times 10^4\ \mathrm{Pa}$. By contrast, the five dashed colored trajectories of the thermorheologically complex fluid fan wildly apart across the vertical dotted probe line at $\lvert G^{\ast}\rvert = 3.0\times 10^4\ \mathrm{Pa}$: at $150\ ^{\circ}\mathrm{C}$ (plum), the slow $135\ \mathrm{kJ/mol}$ mode separates far from the fast $45\ \mathrm{kJ/mol}$ mode, carving a deep elastic valley down to $\delta \approx 16^{\circ}$, whereas at $210\ ^{\circ}\mathrm{C}$ (carmine) the faster-accelerating slow mode catches up to the fast mode and lifts the valley above $\delta \approx 44^{\circ}$.
"""
    ),
]
