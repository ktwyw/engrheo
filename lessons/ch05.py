"""Chapter 05: Temperature Dependence and Time-Temperature Superposition."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(5)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Temperature is frequently the strongest process variable acting on complex fluids. A multigrade engine lubricant thickens by more than two orders of magnitude between normal bearing operation at $100\ ^{\circ}\mathrm{C}$ and winter cranking at $0\ ^{\circ}\mathrm{C}$, while an amorphous polymer melt near its glass transition can double its viscosity over a temperature drop of only $3$ to $5\ \mathrm{K}$. Small thermal gradients across an extrusion die lip, injection-mold runner, or coating roll therefore translate directly into large variations in pressure drop, flow distribution, and frozen-in molecular orientation.

Temperature sensitivity also provides an experimental lever in rotational rheometry. Standard mechanical frequency sweeps cover roughly three decades of angular frequency, typically $0.1 \le \omega \le 100\ \mathrm{rad/s}$: lower frequencies require prohibitively long acquisition times where thermal degradation or solvent loss intervenes, whereas higher frequencies run into motor inertia and sample-wavelength limits. For **thermorheologically simple** materials, changing temperature rescales every molecular relaxation time by a common horizontal shift factor $a_T$ and rescales entropic modulus magnitudes by a gentle vertical factor $b_T$. Superposing isothermal sweeps onto a single reference temperature $T_{\mathrm{ref}}$ extends the accessible dynamic window across seven or more decades without specialized high-frequency hardware.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Contrast constant-barrier Arrhenius activation against cooperative Vogel-Fulcher-Tammann (VFT) and Williams-Landel-Ferry (WLF) free-volume scaling, incorporate the entropic vertical shift $b_T = (\rho T)/(\rho_{\mathrm{ref}} T_{\mathrm{ref}})$, and diagnose thermorheological complexity on a shift-free van Gurp-Palmen diagram of $\delta$ versus $\lvert G^{\ast}\rvert$.
- **Algorithmic & Practical:** Implement pairwise log-log horizontal curve shifting from scratch in NumPy/SciPy, chain isothermal sweeps into a master curve, and fit WLF and VFT parameters while enforcing singularity bounds.
- **Verification:** Recover known VFT and WLF generating parameters on noisy synthetic benchmarks, quantify the systematic cold-start bias of hot-range Arrhenius extrapolations, and verify master-curve shifting against `engrheo.tts`.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Thermally Activated Hopping vs. Cooperative Free-Volume Divergence

When viscous flow is governed by local molecular hops over an invariant energy barrier $E_a$ (as in simple molecular liquids far above vitrification, or polyolefin melts well above their glass-transition temperature $T_g$ in kelvin), the zero-shear viscosity $\eta(T)$ and horizontal time-temperature shift factor $a_T = \eta_0(T) / [b_T \eta_0(T_{\mathrm{ref}})]$ follow the **Arrhenius law**:

$$\eta(T) = A \exp\left(\frac{E_a}{R T}\right), \qquad \log_{10} a_T = \frac{E_a}{R \ln 10}\left(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\right) \tag{5.1}$$

where $T$ is absolute temperature in kelvin and $R = 8.31446\ \mathrm{J/(mol\cdot K)}$ is the universal gas constant. On an Arrhenius plot of $\ln \eta$ against $1/T$, Eq. (5.1) produces a straight line with constant slope $E_a / R$.

As a glass-forming liquid or formulated lubricant cools toward $T_g$, free volume contracts and molecular rearrangements become cooperative across growing domains. The apparent activation barrier increases sharply upon cooling, producing upward curvature on an Arrhenius plot that is captured by the **Vogel-Fulcher-Tammann (VFT)** equation:

$$\eta(T) = A \exp\left(\frac{B}{T - T_0}\right), \qquad E_{a,\mathrm{app}}(T) = R \frac{d \ln \eta}{d(1/T)} = \frac{R B T^2}{(T - T_0)^2} \tag{5.2}$$

Here $B > 0$ in $\mathrm{K}$ is the Vogel pseudo-activation temperature and $T_0$ in $\mathrm{K}$ (typically $30$ to $60\ \mathrm{K}$ below laboratory $T_g$ values) is the ideal glass-singularity temperature where free volume vanishes. Equation (5.2) shows why fitting Eq. (5.1) over a hot operating interval underpredicts cold-start viscosity: $E_{a,\mathrm{app}}(T)$ grows quadratically with $T / (T - T_0)$ as $T$ approaches $T_0$.

### 2.2 Time-Temperature Superposition, Vertical Shifting, and WLF Equivalence

Consider a linear viscoelastic material whose discrete relaxation modes $(\tau_i, g_i)$ all share the *same* temperature dependence $\tau_i(T) = a_T \tau_i(T_{\mathrm{ref}})$ while rubber-elastic entropic stiffness scales mode strengths in proportion to thermal energy per unit volume, $g_i(T) = b_T g_i(T_{\mathrm{ref}})$. The dynamic storage and loss moduli then satisfy exact **time-temperature superposition (TTS)** (Ferry 1980, Ch. 11):

$$\frac{G'(\omega, T)}{b_T} = G'(a_T \omega, T_{\mathrm{ref}}), \qquad \frac{G''(\omega, T)}{b_T} = G''(a_T \omega, T_{\mathrm{ref}}), \qquad b_T = \frac{\rho(T) T}{\rho(T_{\mathrm{ref}}) T_{\mathrm{ref}}} \tag{5.3}$$

Consequently, the zero-shear viscosity transforms as $\eta_0(T) = \sum_i g_i(T)\tau_i(T) = a_T b_T \eta_0(T_{\mathrm{ref}})$, while the loss tangent $\tan\delta = G''/G'$ and phase angle $\delta = \arctan(G''/G')$ are invariant to $b_T$ because $b_T$ cancels identically in the ratio $G''/G'$. Note that thermal expansion with $d\rho/dT < 0$ partially offsets the direct proportionality to absolute temperature $T$, keeping $b_T$ within a few percent of unity over moderate temperature spans.

Taking the ratio of VFT relaxation times at temperatures $T$ and $T_{\mathrm{ref}} > T_0$ yields the **Williams-Landel-Ferry (WLF)** equation (Williams, Landel & Ferry 1955), applicable to amorphous polymers roughly across $T_g \le T \le T_g + 100\ \mathrm{K}$:

$$\log_{10} a_T = -\frac{C_1 (T - T_{\mathrm{ref}})}{C_2 + T - T_{\mathrm{ref}}}, \qquad C_2 = T_{\mathrm{ref}} - T_0, \qquad C_1 = \frac{B}{(T_{\mathrm{ref}} - T_0)\ln 10} \tag{5.4}$$

Equation (5.4) establishes exact algebraic equivalence between VFT and WLF: the product $C_1 C_2 = B / \ln 10$ and the Vogel temperature $T_0 = T_{\mathrm{ref}} - C_2$ are material invariants independent of the chosen reference temperature $T_{\mathrm{ref}}$. Physical admissibility requires $C_2 > 0$ and $T > T_{\mathrm{ref}} - C_2 = T_0$.

### 2.3 Diagnosing Thermorheological Complexity: The van Gurp-Palmen Plot

Superposition is a falsifiable constitutive hypothesis, not a universal mathematical right. Before running an automated horizontal shift optimizer, plot the phase angle $\delta(\omega, T)$ against the vertically reduced complex modulus magnitude $\lvert G^{\ast}(\omega, T)\rvert / b_T$, known as the **van Gurp-Palmen plot**. Because $\omega$ does not appear explicitly on either coordinate axis, horizontal multiplication by $a_T$ moves points *along* the master trajectory without displacing them transversely:

$$\delta(\omega, T) = \delta(a_T \omega, T_{\mathrm{ref}}) = \mathcal{F}\left(\frac{\lvert G^{\ast}(\omega, T)\rvert}{b_T}\right) \tag{5.5}$$

If isothermal sweeps splay apart or cross on a van Gurp-Palmen plot, the fluid is **thermorheologically complex**—common in immiscible blends, block copolymers, long-chain-branched polyolefins with distinct backbone/arm activation energies, and semicrystalline melts near crystallization—and forced horizontal shifting produces unphysical master curves.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $T, T_{\mathrm{ref}}, T_0$ | Measurement, reference, and Vogel singularity temperatures | $\mathrm{K}$ |
| $\eta, \eta_0$ | Steady or zero-shear dynamic viscosity | $\mathrm{Pa\cdot s}$ |
| $E_a, E_{a,\mathrm{app}}$ | Constant or local apparent flow activation energy | $\mathrm{J/mol}$ |
| $B$ | Vogel-Fulcher-Tammann temperature parameter | $\mathrm{K}$ |
| $a_T$ | Horizontal time/frequency shift factor, equal to $1$ at $T_{\mathrm{ref}}$ | $-$ |
| $b_T$ | Entropic vertical modulus shift factor $(\rho T)/(\rho_{\mathrm{ref}} T_{\mathrm{ref}})$ | $-$ |
| $C_1, C_2$ | WLF dimensionless constant and temperature constant at $T_{\mathrm{ref}}$ | $-,\ \mathrm{K}$ |
| $G', G'', \lvert G^{\ast}\rvert$ | Storage, loss, and complex shear modulus magnitude | $\mathrm{Pa}$ |
| $\delta$ | Viscoelastic phase angle $\arctan(G''/G')$ | $\mathrm{deg}$ or $\mathrm{rad}$ |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

To align an isothermal sweep $\omega, Y$ at temperature $T$ onto a neighbor sweep $\omega_{\mathrm{prev}}, Y_{\mathrm{prev}}$ after dividing moduli by $b_T$, we seek $\ell = \log_{10}(a_T / a_{T_{\mathrm{prev}}})$ minimizing the mean-squared log-modulus mismatch across the overlapping reduced-frequency interval:

$$\mathcal{J}(\ell) = \frac{1}{2 N_{\mathrm{ov}}} \sum_{j \in \{G', G''\}} \sum_{i \in \Omega(\ell)} \left[\ln Y_{i,j} - I_{\log}\left(\log_{10}\omega_i + \ell;\ \log_{10}\omega_{\mathrm{prev}}, \ln Y_{\mathrm{prev},j}\right)\right]^2 \tag{5.6}$$

where $I_{\log}$ denotes linear interpolation in $(\log_{10}\omega, \ln G)$ coordinates and $\Omega(\ell)$ collects the $N_{\mathrm{ov}} \ge 2$ points falling inside $[\min \log_{10}\omega_{\mathrm{prev}}, \max \log_{10}\omega_{\mathrm{prev}}]$. Because $\mathcal{J}(\ell)$ is discontinuous whenever a discrete data point enters or exits the overlap window, a derivative-based local solver started far from the optimum can stall. `engrheo.tts.shift_factor` therefore evaluates $\mathcal{J}(\ell)$ on a coarse bracket grid first, isolates the global minimum cell, and polishes the optimum to tolerance $10^{-10}$ via bounded Brent minimization (`scipy.optimize.minimize_scalar`).

> **Numerical & Experimental Watch-Outs:**
> - **Absolute kelvin vs. Celsius discipline:** Arrhenius expressions in $1/T$ and vertical shifts $b_T = (\rho T)/(\rho_{\mathrm{ref}} T_{\mathrm{ref}})$ require absolute kelvin; passing degrees Celsius produces nonsensical negative or infinite ratios. WLF depends on differences $T - T_{\mathrm{ref}}$, which are numerically identical in $\mathrm{K}$ and $^{\circ}\mathrm{C}$, but consistent use of kelvin prevents cross-formula bugs.
> - **Crossing the WLF/VFT pole during regression:** Unconstrained nonlinear least squares can step into $C_2 \le T_{\mathrm{ref}} - T_{\min}$, equivalently $T_0 \ge T_{\min}$, flipping the sign of the denominator in Eq. (5.4). Always enforce the lower bound $C_2 > T_{\mathrm{ref}} - T_{\min}$ as implemented in `tts.fit_wlf`.
> - **Insufficient frequency overlap and chaining drift:** Pairwise shifting requires genuine overlap in $\log_{10}(a_T \omega)$, ideally at least $0.5$ to $1.0$ decade between adjacent temperatures. Temperature steps that are too wide near $T_g$ leave zero overlap so `tts.shift_factor` raises `ValueError`, whereas chaining dozens of tiny noisy steps accumulates random-walk drift in $\log_{10} a_T$.
"""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, oscillatory, tts"]),
    code(
        r"""# Inside the Algorithm: transparent pairwise horizontal log-log shift finder
melt_df = pd.read_csv(datasets.path("polystyrene_frequency_sweeps.csv"), comment="#")
curves_K = {
    float(T_C) + 273.15: (
        grp["omega_rad_s"].to_numpy(),
        grp[["G_storage_Pa", "G_loss_Pa"]].to_numpy(),
    )
    for T_C, grp in melt_df.groupby("temperature_C")
}


def pairwise_shift_scratch(w_ref: np.ndarray, y_ref: np.ndarray, w: np.ndarray, y: np.ndarray, bounds=(-6.0, 6.0)) -> float:
    # Minimize log-modulus interpolation mismatch across overlapping log10 frequencies
    lwr = np.log10(w_ref)
    lw = np.log10(w)
    order = np.argsort(lwr)
    lwr_s, lyr_s = lwr[order], np.log(y_ref[order])
    ly = np.log(y)

    def mismatch(la: float) -> float:
        shifted = lw + la
        inside = (shifted >= lwr_s[0]) & (shifted <= lwr_s[-1])
        if int(inside.sum()) < 2:
            return 1.0e12 * (1.0 + abs(la))
        errs = [ly[inside, col] - np.interp(shifted[inside], lwr_s, lyr_s[:, col]) for col in range(y.shape[1])]
        return float(np.mean(np.concatenate(errs) ** 2))

    grid = np.linspace(bounds[0], bounds[1], 321)
    vals = np.array([mismatch(float(v)) for v in grid])
    k = int(np.argmin(vals))
    lo, hi = float(grid[max(k - 1, 0)]), float(grid[min(k + 1, grid.size - 1)])
    res = optimize.minimize_scalar(mismatch, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    return float(res.x)


T_ref_K = 170.0 + 273.15
T_probe_K = 180.0 + 273.15
w_170, y_170 = curves_K[T_ref_K]
w_180, y_180 = curves_K[T_probe_K]

la_scratch = pairwise_shift_scratch(w_170, y_170, w_180, y_180)
la_library = tts.shift_factor(w_170, y_170, w_180, y_180)

# Verify entropic vertical shift factor b_T with melt density thermal expansion
rho_fn = lambda T_K: 1050.0 - 0.61 * (T_K - 298.15)  # kg/m^3 for amorphous polystyrene melt
bT_scratch = (rho_fn(T_probe_K) * T_probe_K) / (rho_fn(T_ref_K) * T_ref_K)
bT_library = tts.vertical_shift(T_probe_K, T_ref_K, rho=rho_fn(T_probe_K), rho_ref=rho_fn(T_ref_K))

print(f"Pairwise log10 aT (180 C -> 170 C): scratch = {la_scratch:+.6f}, engrheo = {la_library:+.6f}")
print(f"Vertical factor bT (180 C / 170 C): scratch = {bT_scratch:.6f}, engrheo = {bT_library:.6f}")
assert np.isclose(la_scratch, la_library, atol=1e-9)
assert np.isclose(bT_scratch, bT_library, rtol=1e-12)
"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Case Study 1: Arrhenius vs. VFT on Multigrade Engine Oil (Tier 2 — Synthetic Teaching Dataset)

We first examine `engine_oil_viscosity_temperature.csv`, a **Tier 2 synthetic teaching dataset** generated from a VFT law with $B = 1100\ \mathrm{K}$ and $T_0 = 160\ \mathrm{K}$ plus $1\%$ multiplicative noise spanning $0\ ^{\circ}\mathrm{C}$ to $120\ ^{\circ}\mathrm{C}$. Both models are fitted in $\ln \eta$ coordinates so equal relative viscosity errors receive equal weight across more than two decades of viscosity.
"""
    ),
    code(
        r"""oil_df = pd.read_csv(datasets.path("engine_oil_viscosity_temperature.csv"), comment="#")
T_oil_C = oil_df["temperature_C"].to_numpy()
T_oil_K = T_oil_C + 273.15
eta_oil = oil_df["viscosity_Pa_s"].to_numpy()

# Global Arrhenius fit in log-viscosity space: ln(eta) = lnA + (Ea / R) / T
slope_arr, lnA_arr = np.polyfit(1.0 / T_oil_K, np.log(eta_oil), 1)
Ea_global_kJ = slope_arr * tts.R_GAS / 1000.0
eta_arr_fit = np.exp(lnA_arr + slope_arr / T_oil_K)

# Constrained VFT fit in log-viscosity space: ln(eta) = lnA + B / (T - T0) with T0 < T_min
vft_popt, _ = optimize.curve_fit(
    lambda T_, lnA, B, T0: lnA + B / (T_ - T0),
    T_oil_K,
    np.log(eta_oil),
    p0=[-10.0, 1000.0, 150.0],
    bounds=([-30.0, 10.0, 1.0], [10.0, 2.0e4, float(T_oil_K.min() - 1.0)]),
)
lnA_vft, B_vft, T0_vft = (float(v) for v in vft_popt)
eta_vft_fit = np.exp(lnA_vft + B_vft / (T_oil_K - T0_vft))

rel_err_arr = 100.0 * (eta_arr_fit / eta_oil - 1.0)
rel_err_vft = 100.0 * (eta_vft_fit / eta_oil - 1.0)
rms_arr_pct = float(np.sqrt(np.mean(rel_err_arr**2)))
rms_vft_pct = float(np.sqrt(np.mean(rel_err_vft**2)))

# Local apparent activation energy from analytical VFT derivative Eq. (5.2)
Ea_app_kJ = (tts.R_GAS * B_vft * T_oil_K**2 / (T_oil_K - T0_vft) ** 2) / 1000.0

T_fine_K = np.linspace(T_oil_K.min(), T_oil_K.max(), 200)
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

ax1.semilogy(
    1000.0 / T_oil_K,
    eta_oil,
    "o",
    mfc="none",
    mec=COLORS["ink"],
    mew=1.2,
    label="synthetic observations",
)
ax1.semilogy(
    1000.0 / T_fine_K,
    np.exp(lnA_arr + slope_arr / T_fine_K),
    "--",
    color=COLORS["crimson"],
    label=f"Arrhenius fit ($E_a = {Ea_global_kJ:.1f}$ kJ/mol)",
)
ax1.semilogy(
    1000.0 / T_fine_K,
    np.exp(lnA_vft + B_vft / (T_fine_K - T0_vft)),
    "-",
    color=COLORS["cobalt"],
    label=f"VFT fit ($B = {B_vft:.0f}$ K, $T_0 = {T0_vft:.0f}$ K)",
)
ax1.set(xlabel=r"Inverse temperature $1000 / T$ ($\mathrm{K^{-1}}$)", ylabel=r"Dynamic viscosity $\eta$ (Pa$\cdot$s)")
ax1.legend(loc="upper left", fontsize=8)
panel_label(ax1, "(a)", x=0.88, y=0.20)

ax2.axhline(0.0, color=COLORS["muted"], lw=0.8, ls=":")
ax2.plot(T_oil_C, rel_err_arr, "s--", mfc="none", color=COLORS["crimson"], label=f"Arrhenius (RMS {rms_arr_pct:.1f} %)")
ax2.plot(T_oil_C, rel_err_vft, "o-", mfc="none", color=COLORS["cobalt"], label=f"VFT (RMS {rms_vft_pct:.2f} %)")
ax2.set(xlabel=r"Temperature $T$ ($^{\circ}$C)", ylabel=r"Relative residual $100(\eta_{\mathrm{fit}}/\eta - 1)$ (%)")
ax2.legend(loc="lower right", fontsize=8)
panel_label(ax2, "(b)")

show_figure(fig, "ch05_oil_vft_arrhenius")

print(f"Recovered VFT parameters: B = {B_vft:.1f} K (true 1100 K), T0 = {T0_vft:.1f} K (true 160 K)")
print(f"RMS relative error: Arrhenius = {rms_arr_pct:.2f} %, VFT = {rms_vft_pct:.2f} %")
print(f"Apparent activation energy Ea,app: {Ea_app_kJ[0]:.1f} kJ/mol at 0 C vs. {Ea_app_kJ[-1]:.1f} kJ/mol at 120 C")

assert abs(B_vft - 1100.0) / 1100.0 < 0.08
assert abs(T0_vft - 160.0) < 6.0
assert rms_vft_pct < 1.5 and rms_arr_pct > 10.0 * rms_vft_pct
assert Ea_app_kJ[0] > 2.0 * Ea_app_kJ[-1]
"""
    ),
    md(
        r"""
### How to Read Figure 5.1
- **Panel (a)** plots viscosity on a logarithmic vertical axis against inverse temperature $1000/T$ in $\mathrm{K^{-1}}$: open black circles represent noisy synthetic observations from `engine_oil_viscosity_temperature.csv`, the dashed crimson line is the global log-linear Arrhenius regression of Eq. (5.1), and the solid cobalt curve is the nonlinear VFT fit of Eq. (5.2).
- **Panel (b)** isolates relative percentage residuals across temperature: the Arrhenius fit exhibits a deterministic U-shaped error exceeding $15\%$ because a single constant $E_a$ underpredicts viscosity at $0\ ^{\circ}\mathrm{C}$ and $120\ ^{\circ}\mathrm{C}$ while overpredicting midrange viscosity, whereas VFT reduces residuals to the $1\%$ noise floor.

### 4.2 Case Study 2: Van Gurp-Palmen Diagnosis, Vertical Shifting, and WLF Master Curve (Tier 2 — Synthetic Teaching Dataset)

We next analyze `polystyrene_frequency_sweeps.csv`, a **Tier 2 synthetic teaching dataset** containing small-amplitude oscillatory shear (SAOS) sweeps at six temperatures from $150$ to $220\ ^{\circ}\mathrm{C}$ generated from a 7-mode Prony relaxation spectrum shifted with WLF constants $C_1 = 8.86$ and $C_2 = 101.6\ \mathrm{K}$ at $T_{\mathrm{ref}} = 170\ ^{\circ}\mathrm{C}$, namely $443.15\ \mathrm{K}$, with $2\%$ measurement noise. We first check thermorheological simplicity on a van Gurp-Palmen plot, then compare horizontal-only shifting with $b_T = 1$ against full entropic vertical-plus-horizontal shifting (`vertical=True`).
"""
    ),
    code(
        r"""temps_K = np.array(sorted(curves_K))
densities_ps = {T_K: float(rho_fn(T_K)) for T_K in temps_K}

mc_horiz = tts.master_curve(curves_K, T_ref_K, vertical=False)
mc_full = tts.master_curve(curves_K, T_ref_K, vertical=True, densities=densities_ps)

laT_horiz = np.array([mc_horiz["log10_aT"][T_K] for T_K in temps_K])
laT_full = np.array([mc_full["log10_aT"][T_K] for T_K in temps_K])
bT_vals = np.array([mc_full["bT"][T_K] for T_K in temps_K])

wlf_horiz = tts.fit_wlf(temps_K, laT_horiz, T_ref_K)
wlf_full = tts.fit_wlf(temps_K, laT_full, T_ref_K)

cols6 = palette(len(temps_K))
markers6 = ("o", "s", "^", "D", "v", "P")

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.1)

for idx, T_K in enumerate(temps_K):
    w_i, y_i = curves_K[T_K]
    cq = oscillatory.complex_quantities(w_i, y_i[:, 0], y_i[:, 1])
    T_C_label = f"{T_K - 273.15:.0f}" + r"$^{\circ}$C"
    ax1.semilogx(
        cq["G_star"] / mc_full["bT"][T_K],
        cq["delta_deg"],
        marker=markers6[idx],
        ls="none",
        mfc="none",
        mec=cols6[idx],
        mew=1.1,
        ms=4.5,
        label=T_C_label,
    )
    ax2.loglog(
        mc_full["omega_reduced"][T_K],
        mc_full["y"][T_K][:, 0],
        marker=markers6[idx],
        ls="none",
        mfc="none",
        mec=COLORS["cobalt"],
        mew=1.0,
        ms=4.0,
        label="synthetic $G'/b_T$" if idx == 0 else None,
    )
    ax2.loglog(
        mc_full["omega_reduced"][T_K],
        mc_full["y"][T_K][:, 1],
        marker=markers6[idx],
        ls="none",
        mfc="none",
        mec=COLORS["crimson"],
        mew=1.0,
        ms=4.0,
        label="synthetic $G''/b_T$" if idx == 0 else None,
    )

ax1.set(
    xlabel=r"Reduced complex modulus $|G^{\ast}| / b_T$ (Pa)",
    ylabel=r"Phase angle $\delta$ (deg)",
    ylim=(0.0, 95.0),
)
ax1.legend(loc="lower left", ncol=2, fontsize=7.5)
panel_label(ax1, "(a)", x=0.88, y=0.95)

slope_triangle(ax2, 3.5e-4, 2.2e3, slope=1.0, width_decades=0.55, label="slope 1", above=True, color=COLORS["crimson"])
slope_triangle(ax2, 1.2e-3, 1.2e1, slope=2.0, width_decades=0.55, label="slope 2", above=False, color=COLORS["cobalt"])
ax2.set(
    xlabel=r"Reduced frequency $a_T \omega$ (rad/s) at $170\ ^{\circ}\mathrm{C}$",
    ylabel=r"Reduced moduli $G'/b_T,\ G''/b_T$ (Pa)",
)
ax2.legend(loc="lower right", fontsize=8)
panel_label(ax2, "(b)")

show_figure(fig, "ch05_ps_vgp_master")

# Second diagnostic figure: WLF shift factor curve and entropic vertical shift factor b_T
dT_grid = np.linspace(temps_K.min() - T_ref_K - 3.0, temps_K.max() - T_ref_K + 3.0, 200)
T_grid_K = T_ref_K + dT_grid
Ea_tangent = tts.R_GAS * np.log(10.0) * wlf_horiz["C1"] * (T_ref_K**2) / wlf_horiz["C2"]

fig2, (bx1, bx2) = figure(1, 2, width=7.2, height=2.9)
bx1.plot(
    temps_K - T_ref_K,
    laT_horiz,
    "o",
    mfc="none",
    mec=COLORS["ink"],
    mew=1.2,
    label=r"empirical $\log_{10} a_T$ ($b_T = 1$)",
)
bx1.plot(
    temps_K - T_ref_K,
    laT_full,
    "s",
    mfc="none",
    mec=COLORS["cerulean"],
    mew=1.1,
    label=r"empirical $\log_{10} a_T$ (with $b_T$)",
)
bx1.plot(
    dT_grid,
    tts.wlf(T_grid_K, wlf_horiz["C1"], wlf_horiz["C2"], T_ref_K),
    "-",
    color=COLORS["cobalt"],
    label=f"WLF fit ($C_1={wlf_horiz['C1']:.2f},\\ C_2={wlf_horiz['C2']:.1f}$ K)",
)
bx1.plot(
    dT_grid,
    tts.arrhenius(T_grid_K, Ea_tangent, T_ref_K),
    "--",
    color=COLORS["crimson"],
    label=r"local Arrhenius tangent at $T_{\mathrm{ref}}$",
)
bx1.set(xlabel=r"Temperature offset $T - T_{\mathrm{ref}}$ (K)", ylabel=r"Shift factor $\log_{10} a_T$ (-)")
bx1.legend(loc="upper right", fontsize=7.5)
panel_label(bx1, "(a)", x=0.04, y=0.22)

bx2.axhline(1.0, color=COLORS["muted"], lw=0.8, ls=":")
bx2.plot(temps_K - 273.15, temps_K / T_ref_K, "--", color=COLORS["crimson"], label=r"pure thermal ratio $T / T_{\mathrm{ref}}$")
bx2.plot(temps_K - 273.15, bT_vals, "o-", mfc="none", color=COLORS["cobalt"], label=r"full entropic $b_T = (\rho T)/(\rho_{\mathrm{ref}} T_{\mathrm{ref}})$")
bx2.set(xlabel=r"Temperature $T$ ($^{\circ}$C)", ylabel=r"Vertical modulus factor $b_T$ (-)")
bx2.legend(loc="upper left", fontsize=7.8)
panel_label(bx2, "(b)", x=0.88, y=0.22)

show_figure(fig2, "ch05_wlf_shifts")

w_all = np.concatenate([mc_full["omega_reduced"][T_K] for T_K in temps_K])
decades_spanned = float(np.log10(w_all.max() / w_all.min()))
print(f"Master curve frequency span: {decades_spanned:.2f} decades (from 3.00 decades per isothermal sweep)")
print(f"WLF fit (bT = 1):      C1 = {wlf_horiz['C1']:.2f}, C2 = {wlf_horiz['C2']:.1f} K, RMS = {wlf_horiz['rms']:.4f}")
print(f"WLF fit (with bT):     C1 = {wlf_full['C1']:.2f}, C2 = {wlf_full['C2']:.1f} K, RMS = {wlf_full['rms']:.4f}")
print(f"Max |bT - 1| across 150..220 C: {np.max(np.abs(bT_vals - 1.0)):.4f}")

assert decades_spanned > 7.5
assert abs(wlf_horiz["C1"] - 8.86) < 0.8 and abs(wlf_horiz["C2"] - 101.6) < 12.0
assert wlf_horiz["rms"] < 0.03 and wlf_full["rms"] < 0.03
assert np.isclose(mc_full["bT"][T_ref_K], 1.0, atol=1e-12)
assert np.all((bT_vals > 0.94) & (bT_vals < 1.09))
"""
    ),
    md(
        r"""
### How to Read Figures 5.2 and 5.3
- **Figure 5.2(a)** displays the shift-free van Gurp-Palmen trajectory of phase angle $\delta$ against $\lvert G^{\ast}\rvert / b_T$ using distinct open symbols across all six temperatures: their collapse onto one smooth curve from the rubbery plateau near $\delta \approx 14^{\circ}$ at high $\lvert G^{\ast}\rvert$ to terminal Newtonian flow approaching $\delta \to 90^{\circ}$ at low $\lvert G^{\ast}\rvert$ verifies thermorheological simplicity prior to any horizontal optimization.
- **Figure 5.2(b)** shows the resulting master curve at $T_{\mathrm{ref}} = 170\ ^{\circ}\mathrm{C}$, extending three-decade laboratory sweeps across nearly eight decades of reduced frequency $a_T \omega$ and resolving both terminal power-law scalings $G' \propto \omega^2$ and $G'' \propto \omega^1$ and entanglement plateau behavior.
- **Figure 5.3(a)** compares pairwise empirical shifts $\log_{10} a_T$ (open circles with $b_T = 1$ fixed, open squares with $b_T$ pre-scaling) against the WLF hyperbola (solid cobalt) and the local Arrhenius tangent at $T_{\mathrm{ref}}$ (dashed crimson), showing strong non-Arrhenius curvature as $T$ cools toward $150\ ^{\circ}\mathrm{C}$.
- **Figure 5.3(b)** quantifies why $b_T$ remains close to unity: melt thermal expansion where $d\rho/dT < 0$ partially cancels the direct $T/T_{\mathrm{ref}}$ factor, keeping $\lvert b_T - 1\rvert < 8\%$ across a $70\ \mathrm{K}$ window while subtly refining high-precision WLF constants.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

Examine the physical limiting cases of Eqs. (5.1)-(5.5):
1. **High-temperature far-above-glass limit:** When $T - T_{\mathrm{ref}} \ll C_2$ and $C_2 \gg T_{\mathrm{ref}}$, expanding Eq. (5.4) for large $C_2$ compared with $\lvert T - T_{\mathrm{ref}}\rvert$ recovers locally linear Arrhenius behavior with apparent activation energy $E_a(T_{\mathrm{ref}}) = R (\ln 10) C_1 T_{\mathrm{ref}}^2 / C_2$.
2. **Approach to vitrification:** As $T \to T_0^+$ from above, both $\eta(T)$ in Eq. (5.2) and $a_T(T)$ in Eq. (5.4) diverge super-exponentially, explaining why a $5\ \mathrm{K}$ cold spot near a mold wall freezes polymer relaxation times by orders of magnitude while barely altering density or $b_T$.

<details>
<summary><b>Self-Check Question 1:</b> Suppose you test an immiscible polymer blend across five temperatures and run <code>tts.master_curve</code> on storage modulus data alone. The shifted storage curves look smooth, yet loss modulus curves fail to superpose and the van Gurp-Palmen curves split into five separate branches. What physical mechanism is occurring, and can the shifted curve be trusted for long-time relaxation prediction?</summary>

**Answer:** Each phase in an immiscible blend (plus interfacial droplet-shape relaxation) possesses its own glass-transition temperature and distinct shift factor $a_{T,\alpha}(T)$. Minimizing mismatch on $G'$ alone forces a compromise shift that artificially stitches segments of different slopes together, masking failure on a relatively featureless $G'$ curve while leaving $G''$ misaligned and splitting $\delta$ vs. $\lvert G^{\ast}\rvert$ on the van Gurp-Palmen plot. The resulting pseudo-master curve violates linear viscoelastic causality and must not be used to extrapolate terminal viscosity or long-time stress relaxation.
</details>

<details>
<summary><b>Self-Check Question 2:</b> An engineer measures lubricant viscosity only between $70\ ^{\circ}\mathrm{C}$ and $120\ ^{\circ}\mathrm{C}$, fits an Arrhenius line, and uses it to size a starter pump for $-10\ ^{\circ}\mathrm{C}$ winter startup. Will the pump be oversized or undersized, and why?</summary>

**Answer:** The starter pump will be **severely undersized**. According to Eq. (5.2), $E_{a,\mathrm{app}}(T) = R B T^2 / (T - T_0)^2$ increases rapidly as temperature drops toward $T_0$. Extrapolating the comparatively shallow hot-temperature Arrhenius slope down to $-10\ ^{\circ}\mathrm{C}$ underestimates true cold-start viscosity—and required shaft torque or pressure drop—by a large factor.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Reference-Temperature Invariance of WLF Constants:** Derive and implement a function `wlf_re_reference(C1, C2, T_ref, T_new)` that transforms WLF constants from $T_{\mathrm{ref}}$ to a new reference temperature $T_{\mathrm{new}}$ via $C_{2,\mathrm{new}} = C_2 + T_{\mathrm{new}} - T_{\mathrm{ref}}$ and $C_{1,\mathrm{new}} = C_1 C_2 / C_{2,\mathrm{new}}$. For $C_1 = 8.86$ and $C_2 = 101.6\ \mathrm{K}$ at $T_{\mathrm{ref}} = 443.15\ \mathrm{K}$ (corresponding to $170\ ^{\circ}\mathrm{C}$ reference) shifted to $T_{\mathrm{new}} = 473.15\ \mathrm{K}$ (corresponding to $200\ ^{\circ}\mathrm{C}$ reference), verify numerically that $C_1 C_2$ and $T_0 = T_{\mathrm{ref}} - C_2$ are invariant and that $\log_{10} a_T(T; T_{\mathrm{new}})$ equals $\log_{10} a_T(T; T_{\mathrm{ref}}) - \log_{10} a_T(T_{\mathrm{new}}; T_{\mathrm{ref}})$ to machine precision across $150$ to $220\ ^{\circ}\mathrm{C}$.
2. **[Diagnose] Hot-Range Arrhenius Extrapolation Bias & Mold-Cooling Sensitivity:** Fit an Arrhenius model exclusively to the hot operating window from $60$ to $120\ ^{\circ}\mathrm{C}$ of `engine_oil_viscosity_temperature.csv` and quantify the ratio of predicted-to-actual viscosity at $0\ ^{\circ}\mathrm{C}$ compared with VFT. Then, using the fitted WLF model of `polystyrene_frequency_sweeps.csv` with longest relaxation mode $\tau_{\max} = 20\ \mathrm{s}$ at $170\ ^{\circ}\mathrm{C}$, compute by what factor $\tau_{\max}$ changes between a $220\ ^{\circ}\mathrm{C}$ melt core and a $150\ ^{\circ}\mathrm{C}$ chilled mold skin.
3. **[Extend — Implement It Yourself] Detecting Thermorheological Complexity on a van Gurp-Palmen Plot:** Synthesize a two-mode viscoelastic liquid with $g_1 = 2.0\times 10^5\ \mathrm{Pa}, \tau_{1,\mathrm{ref}} = 0.02\ \mathrm{s}$ and $g_2 = 4.0\times 10^4\ \mathrm{Pa}, \tau_{2,\mathrm{ref}} = 2.0\ \mathrm{s}$ at $T_{\mathrm{ref}} = 443.15\ \mathrm{K}$ across five temperatures from $150$ to $210\ ^{\circ}\mathrm{C}$ for two cases: (a) thermorheologically simple with $E_{a,1} = E_{a,2} = 85\ \mathrm{kJ/mol}$ and (b) thermorheologically complex with $E_{a,1} = 45\ \mathrm{kJ/mol}$ and $E_{a,2} = 135\ \mathrm{kJ/mol}$. Quantify the transverse phase-angle spread $\Delta \delta$ in degrees at fixed $\lvert G^{\ast}\rvert = 3.0\times 10^4\ \mathrm{Pa}$ to build an automated TTS acceptance gate.
"""
    ),
]
