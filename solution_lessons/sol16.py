"""Worked Solutions — Chapter 16: Mixing and Polymer Processing: Metzner-Otto Power, Yield Caverns, Slit Dies, and Swell."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(16)
        + r"""

This notebook presents self-verifying worked solutions for all three graded exercises in Chapter 16, covering Metzner-Otto laminar power scaling, Carreau sheet-die gap-opening and sharkskin mitigation, and analytical/numerical inversion of Tanner's `0.13` extrudate-swell equation.
"""
    ),
    setup_cell(["from engrheo import flows, models"]),
    md(
        r"""
## Exercise 1 — Metzner-Otto Shaft-Power Scaling Exponent

**Engineering & Mathematical Strategy:**
Between $N_1 = 0.5\ \mathrm{rev\cdot s^{-1}}$ [where $\dot\gamma_1 = k_s N_1 = 5.5\ \mathrm{s^{-1}}$ and $\lambda\dot\gamma_1 = 66 \gg 1$] and $N_2 = 2.0\ \mathrm{rev\cdot s^{-1}}$ [where $\dot\gamma_2 = 22.0\ \mathrm{s^{-1}}$ and $\lambda\dot\gamma_2 = 264 \gg 1$], the Carreau xanthan dispersion with $\lambda = 12\ \mathrm{s}$ and $n = 0.25$ sits deep inside its power-law thinning regime. Fitting the exact chord power-law representation $\eta(\dot\gamma) = K_{\mathrm{eff}}\dot\gamma^{n_{\mathrm{eff}} - 1}$ across $[\dot\gamma_1, \dot\gamma_2]$ via

$$n_{\mathrm{eff}} = 1 + \frac{\ln[\eta(\dot\gamma_2)/\eta(\dot\gamma_1)]}{\ln(\dot\gamma_2 / \dot\gamma_1)}, \qquad K_{\mathrm{eff}} = \eta(\dot\gamma_1)\ \dot\gamma_1^{1 - n_{\mathrm{eff}}}$$

guarantees $\ln(P_2 / P_1) / \ln(N_2 / N_1) = n_{\mathrm{eff}} + 1$ identically and allows direct verification against `flows.mixing_power_laminar`.
"""
    ),
    code(
        r"""car_xan = (35.0, 0.002, 12.0, 0.25)
D_imp, ks_imp, Kp_imp = 0.10, 11.0, 70.0
N_pair = np.array([0.5, 2.0])
rates_pair = ks_imp * N_pair
etas_pair = models.viscosity("carreau", rates_pair, *car_xan)
P_pair = Kp_imp * etas_pair * (N_pair**2) * (D_imp**3)

power_exp = float(np.log(P_pair[1] / P_pair[0]) / np.log(N_pair[1] / N_pair[0]))
n_eff = float(1.0 + np.log(etas_pair[1] / etas_pair[0]) / np.log(rates_pair[1] / rates_pair[0]))
K_eff = float(etas_pair[0] * (rates_pair[0] ** (1.0 - n_eff)))

lib_1 = flows.mixing_power_laminar(float(N_pair[0]), D_imp, K_eff, n_eff, ks_imp, Kp_imp)
lib_2 = flows.mixing_power_laminar(float(N_pair[1]), D_imp, K_eff, n_eff, ks_imp, Kp_imp)

print(f"Carreau shaft power: P(0.5 rev/s) = {P_pair[0]*1e3:.2f} mW, P(2.0 rev/s) = {P_pair[1]*1e3:.2f} mW")
print(f"Empirical speed exponent = {power_exp:.4f} vs n_eff + 1 = {n_eff + 1.0:.4f} (Newtonian laminar = 2.0000)")
print(f"Torque ratio M(2.0)/M(0.5) = {(lib_2['torque']/lib_1['torque']):.3f} (= 4^n_eff = {4.0**n_eff:.3f}, Newtonian = 4.000)")

assert np.isclose(power_exp, n_eff + 1.0, rtol=1e-13)
assert np.isclose(lib_1["power"], P_pair[0], rtol=1e-13) and np.isclose(lib_2["power"], P_pair[1], rtol=1e-13)
assert 1.24 < power_exp < 1.27"""
    ),
    md(
        r"""
Quadrupling rotational speed from $0.5$ to $2.0\ \mathrm{rev\cdot s^{-1}}$ increases shaft power by only $4^{1.252} \approx 5.67\times$ instead of the Newtonian $4^2 = 16\times$, and shaft torque rises by just $1.42\times$.

---

## Exercise 2 — Sheet-Die Lip Opening and Sharkskin Clearance

**Engineering & Mathematical Strategy:**
For a pure power-law slit flow Eq. (16.3) at fixed volumetric throughput $Q$, pressure gradient scales as $\Delta P / L_{\mathrm{die}} \propto H^{-(2n + 1)}$ and wall shear stress as $\tau_w = (\Delta P / L_{\mathrm{die}})(H / 2) \propto H^{-2n}$. For a Carreau melt [$\eta_0 = 3000\ \mathrm{Pa\cdot s}$, $\lambda = 0.30\ \mathrm{s}$, $n = 0.30$], opening the gap lowers $\dot\gamma_w \propto H^{-2}$, shifting the operating point slightly closer to the Carreau knee so $n_{\mathrm{loc}}$ increases slightly above $0.30$. We solve the self-consistent Carreau fixed-point iteration at $H = 1.0,\ 2.0\ \mathrm{mm}$ for $\dot{m} = 100\ \mathrm{kg\cdot h^{-1}}$ and audit sharkskin clearance between $H = 0.50\ \mathrm{mm}$ and $H = 1.0\ \mathrm{mm}$ at commercial output $\dot{m} = 1000\ \mathrm{kg\cdot h^{-1}}$.
"""
    ),
    code(
        r"""melt_c = (3000.0, 0.0, 0.30, 0.30)
W_d, L_d, rho_m = 1.0, 0.050, 750.0


def carreau_slit_iter(mdot_kgh: float, H_gap: float) -> dict:
    eta0, eta_inf, lam_c, n_c = melt_c
    Q_v = (mdot_kgh / 3600.0) / rho_m
    rw = 6.0 * Q_v / (W_d * H_gap**2)
    for _ in range(20):
        u2 = (lam_c * rw) ** 2
        eta_w = float(models.viscosity("carreau", rw, *melt_c))
        n_loc = 1.0 + ((eta0 - eta_inf) * ((1.0 + u2) ** ((n_c - 3.0) / 2.0)) * (n_c - 1.0) * u2) / eta_w
        K_loc = (eta_w * rw) / (rw**n_loc)
        res = flows.slit_power_law(K_loc, n_loc, W_d, H_gap, Q=Q_v)
        if abs(res["rate_w"] / rw - 1.0) < 1e-11:
            return {**res, "dp": res["dp_per_L"] * L_d, "n_loc": n_loc}
        rw = res["rate_w"]
    raise RuntimeError("Did not converge.")


s_1mm = carreau_slit_iter(100.0, 1.0e-3)
s_2mm = carreau_slit_iter(100.0, 2.0e-3)
dp_ratio_carreau = s_1mm["dp"] / s_2mm["dp"]
dp_ratio_pl_asymp = 2.0 ** (2.0 * 0.30 + 1.0)

s_1000_0p5mm = carreau_slit_iter(1000.0, 0.5e-3)
s_1000_1mm = carreau_slit_iter(1000.0, 1.0e-3)

print(f"At 100 kg/h: dP(1.0 mm) = {s_1mm['dp']/1e5:.2f} bar, dP(2.0 mm) = {s_2mm['dp']/1e5:.2f} bar")
print(f"  Reduction factor = {dp_ratio_carreau:.3f} (asymptotic PL 2^(2n+1) = {dp_ratio_pl_asymp:.3f}; Newtonian = 8.000)")
print(f"At 1000 kg/h: tau_w(0.5 mm) = {s_1000_0p5mm['tau_w']/1e6:.3f} MPa (sharkskin) -> tau_w(1.0 mm) = {s_1000_1mm['tau_w']/1e6:.3f} MPa (clear)")

assert 3.0 < dp_ratio_carreau < 3.2
assert s_1000_0p5mm["tau_w"] > 0.12e6 and s_1000_1mm["tau_w"] < 0.12e6"""
    ),
    md(
        r"""
Doubling the die gap at $100\ \mathrm{kg\cdot h^{-1}}$ cuts Carreau melt pressure by $3.05\times$ [$41.89\ \mathrm{bar} \to 13.75\ \mathrm{bar}$, matching $2^{1.6} = 3.03\times$ and far milder than the Newtonian $8\times$]. At commercial throughput $\dot{m} = 1000\ \mathrm{kg\cdot h^{-1}}$, a tight $0.50\ \mathrm{mm}$ cast-film lip exceeds the sharkskin fracture limit [$\tau_w = 0.127\ \mathrm{MPa} > 0.12\ \mathrm{MPa}$], whereas opening the die lip to $1.0\ \mathrm{mm}$ (and drawing the molten web down externally on the chill roll) lowers $\tau_w$ by $2^{0.6} \approx 1.52\times$ to $0.084\ \mathrm{MPa}$, restoring smooth optical finish.

---

## Exercise 3 — Exact Tanner Swell Inversion and Die/Swell Design Chart

**Engineering & Mathematical Strategy:**
Setting $B = D_{\mathrm{ext}} / D_{\mathrm{die}}$ and $R_N = N_{1,w} / \tau_w$ in Tanner's Eq. (16.6) with creeping offset $c_0 = 0.13$:

$$B = c_0 + \left[1 + \frac{1}{2}\left(\frac{R_N}{2}\right)^2\right]^{1/6} = c_0 + \left(1 + \frac{R_N^2}{8}\right)^{1/6} \quad \Longrightarrow \quad R_N(B) = \sqrt{8\left[(B - c_0)^6 - 1\right]} \qquad (B \ge 1 + c_0)$$

We verify this closed-form inverse at $B = 1.50$ against `flows.tanner_swell` and plot both the die-gap scaling law and the Tanner swell design curve (`sol16_fig1`).
"""
    ),
    code(
        r"""def tanner_swell_scratch(n1_over_tau, offset: float = 0.13):
    r_arr = np.asarray(n1_over_tau, float)
    return offset + (1.0 + 0.125 * (r_arr**2)) ** (1.0 / 6.0)


target_B = 1.50
rn_50pct = float(np.sqrt(8.0 * (((target_B - 0.13) ** 6) - 1.0)))
check_B = flows.tanner_swell(rn_50pct, 1.0)

rn_grid = np.linspace(0.0, 10.0, 200)
swell_scratch_vals = tanner_swell_scratch(rn_grid)
swell_pkg_vals = np.array([flows.tanner_swell(float(r), 1.0) for r in rn_grid])

print(f"50% extrudate swell (D_ext/D_die = 1.50) requires N1,w / tau_w = {rn_50pct:.4f} (recoverable shear S_R = {0.5*rn_50pct:.4f})")
print(f"Library verification flows.tanner_swell({rn_50pct:.4f}, 1.0) = {check_B:.6f}")
assert np.isclose(check_B, target_B, rtol=1e-13)
assert np.allclose(swell_scratch_vals, swell_pkg_vals, rtol=1e-13)

# Build 2-panel engineering design figure sol16_fig1
H_mm_grid = np.linspace(0.8, 3.0, 45)
dp_car_gap = np.array([carreau_slit_iter(100.0, float(h * 1e-3))["dp"] / 1e5 for h in H_mm_grid])
# Reference Newtonian curve matched to Carreau pressure at H = 1.0 mm to highlight exponent difference H^-1.6 vs H^-3
dp_ref_1mm = carreau_slit_iter(100.0, 1.0e-3)["dp"] / 1e5
dp_newt_matched_gap = dp_ref_1mm * ((1.0 / H_mm_grid) ** 3)

import matplotlib.ticker as mticker

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

# Panel (a): Die pressure drop vs gap thickness H at 100 kg/h
ax1.loglog(H_mm_grid, dp_car_gap, "-", color=COLORS["cobalt"], lw=1.9, label=r"Carreau melt ($\propto H^{-1.6}$)")
ax1.loglog(H_mm_grid, dp_newt_matched_gap, "--", color=COLORS["crimson"], lw=1.6, label=r"Newtonian scaling ($\propto H^{-3}$)")
ax1.loglog([1.0, 2.0], [s_1mm["dp"] / 1e5, s_2mm["dp"] / 1e5], "o", color=COLORS["cobalt"], mfc="none", ms=5.2, mew=1.3)
ax1.set(
    xlabel="Sheet-die gap $H$ (mm)",
    ylabel=r"Die pressure drop $\Delta P$ (bar)",
    xlim=(0.75, 3.1),
    ylim=(2.5, 220.0),
)
ax1.set_xticks([0.8, 1.0, 1.5, 2.0, 3.0])
ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
ax1.legend(loc="upper right", fontsize=7.3)
panel_label(ax1, "(a)", x=0.05, y=0.14)

# Panel (b): Tanner (2000) extrudate swell design curve vs N1,w / tau_w
ax2.plot(rn_grid, swell_scratch_vals, "-", color=COLORS["indigo"], lw=1.9, label=r"Tanner Eq. (16.6) ($c_0 = 0.13$)")
ax2.axhline(1.13, color=COLORS["muted"], ls=":", lw=1.1, label="Newtonian offset (1.13)")
ax2.plot([rn_50pct], [target_B], "o", color=COLORS["crimson"], mfc="none", ms=6.0, mew=1.4, label=rf"$1.50$ at $N_1/\tau_w = {rn_50pct:.2f}$")
ax2.vlines(rn_50pct, 1.08, target_B, color=COLORS["crimson"], ls="--", lw=1.0)
ax2.hlines(target_B, 0.0, rn_50pct, color=COLORS["crimson"], ls="--", lw=1.0)
ax2.set(
    xlabel=r"Wall normal-stress ratio $N_{1,w} / \tau_w$ (-)",
    ylabel=r"Extrudate swell ratio $D_{\mathrm{ext}} / D_{\mathrm{die}}$ (-)",
    xlim=(0.0, 10.0),
    ylim=(1.08, 1.75),
)
ax2.legend(loc="upper left", fontsize=7.2)
panel_label(ax2, "(b)", x=0.96, y=0.22, ha="right")

show_figure(fig, "sol16_fig1")"""
    ),
    md(
        r"""
### Key Takeaway from Figure S16.1

Because of the $H^{-(2n + 1)} = H^{-1.6}$ sensitivity in panel (a), adjusting die-lip bolts alters local flow distribution far more gently in a shear-thinning polyolefin than in a Newtonian coating fluid. In panel (b), the $1/6$ exponent in Tanner's formula keeps swell modest at low elasticity, requiring $N_{1,w} / \tau_w \approx 6.72$ [recoverable shear $S_R \approx 3.36$] to reach $D_{\mathrm{ext}} / D_{\mathrm{die}} = 1.50$.
"""
    ),
]
