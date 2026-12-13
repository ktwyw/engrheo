"""Worked Solutions — Chapter 16: Mixing and Polymer Processing: Metzner-Otto Power, Yield Caverns, Slit Dies, and Swell."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(16)
        + r"""

This self-study tutor guide presents step-by-step worked solutions for all three graded exercises in Chapter 16, linking non-Newtonian constitutive exponents directly to agitator drive sizing, extrusion die-lip gap adjustments, and viscoelastic profile-die compensation:

1. **Exercise 1 (`[Verify]`)** proves the exact algebraic identity connecting log-chord Carreau shear thinning across an agitator speed interval $[N_1, N_2]$ to Metzner-Otto shaft-power [$P \propto N^{n_{\mathrm{eff}} + 1}$] and gearbox-torque [$M \propto N^{n_{\mathrm{eff}}}$] scaling.
2. **Exercise 2 (`[Diagnose]`)** quantifies how opening a coat-hanger sheet-die lip gap lowers head pressure [scaling as $H^{-(2n + 1)}$] and wall shear stress [scaling as $H^{-2n}$], clearing sharkskin melt fracture at commercial throughput.
3. **Exercise 3 (`[Extend]`)** inverts Tanner's extrudate-swell equation in closed form to determine the exact recoverable shear and normal-stress ratio required for $50\%$ die swell, paired with a two-panel extrusion design chart.
"""
    ),
    setup_cell(["from engrheo import flows, models"]),
    md(
        r"""
## Exercise 1 — [Verify] Metzner-Otto Shaft-Power and Torque Scaling Exponents

### Engineering & Mathematical Strategy

In the laminar mixing regime, Eq. (16.1) gives shaft power $P(N) = K_p\ \eta(k_s N)\ N^2 D^3$ and torque $M(N) = P(N) / (2\pi N)$ with $N$ in $\mathrm{rev\cdot s^{-1}}$. Between $N_1 = 0.50\ \mathrm{rev\cdot s^{-1}}$ [where $\dot\gamma_1 = k_s N_1 = 5.50\ \mathrm{s^{-1}}$ and $\lambda\dot\gamma_1 = 66 \gg 1$] and $N_2 = 2.00\ \mathrm{rev\cdot s^{-1}}$ [where $\dot\gamma_2 = 22.0\ \mathrm{s^{-1}}$ and $\lambda\dot\gamma_2 = 264 \gg 1$], the Carreau xanthan dispersion sits deep inside its shear-thinning branch. Defining the exact log-chord power-law parameters $(K_{\mathrm{eff}}, n_{\mathrm{eff}})$ matching $\eta(\dot\gamma_1)$ and $\eta(\dot\gamma_2)$ via

$$n_{\mathrm{eff}} = 1 + \frac{\ln[\eta(\dot\gamma_2) / \eta(\dot\gamma_1)]}{\ln(\dot\gamma_2 / \dot\gamma_1)}, \qquad K_{\mathrm{eff}} = \eta(\dot\gamma_1)\ \dot\gamma_1^{1 - n_{\mathrm{eff}}}$$

ensures an exact algebraic identity because $\dot\gamma_2 / \dot\gamma_1 = N_2 / N_1$:

$$\frac{\ln(P_2 / P_1)}{\ln(N_2 / N_1)} = \frac{\ln[\eta(\dot\gamma_2) / \eta(\dot\gamma_1)] + 2\ln(N_2 / N_1)}{\ln(N_2 / N_1)} = n_{\mathrm{eff}} + 1$$

Passing $(K_{\mathrm{eff}}, n_{\mathrm{eff}})$ into `flows.mixing_power_laminar` must therefore reproduce $P_1, P_2$ and $M_1, M_2$ to machine precision.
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
### Engineering Interpretation

1. **Exact exponent verification:** `power_exp` matches $n_{\mathrm{eff}} + 1 = 1.2518$ to $13$ significant digits, sitting $0.0018$ above the asymptotic Carreau index $n = 0.2500$ due to slight residual knee curvature and the $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$ solvent floor.
2. **Motor and gearbox sizing implications:** Quadrupling speed from $0.5$ to $2.0\ \mathrm{rev\cdot s^{-1}}$ increases shaft power by only $4^{1.2518} = 5.67\times$ [from $26.48\ \mathrm{mW}$ to $150.18\ \mathrm{mW}$] instead of the Newtonian $16.0\times$, and raises shaft torque by just $4^{0.2518} = 1.418\times$ instead of $4.0\times$—preventing severe gearbox oversizing during scale-up while highlighting that low-speed starting torque is already $71\%$ of full-speed laminar torque. In industrial fermentation and hydrocolloid blending vessels equipped with variable-frequency drives, specifying the speed reducer from Metzner-Otto torque scaling rather than Newtonian extrapolations avoids costly over-rating of shafts, mechanical seals, and gear housings while ensuring adequate torque margin during cold low-rpm startup.

---

## Exercise 2 — [Diagnose] Sheet-Die Lip Opening and Commercial Sharkskin Clearance

### Engineering & Mathematical Strategy

For a planar slit die of width $W \gg H$, gap $H$, and land length $L_{\mathrm{die}}$ at fixed mass throughput $\dot{m} = \rho_m Q$, Eq. (16.3) predicts pure power-law gap scalings:

$$\Delta P \propto H^{-(2n + 1)}, \qquad \tau_w = \frac{\Delta P\ H}{2 L_{\mathrm{die}}} \propto H^{-2n}$$

For our Carreau polyolefin [with $n = 0.30$], doubling $H$ from $1.0\ \mathrm{mm}$ to $2.0\ \mathrm{mm}$ at $100\ \mathrm{kg\cdot h^{-1}}$ reduces $\Delta P$ by $\approx 2^{1.60} = 3.031\times$ [much gentler than Newtonian $2^3 = 8.000\times$]. At commercial throughput $\dot{m} = 1000\ \mathrm{kg\cdot h^{-1}}$, widening a tight $0.50\ \mathrm{mm}$ lip to $1.0\ \mathrm{mm}$ lowers $\tau_w$ by $2^{0.60} = 1.516\times$ to clear the $\tau_{w,\mathrm{crit}} = 0.12\ \mathrm{MPa}$ sharkskin fracture ceiling.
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
### Engineering Interpretation

1. **Gap-doubling pressure ratio:** Doubling lip opening from $1.0$ to $2.0\ \mathrm{mm}$ lowers head pressure at $100\ \mathrm{kg\cdot h^{-1}}$ from $41.89\ \mathrm{bar}$ to $13.81\ \mathrm{bar}$—a $3.034\times$ reduction matching the asymptotic power-law factor $2^{1.60} = 3.031$ within $0.1\%$, and far milder than the $8.000\times$ drop predicted by Newtonian cubic slit scaling. Notice why $3.034$ sits marginally above $3.031$: widening the gap reduces wall shear rate fourfold [from $395\ \mathrm{s^{-1}}$ down to $98.7\ \mathrm{s^{-1}}$], nudging $\lambda\dot\gamma_w$ slightly closer to the Carreau plateau knee where $n_{\mathrm{loc}}$ increases slightly above $0.300$.
2. **External chill-roll drawdown strategy for thin-gauge cast film:** At commercial output $\dot{m} = 1000\ \mathrm{kg\cdot h^{-1}}$, machining the die lips directly to the finished $0.50\ \mathrm{mm}$ sheet thickness drives $\tau_w = 0.127\ \mathrm{MPa} > 0.120\ \mathrm{MPa}$ [alongside a steep $254\ \mathrm{bar}$ manifold pressure], triggering matte sharkskin surface fracture across the web. Opening the die lip to $1.0\ \mathrm{mm}$ cuts wall shear stress by $1.52\times$ down to $0.084\ \mathrm{MPa}$ [$30\%$ below the sharkskin ceiling, with head pressure dropping threefold to $83.8\ \mathrm{bar}$] while external chill-roll haul-off tension draws the molten curtain smoothly down to $0.50\ \mathrm{mm}$ gauge in planar extension without wall-slip fracture.

---

## Exercise 3 — [Extend] Exact Tanner Swell Inversion and Die/Swell Design Chart

### Engineering & Mathematical Strategy

Writing $B = D_{\mathrm{ext}} / D_{\mathrm{die}}$, $c_0 = 0.13$, and $R_N = N_{1,w} / \tau_w = 2 S_R \ge 0$ in Tanner's Eq. (16.6) gives $B = c_0 + (1 + R_N^2 / 8)^{1/6}$. Isolating $R_N$ step by step for $B \ge 1 + c_0 = 1.13$ yields the closed-form inverse:

$$R_N(B) = \sqrt{8\left[(B - c_0)^6 - 1\right]}, \qquad S_R(B) = \frac{1}{2} R_N(B)$$

At $B = 1.50$, $(1.50 - 0.13)^6 = 1.37^6 = 6.6117$, giving $R_N = \sqrt{8 \times 5.6117} = 6.7004$ and $S_R = 3.3502$. We verify against `flows.tanner_swell` and build `sol16_fig1`.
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

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

# Panel (a): Die pressure drop vs gap thickness H at 100 kg/h
ax1.loglog(H_mm_grid, dp_car_gap, "-", color=COLORS["cobalt"], lw=1.9, label=r"Carreau melt ($\propto H^{-1.6}$)")
ax1.loglog(H_mm_grid, dp_newt_matched_gap, "--", color=COLORS["crimson"], lw=1.6, label=r"Newtonian ($\propto H^{-3}$)")
ax1.loglog([1.0, 2.0], [s_1mm["dp"] / 1e5, s_2mm["dp"] / 1e5], "o", color=COLORS["cobalt"], mfc="none", ms=5.2, mew=1.3, label=r"$H = 1.0, 2.0$ mm")
ax1.set(
    xlabel="Sheet-die gap $H$ (mm)",
    ylabel=r"Die pressure drop $\Delta P$ (bar)",
    xlim=(0.75, 3.1),
    ylim=(1.4, 220.0),
)
ax1.set_xticks([0.8, 1.0, 1.5, 2.0, 3.0])
ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
ax1.legend(loc="upper right", fontsize=6.9)
panel_label(ax1, "(a)", "Slit-die gap pressure scaling")

# Panel (b): Tanner (2000) extrudate swell design curve vs N1,w / tau_w
ax2.plot(rn_grid, swell_scratch_vals, "-", color=COLORS["indigo"], lw=1.9, label=r"Tanner Eq. (16.6) ($c_0 = 0.13$)")
ax2.axhline(1.13, color=COLORS["muted"], ls=":", lw=1.1, label="Newtonian offset (1.13)")
ax2.plot([rn_50pct], [target_B], "o", color=COLORS["crimson"], mfc="none", ms=6.0, mew=1.4, label=rf"$1.50$ at $N_1/\tau_w = {rn_50pct:.2f}$")
ax2.vlines(rn_50pct, 1.08, target_B, color=COLORS["crimson"], ls="--", lw=1.0)
ax2.hlines(target_B, 0.0, rn_50pct, color=COLORS["crimson"], ls="--", lw=1.0)
ax2.set(
    xlabel=r"Wall normal-stress ratio $N_{1,w} / \tau_w$ ($-$)",
    ylabel=r"Extrudate swell ratio $D_{\mathrm{ext}} / D_{\mathrm{die}}$ ($-$)",
    xlim=(0.0, 10.0),
    ylim=(1.08, 1.75),
)
ax2.legend(loc="upper left", fontsize=7.0)
panel_label(ax2, "(b)", "Inverted Tanner swell curve")

show_figure(fig, "sol16_fig1")"""
    ),
    md(
        r"""
### Engineering Interpretation

1. **Large normal-stress requirement for fifty-percent diameter swell:** Because of the $1/6$ three-dimensional elastic recoil exponent in Tanner's balance, modest normal-stress ratios where $N_{1,w} / \tau_w \le 1$ add barely $2\%$ elastic expansion on top of the $13\%$ Newtonian creeping-jet rearrangement. Reaching $D_{\mathrm{ext}} / D_{\mathrm{die}} = 1.50$ [a $2.25\times$ cross-sectional area expansion] requires first normal stress at the die wall to exceed wall shear stress by $6.7004\times$ [recoverable shear $S_R = 3.3502$], a level commonly reached in broad-molar-mass-distribution polyolefins, PVC profile compounds, and elastomers.
2. **Tooling undersize compensation:** Producing a zero-drawdown cylindrical rod or medical-tubing outer diameter of $D_{\mathrm{ext}} = 3.00\ \mathrm{mm}$ at an operating wall shear rate where $N_{1,w} / \tau_w = 6.70$ requires machining a long-land circular die orifice to $D_{\mathrm{die}} = 3.00 / 1.50 = 2.00\ \mathrm{mm}$. In plant practice, pairing this long-land Tanner baseline with controlled air-gap haul-off drawdown allows extrusion engineers to fine-tune finished diameter across resin lot-to-lot molar-mass variations without re-machining steel die inserts.

### How to Read the Solution Figure (`Figure S16.1`)

- **Panel (a) — Lip-Gap Scaling Contrast:** Matched at $H = 1.0\ \mathrm{mm}$ [where $\Delta P = 41.89\ \mathrm{bar}$], the Carreau curve [solid cobalt, log-log slope $-1.6$] varies far more gently across human-readable lip openings $[0.8, 1.0, 1.5, 2.0, 3.0]\ \mathrm{mm}$ than the dashed crimson Newtonian curve [log-log slope $-3.0$]. Consequently, operators adjusting flexible lip bolts on a coat-hanger sheet die need roughly twice the bolt displacement to correct a local gauge band in a strongly shear-thinning polyolefin compared with a Newtonian coating liquid, while wider gaps retain healthy manifold back-pressure for uniform cross-width distribution.
- **Panel (b) — Graphical Tanner Inversion:** Rising with zero initial slope from the dotted $1.13$ Newtonian baseline at $N_{1,w} / \tau_w = 0$ before bending onto an approximately $R_N^{1/3}$ elastic recoil curve, the solid indigo trajectory passes directly through the open crimson target marker and dashed hairlines at $N_{1,w} / \tau_w = 6.70$ and $D_{\mathrm{ext}} / D_{\mathrm{die}} = 1.50$.
"""
    ),
]
