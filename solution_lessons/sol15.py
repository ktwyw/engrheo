"""Worked Solutions — Chapter 15: Pipe Flow of Non-Newtonian Fluids: Plug Profiles, Turbulence, and Restart."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(15)
        + r"""

This self-study tutor guide presents step-by-step worked solutions for all three graded exercises in Chapter 15, unifying viscoplastic line sizing, non-Newtonian laminar-to-turbulent transition penalties, and first-principles generalized friction identities:

1. **Exercise 1 (`[Verify]`)** decomposes no-slip Bingham concrete pumping pressure into its $D^{-1}$ static yield floor and its $\sim D^{-4}$ viscous dissipation surplus across standard slickline diameters, confirming exact equivalence between Herschel-Bulkley velocity integration and the Buckingham-Reiner dimensionless friction law.
2. **Exercise 2 (`[Diagnose]`)** quantifies the standpipe pressure penalty when doubling drilling-mud circulation rate pushes a drill string across the Ryan-Johnson laminar stability limit into Dodge-Metzner turbulence.
3. **Exercise 3 (`[Extend]`)** proves algebraically and numerically why Metzner and Reed's generalized Reynolds number $Re_{\mathrm{MR}}$ collapses all laminar power-law flows onto $f = 16 / Re_{\mathrm{MR}}$ and compiles a two-panel hydraulic design chart.
"""
    ),
    setup_cell(["from engrheo import datasets, fitting, flows, geometry"]),
    md(
        r"""
## Exercise 1 — [Verify] Concrete Slickline Diameter Scaling and Yield vs. Viscous Decomposition

### Engineering & Mathematical Strategy

For steady laminar flow of a Bingham plastic [where $\tau = \tau_y + \mu_p\dot\gamma$ for $\tau > \tau_y$] through a horizontal pipe of inner diameter $D$ and length $L$ at fixed volumetric throughput $Q$, total axial pressure drop $\Delta P$ decomposes into two physical terms:

$$\Delta P(D) = \Delta P_{\mathrm{yield}}(D) + \Delta P_{\mathrm{visc}}(D), \qquad \Delta P_{\mathrm{yield}}(D) = \frac{4\tau_y L}{D}$$

Examine how each component scales with pipe diameter $D$ at constant $Q$:
- **Static yield floor** [scaling as $\propto D^{-1}$]: $\Delta P_{\mathrm{yield}}$ balances yield stress acting over wall perimeter $\pi D L$ against pressure acting over cross-sectional area $\frac{\pi}{4}D^2$, giving $\Delta P_{\mathrm{yield}} \propto D / D^2 = D^{-1}$. Enlarging $D$ from $100\ \mathrm{mm}$ to $150\ \mathrm{mm}$ lowers $\Delta P_{\mathrm{yield}}$ by exactly $1.500\times$.
- **Viscous surplus** [scaling nearly as $\propto D^{-4}$]: When $\xi = \tau_y / \tau_w \ll 1$, expanding Buckingham's equation gives $\Delta P \approx \frac{16}{3}\tau_y L / D + 128\mu_p Q L / (\pi D^4)$, so $\Delta P_{\mathrm{visc}} \approx 128\mu_p Q L / (\pi D^4) + \frac{4}{3}\tau_y L / D$. The dominant Hagen-Poiseuille viscous term plunges as $D^{-4}$ [$1.5^4 = 5.0625\times$ between $100$ and $150\ \mathrm{mm}$, tempered slightly by the $\frac{4}{3}\tau_y L / D$ plug coupling term] because widening the pipe slows bulk speed $V \propto D^{-2}$ and widens the shear lengthscale $R \propto D$ simultaneously.

We regress $(\tau_y, \mu_p)$ from `concrete_flow_curve.csv`, evaluate `flows.pipe_hb` across $D \in \{100, 125, 150\}\ \mathrm{mm}$ at $Q = 30\ \mathrm{m^3\cdot h^{-1}}$ and $L = 100\ \mathrm{m}$, and assert machine-precision agreement (`rtol=1e-11`) against `flows.fanning_bingham_laminar`.
"""
    ),
    code(
        r"""conc_df = pd.read_csv(datasets.path("concrete_flow_curve.csv"), comment="#")
b_params = fitting.fit_flow_curve(conc_df["shear_rate_1_s"], conc_df["shear_stress_Pa"], "bingham").params
ty_c, mup_c = b_params["tau_y"], b_params["mu_p"]

Q_c, L_c, rho_c = 30.0 / 3600.0, 100.0, 2350.0
diams_m = (0.100, 0.125, 0.150)
records = []

for D_val in diams_m:
    s = flows.pipe_hb(ty_c, mup_c, 1.0, D_val / 2.0, Q=Q_c)
    dp_tot = s["dp_per_L"] * L_c
    dp_yld = 4.0 * ty_c * L_c / D_val
    dp_vis = dp_tot - dp_yld

    Re_b = rho_c * s["V"] * D_val / mup_c
    He_b = flows.hedstrom(rho_c, D_val, ty_c, mup_c)
    f_br = flows.fanning_bingham_laminar(Re_b, He_b)
    dp_br = 4.0 * f_br * (L_c / D_val) * (0.5 * rho_c * s["V"] ** 2)
    assert np.isclose(dp_tot, dp_br, rtol=1e-11)

    records.append((D_val * 1e3, dp_tot / 1e5, dp_yld / 1e5, dp_vis / 1e5, s["plug_radius"] / (D_val / 2.0)))
    print(
        f"D = {D_val*1e3:3.0f} mm: total = {dp_tot/1e5:6.2f} bar | "
        f"yield = {dp_yld/1e5:5.2f} bar | viscous = {dp_vis/1e5:6.2f} bar | plug r_p/R = {s['plug_radius']/(D_val/2.0):.3f}"
    )

yield_ratio_100_150 = records[0][2] / records[2][2]
visc_ratio_100_150 = records[0][3] / records[2][3]
print(f"100 mm vs 150 mm ratio: yield = {yield_ratio_100_150:.3f} (exact 1.500), viscous = {visc_ratio_100_150:.2f} (near 1.5^4 = {1.5**4:.2f})")

assert np.isclose(yield_ratio_100_150, 1.5, rtol=1e-12)
assert visc_ratio_100_150 > 4.5"""
    ),
    md(
        r"""
### Engineering Interpretation

1. **Steep pressure relief from upsizing slickline diameter:** At $Q = 30\ \mathrm{m^3\cdot h^{-1}}$, a narrow $100\ \mathrm{mm}$ line demands a conservative no-slip head of $179.60\ \mathrm{bar}$ per $100\ \mathrm{m}$—exceeding standard $85 - 130\ \mathrm{bar}$ trailer concrete pumps if wall lubrication degrades. Upsizing by $50\%$ to a $150\ \mathrm{mm}$ line cuts the viscous surplus by $4.51\times$ [from $154.64\ \mathrm{bar}$ down to $34.26\ \mathrm{bar}$] while lowering the yield floor by $1.500\times$ [from $24.96\ \mathrm{bar}$ to $16.64\ \mathrm{bar}$], slashing total no-slip pressure by $3.53\times$ to $50.90\ \mathrm{bar}$. Notice also that `flows.pipe_hb` and `flows.fanning_bingham_laminar` agree to relative tolerance $10^{-11}$ at every diameter tested, providing an independent algebraic cross-check on the pump schedule before issuing field piping drawings.
2. **Core plug growth in wider pipes:** Notice how $r_p / R = \tau_y / \tau_w$ expands from $0.139$ in the $100\ \mathrm{mm}$ pipe to $0.327$ in the $150\ \mathrm{mm}$ pipe as total wall shear stress drops closer to $\tau_y$, widening the unsheared central aggregate plug from $1.9\%$ to $10.7\%$ of the pipe cross-sectional area.

---

## Exercise 2 — [Diagnose] Regime-Transition Error When Doubling Drilling-Mud Pump Rate

### Engineering & Mathematical Strategy

In laminar power-law pipe flow, Eq. (15.2) implies $\Delta P_{\mathrm{lam}} \propto Q^n$, so doubling circulation rate multiplies laminar pressure loss by $2^n$. However, because $Re_{\mathrm{MR}} \propto V^{2 - n} \propto Q^{2 - n}$ grows super-linearly when $n < 1$ [with exponent $2 - 0.459 = 1.541$], doubling $Q$ from $250$ to $500\ \mathrm{US\ gal\cdot min^{-1}}$ multiplies $Re_{\mathrm{MR}}$ by $2^{1.541} = 2.91\times$, driving flow across the Ryan-Johnson threshold $Re_c(n) = 2392$ deep into Dodge-Metzner turbulence where $\Delta P_{\mathrm{turb}} \propto Q^{1.75 - 1.85}$.
"""
    ),
    code(
        r"""mud_df = pd.read_csv(datasets.path("drilling_mud_fann.csv"), comment="#")
tau_m, rate_m = geometry.fann35(mud_df["rpm"].to_numpy(), mud_df["dial_reading_deg"].to_numpy())
fast = rate_m >= 170.0
ord_f = np.argsort(rate_m[fast])
pl_m = fitting.fit_flow_curve(rate_m[fast][ord_f], tau_m[fast][ord_f], "power_law").params

D_m, L_m, rho_m = 0.1086, 1000.0, 1200.0
gpm_to_m3s = 6.30901964e-5

res_250 = flows.pressure_drop_power_law(250.0 * gpm_to_m3s, D_m, L_m, rho_m, pl_m["K"], pl_m["n"])
res_500 = flows.pressure_drop_power_law(500.0 * gpm_to_m3s, D_m, L_m, rho_m, pl_m["K"], pl_m["n"])

actual_ratio = res_500["dp"] / res_250["dp"]
laminar_scaling = 2.0 ** pl_m["n"]
naive_500_bar = (res_250["dp"] * laminar_scaling) / 1e5
deficit_bar = res_500["dp"] / 1e5 - naive_500_bar

print(f"250 gpm: Re_MR = {res_250['Re_MR']:.0f} ({res_250['regime']}), dP = {res_250['dp']/1e5:.2f} bar/km")
print(f"500 gpm: Re_MR = {res_500['Re_MR']:.0f} ({res_500['regime']}), dP = {res_500['dp']/1e5:.2f} bar/km")
print(f"Pressure amplification factor = {actual_ratio:.3f} vs laminar 2^n = {laminar_scaling:.3f}")
print(f"Pump-head deficit if turbulence is ignored at 500 gpm: {deficit_bar:.2f} bar per km")

assert res_250["regime"] == "laminar" and res_500["regime"] == "turbulent"
assert actual_ratio > 1.9 * laminar_scaling
assert deficit_bar > 6.5"""
    ),
    md(
        r"""
### Engineering Interpretation

1. **Quantifying the turbulence jump:** At $250\ \mathrm{gpm}$, $Re_{\mathrm{MR}} = 2092 < Re_c = 2392$, keeping the $4.276\ \mathrm{in}$ ID drill string inside the laminar regime at $\Delta P = 4.90\ \mathrm{bar\cdot km^{-1}}$. Applying naive laminar power-law scaling $2^n = 2^{0.459} = 1.375$ predicts only $6.74\ \mathrm{bar\cdot km^{-1}}$ at $500\ \mathrm{gpm}$, whereas actual turbulent pressure loss [at $Re_{\mathrm{MR}} = 6085$] jumps by $2.832\times$ to $13.88\ \mathrm{bar\cdot km^{-1}}$—creating an unaccounted $7.14\ \mathrm{bar\cdot km^{-1}}$ standpipe head shortfall.
2. **Deep-well standpipe and bit-hydraulics impact:** Along a $4.5\ \mathrm{km}$ directional drill string, overlooking the Ryan-Johnson / Dodge-Metzner transition underpredicts drill-pipe friction alone by $32.1\ \mathrm{bar}$ [$466\ \mathrm{psi}$]. Because surface mud pumps operate under a fixed maximum standpipe pressure rating, that unexpected friction penalty directly steals pressure drop from the drill-bit nozzles and downhole mud motor, forcing operators to throttle circulation back and risking poor cuttings transport in deviated wellbore sections.

---

## Exercise 3 — [Extend] First-Principles Metzner-Reed Identity and Hydraulic Design Chart

### Engineering & Mathematical Strategy

Eliminating $\tau_w$ between Eq. (15.2) [with $Q = \frac{\pi}{4}D^2 V$ and $R = D / 2$] and $f = \tau_w / (\frac{1}{2}\rho V^2)$ yields

$$\tau_w = K\left(\frac{3n + 1}{4n}\frac{8V}{D}\right)^n \quad \Longrightarrow \quad f = \frac{16\cdot 8^{n - 1}\ K \left(\frac{3n + 1}{4n}\right)^n}{\rho V^{2 - n} D^n} \equiv \frac{16}{Re_{\mathrm{MR}}}$$

because $2 \cdot 8^n = 16 \cdot 8^{n - 1}$ identically, and $\rho$ cancels completely out of $4(16 / Re_{\mathrm{MR}})(\frac{1}{2}\rho V^2) / D = 4\tau_w / D = \Delta P / L$. We verify this identity across four $(K, n, Q)$ fluids spanning $n \in [0.25, 1.35]$ and generate the two-panel hydraulic design chart `sol15_fig1`.
"""
    ),
    code(
        r"""def reynolds_metzner_reed_scratch(rho: float, V: float, D: float, K: float, n: float) -> float:
    return float(rho * (V ** (2.0 - n)) * (D**n) / ((8.0 ** (n - 1.0)) * K * (((3.0 * n + 1.0) / (4.0 * n)) ** n)))


for K_t, n_t, Q_t in ((0.15, 1.0, 1.0e-3), (0.50, 0.40, 1.5e-3), (2.40, 0.25, 0.8e-3), (0.80, 1.35, 1.2e-3)):
    R_t, rho_t = 0.025, 1050.0
    D_t = 2.0 * R_t
    V_t = Q_t / (np.pi * R_t**2)
    re_s = reynolds_metzner_reed_scratch(rho_t, V_t, D_t, K_t, n_t)
    re_lib = flows.reynolds_metzner_reed(rho_t, V_t, D_t, K_t, n_t)
    dp_from_f = 4.0 * (16.0 / re_s) / D_t * (0.5 * rho_t * V_t**2)
    dp_exact = flows.pipe_power_law(K_t, n_t, R_t, Q=Q_t)["dp_per_L"]
    assert np.isclose(re_s, re_lib, rtol=1e-13)
    assert np.isclose(dp_from_f, dp_exact, rtol=1e-13)

print("Verified exact identity 4*(16/Re_MR)*(0.5*rho*V^2)/D == pipe_power_law['dp_per_L'] across 4 test fluids.")

# Build 2-panel diagnostic figure sol15_fig1
D_grid_mm = np.linspace(80.0, 180.0, 60)
dp_tot_grid = np.array([flows.pipe_hb(ty_c, mup_c, 1.0, (d * 1e-3) / 2.0, Q=Q_c)["dp_per_L"] * L_c / 1e5 for d in D_grid_mm])
dp_yld_grid = np.array([4.0 * ty_c * L_c / (d * 1e-3) / 1e5 for d in D_grid_mm])
dp_vis_grid = dp_tot_grid - dp_yld_grid

gpm_sweep = np.linspace(50.0, 600.0, 120)
re_sweep = []
ratio_turb_to_lam = []
for g in gpm_sweep:
    q_s = float(g * gpm_to_m3s)
    hyd = flows.pressure_drop_power_law(q_s, D_m, L_m, rho_m, pl_m["K"], pl_m["n"])
    dp_lam = flows.pipe_power_law(pl_m["K"], pl_m["n"], D_m / 2.0, Q=q_s)["dp_per_L"] * L_m
    re_sweep.append(hyd["Re_MR"])
    ratio_turb_to_lam.append(hyd["dp"] / dp_lam)

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

# Panel (a): Concrete line-diameter sensitivity decomposition
ax1.plot(D_grid_mm, dp_tot_grid, "-", color=COLORS["indigo"], lw=1.8, label=r"Total no-slip $\Delta P$")
ax1.plot(D_grid_mm, dp_vis_grid, "--", color=COLORS["crimson"], lw=1.6, label=r"Viscous part ($\sim D^{-4}$)")
ax1.plot(D_grid_mm, dp_yld_grid, ":", color=COLORS["cerulean"], lw=1.7, label=r"Yield floor $4\tau_y L/D$ ($\sim D^{-1}$)")
ax1.plot([r[0] for r in records], [r[1] for r in records], "o", color=COLORS["indigo"], mfc="none", ms=4.8, label="100, 125, 150 mm")
ax1.set(
    xlabel="Pipe inner diameter $D$ (mm)",
    ylabel=r"Pressure drop $\Delta P$ (bar)",
    xlim=(80.0, 180.0),
    ylim=(0.0, 320.0),
)
ax1.legend(loc="upper right", fontsize=7.0)
panel_label(ax1, "(a)", "Concrete line-size decomposition")

# Panel (b): Turbulent-to-laminar pressure-drop amplification vs Re_MR
Re_c_mud = flows.critical_reynolds_power_law(pl_m["n"])
ax2.axvline(Re_c_mud, color=COLORS["muted"], ls="--", lw=1.1, label=rf"Ryan-Johnson $Re_c = {Re_c_mud:.0f}$")
ax2.plot(re_sweep, ratio_turb_to_lam, "-", color=COLORS["crimson"], lw=1.8, label=r"$\Delta P_{\mathrm{actual}} / \Delta P_{\mathrm{laminar}}$")
ax2.plot(
    [res_250["Re_MR"], res_500["Re_MR"]],
    [1.0, res_500["dp"] / (flows.pipe_power_law(pl_m["K"], pl_m["n"], D_m / 2.0, Q=500.0 * gpm_to_m3s)["dp_per_L"] * L_m)],
    "o",
    color=COLORS["indigo"],
    mfc="none",
    ms=5.2,
    mew=1.3,
    label="250 and 500 gpm",
)
ax2.set(
    xlabel=r"Metzner-Reed Reynolds number $Re_{\mathrm{MR}}$ ($-$)",
    ylabel=r"Amplification $\Delta P_{\mathrm{actual}} / \Delta P_{\mathrm{laminar}}$ ($-$)",
    xlim=(200.0, 8200.0),
    ylim=(0.85, 2.5),
)
ax2.legend(loc="lower right", fontsize=7.0)
panel_label(ax2, "(b)", "Turbulent pressure amplification")

show_figure(fig, "sol15_fig1")"""
    ),
    md(
        r"""
### Engineering Interpretation

1. **Exact Metzner-Reed collapse across constitutive regimes:** Across strongly shear-thinning [$n = 0.25, 0.40$], Newtonian [$n = 1.00$], and shear-thickening [$n = 1.35$] power-law test fluids, $4(16 / Re_{\mathrm{MR}})(\frac{1}{2}\rho V^2) / D$ matches `flows.pipe_power_law` to $13$ significant digits, confirming why $Re_{\mathrm{MR}}$ serves as the universal single abscissa for generalized non-Newtonian Moody charts.
2. **Diminishing returns at large slickline diameters:** Once pipe widening lowers $\Delta P_{\mathrm{visc}}$ down toward $\Delta P_{\mathrm{yield}}$ [near $D \approx 170\ \mathrm{mm}$], further diameter increases deliver modest pressure savings because the irreducible $4\tau_y L / D$ static yield floor decays only inversely with diameter while concrete hold-up weight inside placing booms increases quadratically as $D^2$.

### How to Read the Solution Figure (`Figure S15.1`)

- **Panel (a) — Slickline Diameter Decomposition:** At fixed placement rate $Q = 30\ \mathrm{m^3\cdot h^{-1}}$, total no-slip Bingham pressure [solid indigo curve, with open indigo circles marking $100, 125, 150\ \mathrm{mm}$] plunges from $> 320\ \mathrm{bar}$ at $80\ \mathrm{mm}$ to $50.9\ \mathrm{bar}$ at $150\ \mathrm{mm}$ and $32.2\ \mathrm{bar}$ at $180\ \mathrm{mm}$. Comparing the dashed crimson viscous curve [scaling nearly as $D^{-4}$] against the dotted cerulean static yield floor [scaling as $D^{-1}$] shows visually why narrow lines below $115\ \mathrm{mm}$ are choked by viscous wall shear while wide lines approach the yield floor.
- **Panel (b) — Dimensionless Turbulence Multiplier:** Below the vertical dashed Ryan-Johnson threshold $Re_c = 2392$ [including the left indigo circle at $250\ \mathrm{gpm}$], $\Delta P_{\mathrm{actual}} / \Delta P_{\mathrm{laminar}} = 1.000$ identically by construction of $Re_{\mathrm{MR}}$. Crossing $Re_c$ triggers a discontinuous step jump onto the Dodge-Metzner turbulent branch followed by steady monotonic growth through $2.06\times$ at $500\ \mathrm{gpm}$ [right indigo circle at $Re_{\mathrm{MR}} = 6085$] and $2.48\times$ near $Re_{\mathrm{MR}} = 8000$.
"""
    ),
]
