"""Worked Solutions — Chapter 15: Pipe Flow of Non-Newtonian Fluids: Plug Profiles, Turbulence, and Restart."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(15)
        + r"""

This notebook provides self-verifying worked solutions for all three graded exercises in Chapter 15, examining concrete slickline diameter scaling, laminar-to-turbulent regime amplification in drill strings, and the exact algebraic identity behind the Metzner-Reed Reynolds number.
"""
    ),
    setup_cell(["from engrheo import datasets, fitting, flows, geometry"]),
    md(
        r"""
## Exercise 1 — Concrete Slickline Diameter Scaling and Yield vs. Viscous Decomposition

**Engineering & Mathematical Strategy:**
For a Bingham plastic where $\tau = \tau_y + \mu_p\dot\gamma$ at fixed volumetric flow rate $Q$, the static yield contribution to pressure drop is $\Delta P_{\mathrm{yield}} = 4\tau_y L / D \propto D^{-1}$, whereas in the high-shear limit $\tau_w \gg \tau_y$ the viscous term approaches Hagen-Poiseuille scaling $128\mu_p Q L / (\pi D^4) \propto D^{-4}$ [with exact intermediate coupling captured by Eq. (15.4) and the Buckingham-Reiner equation Eq. (15.5)]. We evaluate both `flows.pipe_hb` and `flows.fanning_bingham_laminar` at $D \in \{100,\ 125,\ 150\}\ \mathrm{mm}$ and verify machine-precision equivalence.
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
Stepping up from a $100\ \mathrm{mm}$ to a $150\ \mathrm{mm}$ line reduces the yield floor by $1.5\times$ [$24.2\ \mathrm{bar} \to 16.1\ \mathrm{bar}$] while cutting the viscous surplus by nearly $5\times$ [$123.5\ \mathrm{bar} \to 25.1\ \mathrm{bar}$], slashing total no-slip pump pressure from $147.7\ \mathrm{bar}$ to $41.2\ \mathrm{bar}$.

---

## Exercise 2 — Regime-Transition Error When Doubling Drilling-Mud Pump Rate

**Engineering & Mathematical Strategy:**
In laminar power-law pipe flow, Eq. (15.2) implies $\Delta P \propto Q^n$, so doubling $Q$ multiplies $\Delta P$ by $2^n$. However, if doubling $Q$ crosses the Ryan-Johnson threshold $Re_c(n)$ into Dodge-Metzner turbulence, the friction factor ceases to fall as $16 / Re_{\mathrm{MR}}$ and flattens onto a logarithmic turbulent branch where $\Delta P \propto Q^{1.75 - 1.90}$.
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
At $250\ \mathrm{gpm}$, $Re_{\mathrm{MR}} \approx 2092 < Re_c = 2392$, so the drill string is still laminar with $\Delta P = 4.90\ \mathrm{bar\cdot km^{-1}}$. Doubling to $500\ \mathrm{gpm}$ raises $Re_{\mathrm{MR}}$ to $6085$ (turbulent), jumping $\Delta P$ by $2.83\times$ to $13.88\ \mathrm{bar\cdot km^{-1}}$ instead of the $2^{0.46} = 1.38\times$ [$6.74\ \mathrm{bar\cdot km^{-1}}$] predicted by laminar scaling—a $7.14\ \mathrm{bar\cdot km^{-1}}$ underestimation per kilometer of drill pipe.

---

## Exercise 3 — First-Principles Metzner-Reed Identity and Hydraulic Design Chart

**Engineering & Mathematical Strategy:**
Eliminating $\tau_w$ between $Q = \frac{\pi R^3 n}{3n + 1}(\tau_w / K)^{1/n}$ and $f = \tau_w / (\frac{1}{2}\rho V^2)$ with $V = Q / (\pi R^2)$ and $D = 2R$ gives

$$\tau_w = K\left(\frac{3n + 1}{4n}\frac{8V}{D}\right)^n \implies f = \frac{16}{Re_{\mathrm{MR}}} \quad \Longleftrightarrow \quad Re_{\mathrm{MR}} = \frac{\rho V^{2-n} D^n}{8^{n-1} K \left(\frac{3n + 1}{4n}\right)^n}$$

We verify this algebraic identity across diverse $(K, n, Q)$ states and plot the two-panel hydraulic design summary (`sol15_fig1`).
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

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

# Panel (a): Concrete line-diameter sensitivity decomposition
ax1.plot(D_grid_mm, dp_tot_grid, "-", color=COLORS["indigo"], lw=1.8, label="Total no-slip dP")
ax1.plot(D_grid_mm, dp_vis_grid, "--", color=COLORS["crimson"], lw=1.6, label=r"Viscous part ($\sim D^{-4}$)")
ax1.plot(D_grid_mm, dp_yld_grid, ":", color=COLORS["cerulean"], lw=1.7, label=r"Yield floor $4\tau_y L/D$ ($\sim D^{-1}$)")
ax1.plot([r[0] for r in records], [r[1] for r in records], "o", color=COLORS["indigo"], mfc="none", ms=4.8)
ax1.set(
    xlabel="Pipe inner diameter $D$ (mm)",
    ylabel=r"Pressure drop $\Delta P$ (bar)",
    xlim=(80.0, 180.0),
    ylim=(0.0, 320.0),
)
ax1.legend(loc="upper right", fontsize=7.3)
panel_label(ax1, "(a)", x=0.96, y=0.52, ha="right")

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
    xlabel=r"Metzner-Reed Reynolds number $Re_{\mathrm{MR}}$ (-)",
    ylabel=r"Amplification $\Delta P_{\mathrm{actual}} / \Delta P_{\mathrm{laminar}}$ (-)",
    xlim=(200.0, 8200.0),
    ylim=(0.85, 2.5),
)
ax2.legend(loc="upper left", fontsize=7.3)
panel_label(ax2, "(b)", x=0.96, y=0.15, ha="right")

show_figure(fig, "sol15_fig1")"""
    ),
    md(
        r"""
### Key Takeaway from Figure S15.1

In concrete slicklines (panel a), the viscous component dominates narrow lines where $D < 130\ \mathrm{mm}$ because of its steep $D^{-4}$ sensitivity, whereas in wide lines where $D \ge 160\ \mathrm{mm}$ the $D^{-1}$ yield floor approaches half of the total pressure budget. In drill strings (panel b), $\Delta P_{\mathrm{actual}} / \Delta P_{\mathrm{laminar}}$ equals $1.0$ identically up to $Re_c \approx 2392$ by construction of $Re_{\mathrm{MR}}$, then climbs past $2.0$ once $Re_{\mathrm{MR}}$ exceeds $6000$.
"""
    ),
]
