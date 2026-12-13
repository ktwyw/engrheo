"""Worked Solutions for Chapter 13: Suspensions and Emulsions."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(13)
        + r"""

## Worked Solutions Overview

These self-verifying solutions address the three graded exercises in Chapter 13 (`Verify`, `Diagnose`, `Extend`), deriving exact Krieger-Dougherty dosing tolerances, dilute-expansion validity thresholds on `glass_beads_suspension.csv` (Tier 2 synthetic teaching dataset), and asymmetric Farris bimodal optimization."""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, suspensions as su"]),
    md(
        r"""## Exercise 1 — [Verify] Analytical Inversion of Krieger-Dougherty & Solids Dosing Tolerance

**Engineering & Mathematical Strategy:**
Inverting $\eta_r = (1 - \phi / \phi_{\mathrm{max}})^{-[\eta]\phi_{\mathrm{max}}}$ algebraically gives

$$
\phi(\eta_r) = \phi_{\mathrm{max}} \left[ 1 - \eta_r^{-1 / ([\eta]\phi_{\mathrm{max}})} \right].
$$

Evaluating $\Delta\phi = \phi(1.25\ \eta_r) - \phi(\eta_r)$ at $\eta_r = 50$ quantifies directly how tight gravimetric moisture and solids control must be near maximum packing."""
    ),
    code(
        r"""gb_df = pd.read_csv(datasets.path("glass_beads_suspension.csv"), comment="#")
phi_obs = gb_df["volume_fraction"].to_numpy()
etar_obs = gb_df["relative_viscosity"].to_numpy()
pm = su.fit_krieger_dougherty(phi_obs, etar_obs, fix_intrinsic=2.5)["phi_max"]


def invert_kd(etar_target: float, phi_max_val: float, intrinsic_val: float = 2.5) -> float:
    return float(phi_max_val * (1.0 - etar_target ** (-1.0 / (intrinsic_val * phi_max_val))))


for target in (10.0, 50.0, 100.0):
    p_sol = invert_kd(target, pm)
    rt_check = su.krieger_dougherty(p_sol, pm)
    assert np.isclose(rt_check, target, rtol=1e-13)
    print(f"Target eta_r = {target:5.0f} -> phi = {p_sol:.4f} (round-trip check = {rt_check:.2f})")

phi_50 = invert_kd(50.0, pm)
phi_625 = invert_kd(50.0 * 1.25, pm)
dphi_25pct = phi_625 - phi_50
print(f"\nAt eta_r = 50 (phi = {phi_50:.4f}), a +25% viscosity cap allows only delta_phi = +{dphi_25pct:.4f} (+{100*dphi_25pct:.2f} vol% solids)")
assert 0.004 < dphi_25pct < 0.012"""
    ),
    md(
        r"""## Exercise 2 — [Diagnose] Quantitative Breakdown Thresholds of Einstein, Batchelor, and Quemada

**Engineering & Mathematical Strategy:**
Comparing `su.einstein` and `su.batchelor` against `su.krieger_dougherty(..., pm)` on both the discrete `glass_beads_suspension.csv` grid and a continuous grid $\phi \in (0, 0.50]$ isolates the exact volume fractions where neglecting pairwise $O(\phi^2)$ and multi-body $O(\phi^3)$ crowding exceeds $10\%$ and $25\%$ relative underestimation."""
    ),
    code(
        r"""comp_table = pd.DataFrame({
    "phi": phi_obs,
    "Synthetic obs.": etar_obs,
    "Einstein": su.einstein(phi_obs),
    "Batchelor": su.batchelor(phi_obs),
    "Krieger-Dougherty": su.krieger_dougherty(phi_obs, pm),
    "Quemada": su.quemada(phi_obs, pm),
})
print(comp_table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

phi_dense = np.linspace(0.001, 0.50, 2000)
kd_ref = su.krieger_dougherty(phi_dense, pm)
err_ein = 1.0 - su.einstein(phi_dense) / kd_ref
err_bat = 1.0 - su.batchelor(phi_dense) / kd_ref

phi_ein_10 = float(phi_dense[np.nonzero(err_ein > 0.10)[0][0]])
phi_ein_25 = float(phi_dense[np.nonzero(err_ein > 0.25)[0][0]])
phi_bat_10 = float(phi_dense[np.nonzero(err_bat > 0.10)[0][0]])
phi_bat_25 = float(phi_dense[np.nonzero(err_bat > 0.25)[0][0]])

print(
    f"\nRelative underestimation vs Krieger-Dougherty (phi_max = {pm:.3f}):\n"
    f"  Einstein  exceeds 10% error at phi = {phi_ein_10:.3f}, 25% error at phi = {phi_ein_25:.3f}\n"
    f"  Batchelor exceeds 10% error at phi = {phi_bat_10:.3f}, 25% error at phi = {phi_bat_25:.3f}"
)
assert 0.08 < phi_ein_10 < phi_bat_10 < 0.28
assert phi_ein_25 < phi_bat_25"""
    ),
    md(
        r"""## Exercise 3 — [Extend — Implement It Yourself] Asymmetric Farris Bimodal Optimizer (Angular Fines + Spherical Coarse Particles)

**Engineering & Mathematical Strategy:**
At high total solids $\phi_{\mathrm{tot}}$ (potentially exceeding one or both monodisperse packing limits), `su.farris_bimodal` is finite strictly inside the admissible fine-fraction interval where $\phi_c = (1 - x_f)\phi_{\mathrm{tot}} < \phi_{\mathrm{max},c}$ and $\phi_{f,\mathrm{eff}} = x_f\phi_{\mathrm{tot}} / [1 - (1 - x_f)\phi_{\mathrm{tot}}] < \phi_{\mathrm{max},f}$. Solving those two inequalities yields the exact feasible open interval $(x_{f,\min},\ x_{f,\max})$:

$$
x_{f,\min} = \max\left(0,\ 1 - \frac{\phi_{\mathrm{max},c}}{\phi_{\mathrm{tot}}}\right), \qquad x_{f,\max} = \min\left(1,\ \frac{\phi_{\mathrm{max},f}(1 - \phi_{\mathrm{tot}})}{\phi_{\mathrm{tot}}(1 - \phi_{\mathrm{max},f})}\right).
$$

Minimizing `su.farris_bimodal` inside $(x_{f,\min}, x_{f,\max})$ for $\phi_{\mathrm{max},f} = 0.54 < \phi_{\mathrm{max},c} = 0.64$ shows that poorer-packing angular fines shift $x_f^{\ast}$ downward (favoring a larger coarse fraction) while still boosting the maximum pumpable solids at $\eta_r \le 25$ well beyond the monodisperse coarse ceiling."""
    ),
    code(
        r"""pm_f_asym, pm_c_asym = 0.54, 0.64


def optimize_bimodal(phi_tot: float, pm_f: float, pm_c: float) -> tuple[float, float]:
    eps = 1.0e-5
    xf_lo = max(0.0, 1.0 - pm_c / phi_tot) + eps
    xf_hi = min(1.0, pm_f * (1.0 - phi_tot) / (phi_tot * (1.0 - pm_f))) - eps
    if xf_lo >= xf_hi:
        return np.nan, np.inf
    res = optimize.minimize_scalar(
        lambda x: np.log(su.farris_bimodal(phi_tot, float(x), pm_f, pm_c)),
        bounds=(xf_lo, xf_hi),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return float(res.x), float(np.exp(res.fun))


phi_scan = np.linspace(0.45, 0.72, 55)
xf_asym_list, etar_asym_list = [], []
xf_sym_list, etar_sym_list = [], []

for pt in phi_scan:
    xa, ea = optimize_bimodal(float(pt), pm_f_asym, pm_c_asym)
    xs, es = optimize_bimodal(float(pt), pm_c_asym, pm_c_asym)
    xf_asym_list.append(xa)
    etar_asym_list.append(ea)
    xf_sym_list.append(xs)
    etar_sym_list.append(es)

xf_asym_arr = np.asarray(xf_asym_list)
etar_asym_arr = np.asarray(etar_asym_list)
xf_sym_arr = np.asarray(xf_sym_list)
etar_sym_arr = np.asarray(etar_sym_list)

# At phi_tot = 0.58, angular fines (pm_f = 0.54 < pm_c = 0.64) shift optimal x_f* strictly below symmetric x_f*
idx_58 = int(np.argmin(np.abs(phi_scan - 0.58)))
assert xf_asym_arr[idx_58] < xf_sym_arr[idx_58] - 0.03

# Maximum pumpable solids below eta_r <= 25: monodisperse coarse (pm = 0.64) vs asymmetric bimodal vs symmetric bimodal
phi_mono_25 = invert_kd(25.0, pm_c_asym)
phi_asym_25 = float(np.interp(np.log(25.0), np.log(etar_asym_arr), phi_scan))
phi_sym_25 = float(np.interp(np.log(25.0), np.log(etar_sym_arr), phi_scan))

print(
    f"At phi_tot = {phi_scan[idx_58]:.2f}: symmetric x_f* = {xf_sym_arr[idx_58]:.3f} (eta_r = {etar_sym_arr[idx_58]:.2f}) | "
    f"asymmetric x_f* = {xf_asym_arr[idx_58]:.3f} (eta_r = {etar_asym_arr[idx_58]:.2f})\n"
    f"Max pumpable solids at eta_r <= 25:\n"
    f"  Monodisperse spheres (0.64)         : phi_max_25 = {phi_mono_25:.4f}\n"
    f"  Asymmetric bimodal (0.54 fine/0.64) : phi_max_25 = {phi_asym_25:.4f} (+{100*(phi_asym_25-phi_mono_25):.1f} vol% solids)\n"
    f"  Symmetric bimodal  (0.64 fine/0.64) : phi_max_25 = {phi_sym_25:.4f} (+{100*(phi_sym_25-phi_mono_25):.1f} vol% solids)"
)
assert phi_mono_25 < phi_asym_25 < phi_sym_25
assert phi_asym_25 > phi_mono_25 + 0.07  # asymmetric blend adds +7.7 vol% pumpable solids over monodisperse coarse spheres
assert phi_sym_25 > 0.64                 # symmetric blend exceeds monodisperse coarse jamming limit while staying <= 25x viscosity

phi_mono_curve = np.linspace(0.45, 0.625, 100)
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

ax1.semilogy(
    phi_mono_curve, su.krieger_dougherty(phi_mono_curve, pm_c_asym), ":",
    color=COLORS["muted"], lw=1.5, label="Monodisperse coarse (0.64)",
)
ax1.semilogy(phi_scan, etar_asym_arr, "-", color=COLORS["crimson"], lw=1.7, label="Asymmetric bimodal (0.54 / 0.64)")
ax1.semilogy(phi_scan, etar_sym_arr, "--", color=COLORS["cobalt"], lw=1.6, label="Symmetric bimodal (0.64 / 0.64)")
ax1.axhline(25.0, color=COLORS["ink"], ls="-.", lw=1.0, label=r"Pumpability limit ($\eta_r = 25$)")
ax1.set_xlabel(r"Total solids volume fraction, $\phi_{\mathrm{tot}}$ (-)")
ax1.set_ylabel(r"Minimum relative viscosity, $\eta_{r,\min}$ (-)")
ax1.set_ylim(3.0, 200.0)
ax1.legend(loc="upper left", fontsize=7.0)
panel_label(ax1, "(a)", x=0.96, y=0.06, ha="right", va="bottom")

ax2.plot(phi_scan, xf_sym_arr, "--", color=COLORS["cobalt"], lw=1.6, label="Symmetric Eq. 13.4 (0.64 / 0.64)")
ax2.plot(phi_scan, xf_asym_arr, "-", color=COLORS["crimson"], lw=1.7, label="Asymmetric optimum (0.54 / 0.64)")
ax2.set_xlabel(r"Total solids volume fraction, $\phi_{\mathrm{tot}}$ (-)")
ax2.set_ylabel(r"Optimal fine-particle share, $x_f^{\ast}$ (-)")
ax2.set_ylim(0.20, 0.50)
ax2.legend(loc="upper right", fontsize=7.4)
panel_label(ax2, "(b)")

show_figure(fig, "sol13_fig1")"""
    ),
]
