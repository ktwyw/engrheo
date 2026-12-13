"""Worked Solutions for Chapter 07: Linear Viscoelasticity."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(7)
        + r"""

## Exercise 1 — Grid-Convergence Order of Hopkins-Hamming Volterra Interconversion (`Verify`)

**Engineering & Mathematical Strategy:**  
In Hopkins-Hamming product integration Eq. (7.6), replacing $J'(u)$ on each uniform interval $[t_{j-1}, t_j]$ of width $\Delta t = T_{\max} / N$ by its centered finite-difference average $(J_j - J_{j-1})/\Delta t$ while integrating the kernel $G(t_k - u)$ *analytically* commits a local midpoint-rule quadrature truncation error of $O(\Delta t^3)$ per cell, accumulating to global second-order accuracy $O(\Delta t^2)$ across $k \le N$ cells. We verify this directly against the exact Zener Standard Linear Solid creep compliance Eq. (7.3).
"""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets", "from engrheo import viscoelastic as ve"]),
    code(
        r"""sls = ve.standard_linear_solid(Ge=300.0, G1=700.0, tau1=1.0)
N_list = np.array([32, 64, 128, 256, 512])
dt_list = 5.0 / N_list
err_l2 = []
err_inf = []

for N_grid in N_list:
    t_u = np.linspace(0.0, 5.0, int(N_grid) + 1)
    J_num = ve.creep_from_spectrum([700.0], [1.0], t_u, Ge=300.0)
    J_ex = sls["creep"](t_u)
    err_l2.append(float(np.linalg.norm(J_num - J_ex) / np.linalg.norm(J_ex)))
    err_inf.append(float(np.max(np.abs(J_num - J_ex)) / np.max(J_ex)))

err_l2_arr = np.array(err_l2)
err_inf_arr = np.array(err_inf)
order_l2 = float(np.polyfit(np.log(dt_list), np.log(err_l2_arr), 1)[0])
order_inf = float(np.polyfit(np.log(dt_list), np.log(err_inf_arr), 1)[0])

for N_grid, dt_v, e2, ei in zip(N_list, dt_list, err_l2_arr, err_inf_arr):
    print(f"N = {N_grid:3d} (dt = {dt_v:.5f} s): rel L2 = {e2:.3e}, rel Linf = {ei:.3e}")
print(f"Observed empirical convergence orders: p_L2 = {order_l2:.3f}, p_Linf = {order_inf:.3f} (theory 2.000)")

assert 1.95 < order_l2 < 2.05
assert 1.95 < order_inf < 2.05
assert err_l2_arr[-1] < 1.0e-6
"""
    ),
    md(
        r"""
## Exercise 2 — Creep-Duration Sensitivity & Permanent Pan-Spread Prediction (`Diagnose`)

**Engineering & Mathematical Strategy:**  
With retardation time $\tau_2 = \eta_2 / G_2 = 25.0\ \mathrm{s}$, short creep windows where $t_1 \lesssim \tau_2$ sample only the initial linear expansion of delayed Kelvin-Voigt compliance, causing `curve_fit` on creep-only data to confound $1/\eta_2$ with $1/\eta_1$. Appending $180\ \mathrm{s}$ (more than $7 \tau_2$ in duration) of zero-stress recovery anchors the permanent strain plateau $\tau_0 t_1 / \eta_1$ and collapses $\eta_1$ estimation error across every tested creep duration.
"""
    ),
    code(
        r"""G1_t, eta1_t, G2_t, eta2_t = 5000.0, 1.0e6, 2000.0, 5.0e4
tau0_t = 50.0
t1_values = (15.0, 30.0, 60.0, 120.0, 240.0)
err_eta1_creep = []
err_eta1_recov = []

for idx, t1_v in enumerate(t1_values):
    rng_i = np.random.default_rng(70 + idx)
    t_sim = np.arange(0.0, t1_v + 180.0 + 0.5, 1.0)

    def hist_model(t_arr, G1, eta1, G2, eta2, t_un=t1_v):
        J_fn = lambda s: np.where(s >= 0.0, ve.burgers_creep(np.maximum(s, 0.0), G1, eta1, G2, eta2), 0.0)
        return tau0_t * (J_fn(t_arr) - np.where(t_arr > t_un, J_fn(t_arr - t_un), 0.0))

    y_sim = hist_model(t_sim, G1_t, eta1_t, G2_t, eta2_t) + rng_i.normal(0.0, 1.0e-4, t_sim.size)
    m_c = t_sim <= t1_v

    pc, _ = optimize.curve_fit(
        lambda s, G1, eta1, G2, eta2: tau0_t * ve.burgers_creep(s, G1, eta1, G2, eta2),
        t_sim[m_c],
        y_sim[m_c],
        p0=[4.5e3, 7.0e5, 1.8e3, 4.0e4],
        bounds=(1.0, 1.0e9),
        maxfev=20000,
    )
    pr, _ = optimize.curve_fit(
        hist_model,
        t_sim,
        y_sim,
        p0=[4.5e3, 7.0e5, 1.8e3, 4.0e4],
        bounds=(1.0, 1.0e9),
        maxfev=20000,
    )
    e_c = abs(pc[1] - eta1_t) / eta1_t
    e_r = abs(pr[1] - eta1_t) / eta1_t
    err_eta1_creep.append(float(e_c))
    err_eta1_recov.append(float(e_r))
    print(f"t1 = {t1_v:5.1f} s (t1/tau2 = {t1_v/25.0:4.2f}): |eta1 rel err| creep-only = {100*e_c:6.2f} %, with recovery = {100*e_r:5.2f} %")

assert max(err_eta1_creep[:2]) > 0.15
assert max(err_eta1_recov) < 0.08
assert err_eta1_recov[-1] < 0.02
"""
    ),
    md(
        r"""
## Exercise 3 — Multi-Step Boltzmann Stress Superposition & Stress Reversal (`Extend`)

**Engineering & Mathematical Strategy:**  
For discrete strain jumps $\Delta\gamma_m$ applied at $t_m$, exact Boltzmann superposition gives $\tau(t) = \sum_{t_m \le t} \Delta\gamma_m G(t - t_m)$. During the positive holding stages over $0 \le t < 3.0\ \mathrm{s}$, the fast mode with $\tau_1 = 0.4\ \mathrm{s}$ relaxes nearly completely while the slow mode with $\tau_2 = 4.0\ \mathrm{s}$ retains positive tension. Returning total strain abruptly to $\gamma = 0$ at $t = 3.0\ \mathrm{s}$ imposes a negative jump $\Delta\gamma_3 = -0.16$, loading the fast mode with $-0.16 \times 1200 = -192\ \mathrm{Pa}$ of fresh compressive elastic stress that outweighs the partially relaxed positive tension in the slow mode—producing transient negative recoil shear stress. Figure `sol07_fig1` displays both the second-order Volterra convergence curve and the three-step Boltzmann stress reversal.
"""
    ),
    code(
        r"""def boltzmann_steps_exact(G_fn, step_times: np.ndarray, step_deltas: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
    out = np.zeros_like(t_eval, dtype=float)
    for t_m, dg_m in zip(step_times, step_deltas):
        active = t_eval >= t_m
        out[active] += dg_m * np.asarray(G_fn(t_eval[active] - t_m), dtype=float)
    return out


g_modes = np.array([1200.0, 400.0])
tau_modes = np.array([0.4, 4.0])
G_two_fn = lambda s: ve.relaxation_modulus(g_modes, tau_modes, s)

step_t = np.array([0.0, 1.5, 3.0])
step_dg = np.array([0.08, 0.08, -0.16])

t_fine = np.linspace(0.0, 7.0, 7001)
strain_fine = np.where(t_fine < 1.5, 0.08, np.where(t_fine < 3.0, 0.16, 0.0))
tau_exact_steps = boltzmann_steps_exact(G_two_fn, step_t, step_dg, t_fine)
tau_lib_fine = ve.boltzmann_stress(G_two_fn, t_fine, strain_fine)

# Compare away from the two discontinuity grid indices (0.5*dt midpoint shift gives O(dt) = 0.25 Pa max difference)
away = (np.abs(t_fine - 1.5) > 2.0e-3) & (np.abs(t_fine - 3.0) > 2.0e-3)
max_diff_boltz = float(np.max(np.abs(tau_exact_steps[away] - tau_lib_fine[away])))
rel_l2_boltz = float(np.linalg.norm(tau_exact_steps[away] - tau_lib_fine[away]) / np.linalg.norm(tau_exact_steps[away]))
tau_just_after_unload = float(boltzmann_steps_exact(G_two_fn, step_t, step_dg, np.array([3.001]))[0])

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

ax1.loglog(dt_list, err_l2_arr, "o-", mfc="none", color=COLORS["cobalt"], label=r"relative $L_2$ error")
ax1.loglog(dt_list, err_inf_arr, "s--", mfc="none", color=COLORS["crimson"], label=r"relative $L_{\infty}$ error")
slope_triangle(ax1, 0.02, 2.5e-6, slope=2.0, width_decades=0.45, label="slope 2", above=False, color=COLORS["ink"])
ax1.set(xlabel=r"Grid step $\Delta t$ (s)", ylabel="Relative Volterra error (-)")
ax1.legend(loc="upper left", fontsize=7.8)
panel_label(ax1, "(a)", x=0.88, y=0.22)

ax2.axhline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
ax2.plot(t_fine, tau_exact_steps, "-", color=COLORS["cobalt"], lw=1.7, label="exact step Boltzmann")
ax2.plot(t_fine[::250], tau_lib_fine[::250], "o", mfc="none", mec=COLORS["crimson"], ms=4.5, label="ve.boltzmann_stress")
ax2.set(xlabel="Time $t$ (s)", ylabel=r"Shear stress $\tau(t)$ (Pa)")
ax2.legend(loc="upper right", fontsize=7.6)
panel_label(ax2, "(b)", x=0.04, y=0.20)

show_figure(fig, "sol07_fig1")

print(f"Discrepancy vs. ve.boltzmann_stress (dt = 1 ms): max = {max_diff_boltz:.3e} Pa, rel L2 = {rel_l2_boltz:.3e}")
print(f"Stress immediately after returning strain to zero at t = 3.001 s: {tau_just_after_unload:.2f} Pa (compressive reversal)")

assert max_diff_boltz < 0.30 and rel_l2_boltz < 1.0e-3
assert tau_just_after_unload < -140.0
"""
    ),
]
