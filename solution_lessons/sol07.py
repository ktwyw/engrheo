"""Worked Solutions for Chapter 07: Linear Viscoelasticity."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(7)
        + r"""

## Exercise 1 — [Verify] Grid-Convergence Order of Hopkins-Hamming Volterra Interconversion

**Engineering & Mathematical Strategy:**  
Whenever we implement a numerical integral-equation solver, checking that error decreases on a single fine grid is not enough—a subtle indexing shift (such as evaluating $G_{\mathrm{avg}}$ at an off-by-one time lag) can still converge slowly at first order $O(\Delta t)$ instead of the theoretical second order $O(\Delta t^2)$. Let us derive *why* Hopkins-Hamming product integration Eq. (7.6) is second-order accurate and design a strict **Tier 1 grid-refinement verification**.

On each uniform subinterval $[t_{j-1}, t_j]$ of step width $\Delta t = T_{\max} / N$, expand $J'(u)$ in a Taylor series around the cell midpoint $t_{j-1/2} = \frac{1}{2}(t_{j-1} + t_j)$:

$$J'(u) = \frac{J_j - J_{j-1}}{\Delta t} + J''(t_{j-1/2})(u - t_{j-1/2}) + O(\Delta t^2)$$

Notice that the finite-difference quotient $(J_j - J_{j-1})/\Delta t$ equals $J'(t_{j-1/2}) + O(\Delta t^2)$ by centered-difference symmetry. Multiplying by the kernel $G(t_k - u)$—which itself varies by $O(\Delta t)$ across $[t_{j-1}, t_j]$ when $\Delta t \ll \tau_1$—and integrating $(u - t_{j-1/2})$ across the symmetric cell $[- \Delta t / 2, +\Delta t / 2]$ cancels the leading constant term of $G(t_k - u)$, leaving a local quadrature truncation error of $O(\Delta t^3)$ per cell:

$$\int_{t_{j-1}}^{t_j} G(t_k - u) J'(u) du - \left(\frac{J_j - J_{j-1}}{\Delta t}\right)\int_{t_{j-1}}^{t_j} G(t_k - u) du = O(\Delta t^3)$$

Summing $O(\Delta t^3)$ local errors across $k \le N = T_{\max}/\Delta t$ history cells accumulates to global truncation error $E(\Delta t) = C \Delta t^2 + O(\Delta t^3)$, so halving $\Delta t$ reduces both the full-domain relative $L_2$ norm $\lVert J_{\mathrm{num}} - J_{\mathrm{exact}}\rVert_2 / \lVert J_{\mathrm{exact}}\rVert_2$ and relative $L_{\infty}$ norm $\lVert J_{\mathrm{num}} - J_{\mathrm{exact}}\rVert_{\infty} / \lVert J_{\mathrm{exact}}\rVert_{\infty}$ by a factor of $4.0$ [log-log slope $p = d\ln E / d\ln\Delta t = 2.000$]. Note that we benchmark on the Zener Standard Linear Solid [$G_e = 300\ \mathrm{Pa}$, $G_1 = 700\ \mathrm{Pa}$, $\tau_1 = 1.0\ \mathrm{s}$] rather than a single Maxwell liquid because $J_{\mathrm{Maxwell}}(t) = 1/G + t/\eta$ has $J''(u) \equiv 0$, making Eq. (7.6) exact to machine precision at any $N \ge 1$.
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
### Engineering Interpretation — Exercise 1

- **Exact factor-of-four error reduction per grid doubling:** Every doubling of $N$ from $32$ [$\Delta t = 0.15625\ \mathrm{s}$] to $512$ [$\Delta t = 0.00977\ \mathrm{s}$] divides both relative $L_2$ and $L_{\infty}$ discrepancies by $4.00$, yielding empirical convergence orders $p_{L_2} \approx 2.000$ and $p_{L_{\infty}} \approx 1.999$. Even on a coarse $32$-step grid [$\Delta t \approx 0.16\tau_1$], relative accuracy is already better than $0.03\%$ [$2.2\times 10^{-4}$], reaching sub-part-per-million fidelity [$8.6\times 10^{-7}$] at $N = 512$.

---

## Exercise 2 — [Diagnose] Creep-Duration Sensitivity & Permanent Pan-Spread Prediction

**Engineering & Mathematical Strategy:**  
In bakery, adhesive, and polymer QC labs, operators are constantly tempted to shorten creep tests to increase sample throughput. Let us quantify how the dimensionless loading duration $t_1 / \tau_2$ controls terminal-viscosity estimation accuracy $\lvert\hat\eta_1 - \eta_1\rvert / \eta_1$ for our bread-dough Burgers system [$\tau_2 = \eta_2 / G_2 = 5.0\times 10^4 / 2000 = 25.0\ \mathrm{s}$, $\eta_1 = 1.0\times 10^6\ \mathrm{Pa\cdot s}$, $\tau_0 = 50\ \mathrm{Pa}$, strain noise $\sigma_{\varepsilon} = 10^{-4}$]:

- **Creep-only protocol (**$0 \le t \le t_1$**):** When $t_1 \in \{15, 30\}\ \mathrm{s}$ $(t_1 / \tau_2 \in \{0.60, 1.20\})$, the delayed Kelvin-Voigt compliance $[1 - \exp(-t/\tau_2)]/G_2$ is still curving smoothly from initial slope $1/\eta_2 = 2.0\times 10^{-5}\ \mathrm{(Pa\cdot s)^{-1}}$—which is **twenty times steeper** than the true terminal viscous slope $1/\eta_1 = 1.0\times 10^{-6}\ \mathrm{(Pa\cdot s)^{-1}}$. Even tiny $10^{-4}$ strain noise easily perturbs the small terminal slope estimate by $20\%$ to $60\%$.
- **Creep +** $180\ \mathrm{s}$ **recovery protocol (**$0 \le t \le t_1 + 180\ \mathrm{s}$**):** Because $180\ \mathrm{s} = 7.2 \tau_2$ allows $\exp(-7.2) < 0.08\%$ of delayed recoil to remain, the final recovery tail directly measures the permanent strain plateau $\gamma_{\infty} = \tau_0 t_1 / \eta_1$ free of Kelvin-Voigt interference, keeping $\eta_1$ accurate even when $t_1 < \tau_2$.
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
### Engineering Interpretation — Exercise 2

- **Recovery beats doubling creep duration:** Without recovery, short creep windows [$t_1 = 15$ to $30\ \mathrm{s}$, i.e., $t_1 / \tau_2 \le 1.2$] suffer severe $\eta_1$ instability—from $14\%$ error at $15\ \mathrm{s}$ to hitting the optimizer's $10^9\ \mathrm{Pa\cdot s}$ upper box bound [$>99{,}000\%$ nominal error, attributing virtually all slope to $1/\eta_2$] at $30\ \mathrm{s}$. Appending the $180\ \mathrm{s}$ zero-stress recovery window slashes $\eta_1$ error to $0.01\%$–$1.50\%$ across every single creep duration, proving that recording unloading recovery is far more informative than extending constant-stress creep alone.

---

## Exercise 3 — [Extend] Multi-Step Boltzmann Stress Superposition & Stress Reversal

**Engineering & Mathematical Strategy:**  
Consider a two-mode generalized Maxwell liquid [$g_1 = 1200\ \mathrm{Pa},\ \tau_1 = 0.40\ \mathrm{s}$; $g_2 = 400\ \mathrm{Pa},\ \tau_2 = 4.0\ \mathrm{s}$] subjected to three discrete step-strain jumps:
- $\Delta\gamma_1 = +0.08$ at $t_1 = 0.0\ \mathrm{s}$ [total strain $\gamma = 0.08$],
- $\Delta\gamma_2 = +0.08$ at $t_2 = 1.5\ \mathrm{s}$ [total strain $\gamma = 0.16$], and
- $\Delta\gamma_3 = -0.16$ at $t_3 = 3.0\ \mathrm{s}$ [returning net macroscopic strain back to $\gamma = 0.00$].

Substituting the impulse strain rate $\dot\gamma(t') = \sum_{m=1}^{3} \Delta\gamma_m \delta(t' - t_m)$ into Boltzmann's hereditary integral Eq. (7.1) gives the exact piecewise-analytical superposition sum:

$$\tau(t) = \sum_{m : t_m \le t} \Delta\gamma_m G(t - t_m), \qquad G(u) = g_1 e^{-u/\tau_1} + g_2 e^{-u/\tau_2}$$

Let us predict $\tau(3.0^+\ \mathrm{s})$ by hand before running Python to understand why **zero net strain produces strong negative (reverse) stress**:
1. **Fast mode (**$g_1 = 1200\ \mathrm{Pa}, \tau_1 = 0.40\ \mathrm{s}$**):** By $t = 3.0^-\ \mathrm{s}$, the first $+0.08$ step has aged $7.5 \tau_1$ [$e^{-7.5} = 0.00055$] and the second $+0.08$ step has aged $3.75 \tau_1$ [$e^{-3.75} = 0.0235$], leaving only $+96(0.00055 + 0.0235) = +2.31\ \mathrm{Pa}$ of residual positive tension in mode 1—its dashpot has already slipped almost all the way to $\gamma = +0.16$. Applying $\Delta\gamma_3 = -0.16$ at $t = 3.0\ \mathrm{s}$ compresses spring 1 instantaneously by $-0.16 \times 1200 = -192.00\ \mathrm{Pa}$, leaving mode-1 stress $\tau_1(3.0^+) = +2.31 - 192.00 = -189.69\ \mathrm{Pa}$.
2. **Slow mode (**$g_2 = 400\ \mathrm{Pa}, \tau_2 = 4.0\ \mathrm{s}$**):** By $t = 3.0^-\ \mathrm{s}$, the two $+0.08$ steps have aged only $0.75\tau_2$ [$e^{-0.75} = 0.4724$] and $0.375\tau_2$ [$e^{-0.375} = 0.6873$], retaining $+32(0.4724 + 0.6873) = +37.11\ \mathrm{Pa}$ of positive stress. Applying $\Delta\gamma_3 = -0.16$ subtracts $0.16 \times 400 = 64.00\ \mathrm{Pa}$, giving $\tau_2(3.0^+) = +37.11 - 64.00 = -26.89\ \mathrm{Pa}$.
3. **Total net stress at** $\gamma = 0$ **(**$t = 3.0^+\ \mathrm{s}$**):** Summing both arms gives $\tau(3.0^+\ \mathrm{s}) = -189.69 - 26.89 = -216.58\ \mathrm{Pa}$ [relaxing rapidly past $-216\ \mathrm{Pa}$ toward zero as fast mode 1 discharges over $0.4\ \mathrm{s}$ and slow mode 2 discharges over $4.0\ \mathrm{s}$]. Physically, because the internal dashpots slipped forward during $0 < t < 3\ \mathrm{s}$, forcing the outer plates back to $\gamma = 0$ puts every internal Maxwell spring into **compression**.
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

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

ax1.loglog(dt_list, err_l2_arr, "o-", mfc="none", color=COLORS["cobalt"], label=r"Relative $L_2$ error")
ax1.loglog(dt_list, err_inf_arr, "s--", mfc="none", color=COLORS["crimson"], label=r"Relative $L_{\infty}$ error")
slope_triangle(ax1, 0.02, 4.0e-7, slope=2.0, width_decades=0.45, label="Slope 2", above=False, color=COLORS["ink"])
ax1.set(
    xlabel=r"Grid step $\Delta t$ (s)",
    ylabel=r"Relative Volterra error ($-$)",
    ylim=(1.2e-7, 2.5e-3),
)
ax1.legend(loc="upper left", fontsize=7.8)
panel_label(ax1, "(a)", "Hopkins–Hamming grid convergence")

ax2.axhline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
ax2.plot(t_fine, tau_exact_steps, "-", color=COLORS["cobalt"], lw=1.7, label="Exact step Boltzmann")
ax2.plot(
    t_fine[::250],
    tau_lib_fine[::250],
    "o",
    mfc="none",
    mec=COLORS["crimson"],
    ms=4.5,
    label="Numerical Boltzmann quadrature",
)
ax2.set(xlabel="Time $t$ (s)", ylabel=r"Shear stress $\tau(t)$ (Pa)", ylim=(-245.0, 235.0))
ax2.legend(loc="upper right", fontsize=7.4)
panel_label(ax2, "(b)", "Multi-step Boltzmann stress reversal")

show_figure(fig, "sol07_fig1")

print(f"Discrepancy vs. numerical Boltzmann quadrature (dt = 1 ms): max = {max_diff_boltz:.3e} Pa, rel L2 = {rel_l2_boltz:.3e}")
print(f"Stress immediately after returning strain to zero at t = 3.001 s: {tau_just_after_unload:.2f} Pa (compressive reversal)")

assert max_diff_boltz < 0.30 and rel_l2_boltz < 1.0e-3
assert tau_just_after_unload < -140.0
"""
    ),
    md(
        r"""
### Engineering Interpretation — Exercise 3

- **Hereditary memory & polymer processing warpage:** At $t = 3.001\ \mathrm{s}$, returning macroscopic strain cleanly to $\gamma = 0$ generates $\tau(3.001\ \mathrm{s}) = -216.1\ \mathrm{Pa}$ of reverse shear stress [matching our $-216.6\ \mathrm{Pa}$ analytical limit at $t = 3.0^+$], and numerical Boltzmann Stieltjes quadrature matches exact analytical step superposition to $8.5\times 10^{-4}$ relative $L_2$ error across the entire $7\ \mathrm{s}$ history. This multi-mode memory reversal explains the classic **Bauschinger / viscoelastic memory effect** in thermoforming and polymer blow-molding: if a sheet is stretched forward slowly (allowing fast modes to slip while slow modes stay stretched) and then pushed rapidly back to its original dimensions before cooling, opposing signs of residual stress remain locked inside fast versus slow molecular modes, driving post-molding twist when reheated.

### How to Read the Solution Figure (`sol07_fig1`)

- **Panel (a) — Hopkins-Hamming grid convergence:** Both the full-domain relative $L_2$ error (open cobalt circles) and relative $L_{\infty}$ error (open crimson squares) follow straight parallel lines on log-log axes against $\Delta t$, matching the reference `slope 2` triangle cleanly across more than a decade of grid refinement without roundoff stall.
- **Panel (b) — Multi-step Boltzmann stress reversal:** Open crimson circles from general-purpose numerical Boltzmann quadrature track the solid cobalt exact step-superposition trajectory seamlessly across all three loading discontinuities: an initial jump to $+128\ \mathrm{Pa}$ at $t = 0\ \mathrm{s}$ relaxing toward $+24\ \mathrm{Pa}$, a second jump to $+152\ \mathrm{Pa}$ at $t = 1.5\ \mathrm{s}$ relaxing toward $+39\ \mathrm{Pa}$, and a sharp plunge to $-216\ \mathrm{Pa}$ at $t = 3.0\ \mathrm{s}$ upon returning strain to zero before decaying smoothly back to the dotted zero-stress baseline.
"""
    ),
]
