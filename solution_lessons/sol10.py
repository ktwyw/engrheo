"""Worked Solutions for Chapter 10: Nonlinear Viscoelasticity."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(10)
        + r"""

## Worked Solutions & Self-Study Tutor Guide

These self-verifying solutions address the three graded exercises in Chapter 10 (`Verify`, `Diagnose`, `Extend`) using the 3-mode polyacrylamide start-up benchmark (`polymer_solution_startup.csv`, Tier 2 synthetic teaching dataset) and from-scratch differential time-integration analysis. Together they connect three pillars of nonlinear viscoelastic practice:

1. **Slow-Flow Asymptotics & Instrument Force Limits (Exercise 1):** Linking linear SAOS Prony moments directly to low-rate $N_1(\dot\gamma)$ and rotational normal-force transducer sizing.
2. **Kinematic Strain Scaling of Start-Up Overshoot (Exercise 2):** Proving why breakaway stress peaks occur at a characteristic accumulated strain $\gamma_{\mathrm{peak}} \approx 3 - 7$ rather than a fixed clock time.
3. **Numerical Time-Step Convergence & Stability Limits (Exercise 3):** Demonstrating first-order $O(\Delta t^1)$ global error scaling and the explicit forward-Euler stability ceiling $\Delta t < 2\lambda$."""
    ),
    setup_cell(["from engrheo import datasets, constitutive as cm"]),
    md(
        r"""## Exercise 1 — [Verify] Zero-Shear Normal-Stress Coefficient $\Psi_{1,0}$ & Cone-Plate Axial Thrust Limit

### Engineering & Mathematical Strategy

In the slow-flow retarded-motion limit where every mode Weissenberg number satisfies $Wi_k = \tau_k\dot\gamma \ll 1$, let us expand the steady-state simple-shear ODEs (Eq. 10.5) in powers of $\dot\gamma$. At leading order $O(\dot\gamma^1)$, nonlinear drag and trace destruction are higher-order where $f_k = 1 + O(\dot\gamma^2)$ and $\tau^2 = O(\dot\gamma^2)$, so $\tau_{xy,k} = \eta_{p,k}\dot\gamma + O(\dot\gamma^3)$ with $\eta_{p,k} = g_k\tau_k$. Substituting $\tau_{xy,k} = g_k\tau_k\dot\gamma$ into the steady transverse and streamwise normal-stress balances of Eq. 10.5 reveals an exact algebraic cancellation of $\alpha_k$:

$$
\begin{aligned}
0 &= -\tau_{yy,k} - \frac{\alpha_k \tau_k}{g_k \tau_k}(g_k\tau_k\dot\gamma)^2 + O(\dot\gamma^4) &&\implies \tau_{yy,k} = -\alpha_k g_k \tau_k^2 \dot\gamma^2 + O(\dot\gamma^4), \\
0 &= -\tau_{xx,k} + 2\tau_k\dot\gamma(g_k\tau_k\dot\gamma) - \frac{\alpha_k}{g_k}(g_k\tau_k\dot\gamma)^2 + O(\dot\gamma^4) &&\implies \tau_{xx,k} = (2 - \alpha_k) g_k \tau_k^2 \dot\gamma^2 + O(\dot\gamma^4).
\end{aligned}
$$

Subtracting $\tau_{yy,k}$ from $\tau_{xx,k}$ cancels $-\alpha_k g_k \tau_k^2 \dot\gamma^2$ identically, leaving the universal second-order-fluid asymptote:

$$
N_{1,k} = \tau_{xx,k} - \tau_{yy,k} = 2 g_k \tau_k^2 \dot\gamma^2 + O(\dot\gamma^4), \qquad \Psi_{1,0} = \lim_{\dot\gamma \to 0} \frac{N_1(\dot\gamma)}{\dot\gamma^2} = 2\sum_{k=1}^{N} g_k \tau_k^2.
$$

That algebraic cancellation is an essential physical check: regardless of whether a fluid obeys UCM with $\alpha_k = 0$, Giesekus with $\alpha_k > 0$, or linear and exponential PTT where $f_k = 1 + O(\dot\gamma^2)$, its zero-shear first normal-stress coefficient $\Psi_{1,0}$ is fixed **100 percent by the second moment of the linear SAOS spectrum**, namely $2\sum g_k\tau_k^2 = 2\eta_0^2 J_e^0$ in SI units $\mathrm{Pa\cdot s^2}$, while $-N_2 / N_1 \to \alpha_k / 2$ at low rate.

For our 3-mode spectrum $g = [60, 25, 8]\ \mathrm{Pa}$ and $\tau = [0.02, 0.2, 2.0]\ \mathrm{s}$, hand arithmetic gives $\Psi_{1,0} = 2[60(0.0004) + 25(0.04) + 8(4.0)] = 2(0.024 + 1.00 + 32.0) = 66.048\ \mathrm{Pa\cdot s^2}$. Finally, in a cone-plate fixture of diameter $D = 50\ \mathrm{mm}$ and radius $R = 0.025\ \mathrm{m}$, Eq. 10.7 links $N_1$ to axial thrust $F_z = \frac{1}{2}\pi R^2 N_1$ in SI units $\mathrm{m^2 \cdot Pa = N}$, so reaching $F_z = 2.0\ \mathrm{N}$ requires $N_1 = 4.0 / [\pi (0.025)^2] = 2037\ \mathrm{Pa}$, which we invert numerically on the 3-mode Giesekus curve."""
    ),
    code(
        r"""startup_df = pd.read_csv(datasets.path("polymer_solution_startup.csv"), comment="#")
g_spec = np.array([60.0, 25.0, 8.0])
tau_spec = np.array([0.02, 0.2, 2.0])
psi10_exact = float(2.0 * np.sum(g_spec * (tau_spec**2)))

models_dict = {
    "Giesekus (alpha=0.25)": cm.modes_from_spectrum(g_spec, tau_spec, "giesekus", alpha=0.25),
    "Linear PTT (eps=0.25)": cm.modes_from_spectrum(g_spec, tau_spec, "ptt", eps=0.25, ptt_form="linear"),
    "Exp. PTT (eps=0.25)": cm.modes_from_spectrum(g_spec, tau_spec, "ptt", eps=0.25, ptt_form="exponential"),
}

rate_low = 1.0e-3
for name, m_list in models_dict.items():
    st = cm.steady_shear(m_list, [rate_low])
    psi1_num = float(st["N1"][0] / (rate_low**2))
    assert np.isclose(psi1_num, psi10_exact, rtol=1e-3)
    print(f"{name:<24}: Psi_1(1e-3 1/s) = {psi1_num:.4f} Pa s^2 (exact 2 sum g tau^2 = {psi10_exact:.4f} Pa s^2)")

d01 = startup_df[startup_df["shear_rate_1_s"] == 0.1]
psi1_obs_01 = float(d01["N1_Pa"].iloc[-1] / (0.1**2))
psi1_gie_01 = float(cm.steady_shear(models_dict["Giesekus (alpha=0.25)"], [0.1])["N1"][0] / (0.1**2))
print(f"At 0.1 1/s: Giesekus steady Psi_1 = {psi1_gie_01:.2f} Pa s^2, end-of-run synthetic obs. = {psi1_obs_01:.2f} Pa s^2")
assert abs(psi1_obs_01 / psi1_gie_01 - 1.0) < 0.10

R_50 = 25.0e-3
rates_fz = np.logspace(0, 3.5, 100)
st_fz = cm.steady_shear(models_dict["Giesekus (alpha=0.25)"], rates_fz)
Fz_N = 0.5 * np.pi * (R_50**2) * st_fz["N1"]
rate_2N = float(np.exp(np.interp(np.log(2.0), np.log(Fz_N), np.log(rates_fz))))
print(f"50 mm cone reaches F_z = 2.0 N normal-force threshold at shear rate = {rate_2N:.1f} 1/s")
assert 100.0 < rate_2N < 1500.0"""
    ),
    md(
        r"""### Engineering Interpretation

- At $\dot\gamma = 10^{-3}\ \mathrm{s}^{-1}$ where $Wi_{\max} = 2 \times 10^{-3} \ll 1$, Giesekus, linear PTT, and exponential PTT all converge to $\Psi_1 = 66.048\ \mathrm{Pa\cdot s^2}$ to five significant digits, confirming exact universal Coleman-Noll second-order-fluid consistency with SAOS.
- Even at $\dot\gamma = 0.1\ \mathrm{s}^{-1}$ where $Wi_3 = 0.20$, weak shear thinning of the $2.0\ \mathrm{s}$ mode already reduces steady $\Psi_1$ slightly from $66.05$ to $63.64\ \mathrm{Pa\cdot s^2}$ (matching the synthetic datum $60.77\ \mathrm{Pa\cdot s^2}$ within noise), showing that normal-stress thinning sets in earlier than shear-viscosity thinning.
- Reaching a $2.0\ \mathrm{N}$ axial load threshold on a $50\ \mathrm{mm}$ cone requires $\dot\gamma = 384.9\ \mathrm{s}^{-1}$—nearly twice the $\approx 194\ \mathrm{s}^{-1}$ edge-fracture onset found in Chapter 10 for a $4^{\circ}$ cone. In practice, free-surface edge fracture or centrifugal sample expulsion limits wide-cone testing of semi-dilute solutions before axial load cells saturate, whereas stiff entangled polymer melts with $G_N^0 \sim 10^5 - 10^6\ \mathrm{Pa}$ hit normal-force transducer ceilings of $20 - 50\ \mathrm{N}$ at modest shear rates, requiring smaller $8\ \mathrm{mm}$ or $25\ \mathrm{mm}$ plates since $F_z \propto R^2$."""
    ),
    md(
        r"""## Exercise 2 — [Diagnose] Strain Scaling of Start-Up Stress Overshoot

### Engineering & Mathematical Strategy

Why do rheologists plot high-rate start-up transients against **accumulated shear strain** $\gamma = \dot\gamma t$ rather than raw clock time $t$? Return to Eq. 10.5 during rapid start-up where $Wi_k = \tau_k\dot\gamma \gg 1$. Changing the independent variable from $t$ to dimensionless strain $\gamma = \dot\gamma t$ via $\mathrm{d}/\mathrm{d}t = \dot\gamma\ \mathrm{d}/\mathrm{d}\gamma$ divides every linear relaxation term by $Wi_k$:

$$
\frac{\mathrm{d}\tau_{xx,k}}{\mathrm{d}\gamma} = 2\tau_{xy,k} - \frac{1}{Wi_k}\left[f_k\tau_{xx,k} + \frac{\alpha_k\tau_k}{\eta_{p,k}}(\tau_{xx,k}^2 + \tau_{xy,k}^2)\right], \qquad \frac{\mathrm{d}\tau_{xy,k}}{\mathrm{d}\gamma} = g_k + \tau_{yy,k} - \frac{1}{Wi_k}\left[f_k\tau_{xy,k} + \frac{\alpha_k\tau_k}{\eta_{p,k}}\tau_{xy,k}(\tau_{xx,k} + \tau_{yy,k})\right].
$$

For $Wi_k \gg 1$, polymer coils deform nearly affinely with the macroscopic strain $\gamma$ at early times where $\tau_{xy,k} \approx g_k\gamma$ and $\tau_{xx,k} \approx g_k\gamma^2$ until nonlinear drag $(\alpha_k / g_k)\tau^2 / Wi_k$ grows large enough to balance convective production $g_k$. Balancing those terms shows that the stress maximum occurs at an $O(1)$ geometric strain $\gamma_{\mathrm{peak}} = \dot\gamma t_{\mathrm{peak}} \approx 3 - 7$ (drifting only weakly as faster modes join the nonlinear regime at higher $\dot\gamma$ rates), forcing clock peak time to shrink nearly inversely with rate via $t_{\mathrm{peak}} = \gamma_{\mathrm{peak}} / \dot\gamma \propto \dot\gamma^{-1}$."""
    ),
    code(
        r"""gie_modes = models_dict["Giesekus (alpha=0.25)"]

for r_obs in (10.0, 100.0):
    sub = startup_df[startup_df["shear_rate_1_s"] == r_obs]
    idx = int(np.argmax(sub["shear_stress_Pa"].to_numpy()))
    t_pk = float(sub["time_s"].iloc[idx])
    print(f"Synthetic dataset ({r_obs:5.0f} 1/s): peak at t = {t_pk:.3g} s -> strain = {r_obs * t_pk:.2f}")

scan_rates = np.array([2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0])
t_peaks, gamma_peaks = [], []
for r_val in scan_rates:
    # Resolve around gamma in [0.2, 20] on a dense grid
    t_dense = np.r_[0.0, np.geomspace(0.05 / r_val, 25.0 / r_val, 800)]
    sim = cm.startup_shear(gie_modes, float(r_val), t_dense)
    k_pk = int(np.argmax(sim["stress"]))
    t_peaks.append(float(t_dense[k_pk]))
    gamma_peaks.append(float(r_val * t_dense[k_pk]))

peak_df = pd.DataFrame({"rate_1_s": scan_rates, "t_peak_s": t_peaks, "gamma_peak": gamma_peaks})
print("\nFine-grid 3-mode Giesekus overshoot scaling:")
print(peak_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# Clock time t_peak spans ~45x across a 100x rate range while peak strain varies by only ~2.2x (3.1 to 7.1)
assert (max(t_peaks) / min(t_peaks)) > 40.0
assert 2.5 <= min(gamma_peaks) and max(gamma_peaks) <= 8.0"""
    ),
    md(
        r"""### Engineering Interpretation

- Across a **100-fold increase** in shear rate from $2.0\ \mathrm{s}^{-1}$ to $200\ \mathrm{s}^{-1}$, the clock time to peak breakaway stress shrinks **45-fold** from $t_{\mathrm{peak}} = 1.579\ \mathrm{s}$ down to $0.035\ \mathrm{s}$, or $35\ \mathrm{ms}$, whereas the overshoot strain $\gamma_{\mathrm{peak}}$ shifts gently from $3.16$ to $7.04$ strain units as the intermediate $0.2\ \mathrm{s}$ and fast $0.02\ \mathrm{s}$ modes cross $Wi_k > 1$ alongside the $2.0\ \mathrm{s}$ mode.
- **Experimental Sampling Implication:** At $\dot\gamma = 100\ \mathrm{s}^{-1}$, the entire stress overshoot occurs near $t_{\mathrm{peak}} = 0.063\ \mathrm{s}$, or $63\ \mathrm{ms}$. If a rheometer data-logger is left at a default $10\ \mathrm{Hz}$ rate taking $0.10\ \mathrm{s}$ per point—or if the motor requires $50\ \mathrm{ms}$ to accelerate to target speed—the true stress peak is severely clipped or missed altogether. Always sample start-up tests logarithmically in time (or at $\ge 200 - 1000\ \mathrm{Hz}$ initially) so at least $15 - 20$ points resolve $\gamma \in [0.2, 10]$."""
    ),
    md(
        r"""## Exercise 3 — [Extend — Implement It Yourself] Explicit Euler Convergence & Stability Breakdown on Start-Up Shear

### Engineering & Mathematical Strategy

Consider integrating the single-mode Giesekus ODE system $\dot{\mathbf{y}} = \mathbf{F}(\mathbf{y})$ with $\eta_p = 100\ \mathrm{Pa\cdot s}$, $\lambda = 0.5\ \mathrm{s}$, $\alpha = 0.20$, and $\dot\gamma = 2.0\ \mathrm{s}^{-1}$ giving $Wi = 1.0$, using the explicit forward-Euler update $\mathbf{y}^{n+1} = \mathbf{y}^n + \Delta t\ \mathbf{F}(\mathbf{y}^n)$. Two mathematical properties govern every explicit viscoelastic solver in CFD and ODE scripts:

1. **First-Order Global Truncation Error** scaling as $O(\Delta t^1)$: Forward Euler incurs a local Taylor truncation error of $\frac{1}{2}\Delta t^2 \ddot{\mathbf{y}}$ per step; accumulating over $N_{\mathrm{steps}} = T / \Delta t$ steps yields a global full-domain relative $L_2$ error

$$
E_{L_2}(\Delta t) = \frac{\left\lVert \tau_{xy,\mathrm{Euler}} - \tau_{xy,\mathrm{ref}} \right\rVert_2}{\left\lVert \tau_{xy,\mathrm{ref}} \right\rVert_2} = C\ \Delta t^p + O(\Delta t^2), \qquad p = 1.
$$

   Refining $\Delta t$ by successive factors of $4$ across $4\times 10^{-3} \to 1\times 10^{-3} \to 2.5\times 10^{-4}\ \mathrm{s}$ must therefore reduce $E_{L_2}$ by factors of $4.0$, giving log-log slope $p = 1.00$.
2. **Absolute Linear Stability Limit** where $\Delta t < 2\lambda_{\mathrm{eff}}$: Near rest, the linear relaxation operator $\dot{\tau} = -\tau/\lambda + \dots$ multiplies perturbations at each step by $(1 - \Delta t / \lambda)$. Once $\Delta t > \lambda = 0.5\ \mathrm{s}$, the amplification factor turns negative and introduces non-physical saw-tooth sign oscillations; once $\Delta t > 2\lambda = 1.0\ \mathrm{s}$ (and even earlier at finite $Wi$ because nonlinear Giesekus relaxation eigenvalues exceed $1/\lambda$ decay rates), $|1 - \Delta t / \lambda_{\mathrm{eff}}| > 1$ triggers violent oscillatory divergence."""
    ),
    code(
        r"""from matplotlib.ticker import NullFormatter

eta_1, lam_1, alpha_1, rate_1 = 100.0, 0.5, 0.20, 2.0
mode_1 = [cm.Mode(eta_1, lam_1, "giesekus", alpha=alpha_1)]


def euler_giesekus_startup(dt_val: float, t_end: float = 3.0):
    n_steps = int(np.round(t_end / dt_val))
    ts = np.linspace(0.0, n_steps * dt_val, n_steps + 1)
    xx = np.zeros_like(ts)
    yy = np.zeros_like(ts)
    xy = np.zeros_like(ts)
    a_fac = alpha_1 * lam_1 / eta_1
    for i in range(n_steps):
        dxx = (-xx[i] + 2.0 * lam_1 * rate_1 * xy[i] - a_fac * (xx[i] ** 2 + xy[i] ** 2)) / lam_1
        dyy = (-yy[i] - a_fac * (xy[i] ** 2 + yy[i] ** 2)) / lam_1
        dxy = (-xy[i] + lam_1 * rate_1 * yy[i] + eta_1 * rate_1 - a_fac * xy[i] * (xx[i] + yy[i])) / lam_1
        xx[i + 1] = xx[i] + dt_val * dxx
        yy[i + 1] = yy[i] + dt_val * dyy
        xy[i + 1] = xy[i] + dt_val * dxy
    return ts, xy, xx - yy


dts = np.array([4.0e-3, 1.0e-3, 2.5e-4])
rel_l2_errs = []
for dt_v in dts:
    ts_e, xy_e, _ = euler_giesekus_startup(float(dt_v))
    ref_xy = cm.startup_shear(mode_1, rate_1, ts_e)["stress"]
    err = float(np.linalg.norm(xy_e - ref_xy) / np.linalg.norm(ref_xy))
    rel_l2_errs.append(err)
    print(f"dt = {dt_v:8.2e} s: full-domain relative L2 stress error = {err:.4e}")

obs_order = float(np.polyfit(np.log(dts), np.log(rel_l2_errs), 1)[0])
print(f"Observed explicit Euler convergence order p = {obs_order:.3f} (theoretical 1.000)")
assert 0.98 < obs_order < 1.02

# Demonstrate instability when dt > 2 * lam = 1.0 s
ts_bad, xy_bad, _ = euler_giesekus_startup(1.15, t_end=6.9)
ts_ref = np.linspace(0.0, 6.9, 400)
xy_ref = cm.startup_shear(mode_1, rate_1, ts_ref)["stress"]
assert np.max(np.abs(xy_bad)) > 3.0 * np.max(np.abs(xy_ref))

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)

ax1.loglog(dts, rel_l2_errs, "o-", color=COLORS["cobalt"], lw=1.6, label=r"Explicit Euler $L_2$ error")
y_line_x0 = rel_l2_errs[-1] * (3.5e-4 / dts[-1])
slope_triangle(ax1, 3.5e-4, 2.1 * y_line_x0, slope=1.0, width_decades=0.45, label="slope 1", above=True)
ax1.set_xlim(1.8e-4, 6.0e-3)
ax1.set_ylim(4.0e-5, 1.2e-2)
ax1.xaxis.set_minor_formatter(NullFormatter())
ax1.set_xlabel(r"Time step size, $\Delta t$ ($\mathrm{s}$)")
ax1.set_ylabel(r"Full-domain relative $L_2$ error ($-$)")
ax1.legend(loc="lower right", fontsize=7.6)
panel_label(ax1, "(a)", "Explicit Euler convergence")

ax2.plot(ts_ref, xy_ref, "-", color=COLORS["ink"], lw=1.6, label="Adaptive LSODA reference")
ts_coarse, xy_coarse, _ = euler_giesekus_startup(0.25, t_end=6.9)
ax2.plot(ts_coarse, xy_coarse, "o--", ms=3.5, color=COLORS["cobalt"], lw=1.2, label=r"Euler ($\Delta t = 0.5\lambda$, stable)")
ax2.plot(ts_bad, np.clip(xy_bad, -400.0, 500.0), "s:", ms=4.0, color=COLORS["crimson"], lw=1.3, label=r"Euler ($\Delta t = 2.3\lambda$, unstable)")
ax2.set_xlabel(r"Time, $t$ ($\mathrm{s}$)")
ax2.set_ylabel(r"Shear stress, $\tau_{xy}(t)$ ($\mathrm{Pa}$)")
ax2.set_ylim(-250.0, 395.0)
ax2.legend(loc="upper right", fontsize=7.2)
panel_label(ax2, "(b)", "Forward-Euler stability limit")

show_figure(fig, "sol10_fig1")"""
    ),
    md(
        r"""### Engineering Interpretation & How to Read the Solution Figure

- **Panel (a) — Exact First-Order Convergence** at $p = 1.001$: Across the three refined steps $\Delta t \in \{4.0\times 10^{-3}, 1.0\times 10^{-3}, 2.5\times 10^{-4}\}\ \mathrm{s}$, the full-domain relative $L_2$ error drops cleanly by $4.0\times$ per refinement across $1.12\times 10^{-3} \to 2.78\times 10^{-4} \to 6.95\times 10^{-5}$, paralleling the `slope 1` reference triangle above the cobalt curve with fitted power-law slope $p = 1.001$. Whenever you write a custom constitutive integrator or User-Defined Function (UDF) for a CFD package, running this three-grid $N, 4N, 16N$ self-convergence check is the fastest way to catch missing factor-of-2 convective terms or wrong signs in $\boldsymbol{\tau}\cdot\boldsymbol{\tau}$.
- **Panel (b) — Stable Coarse Stepping vs. Catastrophic Explicit Instability:** At $\Delta t = 0.25\ \mathrm{s} = 0.5\lambda$ (dashed cobalt circles), forward Euler remains stable where $|1 - \Delta t/\lambda| = 0.5 < 1$ and tracks the smooth adaptive `LSODA` benchmark (solid black curve) onto its $\approx 148\ \mathrm{Pa}$ steady plateau with only mild transient overshoot amplification. Increasing the step to $\Delta t = 1.15\ \mathrm{s} = 2.3\lambda > 2\lambda$ (dotted crimson squares) crosses the absolute stability boundary: the trajectory overshoots above $+400\ \mathrm{Pa}$ on Step 1, swings wildly negative to $-140\ \mathrm{Pa}$ on Step 2, and diverges exponentially off the chart by $t = 4\ \mathrm{s}$. In a multi-mode melt containing a fast glassy mode $\lambda_1 = 10^{-4}\ \mathrm{s}$ alongside a slow terminal mode $\lambda_7 = 20\ \mathrm{s}$, explicit stepping would be forced below $\Delta t < 2\times 10^{-4}\ \mathrm{s}$ for hundreds of seconds (requiring $> 10^6$ steps), demonstrating why `engrheo.constitutive` uses stiff-switching `LSODA` integration."""
    ),
]
