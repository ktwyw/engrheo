"""Worked Solutions for Chapter 10: Nonlinear Viscoelasticity."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(10)
        + r"""

## Worked Solutions Overview

These self-verifying solutions address the three graded exercises of Chapter 10 (`Verify`, `Diagnose`, `Extend`) using the 3-mode polyacrylamide start-up benchmark (`polymer_solution_startup.csv`, Tier 2 synthetic teaching dataset) and from-scratch time-integration diagnostics."""
    ),
    setup_cell(["from engrheo import datasets, constitutive as cm"]),
    md(
        r"""## Exercise 1 — [Verify] Zero-Shear Normal-Stress Coefficient $\Psi_{1,0}$ & Cone-Plate Axial Thrust Limit

**Engineering & Mathematical Strategy:**
In the slow-flow retarded-motion expansion where $Wi_k = \tau_k\dot\gamma \ll 1$, every frame-invariant differential model sharing the linear Prony spectrum $(g_k, \tau_k)$ reduces to the universal second-order-fluid asymptote $\tau_{xx,k} \simeq 2 g_k \tau_k^2 \dot\gamma^2$ and $\tau_{yy,k} = O(\dot\gamma^4)$, giving $\Psi_{1,0} = \lim_{\dot\gamma \to 0} N_1 / \dot\gamma^2 = 2\sum g_k \tau_k^2$. For a cone-plate geometry of radius $R$, integrating the radial pressure balance driven by hoop tension $N_1$ yields total normal force $F_z = \frac{1}{2}\pi R^2 N_1(\dot\gamma)$, which we invert on a fine shear-rate grid to find the $2.0\ \mathrm{N}$ axial-force threshold for $D = 50\ \mathrm{mm}$, where $R = 25\ \mathrm{mm}$."""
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
        r"""## Exercise 2 — [Diagnose] Strain Scaling of Start-Up Stress Overshoot

**Engineering & Mathematical Strategy:**
During rapid start-up shear at $Wi \gg 1$, polymer segments convectively affine-deform with the imposed strain $\gamma = \dot\gamma t$ until accumulated chain orientation triggers nonlinear anisotropic drag via $\alpha \boldsymbol{\tau}^{(k)} \cdot \boldsymbol{\tau}^{(k)}$ before linear relaxation on time scale $t \sim \tau_k$ has time to act. Consequently, the stress peak is controlled primarily by **accumulated strain** $\gamma_{\mathrm{peak}} = \dot\gamma t_{\mathrm{peak}} \sim O(2 - 5)$ rather than fixed clock time $t_{\mathrm{peak}}$, which shrinks approximately as $\dot\gamma^{-1}$."""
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
        r"""## Exercise 3 — [Extend — Implement It Yourself] Explicit Euler Convergence & Stability Breakdown on Start-Up Shear

**Engineering & Mathematical Strategy:**
For the linear decay term $\lambda \dot\tau = -\tau + \dots$, explicit forward Euler updates $\tau^{n+1} = (1 - \Delta t / \lambda)\tau^n + \dots$, whose amplification factor $|1 - \Delta t / \lambda|$ exceeds unity whenever $\Delta t > 2\lambda$ (and oscillates in sign once $\Delta t > \lambda$ holds). When $\Delta t \ll \lambda$, forward Euler achieves global first-order accuracy $E_{L_2}(\Delta t) = O(\Delta t^1)$, so quadrupling step resolution reduces the full-domain $L_2$ error by a factor of $4.0$. Below we verify the exact first-order convergence slope and contrast stable refinement against an unstable step $\Delta t = 1.15\ \mathrm{s} > 2\lambda = 1.0\ \mathrm{s}$."""
    ),
    code(
        r"""eta_1, lam_1, alpha_1, rate_1 = 100.0, 0.5, 0.20, 2.0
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

from matplotlib.ticker import NullFormatter

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

ax1.loglog(dts, rel_l2_errs, "o-", color=COLORS["cobalt"], lw=1.6, label="Explicit Euler $L_2$ error")
slope_triangle(ax1, 4e-4, 3e-4, slope=1.0, width_decades=0.5, label="slope 1", above=False)
ax1.set_xlim(1.8e-4, 6.0e-3)
ax1.xaxis.set_minor_formatter(NullFormatter())
ax1.set_xlabel(r"Time step size, $\Delta t$ (s)")
ax1.set_ylabel("Full-domain relative $L_2$ error (-)")
ax1.legend(loc="lower right", fontsize=7.8)
panel_label(ax1, "(a)")

ax2.plot(ts_ref, xy_ref, "-", color=COLORS["ink"], lw=1.6, label="Adaptive LSODA reference")
ts_coarse, xy_coarse, _ = euler_giesekus_startup(0.25, t_end=6.9)
ax2.plot(ts_coarse, xy_coarse, "o--", ms=3.5, color=COLORS["cobalt"], lw=1.2, label=r"Euler ($\Delta t = 0.5\lambda$, stable)")
ax2.plot(ts_bad, np.clip(xy_bad, -400.0, 500.0), "s:", ms=4.0, color=COLORS["crimson"], lw=1.3, label=r"Euler ($\Delta t = 2.3\lambda$, unstable)")
ax2.set_xlabel("Time, $t$ (s)")
ax2.set_ylabel(r"Shear stress, $\tau_{xy}(t)$ (Pa)")
ax2.set_ylim(-250.0, 380.0)
ax2.legend(loc="lower right", fontsize=7.3)
panel_label(ax2, "(b)")

show_figure(fig, "sol10_fig1")"""
    ),
]
