"""Chapter 09: Discrete Relaxation Spectra — Ill-Posed Inversion and Robust Moments."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(9)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Small-amplitude oscillatory shear (SAOS) master curves from Chapters 05 and 08 characterize a polymer melt across many decades of reduced angular frequency $a_T \omega$, yet downstream engineering calculations rarely consume raw $G'(\omega)$ and $G''(\omega)$ tables directly. Multi-mode viscoelastic finite-element solvers for extrusion dies, blow-molding parison sag simulators, and transient constitutive models such as Giesekus and Phan-Thien-Tanner in Chapter 10 require a compact **discrete Prony (generalized Maxwell) spectrum** of $N$ modes $(g_i, \tau_i)$ with non-negative mode strengths $g_i \ge 0$. Once this discrete spectrum is available, every linear viscoelastic response function—stress relaxation $G(t)$, creep compliance $J(t)$, zero-shear viscosity $\eta_0$, and steady-state recoverable compliance $J_e^0$—follows systematically.

Extracting the mode set $(g_i, \tau_i)$ from experimental dynamic moduli is, however, a classic **Hadamard ill-posed inverse problem**. Each Maxwell kernel $(\omega\tau_i)^2 / [1 + (\omega\tau_i)^2]$ is smooth and broad on a logarithmic frequency axis, spanning roughly two decades around $\omega \tau_i = 1$. Consequently, high-frequency oscillations or sharp spikes in the discrete mode distribution $g_i(\tau_i)$ integrate out when mapped forward into $G'(\omega)$ and $G''(\omega)$. Without regularization, non-negative least squares (NNLS) amplifies small experimental noise into isolated spikes whose individual mode locations and amplitudes have no direct molecular identity. Industrial rheologists must therefore understand both how **Tikhonov curvature regularization** stabilizes multi-mode spectra for process simulation and which **integral moments** remain invariant across competing fits.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate the generalized Maxwell forward map from a passive discrete spectrum $g_i \ge 0$ to $G(t)$, $G'(\omega)$, and $G''(\omega)$, explain why Fredholm-type kernel smoothing causes non-uniqueness in noisy SAOS inversion, and distinguish ill-conditioned individual mode amplitudes from well-conditioned integral moments $\eta_0$ and $J_e^0$ inside a finite frequency window.
- **Algorithmic & Practical:** Construct a relative-residual non-negative least-squares solver with second-derivative log-time Tikhonov regularization in NumPy and SciPy, calibrate mode density and regularization weight on a shifted polystyrene master curve, and interconvert fitted spectra into time-domain relaxation moduli.
- **Verification:** Verify your from-scratch regularized NNLS matrix assembly to machine precision against `engrheo.viscoelastic.fit_spectrum`, confirm moment invariance for $\eta_0$ and $J_e^0$ against the known generating 7-mode benchmark, and quantify time-domain $G(t)$ prediction accuracy inside versus outside the experimental window $[1/\omega_{\mathrm{max}}, 1/\omega_{\mathrm{min}}]$."""
    ),
    md(
        r"""## 2. Physical Principles & Governing Equations

A passive linear viscoelastic material is represented in discrete Prony form by $N$ parallel Maxwell elements with relaxation moduli $g_i \ge 0$ and strictly positive relaxation times $\tau_1 < \tau_2 < \dots < \tau_N$, optionally accompanied by an equilibrium network modulus $G_e \ge 0$ for cross-linked solids, with $G_e = 0$ for entangled polymer melts:

$$
G(t) = G_e + \sum_{i=1}^{N} g_i \exp\left(-\frac{t}{\tau_i}\right), \qquad t \ge 0,\quad g_i \ge 0,\quad \tau_i > 0. \tag{9.1}
$$

Thermodynamic passivity requires $g_i \ge 0$ and $G_e \ge 0$ so that dissipated power over any closed deformation cycle remains non-negative and numerical time integration of differential modes remains unconditionally dissipative at rest. Applying the Fourier-Laplace transform to Eq. 9.1 yields the dynamic storage and loss moduli at angular frequency $\omega$:

$$
G'(\omega) = G_e + \sum_{i=1}^{N} g_i \frac{(\omega\tau_i)^2}{1 + (\omega\tau_i)^2}, \qquad G''(\omega) = \sum_{i=1}^{N} g_i \frac{\omega\tau_i}{1 + (\omega\tau_i)^2}. \tag{9.2}
$$

Because polymer melt moduli span three to six orders of magnitude between the terminal flow zone and the glassy transition, ordinary unweighted least squares would ignore terminal-zone points altogether. Following Baumgaertel and Winter (1989) and Honerkamp and Weese (1989), we fix a logarithmic grid of candidate relaxation times $\tau_i$ and minimize **relative residuals** subject to $g_i \ge 0$, augmented by a Tikhonov penalty on discrete second differences of $g_i$ with respect to $\ln\tau_i$:

$$
\min_{g_i \ge 0} \left\{ \sum_{k=1}^{M} \left[ \left(\frac{G_{\mathrm{fit}}'(\omega_k)}{G_{\mathrm{obs}}'(\omega_k)} - 1\right)^2 + \left(\frac{G_{\mathrm{fit}}''(\omega_k)}{G_{\mathrm{obs}}''(\omega_k)} - 1\right)^2 \right] + 2M\ \lambda_{\mathrm{reg}}^2 \left\lVert D_2 \frac{g}{G_{\mathrm{ref}}} \right\rVert_2^2 \right\}, \tag{9.3}
$$

where $M$ is the number of measured frequencies, $G_{\mathrm{ref}}$ is the sample median of $\sqrt{[G_{\mathrm{obs}}'(\omega_k)]^2 + [G_{\mathrm{obs}}''(\omega_k)]^2}$ across $k = 1, \dots, M$ (which renders the regularization weight $\lambda_{\mathrm{reg}} \ge 0$ dimensionless across soft gels and stiff melts), and $D_2 \in \mathbb{R}^{(N-2)\times N}$ is the second-derivative finite-difference operator in $\ln\tau$ normalized by the squared median log-spacing.

Although individual weights $g_i$ vary strongly with grid spacing and $\lambda_{\mathrm{reg}}$, the first two moments of a viscoelastic liquid spectrum with $G_e = 0$ correspond to terminal hydrodynamic asymptotes that are tightly constrained whenever the SAOS master curve resolves the low-frequency terminal zone where $\omega \tau_{\mathrm{max}} \ll 1$:

$$
\eta_0 = \int_{0}^{\infty} G(t)\ \mathrm{d}t = \lim_{\omega \to 0} \frac{G''(\omega)}{\omega} = \sum_{i=1}^{N} g_i \tau_i, \qquad J_e^0 = \frac{1}{\eta_0^2}\int_{0}^{\infty} t\ G(t)\ \mathrm{d}t = \lim_{\omega \to 0} \frac{G'(\omega)}{[G''(\omega)]^2} = \frac{\sum_{i=1}^{N} g_i \tau_i^2}{\left(\sum_{i=1}^{N} g_i \tau_i\right)^2}. \tag{9.4}
$$

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Typical Melt / Gel Range |
| :--- | :--- | :--- | :--- |
| $g_i, \tau_i$ | Discrete Prony mode strength and relaxation time | $\mathrm{Pa}$, $\mathrm{s}$ | $10^0 - 10^7\ \mathrm{Pa}$, $10^{-5} - 10^3\ \mathrm{s}$ |
| $G_e$ | Equilibrium network modulus, zero for viscoelastic liquids | $\mathrm{Pa}$ | $0$ or $10^2 - 10^6\ \mathrm{Pa}$ |
| $G'(\omega), G''(\omega)$ | Dynamic storage and loss moduli at frequency $\omega$ | $\mathrm{Pa}$ | $10^1 - 10^7\ \mathrm{Pa}$ |
| $a_T \omega$ | Time-temperature-shifted reduced angular frequency | $\mathrm{rad/s}$ | $10^{-3} - 10^4\ \mathrm{rad/s}$ |
| $\lambda_{\mathrm{reg}}$ | Dimensionless Tikhonov log-curvature penalty weight | $-$ | $0 - 0.5$ |
| $\eta_0$ | Zero-shear viscosity (first spectral moment) | $\mathrm{Pa\cdot s}$ | $10^1 - 10^7\ \mathrm{Pa\cdot s}$ |
| $J_e^0$ | Steady-state recoverable compliance | $\mathrm{Pa}^{-1}$ | $10^{-7} - 10^{-3}\ \mathrm{Pa}^{-1}$ |"""
    ),
    md(
        r"""## 3. Inside the Algorithm

When the relaxation-time grid $\tau_1 < \dots < \tau_N$ is prescribed, Eq. 9.2 is **strictly linear** in the unknown vector $g = [g_1, \dots, g_N]^{\mathsf{T}}$. Defining the dimensionless product $W_{ki} = \omega_k \tau_i$ and scaling the unknown vector as $y = g / G_{\mathrm{ref}}$, the stacked data design matrix $A_{\mathrm{data}} \in \mathbb{R}^{2M \times N}$ has entries

$$
A_{k,i} = G_{\mathrm{ref}} \frac{W_{ki}^2}{(1 + W_{ki}^2)\ G_{\mathrm{obs}}'(\omega_k)}, \qquad A_{M+k,i} = G_{\mathrm{ref}} \frac{W_{ki}}{(1 + W_{ki}^2)\ G_{\mathrm{obs}}''(\omega_k)}, \qquad k = 1, \dots, M, \tag{9.5}
$$

paired with the all-ones target vector $b_{\mathrm{data}}$ of length $2M$. On a uniform logarithmic grid with step $\Delta \ln\tau$, the normalized curvature matrix $D_2$ reduces to standard second differences $[1, -2, 1]$ on each interior triple $(i, i+1, i+2)$. Appending $\sqrt{2M}\ \lambda_{\mathrm{reg}}\ D_2$ below $A_{\mathrm{data}}$ and $N - 2$ zeros below $b_{\mathrm{data}}$ converts Eq. 9.3 into a standard active-set NNLS problem $\min_{y \ge 0} \lVert A_{\mathrm{aug}} y - b_{\mathrm{aug}} \rVert_2^2$, solved via the Lawson-Hanson algorithm (`scipy.optimize.nnls`).

> **Numerical & Experimental Watch-Outs:**
> - **Condition Number Explosion with Dense Grids:** Placing more than $5 - 6$ modes per decade drives singular values of $A_{\mathrm{data}}$ toward machine epsilon. Unregularized NNLS with $\lambda_{\mathrm{reg}} = 0$ naturally prunes redundant columns to zero via the active-set positivity constraint, leaving sharp spikes whose exact $\tau_i$ locations jitter whenever noise realizations change.
> - **Boundary Extrapolation Beyond** $[1/\omega_{\mathrm{max}}, 1/\omega_{\mathrm{min}}]$: Candidate modes placed far outside the reciprocal frequency window, namely $\tau_i \ll 1/\omega_{\mathrm{max}}$ or $\tau_i \gg 1/\omega_{\mathrm{min}}$, are weakly observable: fast modes contribute only a constant offset to $G''(\omega)/\omega$, whereas ultra-slow modes behave like an apparent $G_e$. Never trust $G(t)$ predictions outside $[1/\omega_{\mathrm{max}}, 1/\omega_{\mathrm{min}}]$ without independent creep or glassy-zone measurements.
> - **Thermodynamic Sign Discipline:** Unconstrained linear least squares (`np.linalg.lstsq`) frequently produces alternating positive and negative $g_i$ of large magnitude. Negative $g_i$ violate passivity and cause catastrophic exponential blow-up during transient CFD or start-up ODE integration."""
    ),
    setup_cell(["from scipy.optimize import nnls", "from engrheo import datasets, tts", "from engrheo import viscoelastic as ve"]),
    code(
        r"""# Tier 2 — Synthetic Teaching Dataset: polystyrene SAOS sweeps (150-220 degC, 7-mode Prony + WLF + 2 % scatter)
melt_df = pd.read_csv(datasets.path("polystyrene_frequency_sweeps.csv"), comment="#")
curves = {
    float(T_C) + 273.15: (
        grp["omega_rad_s"].to_numpy(),
        grp[["G_storage_Pa", "G_loss_Pa"]].to_numpy(),
    )
    for T_C, grp in melt_df.groupby("temperature_C")
}
T_ref = 443.15  # 170 degC reference temperature
mc = tts.master_curve(curves, T_ref)

omega = np.concatenate([mc["omega_reduced"][T_K] for T_K in sorted(curves)])
Y_mod = np.vstack([mc["y"][T_K] for T_K in sorted(curves)])
order = np.argsort(omega)
omega, Gp_obs, Gpp_obs = omega[order], Y_mod[order, 0], Y_mod[order, 1]

# Known 7-mode generating spectrum at 170 degC for Tier-2 inverse recovery checks
g_true = np.array([2.70e6, 1.08e6, 6.30e5, 5.40e5, 4.95e5, 3.60e5, 1.35e5])
tau_true = np.array([1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 5.0, 20.0])


def fit_prony_nnls_hand(w_arr, gp_arr, gpp_arr, tau_grid, reg_weight=0.0):
    G_ref = float(np.median(np.hypot(gp_arr, gpp_arr)))
    wt = w_arr[:, None] * tau_grid[None, :]
    A_gp = G_ref * (wt**2 / (1.0 + wt**2)) / gp_arr[:, None]
    A_gpp = G_ref * (wt / (1.0 + wt**2)) / gpp_arr[:, None]
    A_mat = np.vstack([A_gp, A_gpp])
    b_vec = np.ones(2 * w_arr.size)

    if reg_weight > 0.0 and tau_grid.size > 2:
        # Uniform log-spaced grid: normalized second-difference matrix reduces to [1, -2, 1]
        n_m = tau_grid.size
        D2 = np.zeros((n_m - 2, n_m))
        for i in range(n_m - 2):
            D2[i, i : i + 3] = [1.0, -2.0, 1.0]
        scale = reg_weight * np.sqrt(2.0 * w_arr.size)
        A_mat = np.vstack([A_mat, scale * D2])
        b_vec = np.r_[b_vec, np.zeros(n_m - 2)]

    y_sol, _ = nnls(A_mat, b_vec, maxiter=100 * A_mat.shape[1])
    return y_sol * G_ref


tau_test = np.logspace(-5, 3, 25)
for reg in (0.0, 0.05):
    g_hand = fit_prony_nnls_hand(omega, Gp_obs, Gpp_obs, tau_test, reg_weight=reg)
    fit_lib = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, tau=tau_test, regularization=reg)
    assert np.allclose(g_hand, fit_lib.g, rtol=1e-11, atol=1e-6)
    print(
        f"reg = {reg:4.2f}: max |g_hand - g_lib| = {np.max(np.abs(g_hand - fit_lib.g)):.3e} Pa, "
        f"eta0 = {fit_lib.eta0:.5e} Pa s, active modes = {int(np.sum(fit_lib.g > 0))}/{tau_test.size}"
    )"""
    ),
    md(
        r"""## 4. Analysis, Visualization & Benchmark Verification

We now apply `ve.fit_spectrum` across three representative discretization and regularization choices on the shifted **Tier 2 — Synthetic Teaching Dataset** (`polystyrene_frequency_sweeps.csv`, generated from the 7-mode Prony melt above with $2\%$ lognormal scatter):

1. **Unregularized dense free grid** with $\lambda_{\mathrm{reg}} = 0$ and default $5$ candidate modes per decade: achieves the smallest raw SAOS misfit by concentrating weight onto isolated active spikes.
2. **Tikhonov-regularized dense grid** with $\lambda_{\mathrm{reg}} = 0.05$ penalty: trades less than $0.3\%$ additional SAOS misfit for a smooth, physically continuous mode envelope suitable for multi-mode CFD parameter reduction.
3. **Parsimonious coarse grid** with $\lambda_{\mathrm{reg}} = 0$ and $2.0$ modes per decade (using $18$ candidate modes total): limits non-uniqueness by restricting degrees of freedom directly, as commonly required when a 3-D viscoelastic flow solver caps mode count at $6 - 10$ active modes."""
    ),
    code(
        r"""fit_unreg = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, regularization=0.0)
fit_tikh = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, regularization=0.05)
fit_coarse = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, n_modes=18, regularization=0.0)

eta0_true = ve.zero_shear_viscosity(g_true, tau_true)
Je0_true = ve.steady_state_compliance(g_true, tau_true)

summary_rows = []
for label, f_obj in (
    ("Unregularized dense (reg = 0)", fit_unreg),
    ("Tikhonov regularized (reg = 0.05)", fit_tikh),
    ("Parsimonious grid (18 modes)", fit_coarse),
):
    eta_err = 100.0 * (f_obj.eta0 / eta0_true - 1.0)
    je0_err = 100.0 * (f_obj.Je0 / Je0_true - 1.0)
    summary_rows.append(
        (label, int(np.sum(f_obj.g > 0)), 100.0 * f_obj.rel_rms, f_obj.eta0, eta_err, f_obj.Je0, je0_err)
    )
    assert f_obj.rel_rms < 0.035
    assert abs(f_obj.eta0 / eta0_true - 1.0) < 0.04
    assert abs(f_obj.Je0 / Je0_true - 1.0) < 0.12

summary_df = pd.DataFrame(
    summary_rows,
    columns=["Spectrum strategy", "Active modes", "RMS misfit (%)", "eta0 (Pa s)", "eta0 err (%)", "Je0 (1/Pa)", "Je0 err (%)"],
)
print(f"Generating 7-mode truth: eta0 = {eta0_true:.4e} Pa s, Je0 = {Je0_true:.4e} 1/Pa\n")
print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

w_fine = np.logspace(np.log10(omega.min()), np.log10(omega.max()), 300)
gp_unreg, gpp_unreg = fit_unreg.moduli(w_fine)
gp_tikh, gpp_tikh = fit_tikh.moduli(w_fine)

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.1)

ax1.loglog(
    omega, Gp_obs, "o", ms=3.8, mfc="none", mec=COLORS["cobalt"], mew=0.9,
    label=r"$G'$ synthetic observations",
)
ax1.loglog(
    omega, Gpp_obs, "s", ms=3.6, mfc="none", mec=COLORS["crimson"], mew=0.9,
    label=r"$G''$ synthetic observations",
)
ax1.loglog(w_fine, gp_tikh, "-", color=COLORS["ink"], lw=1.5, label="Tikhonov fit (reg = 0.05)")
ax1.loglog(w_fine, gpp_tikh, "--", color=COLORS["ink"], lw=1.4)
ax1.loglog(w_fine, gp_unreg, ":", color=COLORS["cerulean"], lw=1.3, label="Unregularized fit")
ax1.loglog(w_fine, gpp_unreg, ":", color=COLORS["coral"], lw=1.3)
ax1.set_xlabel(r"Reduced frequency, $a_T \omega$ (rad/s)")
ax1.set_ylabel(r"Dynamic moduli, $G', G''$ (Pa)")
ax1.legend(loc="lower right", fontsize=7.6)
panel_label(ax1, "(a)")

m_u = fit_unreg.g > 0
m_t = fit_tikh.g > 0
m_c = fit_coarse.g > 0
ax2.loglog(
    tau_true, g_true, "D", ms=5.5, mfc="none", mec=COLORS["ink"], mew=1.3,
    label="Generating 7-mode truth",
)
ax2.loglog(
    fit_unreg.tau[m_u], fit_unreg.g[m_u], "v--", ms=4.2, lw=1.0, color=COLORS["crimson"],
    label="Unregularized (reg = 0)",
)
ax2.loglog(
    fit_tikh.tau[m_t], fit_tikh.g[m_t], "o-", ms=3.2, lw=1.5, color=COLORS["cobalt"],
    label="Tikhonov (reg = 0.05)",
)
ax2.loglog(
    fit_coarse.tau[m_c], fit_coarse.g[m_c], "^-", ms=4.2, lw=1.2, color=COLORS["plum"],
    label="Parsimonious (18 modes)",
)
ax2.set_xlabel(r"Relaxation time, $\tau_i$ (s)")
ax2.set_ylabel(r"Discrete modulus, $g_i$ (Pa)")
ax2.set_ylim(1e2, 2e7)
ax2.legend(loc="lower left", fontsize=7.5)
panel_label(ax2, "(b)")

show_figure(fig, "ch09_master_and_illposed_spectra")"""
    ),
    md(
        r"""### How to Read Figure 9.1

- **Panel (a) — Indistinguishable Forward SAOS Predictions:** Open circles and open squares show the shifted **Tier 2 synthetic observations** (`polystyrene_frequency_sweeps.csv` at $T_{\mathrm{ref}} = 170\ ^{\circ}\mathrm{C}$ reference). Both the unregularized NNLS spectrum (dotted curves) and the Tikhonov-regularized spectrum with $\lambda_{\mathrm{reg}} = 0.05$ (solid and dashed black curves) overlay one another across all seven decades of $a_T\omega$, matching the observations near the $2\%$ noise floor.
- **Panel (b) — Non-Uniqueness of Individual Prony Modes:** Despite nearly identical forward curves in Panel (a), the inverted mode distributions $(\tau_i, g_i)$ differ dramatically. Unregularized NNLS collapses onto $13$ sharp spikes (red triangles), Tikhonov regularization distributes modulus smoothly across $39$ modes (blue circles; recall that the height of $g_i$ scales inversely with mode density per decade so $\sum g_i$ stays constant), and the 18-mode grid (plum upward triangles) brackets the 7 generating modes (open black diamonds).

Next, we sweep $\lambda_{\mathrm{reg}}$ across four orders of magnitude to locate the regularization L-curve knee and verify time-domain interconversion $G(t)$ inside versus outside the reciprocal experimental window $[1/\omega_{\mathrm{max}}, 1/\omega_{\mathrm{min}}]$."""
    ),
    code(
        r"""reg_grid = np.logspace(-3.5, 0.0, 22)
rms_list, eta_ratio, je0_ratio = [], [], []
for reg_val in reg_grid:
    f_scan = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, regularization=float(reg_val))
    rms_list.append(100.0 * f_scan.rel_rms)
    eta_ratio.append(f_scan.eta0 / eta0_true)
    je0_ratio.append(f_scan.Je0 / Je0_true)

rms_arr = np.asarray(rms_list)
eta_ratio_arr = np.asarray(eta_ratio)
je0_ratio_arr = np.asarray(je0_ratio)

# Over the well-calibrated plateau reg <= 0.1, both moments remain stable
plateau_mask = reg_grid <= 0.1
assert np.max(np.abs(eta_ratio_arr[plateau_mask] - 1.0)) < 0.04
assert np.max(np.abs(je0_ratio_arr[plateau_mask] - 1.0)) < 0.12

t_eval = np.logspace(-6, 2.6, 300)
t_min_win = 1.0 / omega.max()
# In step-strain relaxation, G(t) decays exponentially as exp(-t / tau_max), so signal remains
# observable above the terminal decay floor up to ~2.5 * tau_max (~50 s)
t_max_obs = 50.0
inside_win = (t_eval >= t_min_win) & (t_eval <= t_max_obs)

G_true_t = ve.relaxation_modulus(g_true, tau_true, t_eval)
G_unreg_t = fit_unreg.relaxation(t_eval)
G_tikh_t = fit_tikh.relaxation(t_eval)

max_rel_err_inside_tikh = float(np.max(np.abs(G_tikh_t[inside_win] / G_true_t[inside_win] - 1.0)))
max_rel_err_inside_unreg = float(np.max(np.abs(G_unreg_t[inside_win] / G_true_t[inside_win] - 1.0)))
max_rel_err_outside = float(np.max(np.abs(G_tikh_t[~inside_win] / G_true_t[~inside_win] - 1.0)))

print(
    f"Observable relaxation window [1/w_max, 50 s] = [{t_min_win:.2e}, {t_max_obs:.2e}] s\n"
    f"Max |G_fit(t)/G_true(t) - 1| inside window : {100*max_rel_err_inside_tikh:.2f}% (Tikhonov), "
    f"{100*max_rel_err_inside_unreg:.2f}% (unregularized)\n"
    f"Max |G_fit(t)/G_true(t) - 1| outside window: {100*max_rel_err_outside:.1f}%"
)
assert max_rel_err_inside_unreg < 0.08
assert max_rel_err_inside_tikh < 0.13
assert max_rel_err_outside > 5.0 * max_rel_err_inside_tikh

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

ax1.semilogx(reg_grid, eta_ratio_arr, "o-", ms=3.5, color=COLORS["cobalt"], label=r"$\eta_0 / \eta_{0,\mathrm{true}}$")
ax1.semilogx(reg_grid, je0_ratio_arr, "s-", ms=3.5, color=COLORS["crimson"], label=r"$J_e^0 / J_{e,\mathrm{true}}^0$")
ax1.semilogx(reg_grid, rms_arr / 2.0, "^--", ms=3.5, color=COLORS["plum"], label="RMS misfit / (2% noise)")
ax1.axhline(1.0, color=COLORS["muted"], ls=":", lw=1.0)
ax1.axvline(0.05, color=COLORS["ink"], ls="--", lw=1.0, label=r"Selected $\lambda_{\mathrm{reg}} = 0.05$")
ax1.set_xlabel(r"Regularization weight, $\lambda_{\mathrm{reg}}$ (-)")
ax1.set_ylabel("Normalized moment or misfit ratio (-)")
ax1.set_ylim(0.6, 2.2)
ax1.legend(loc="upper left", fontsize=7.5)
panel_label(ax1, "(a)", x=0.96, y=0.95, ha="right")

ax2.axvspan(t_min_win, t_max_obs, color=COLORS["ice"], alpha=0.8, label="Observable window")
ax2.loglog(t_eval, G_true_t, "-", color=COLORS["ink"], lw=1.6, label=r"Generating $G_{\mathrm{true}}(t)$")
ax2.loglog(t_eval, G_tikh_t, "--", color=COLORS["cobalt"], lw=1.5, label="Tikhonov (reg = 0.05)")
ax2.loglog(t_eval, G_unreg_t, ":", color=COLORS["crimson"], lw=1.4, label="Unregularized (reg = 0)")
ax2.set_xlabel("Relaxation time, $t$ (s)")
ax2.set_ylabel(r"Relaxation modulus, $G(t)$ (Pa)")
ax2.set_ylim(1e1, 2e7)
ax2.legend(loc="lower left", fontsize=7.4)
panel_label(ax2, "(b)", x=0.96, y=0.95, ha="right")

show_figure(fig, "ch09_moment_invariance_and_interconversion")"""
    ),
    md(
        r"""### How to Read Figure 9.2

- **Panel (a) — Moment Invariance Across the Regularization Plateau:** For $\lambda_{\mathrm{reg}} \le 0.1$, both normalized integral moments $\eta_0 / \eta_{0,\mathrm{true}}$ (blue circles) and $J_e^0 / J_{e,\mathrm{true}}^0$ (red squares) stay locked near unity while the RMS misfit remains close to the $2\%$ synthetic noise floor (plum dashed curve). Only when $\lambda_{\mathrm{reg}} \gtrsim 0.2$ does over-smoothing flatten terminal peaks, depressing $J_e^0$ and inflating the data misfit.
- **Panel (b) — Trusted Observable Window for Time-Domain Interconversion:** Inside the pale-blue shaded band $t \in [1/\omega_{\mathrm{max}}, 50\ \mathrm{s}]$ (before exponential relaxation $\exp(-t / \tau_{\mathrm{max}})$ drops $G(t)$ more than three orders of magnitude below $G(0)$ into terminal noise), both fitted spectra track the generating step-strain relaxation modulus $G_{\mathrm{true}}(t)$ closely. Outside that window, for $t < 7 \times 10^{-5}\ \mathrm{s}$ (unmeasured glassy modes) and $t > 100\ \mathrm{s}$ (spurious ultra-slow noise modes), predictions diverge strongly from the generating curve.

---

## 5. Conceptual Exploration & Self-Check Questions

When supplying a Prony spectrum to an industrial extrusion or injection-molding simulator, engineers often ask how many modes to export and why individual mode heights shift when changing the grid spacing. Test your physical and numerical understanding below.

<details>
<summary><b>Self-Check Question 1:</b> Why do the blue circles for $g_i$ of the 39-mode Tikhonov spectrum in Figure 9.1b sit systematically lower on the vertical axis than the 7 generating black diamonds, even though both give the exact same $G'(\omega)$, $G''(\omega)$, and $\eta_0$?</summary>

A discrete Prony weight $g_i$ approximates the integral of the continuous relaxation spectrum $H(\tau)$ over one logarithmic grid bin $\Delta \ln\tau$: $g_i \approx H(\tau_i)\ \Delta\ln\tau$. Doubling the number of grid modes per decade halves $\Delta\ln\tau$, so each individual weight $g_i$ drops by roughly a factor of two while sums over intervals—such as $G(0) = \sum g_i$ and $\eta_0 = \sum g_i \tau_i$—remain invariant. Comparing raw $g_i$ heights between grids with different mode spacings without normalizing by $\Delta\ln\tau$ is therefore a category error.
</details>

<details>
<summary><b>Self-Check Question 2:</b> Why is steady-state recoverable compliance $J_e^0$ far more sensitive to missing low-frequency terminal SAOS data than zero-shear viscosity $\eta_0$?</summary>

From Eq. 9.4, $\eta_0 = \sum g_i \tau_i$ weights mode strengths linearly in $\tau_i$, whereas the numerator of $J_e^0 = (\sum g_i \tau_i^2) / \eta_0^2$ weights mode strengths **quadratically** in $\tau_i^2$. A trace high-molar-mass tail with $\tau_{\mathrm{slow}} = 20\ \mathrm{s}$ and modest $g_{\mathrm{slow}}$ contributes modestly to $\eta_0$ but dominates $\sum g_i \tau_i^2$. If an impatient frequency sweep stops at $\omega_{\mathrm{min}} = 1\ \mathrm{rad/s}$ before entering the terminal $G' \propto \omega^2$ zone, $\tau_{\mathrm{slow}}$ is unobservable and $J_e^0$ (along with die-swell predictions) will be severely underestimated.
</details>

---

## 6. Exercises

1. **[Verify] Terminal-Zone Truncation Bias** in $\eta_0$ and $J_e^0$: Remove all reduced-frequency points below $a_T\omega = 1.0\ \mathrm{rad/s}$ from the polystyrene master curve and refit the spectrum using `ve.fit_spectrum(..., regularization=0.0)`. Quantify the percentage bias in $\eta_0$ and $J_e^0$ relative to the full-window fit and the generating 7-mode truth, confirming mathematically why the $\tau_i^2$-weighted moment $J_e^0$ degrades more than three times as severely as $\eta_0$.
2. **[Diagnose] Mode Density Sweep and Active-Set Sparsity:** Fit unregularized spectra with $\lambda_{\mathrm{reg}} = 0$ and regularized spectra with $\lambda_{\mathrm{reg}} = 0.03$ across candidate densities of $0.75, 1.5, 3, 5,$ and $10$ modes per decade on the polystyrene master curve. Track both `rel_rms` and the number of strictly positive modes (`g > 0`), identifying the mode density at which `rel_rms` saturates at the $2\%$ noise floor and active-set NNLS stops activating additional modes.
3. **[Extend — Implement It Yourself] Volterra Creep Interconversion & Long-Time Terminal Asymptote:** Starting from the regularized polystyrene spectrum with $\lambda_{\mathrm{reg}} = 0.05$, compute $\eta_0$ and $J_e^0$ directly from Eq. 9.4 and evaluate the time-domain creep compliance $J(t)$ from $t = 0$ to $t = 5 \times 10^4\ \mathrm{s}$ via `ve.creep_from_spectrum`. Verify by linear regression on the late-time trajectory that $J(t) \to J_e^0 + t/\eta_0$ and that the recoverable creep compliance $J_r(t) = J(t) - t/\eta_0$ plateaus quantitatively to $J_e^0$."""
    ),
]
