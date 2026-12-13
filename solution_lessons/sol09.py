"""Worked Solutions for Chapter 09: Discrete Relaxation Spectra."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(9)
        + r"""

## Worked Solutions Overview

Each solution below pairs directly with the three graded exercises in Chapter 09 (`Verify`, `Diagnose`, `Extend`), assembling the shifted polystyrene master curve (`polystyrene_frequency_sweeps.csv`, Tier 2 synthetic teaching dataset at $T_{\mathrm{ref}} = 170\ ^{\circ}\mathrm{C}$ reference) and enforcing quantitative `assert` checks."""
    ),
    setup_cell(["from engrheo import datasets, tts", "from engrheo import viscoelastic as ve"]),
    md(
        r"""## Exercise 1 — [Verify] Terminal-Zone Truncation Bias in $\eta_0$ and $J_e^0$

**Engineering & Mathematical Strategy:**
From Eq. 9.4, zero-shear viscosity $\eta_0 = \sum g_i \tau_i$ weights relaxation times to the first power, whereas steady-state recoverable compliance $J_e^0 = (\sum g_i \tau_i^2) / \eta_0^2$ weights the slowest modes quadratically via $\tau_i^2$. When we truncate all reduced frequencies $a_T\omega < 1.0\ \mathrm{rad/s}$, modes with $\tau_i > 1\ \mathrm{s}$ (notably the $5\ \mathrm{s}$ and $20\ \mathrm{s}$ generating modes, which account for $38\%$ of $\eta_0$ and over $85\%$ of $\sum g_i \tau_i^2$ weight) lose their terminal $G' \propto \omega^2$ and $G'' \propto \omega$ leverage. Comparing `fit_full` against `fit_cut` quantifies this asymmetric moment loss."""
    ),
    code(
        r"""melt_df = pd.read_csv(datasets.path("polystyrene_frequency_sweeps.csv"), comment="#")
curves = {
    float(T_C) + 273.15: (
        grp["omega_rad_s"].to_numpy(),
        grp[["G_storage_Pa", "G_loss_Pa"]].to_numpy(),
    )
    for T_C, grp in melt_df.groupby("temperature_C")
}
mc = tts.master_curve(curves, 443.15)
omega = np.concatenate([mc["omega_reduced"][T_K] for T_K in sorted(curves)])
Y_mod = np.vstack([mc["y"][T_K] for T_K in sorted(curves)])
order = np.argsort(omega)
omega, Gp_obs, Gpp_obs = omega[order], Y_mod[order, 0], Y_mod[order, 1]

g_true = np.array([2.70e6, 1.08e6, 6.30e5, 5.40e5, 4.95e5, 3.60e5, 1.35e5])
tau_true = np.array([1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 5.0, 20.0])
eta0_true = ve.zero_shear_viscosity(g_true, tau_true)
Je0_true = ve.steady_state_compliance(g_true, tau_true)

fit_full = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, regularization=0.0)
mask_cut = omega >= 1.0
fit_cut = ve.fit_spectrum(omega[mask_cut], Gp_obs[mask_cut], Gpp_obs[mask_cut], regularization=0.0)

eta_bias_full = 100.0 * (fit_full.eta0 / eta0_true - 1.0)
je0_bias_full = 100.0 * (fit_full.Je0 / Je0_true - 1.0)
eta_bias_cut = 100.0 * (fit_cut.eta0 / eta0_true - 1.0)
je0_bias_cut = 100.0 * (fit_cut.Je0 / Je0_true - 1.0)

print(f"Generating truth          : eta0 = {eta0_true:.4e} Pa s, Je0 = {Je0_true:.4e} 1/Pa")
print(f"Full master curve         : eta0 = {fit_full.eta0:.4e} Pa s ({eta_bias_full:+.1f}%), Je0 = {fit_full.Je0:.4e} 1/Pa ({je0_bias_full:+.1f}%)")
print(f"Truncated (w >= 1 rad/s)  : eta0 = {fit_cut.eta0:.4e} Pa s ({eta_bias_cut:+.1f}%), Je0 = {fit_cut.Je0:.4e} 1/Pa ({je0_bias_cut:+.1f}%)")

# Truncating terminal data biases both moments downward, with |Je0 bias| > 2.5 * |eta0 bias|
assert abs(eta_bias_full) < 4.0 and abs(je0_bias_full) < 10.0
assert fit_cut.eta0 < 0.95 * eta0_true
assert fit_cut.Je0 < 0.80 * Je0_true
assert abs(je0_bias_cut) > 2.5 * abs(eta_bias_cut)"""
    ),
    md(
        r"""## Exercise 2 — [Diagnose] Mode Density Sweep and Active-Set Sparsity

**Engineering & Mathematical Strategy:**
The default candidate span in `ve.fit_spectrum` covers $[\log_{10}(1/\omega_{\mathrm{max}}) - 1,\ \log_{10}(1/\omega_{\mathrm{min}}) + 1]$. Sweeping mode density from $0.75$ to $10$ modes per decade reveals two distinct regimes: below $2$ modes per decade, discrete Maxwell kernels are spaced too widely to blend smoothly, producing artificial waviness and elevated `rel_rms`. Above $3$ modes per decade, `rel_rms` reaches the $2\%$ experimental scatter floor; for $\lambda_{\mathrm{reg}} = 0$, the Lawson-Hanson positivity constraint saturates at roughly $12 - 15$ active non-zero modes regardless of how finely the candidate grid is subdivided."""
    ),
    code(
        r"""span_decades = (np.log10(1.0 / omega.min()) + 1.0) - (np.log10(1.0 / omega.max()) - 1.0)
densities = (0.75, 1.5, 3.0, 5.0, 10.0)
diag_rows = []
for dens in densities:
    n_cand = max(3, int(np.round(dens * span_decades)))
    f0 = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, n_modes=n_cand, regularization=0.0)
    f_reg = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, n_modes=n_cand, regularization=0.03)
    diag_rows.append(
        (
            dens,
            n_cand,
            100.0 * f0.rel_rms,
            int(np.sum(f0.g > 0)),
            100.0 * f_reg.rel_rms,
            int(np.sum(f_reg.g > 0)),
        )
    )

diag_df = pd.DataFrame(
    diag_rows,
    columns=["Modes/dec", "Grid N", "Unreg RMS (%)", "Unreg active", "Reg RMS (%)", "Reg active"],
)
print(diag_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

# Coarse grid (0.75 modes/dec) underfits; >= 3 modes/dec reaches ~2% noise floor
assert diag_df.loc[0, "Unreg RMS (%)"] > 1.8 * diag_df.loc[2, "Unreg RMS (%)"]
assert abs(diag_df.loc[3, "Unreg RMS (%)"] - diag_df.loc[4, "Unreg RMS (%)"]) < 0.12
# Active-set sparsity: unregularized NNLS leaves majority of 10-mode/dec grid strictly zero
assert diag_df.loc[4, "Unreg active"] < 0.30 * diag_df.loc[4, "Grid N"]"""
    ),
    md(
        r"""## Exercise 3 — [Extend — Implement It Yourself] Volterra Creep Interconversion & Long-Time Terminal Asymptote

**Engineering & Mathematical Strategy:**
In linear viscoelasticity, the relaxation modulus $G(t)$ and creep compliance $J(t)$ satisfy the Volterra convolution identity $J(0)G(t) + \int_0^t G(t - s)J'(s)\ \mathrm{d}s = 1$. At times $t \gg \tau_{\mathrm{max}}$ (where $\tau_{\mathrm{max}}$ is the longest active mode in the fitted spectrum), all transient retardation modes decay and $J(t)$ approaches the terminal viscous asymptote $J(t) \simeq J_e^0 + t/\eta_0$. Subtracting the viscous flow drift $t/\eta_0$ isolates the recoverable creep compliance $J_r(t) = J(t) - t/\eta_0$, which must plateau to $J_e^0 = \sum g_i \tau_i^2 / (\sum g_i \tau_i)^2$. Below we verify both the slope $1/\eta_0$ and intercept $J_e^0$ via Volterra product integration and visualize the convergence alongside the mode-density diagnostic."""
    ),
    code(
        r"""fit_ref = ve.fit_spectrum(omega, Gp_obs, Gpp_obs, regularization=0.05)
eta0_mom = float(np.sum(fit_ref.g * fit_ref.tau))
Je0_mom = float(np.sum(fit_ref.g * (fit_ref.tau**2)) / (eta0_mom**2))
tau_longest = float(fit_ref.tau[fit_ref.g > 0].max())

t_creep = np.r_[0.0, np.logspace(-4, np.log10(40.0 * tau_longest), 900)]
J_t = ve.creep_from_spectrum(fit_ref.g, fit_ref.tau, t_creep)

late_mask = t_creep > 12.0 * tau_longest
slope_fit, icpt_fit = np.polyfit(t_creep[late_mask], J_t[late_mask], 1)
J_rec = J_t - t_creep / eta0_mom

rel_err_slope = abs(slope_fit * eta0_mom - 1.0)
rel_err_icpt = abs(icpt_fit / Je0_mom - 1.0)
rel_err_plateau = abs(J_rec[-1] / Je0_mom - 1.0)

print(f"Longest active fitted mode : tau_max = {tau_longest:.1f} s")
print(f"Spectral moment Je0        : {Je0_mom:.5e} 1/Pa | Creep intercept : {icpt_fit:.5e} 1/Pa (rel err {rel_err_icpt:.2e})")
print(f"Spectral fluidity 1/eta0   : {1.0/eta0_mom:.5e} 1/(Pa s) | Creep slope : {slope_fit:.5e} 1/(Pa s) (rel err {rel_err_slope:.2e})")

assert rel_err_slope < 2e-3
assert rel_err_icpt < 5e-3
assert rel_err_plateau < 5e-3

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.15)

ax1.plot(diag_df["Modes/dec"], diag_df["Unreg RMS (%)"], "o-", color=COLORS["crimson"], label="Unregularized (reg = 0)")
ax1.plot(diag_df["Modes/dec"], diag_df["Reg RMS (%)"], "s--", color=COLORS["cobalt"], label="Tikhonov (reg = 0.03)")
ax1.axhline(2.0, color=COLORS["muted"], ls=":", lw=1.0, label="2% synthetic noise floor")
ax1.set_xlabel("Candidate mode density (modes / decade)")
ax1.set_ylabel("Relative SAOS RMS misfit (%)")
ax1.legend(loc="center right", fontsize=7.8)
panel_label(ax1, "(a)", x=0.96, y=0.95, ha="right")

ax2.semilogx(t_creep[1:], J_rec[1:] * 1e5, "-", color=COLORS["cobalt"], lw=1.6, label=r"$J(t) - t/\eta_0$ (Volterra)")
ax2.axhline(Je0_mom * 1e5, color=COLORS["crimson"], ls="--", lw=1.3, label=r"Spectral moment $J_e^0$")
ax2.axhline(Je0_true * 1e5, color=COLORS["ink"], ls=":", lw=1.2, label=r"Generating 7-mode $J_{e,\mathrm{true}}^0$")
ax2.set_xlabel("Creep time, $t$ (s)")
ax2.set_ylabel(r"Recoverable $J_r(t)$ ($10^{-5}\ \mathrm{Pa}^{-1}$)")
ax2.set_ylim(0.0, 0.30)
ax2.legend(loc="lower right", fontsize=7.6)
panel_label(ax2, "(b)")

show_figure(fig, "sol09_fig1")"""
    ),
]
