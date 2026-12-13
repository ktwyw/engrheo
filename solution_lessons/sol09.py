"""Worked Solutions for Chapter 09: Discrete Relaxation Spectra."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(9)
        + r"""

## Worked Solutions & Self-Study Tutor Guide

Each worked solution below pairs 1-to-1 with the three graded exercises in Chapter 09 (`Verify`, `Diagnose`, `Extend`). Together, they build the three quantitative habits every engineer needs when converting oscillatory master curves (`polystyrene_frequency_sweeps.csv`, Tier 2 synthetic teaching dataset shifted to $T_{\mathrm{ref}} = 170\ ^{\circ}\mathrm{C}$ reference) into Prony tables for finite-element simulation or time-domain creep design:

1. **Auditing Terminal Coverage (Exercise 1):** Quantifying how cutting off low-frequency data corrupts the elastic compliance $J_e^0$ more than three times as severely as the steady shear viscosity $\eta_0$.
2. **Selecting Candidate Mode Density (Exercise 2):** Balancing underfitting on overly coarse grids against active-set sparsity saturation on dense grids.
3. **Verifying Time-Domain Creep Interconversion (Exercise 3):** Proving that Volterra interconversion of a regularized Prony spectrum recovers the exact long-time steady flow slope $1/\eta_0$ and recoverable elastic plateau $J_e^0$."""
    ),
    setup_cell(["from engrheo import datasets, tts", "from engrheo import viscoelastic as ve"]),
    md(
        r"""## Exercise 1 — [Verify] Terminal-Zone Truncation Bias in $\eta_0$ and $J_e^0$

### Engineering & Mathematical Strategy

In industrial laboratories, running oscillatory frequency sweeps below $\omega = 1.0\ \mathrm{rad/s}$ takes significant instrument time (a single 3-cycle point at $\omega = 10^{-2}\ \mathrm{rad/s}$ requires over $30\ \mathrm{min}$ unless time-temperature superposition from higher temperatures is performed). To understand mathematically what information is lost when low-frequency terminal points are omitted, compare the two spectral moment formulas from Eq. 9.4 for a viscoelastic liquid with $G_e = 0$:

$$
\eta_0 = \sum_{i=1}^{N} g_i \tau_i, \qquad J_e^0 = \frac{\sum_{i=1}^{N} g_i \tau_i^2}{\left(\sum_{i=1}^{N} g_i \tau_i\right)^2}.
$$

Check the dimensional scaling and weighting of each sum:
- Each product $g_i \tau_i$ has SI units $\mathrm{Pa\cdot s}$ and weights mode strengths **linearly** in $\tau_i$.
- Each product $g_i \tau_i^2$ in the numerator of $J_e^0$ has SI units $\mathrm{Pa\cdot s^2}$ (dividing by $\eta_0^2$ in $\mathrm{Pa^2\cdot s^2}$ leaves $\mathrm{Pa}^{-1}$ compliance units) and weights mode strengths **quadratically** in $\tau_i^2$.

For the 7-mode generating polystyrene melt at $170\ ^{\circ}\mathrm{C}$ spanning $\tau_{\mathrm{true}} \in [10^{-4}, 20]\ \mathrm{s}$, modes with $\tau_i > 1\ \mathrm{s}$—specifically the $5.0\ \mathrm{s}$ and $20.0\ \mathrm{s}$ reptation tail modes—only transition into their terminal $G'(\omega) \propto \omega^2$ and $G''(\omega) \propto \omega$ asymptotes once $a_T\omega \ll 1/\tau_{\max} = 0.05\ \mathrm{rad/s}$. At $a_T\omega \ge 1.0\ \mathrm{rad/s}$, $(\omega\tau_i)^2 / [1 + (\omega\tau_i)^2] \ge 25/26 = 0.962$ for $\tau_i \ge 5\ \mathrm{s}$: both slow modes look nearly like frequency-independent springs where $G' \approx g_i$, while their loss contributions $g_i / (\omega\tau_i)$ are buried beneath faster entanglement modes. Truncating all data below $a_T\omega = 1.0\ \mathrm{rad/s}$ therefore deprives NNLS of the leverage needed to place full weight at $\tau_i = 20\ \mathrm{s}$, biasing both $\eta_0$ and $J_e^0$ downward—with the $\tau_i^2$-weighted compliance suffering far larger fractional loss."""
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
        r"""### Engineering Interpretation

Compare the printed biases between the full master curve reaching $a_T\omega_{\min} \approx 1.2 \times 10^{-4}\ \mathrm{rad/s}$ and the truncated dataset limited to $a_T\omega \ge 1.0\ \mathrm{rad/s}$:
- With full terminal resolution, $\eta_0$ is recovered within $-1.2\%$ of the $5.06 \times 10^6\ \mathrm{Pa\cdot s}$ truth and $J_e^0$ within $+2.4\%$ of $2.48 \times 10^{-6}\ \mathrm{Pa}^{-1}$.
- Once frequencies below $1.0\ \mathrm{rad/s}$ are discarded, $\eta_0$ drops by $-8.2\%$ to $4.64 \times 10^6\ \mathrm{Pa\cdot s}$, whereas $J_e^0$ drops by **-26.7 percent** down to $1.82 \times 10^{-6}\ \mathrm{Pa}^{-1}$—over $3.25$ times larger fractional bias than $\eta_0$.
- **Actionable Lab Protocol:** Never accept $\eta_0$ or $J_e^0$ reported by commercial Prony-fitting software unless the lowest measured or high-temperature TTS-shifted reduced frequency satisfies $\tan\delta(\omega_{\min}) = G''(\omega_{\min}) / G'(\omega_{\min}) \gtrsim 3 - 5$, confirming genuine entry into the viscous terminal zone. If thermal degradation blocks high-temperature SAOS, supplement the master curve with a direct constant-stress creep-recovery run (Chapter 07)."""
    ),
    md(
        r"""## Exercise 2 — [Diagnose] Mode Density Sweep and Active-Set Sparsity

### Engineering & Mathematical Strategy

By default, `ve.fit_spectrum` spans a logarithmic candidate window extending one decade beyond each end of the reciprocal experimental frequency range:

$$
\log_{10}\tau_1 = \log_{10}\left(\frac{1}{\omega_{\max}}\right) - 1, \qquad \log_{10}\tau_N = \log_{10}\left(\frac{1}{\omega_{\min}}\right) + 1.
$$

For our shifted polystyrene master curve spanning roughly eight decades of reduced frequency, the padded candidate grid spans `span_decades` $\approx 10.1$ decades. Multiplying `span_decades` by candidate mode densities $\rho_{\mathrm{modes}} \in \{0.75, 1.5, 3.0, 5.0, 10.0\}$ modes per decade tests $N$ from $8$ up to $101$ candidate modes:
- **Under-resolved regime** where $\rho_{\mathrm{modes}} < 1.5\ \mathrm{modes/decade}$: Neighboring Maxwell kernels $(\omega\tau_i)^2 / [1 + (\omega\tau_i)^2]$ are separated by more than a full decade where $\tau_{i+1}/\tau_i > 10$, creating artificial scalloped ripples in $G'(\omega)$ and $G''(\omega)$ that inflate `rel_rms` far above the $2.0\%$ noise floor.
- **Over-complete regime** where $\rho_{\mathrm{modes}} \ge 3.0\ \mathrm{modes/decade}$: Discrete Maxwell kernels overlap smoothly within measurement noise. Under unregularized NNLS with $\lambda_{\mathrm{reg}} = 0$, the Lawson-Hanson positivity constraint $g_i \ge 0$ acts like a natural sparsity selector, activating only $14 - 16$ isolated spikes and leaving $84\%$ of a 101-mode grid strictly zero, whereas Tikhonov curvature smoothing with $\lambda_{\mathrm{reg}} = 0.03$ couples adjacent modes into a continuous band."""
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
        r"""### Engineering Interpretation

The diagnostic table pinpoints the exact practical sweet spot for Prony discretization:
- At $0.75\ \mathrm{modes/decade}$ with $N = 8$ evenly spaced modes whose fixed grid positions miss the generating timescales, the relative RMS misfit jumps to $21.1\%$—ten times the $2.0\%$ instrument scatter—confirming severe structural underfitting.
- Stepping up to $1.5\ \mathrm{modes/decade}$ cuts RMS misfit dramatically to $3.4\%$, and by $3.0 - 5.0\ \mathrm{modes/decade}$ the misfit reaches $2.08 - 2.28\%$, saturating directly on the $2.0\%$ noise floor. Pushing candidate density from $5$ to $10\ \mathrm{modes/decade}$ with $N = 101$ improves `Unreg RMS` by only $0.07\%$ while keeping `Unreg active` capped at $16$ non-zero modes, meaning $84\%$ of the candidate columns are zeroed out by active-set NNLS.
- **CFD Export Guideline:** For 3-D viscoelastic flow simulation where memory scales linearly with active mode count, $1.5 - 2.0\ \mathrm{modes/decade}$ (yielding $9 - 12$ active modes across an 8-decade melt) achieves near-optimal SAOS accuracy without paying for redundant stress PDEs."""
    ),
    md(
        r"""## Exercise 3 — [Extend — Implement It Yourself] Volterra Creep Interconversion & Long-Time Terminal Asymptote

### Engineering & Mathematical Strategy

In linear viscoelasticity, the shear relaxation modulus $G(t)$ (stress per unit step strain) and shear creep compliance $J(t)$ (strain per unit step stress) are not algebraic reciprocals (that is, $J(t) \ne 1/G(t)$ except in the trivial glassy $t \to 0^+$ and equilibrium rubber $t \to \infty$ limits); instead, they are linked exactly by the causal Volterra integral equation of the second kind (Ferry 1980, Ch. 3; Hopkins & Hamming 1957):

$$
\int_{0}^{t} G(t - t')\ \mathrm{d}J(t') = G(t)J(0) + \int_{0}^{t} G(t - t')\frac{\mathrm{d}J(t')}{\mathrm{d}t'}\ \mathrm{d}t' = 1, \qquad t \ge 0.
$$

`ve.creep_from_spectrum` solves this convolution equation via trapezoidal product integration of each exponential Prony mode $\exp(-t/\tau_i)$. Once creep time far exceeds the longest active relaxation time where $t \gg \tau_{\max}$, all transient Voigt-Kelvin retardation modes decay exponentially to zero, leaving the **steady terminal creep asymptote** and **recoverable creep compliance** $J_r(t)$:

$$
J(t) \simeq J_e^0 + \frac{t}{\eta_0} \quad (t \gg \tau_{\max}), \qquad J_r(t) = J(t) - \frac{t}{\eta_0} \xrightarrow{t \to \infty} J_e^0.
$$

Check units: $t / \eta_0$ has SI units $\mathrm{s / (Pa\cdot s)} = \mathrm{Pa}^{-1}$, matching $J(t)$ and $J_e^0$. Fitting a straight line $J(t) \approx m t + c$ over $t \in [12\ \tau_{\max}, 40\ \tau_{\max}]$ tests two independent quantitative identities simultaneously: whether the late-time slope $m$ equals $1/\eta_0 = (\sum g_i\tau_i)^{-1}$, and whether both the extrapolated intercept $c$ and the subtracted trajectory $J_r(t)$ plateau to $J_e^0 = (\sum g_i\tau_i^2)/\eta_0^2$."""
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

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)

ax1.plot(diag_df["Modes/dec"], diag_df["Unreg RMS (%)"], "o-", color=COLORS["crimson"], label=r"Unregularized ($\lambda_{\mathrm{reg}} = 0$)")
ax1.plot(diag_df["Modes/dec"], diag_df["Reg RMS (%)"], "s--", color=COLORS["cobalt"], label=r"Tikhonov ($\lambda_{\mathrm{reg}} = 0.03$)")
ax1.axhline(2.0, color=COLORS["muted"], ls=":", lw=1.0, label="2% synthetic noise floor")
ax1.set_xlabel("Candidate mode density (modes / decade)")
ax1.set_ylabel("Relative SAOS RMS misfit (%)")
ax1.legend(loc="upper right", fontsize=7.5)
panel_label(ax1, "(a)", "SAOS misfit vs mode density")

ax2.semilogx(t_creep[1:], J_rec[1:] * 1e5, "-", color=COLORS["cobalt"], lw=1.6, label=r"$J(t) - t/\eta_0$ (Volterra)")
ax2.axhline(Je0_mom * 1e5, color=COLORS["crimson"], ls="--", lw=1.3, label=r"Spectral moment $J_e^0$")
ax2.axhline(Je0_true * 1e5, color=COLORS["ink"], ls=":", lw=1.2, label=r"Generating 7-mode $J_{e,\mathrm{true}}^0$")
ax2.set_xlabel(r"Creep time, $t$ ($\mathrm{s}$)")
ax2.set_ylabel(r"Recoverable $J_r(t)$ ($10^{-5}\ \mathrm{Pa}^{-1}$)")
ax2.set_ylim(0.0, 0.30)
ax2.legend(loc="lower right", fontsize=7.4)
panel_label(ax2, "(b)", "Recoverable creep compliance")

show_figure(fig, "sol09_fig1")"""
    ),
    md(
        r"""### Engineering Interpretation & How to Read the Solution Figure

- **Quantitative Agreement Between Moments and Volterra Creep:** Linear regression on the late-time Volterra creep curve recovers the spectral fluidity $1/\eta_0 = 2.004 \times 10^{-7}\ \mathrm{Pa^{-1}\cdot s^{-1}}$ to $2.2 \times 10^{-12}$ relative accuracy and the steady-state recoverable compliance $J_e^0 = 2.55 \times 10^{-6}\ \mathrm{Pa}^{-1}$ within $3.3 \times 10^{-4}$ relative error, demonstrating exact internal consistency between frequency-domain Prony moments (Eq. 9.4) and time-domain creep-recovery mechanics.
- **Panel (a) — SAOS Misfit vs. Candidate Mode Density:** Both unregularized (crimson circles) and Tikhonov-regularized (cobalt squares) misfits plunge steeply from $21.1\%$ at $0.75\ \mathrm{modes/decade}$ down to the horizontal dotted $2\%$ synthetic noise floor by $3 - 5\ \mathrm{modes/decade}$, remaining flat thereafter. Any further grid refinement beyond $5\ \mathrm{modes/decade}$ adds computational degrees of freedom without extracting additional physical information from the measurements.
- **Panel (b) — Evolution of Recoverable Creep Compliance** via $J_r(t) = J(t) - t/\eta_0$: On semilog time axes, delayed elastic compliance builds gradually across eight decades of creep time: below $10^{-2}\ \mathrm{s}$, only local glassy and fast entanglement modes have relaxed where $J_r < 0.06 \times 10^{-5}\ \mathrm{Pa}^{-1}$; between $0.1\ \mathrm{s}$ and $100\ \mathrm{s}$, terminal reptation modes stretch to equilibrium; and above $t \approx 100\ \mathrm{s}$ the solid cobalt curve levels onto the dashed crimson spectral moment $J_e^0$, tracking closely beside the dotted black generating truth of $2.48 \times 10^{-6}\ \mathrm{Pa}^{-1}$. In a laboratory creep-recovery test, Panel (b) also tells you how long you must hold the creep stress before unloading: releasing stress at $t = 5\ \mathrm{s}$ instead of $t \ge 100\ \mathrm{s}$ recovers only about $65\%$ of the true $J_e^0$."""
    ),
]
