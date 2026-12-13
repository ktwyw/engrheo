"""Chapter 03: Shear-Thinning Fluids: Constitutive Fitting, Log Residuals, and AIC."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(3)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Consider a formulation challenge common across food, personal-care, agrochemical, and specialty-coatings plants: an aqueous $0.5\ \mathrm{wt\%}$ xanthan gum suspension stabilizer must keep $300\ \mathrm{\mu m}$ fruit-pulp or active-ingredient particles suspended during months of warehouse storage $(\dot\gamma \lesssim 10^{-2}\ \mathrm{s^{-1}})$, yet pump cleanly through heat exchangers and fill lines at $\dot\gamma \sim 10^{2}$-$10^{3}\ \mathrm{s^{-1}}$. Converting a steady-shear flow curve into equipment-sizing and shelf-life predictions requires selecting an admissible constitutive law, estimating its parameters with honest confidence intervals, and knowing which parameters the measured rate window actually constrains.

Three modeling errors repeatedly derail industrial flow-curve regressions:
1. **Unweighted linear-stress least squares:** Minimizing $\sum (\tau_{\mathrm{model}} - \tau_{\mathrm{obs}})^2$ allows high-rate points (where $\tau \sim 25\ \mathrm{Pa}$ stress occurs) to overwhelm low-rate plateau points (where $\tau \sim 0.35\ \mathrm{Pa}$ stress occurs) by a factor of $(25 / 0.35)^2 \approx 5000$ in squared weight.
2. **Overparameterization and unidentifiable plateaus:** Quoting an infinite-shear viscosity $\eta_{\infty}$ when measurements stop two decades below the upper Newtonian plateau, or adding shape parameters without statistical justification.
3. **Power-law extrapolation to rest:** Using a high-rate Ostwald–de Waele power-law fit (where $\eta \to \infty$ as $\dot\gamma \to 0$ limit) to predict gravitational settling or levelling.

As in Chapter 00, our experimental benchmark `xanthan_flow_curve.csv` is a **Tier 2 — Synthetic Teaching Dataset** generated from a known Carreau fluid — with $\eta_0 = 35\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$, $\lambda = 12\ \mathrm{s}$, and $n = 0.25$ — over $\dot\gamma \in [0.01, 1000]\ \mathrm{s^{-1}}$ with $2\%$ lognormal scatter, allowing falsifiable parameter-recovery and model-selection tests.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate generalized Newtonian shear-thinning models (Power Law, Sisko, Cross, Carreau, Carreau–Yasuda), enforce thermodynamic stress monotonicity $(d\tau / d\dot\gamma > 0)$, and explain why logarithmic residuals correspond to maximum-likelihood estimation under proportional instrument noise.
- **Algorithmic & Practical:** Implement bounded log-residual nonlinear least squares, Gauss–Newton Jacobian covariance estimation, and Akaike Information Criterion — $\mathrm{AIC}$ and $\mathrm{AICc}$ — ranking from scratch in SciPy.
- **Verification:** Verify custom Jacobian standard errors and $\mathrm{AIC}$ values against `engrheo.fitting` (**Tier 1**) and test parameter identifiability of $(\eta_0, \lambda, n, \eta_{\infty})$ against the generating Carreau ground truth (**Tier 2**).
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Generalized Newtonian Constitutive Hierarchy

In steady simple shear, an isotropic inelastic fluid satisfies odd stress parity $\tau(-\dot\gamma) = -\tau(\dot\gamma)$ and even apparent viscosity $\eta(\dot\gamma) = \eta(\lvert\dot\gamma\rvert) \ge 0$, with $\tau(\dot\gamma) = \eta(\dot\gamma)\dot\gamma$. Five standard models capture progressive portions of a multi-decade flow curve:

1. **Ostwald–de Waele Power Law** (using $2$ parameters: $K > 0$, $n > 0$; no low- or high-rate plateau):

$$\tau(\dot\gamma) = \operatorname{sgn}(\dot\gamma)\ K\lvert\dot\gamma\rvert^n, \qquad \eta(\dot\gamma) = K\lvert\dot\gamma\rvert^{n-1} \tag{3.1}$$

2. **Sisko (1958) Model** (using $3$ parameters: $\eta_{\infty} \ge 0$, $K > 0$, $n > 0$; captures transition into a high-rate plateau $\eta_{\infty}$ without a zero-shear plateau):

$$\eta(\dot\gamma) = \eta_{\infty} + K\lvert\dot\gamma\rvert^{n-1} \tag{3.2}$$

3. **Cross (1965) Model** (using $4$ parameters: $\eta_0 \ge \eta_{\infty} \ge 0$, $\lambda \ge 0$, and $m > 0$ exponent):

$$\eta(\dot\gamma) = \eta_{\infty} + \frac{\eta_0 - \eta_{\infty}}{1 + (\lambda\lvert\dot\gamma\rvert)^m} \tag{3.3}$$

Notice an essential **thermodynamic stability bound** on Eq. (3.3): at high rates with $\eta_{\infty} = 0$, $\tau(\dot\gamma) \propto \dot\gamma^{1-m}$. If $m > 1$ and $\eta_{\infty} = 0$, $d\tau / d\dot\gamma < 0$ at high shear rates, which violates mechanical monotonicity; thus $0 < m \le 1$ is required whenever $\eta_{\infty} = 0$ (with high-rate slope matching a power-law index $n_{\mathrm{eff}} = 1 - m$ value).

4. **Carreau (1972) and Carreau–Yasuda (Yasuda et al., 1981) Models** (using $4$ or $5$ parameters: $\eta_0, \eta_{\infty}, \lambda, n$, and transition breadth $a > 0$, where Carreau fixes $a = 2$ identically):

$$\eta(\dot\gamma) = \eta_{\infty} + (\eta_0 - \eta_{\infty})\left[1 + (\lambda\lvert\dot\gamma\rvert)^a\right]^{(n-1)/a} \tag{3.4}$$

In Eq. (3.4), $1/\lambda$ marks the onset shear rate of shear thinning, $a$ controls the sharpness of the knee between the $\eta_0$ plateau and the power-law slope $n - 1$, and $\eta_{\infty}$ is the solvent-dominated infinite-shear plateau approached only when $(\eta_0 - \eta_{\infty})(\lambda\dot\gamma)^{n-1} \lesssim \eta_{\infty}$.

### 2.2 Log-Residual Maximum Likelihood, Covariance, and AIC

Rotational rheometers using auto-ranging torque transducers exhibit approximately constant *relative* error across mid-range torques: $\tau_i = \tau_{\mathrm{true}}(\dot\gamma_i)\ \exp(\varepsilon_i)$ with $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$. Taking logarithms transforms multiplicative scatter into homoscedastic additive Gaussian residuals:

$$r_i(\boldsymbol{\theta}) = \ln\left(\frac{\tau_{\mathrm{model}}(\dot\gamma_i; \boldsymbol{\theta})}{\tau_i}\right) = \ln\left(\frac{\eta_{\mathrm{model}}(\dot\gamma_i; \boldsymbol{\theta})}{\eta_i}\right), \qquad \mathrm{SSR}(\boldsymbol{\theta}) = \sum_{i=1}^N r_i(\boldsymbol{\theta})^2 \tag{3.5}$$

At the least-squares optimum $\hat{\boldsymbol{\theta}}$ with $p = \dim(\boldsymbol{\theta})$ free parameters and $N \times p$ Jacobian $J_{ij} = \partial r_i / \partial \theta_j$, the unbiased residual variance $s^2$ (whose square root $s$ measures typical fractional scatter) and Gauss–Newton parameter covariance matrix $\boldsymbol{\Sigma}$ are:

$$s^2 = \frac{\mathrm{SSR}(\hat{\boldsymbol{\theta}})}{N - p}, \qquad \boldsymbol{\Sigma} = s^2 \left(\mathbf{J}^{\mathsf{T}}\mathbf{J}\right)^{-1}, \qquad \mathrm{SE}(\hat{\theta}_j) = \sqrt{\Sigma_{jj}} \tag{3.6}$$

To rank competing models of differing parameter count $p$ on the same $N$ observations without overfitting, we evaluate the **Akaike Information Criterion** (up to the shared Gaussian constant):

$$\mathrm{AIC} = N\ln\left(\frac{\mathrm{SSR}(\hat{\boldsymbol{\theta}})}{N}\right) + 2p \tag{3.7}$$

Models within $\Delta\mathrm{AIC} = \mathrm{AIC} - AIC_{\mathrm{min}} \lesssim 2$ have comparable empirical support; by parsimony, we select the simplest physically admissible model within $\Delta\mathrm{AIC} \le 2$.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Identifiability Requirement |
| :--- | :--- | :--- | :--- |
| $\eta_0, \eta_{\infty}$ | Zero-shear and infinite-shear viscosity plateaus | $\mathrm{Pa\cdot s}$ | Require data at $\dot\gamma \ll 1/\lambda$ and $\eta(\dot\gamma_{\mathrm{max}}) \sim \eta_{\infty}$ |
| $\lambda$ | Characteristic Carreau / Cross relaxation time | $\mathrm{s}$ | Requires resolving the onset knee $\dot\gamma \approx 1/\lambda$ |
| $n, m, a$ | Power-law exponent, Cross exponent, Yasuda breadth | $-$ | Require multi-decade thinning slope & transition knee |
| $r_i, s$ | Logarithmic residual and relative scatter estimate | $-$ | Eq. (3.5)-(3.6); $100s \approx \%$ scatter |
| $\mathbf{J}, \boldsymbol{\Sigma}$ | Log-residual Jacobian and parameter covariance | varies | Eq. (3.6); invalid for parameters pinned at bounds |
| $\mathrm{AIC}, \Delta\mathrm{AIC}$ | Akaike Information Criterion and difference from best | $-$ | Eq. (3.7); $\Delta\mathrm{AIC} > 10$ rules out candidate |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### 3.1 Bounded Log-Space Gauss–Newton Optimization & Jacobian Covariance

Let us build the log-residual Carreau solver directly using `scipy.optimize.least_squares` with Jacobian column scaling (`x_scale="jac"`), compute $s^2$, $\boldsymbol{\Sigma} = s^2 (\mathbf{J}^{\mathsf{T}}\mathbf{J})^{-1}$, standard errors, $95\%$ Student-$t$ confidence intervals, and $\mathrm{AIC}$, and verify exact numerical equivalence against `fitting.fit_flow_curve`.

> **Numerical & Experimental Watch-Outs:**
> - **Unidentifiable high-rate plateau** $\eta_{\infty}$ **on standard rotational windows:** For our xanthan gum (`eta_inf = 0.002 Pa s`), even at $\dot\gamma = 1000\ \mathrm{s^{-1}}$ the viscosity is $\eta(1000) \approx 0.032\ \mathrm{Pa\cdot s} = 16\ \eta_{\infty}$. As a result, $\partial \ln\tau / \partial \eta_{\infty}$ is tiny, the $95\%$ confidence interval for $\eta_{\infty}$ straddles zero (or hits the lower bound $\eta_{\infty} = 0$ directly), and $\eta_{\infty}$ **must not** be reported as a measured constant unless ultra-high-rate capillary or microfluidic data reach $\dot\gamma \gtrsim 10^{5}\ \mathrm{s^{-1}}$.
> - **Scale mismatch without `x_scale="jac"`:** Parameters such as $\eta_0 \sim 35$ and $\eta_{\infty} \sim 10^{-3}$ differ by four orders of magnitude; automatic Jacobian scaling prevents premature termination along flat parameter directions.
"""
    ),
    setup_cell(["from scipy import optimize, stats", "from engrheo import datasets, fitting, models"]),
    code(
        r"""df = pd.read_csv(datasets.path("xanthan_flow_curve.csv"), comment="#")
rate = df["shear_rate_1_s"].to_numpy()
tau = df["shear_stress_Pa"].to_numpy()
eta_obs = tau / rate

# 1. From-scratch log-residual Carreau fit using scipy.optimize.least_squares
p0_guess = np.array([30.0, 0.01, 10.0, 0.30])
lo_b = np.array([0.0, 0.0, 0.0, 0.01])
hi_b = np.array([np.inf, np.inf, np.inf, 1.50])

sol_manual = optimize.least_squares(
    lambda p: np.log(models.carreau(rate, *p) / tau),
    p0_guess,
    bounds=(lo_b, hi_b),
    x_scale="jac",
    ftol=1e-14,
    xtol=1e-14,
    gtol=1e-14,
)
N_pts, p_cnt = rate.size, p0_guess.size
ssr_manual = float(sol_manual.fun @ sol_manual.fun)
s2_manual = ssr_manual / (N_pts - p_cnt)
cov_manual = s2_manual * np.linalg.inv(sol_manual.jac.T @ sol_manual.jac)
se_manual = np.sqrt(np.diag(cov_manual))
aic_manual = N_pts * np.log(ssr_manual / N_pts) + 2.0 * p_cnt

# Compare against engrheo.fitting.fit_flow_curve (Tier 1 solver equivalence)
fit_car = fitting.fit_flow_curve(rate, tau, "carreau")
print(fit_car)

assert np.allclose(sol_manual.x, list(fit_car.params.values()), rtol=1e-7, atol=1e-9)
assert np.allclose(se_manual, list(fit_car.se.values()), rtol=1e-6, atol=1e-9)
assert np.isclose(aic_manual, fit_car.aic, rtol=1e-10)

# Verify Tier 2 recovery of identifiable generating parameters (eta0=35, lam=12, n=0.25)
ci_95 = fit_car.conf_int(0.95)
assert ci_95["eta0"][0] <= 35.0 <= ci_95["eta0"][1]
assert ci_95["lam"][0] <= 12.0 <= ci_95["lam"][1]
assert abs(fit_car.params["n"] - 0.25) < 0.02
assert ci_95["eta_inf"][0] <= 0.0  # confirms eta_inf is not resolved above zero at 1000 1/s"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

Let us now conduct three quantitative benchmark studies on `xanthan_flow_curve.csv`:
1. **Five-model AIC competition:** Comparing `power_law`, `sisko`, `cross`, `carreau`, and `carreau_yasuda`.
2. **Log-residual MLE versus linear-stress OLS (`scipy.optimize.curve_fit`):** Quantifying the low-rate plateau bias introduced when unweighted absolute stress residuals are minimized.
3. **High-rate power-law extrapolation failure:** Fitting a power law on $[10, 1000]\ \mathrm{s^{-1}}$ and quantifying its divergence when extrapolated backward to shelf-storage shear rates $(\dot\gamma = 0.01\ \mathrm{s^{-1}})$.
"""
    ),
    code(
        r"""# 1. Rank all five shear-thinning models by AIC
candidates = ("power_law", "sisko", "cross", "carreau", "carreau_yasuda")
fits_ranked, table_str = fitting.compare_models(rate, tau, candidates)
print(table_str)

fit_by_name = {f.model: f for f in fits_ranked}
delta_aic_cy = abs(fit_by_name["carreau_yasuda"].aic - fit_by_name["carreau"].aic)
delta_aic_cross = fit_by_name["cross"].aic - fit_by_name["carreau"].aic
assert delta_aic_cy < 2.5          # Yasuda's 5th parameter brings no meaningful gain over Carreau (a=2)
assert delta_aic_cross > 15.0      # Cross transition knee is too broad for this Carreau fluid

# 2. Compare Log-Residual MLE vs Unweighted Linear-Stress OLS
p_ols, _ = optimize.curve_fit(
    models.carreau,
    rate,
    tau,
    p0=list(fit_car.params.values()),
    bounds=([0.0, 0.0, 0.0, 0.01], [np.inf, np.inf, np.inf, 1.5]),
    maxfev=20000,
)
rel_err_ols_low = float(np.max(np.abs(models.carreau(rate[rate < 0.1], *p_ols) / tau[rate < 0.1] - 1.0)))
rel_err_log_low = float(np.max(np.abs(fit_car.predict_stress(rate[rate < 0.1]) / tau[rate < 0.1] - 1.0)))
eta0_err_log = abs(fit_car.params["eta0"] - 35.0)
eta0_err_ols = abs(p_ols[0] - 35.0)
print(f"\nZero-shear viscosity eta0 (true = 35.00 Pa s): log-fit = {fit_car.params['eta0']:.2f} Pa s (|err|={eta0_err_log:.2f}) | linear-stress OLS = {p_ols[0]:.2f} Pa s (|err|={eta0_err_ols:.2f})")
print(f"Max relative error below 0.1 1/s             : log-fit = {100*rel_err_log_low:.1f}%    | linear-stress OLS = {100*rel_err_ols_low:.1f}%")
assert rel_err_log_low < 0.05 and rel_err_ols_low > 1.7 * rel_err_log_low
assert eta0_err_ols > 5.0 * eta0_err_log

# 3. High-rate power-law fit (10-1000 1/s) extrapolated to shelf-storage rate (0.01 1/s)
fit_pl_hi = fitting.fit_flow_curve(rate[rate >= 10.0], tau[rate >= 10.0], "power_law")
overpred_001 = float(fit_pl_hi.predict_viscosity(0.01) / fit_car.predict_viscosity(0.01))
print(f"High-rate power-law extrapolation at 0.01 1/s: {fit_pl_hi.predict_viscosity(0.01):.1f} Pa s vs Carreau {fit_car.predict_viscosity(0.01):.2f} Pa s ({overpred_001:.1f}x overestimate)")
assert overpred_001 > 4.4

# Figure 3.1: Multi-Model Flow-Curve Comparison & Log-Residual Diagnostics
r_dense = np.logspace(-2.3, 3.3, 300)
fig1, (ax1a, ax1b) = figure(1, 2, width=7.2, height=3.0)
ax1a.loglog(
    rate, eta_obs, "o", color=COLORS["ink"], mfc="white", mew=1.3,
    label="synthetic observations (Tier 2)"
)
for m_name, col, ls in (
    ("carreau", COLORS["cobalt"], "-"),
    ("cross", COLORS["cerulean"], "-."),
    ("power_law", COLORS["crimson"], "--"),
):
    ax1a.loglog(r_dense, fit_by_name[m_name].predict_viscosity(r_dense), ls, color=col, lw=1.6, label=m_name)
ax1a.set_ylim(1.0e-2, 4.5e2)
ax1a.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1a.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1a.legend(loc="lower left", fontsize=7.8)
panel_label(ax1a, "(a)")

ax1b.axhspan(-4.0, 4.0, color=COLORS["ice"], alpha=0.55, label=r"$\pm 2\sigma$ noise band ($\pm 4\%$)")
ax1b.semilogx(
    rate, 100.0 * fit_by_name["cross"].log_residuals,
    "s--", color=COLORS["cerulean"], mfc="white", mew=1.2, lw=1.0, label="Cross residuals"
)
ax1b.semilogx(
    rate, 100.0 * fit_car.log_residuals,
    "o", color=COLORS["cobalt"], mfc="white", mew=1.4, label="Carreau residuals"
)
ax1b.axhline(0.0, color=COLORS["muted"], ls=":", lw=1.0)
ax1b.set_ylim(-14.5, 19.5)
ax1b.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1b.set_ylabel(r"Log residual $100 \ln(\tau_{\mathrm{fit}} / \tau_{\mathrm{obs}})$ (%)")
ax1b.legend(loc="upper right", fontsize=7.6)
panel_label(ax1b, "(b)")

show_figure(fig1, "ch03_fig1_model_comparison")"""
    ),
    md(
        r"""
### How to Read Figure 3.1
- **Panel (a) — Constitutive candidate fits (Tier 2 synthetic recovery):** Open dark circles plot the synthetic observations (`xanthan_flow_curve.csv`, with $2\%$ lognormal noise). The global power-law fit (dashed crimson line) cuts straight through the plateau knee, whereas Carreau (solid cobalt curve) captures both the $\eta_0 \approx 35\ \mathrm{Pa\cdot s}$ plateau and high-rate thinning cleanly.
- **Panel (b) — Residual structure diagnoses model misspecification:** Plotting $100\ln(\tau_{\mathrm{fit}}/\tau_{\mathrm{obs}})$ magnifies subtle transition errors invisible on a six-decade log-log viscosity plot. Although the Cross model possesses a zero-shear plateau, its residuals (open cerulean squares) trace a systematic S-wave exceeding $\pm 12\%$ across the transition knee $(\Delta\mathrm{AIC} > 40)$, whereas Carreau residuals (open cobalt circles) scatter randomly inside the $\pm 4\%$ $(2\sigma)$ noise band.
"""
    ),
    code(
        r"""# Figure 3.2: Log-Residual vs Linear-Stress Weighting & Power-Law Extrapolation Hazard
fig2, (ax2a, ax2b) = figure(1, 2, width=7.2, height=3.0)
ax2a.semilogx(
    rate, 100.0 * (models.carreau(rate, *p_ols) / tau - 1.0),
    "s-", color=COLORS["crimson"], mfc="white", mew=1.3, lw=1.2, label="unweighted linear-stress OLS"
)
ax2a.semilogx(
    rate, 100.0 * (fit_car.predict_stress(rate) / tau - 1.0),
    "o-", color=COLORS["cobalt"], mfc="white", mew=1.3, lw=1.2, label="log-residual MLE (Eq. 3.5)"
)
ax2a.axhline(0.0, color=COLORS["muted"], ls=":", lw=1.0)
ax2a.set_ylim(-6.0, 8.2)
ax2a.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2a.set_ylabel(r"Relative prediction error (%)")
ax2a.legend(loc="lower right", fontsize=7.8)
panel_label(ax2a, "(a)")

r_extrap = np.logspace(-3, 3, 300)
ax2b.axvspan(1.0e-3, 1.0e-1, color=COLORS["peach"], alpha=0.55, label="sedimentation window")
ax2b.loglog(
    rate, eta_obs, "o", color=COLORS["ink"], mfc="white", mew=1.3,
    label="synthetic observations (Tier 2)"
)
ax2b.loglog(r_extrap, fit_car.predict_viscosity(r_extrap), "-", color=COLORS["cobalt"], lw=1.6, label="Carreau full fit")
ax2b.loglog(
    r_extrap, fit_pl_hi.predict_viscosity(r_extrap), "--", color=COLORS["crimson"], lw=1.6,
    label=r"power law ($\dot{\gamma} \geq 10\ \mathrm{s^{-1}}$)"
)
ax2b.set_ylim(1.8e-2, 2.5e3)
ax2b.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2b.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax2b.legend(loc="upper right", fontsize=7.4)
panel_label(ax2b, "(b)")

show_figure(fig2, "ch03_fig2_weighting_extrapolation")"""
    ),
    md(
        r"""
### How to Read Figure 3.2
- **Panel (a) — Regression weighting bias (Tier 2 inverse diagnostic):** Minimizing unweighted absolute stress error (`curve_fit` on $\tau$, open crimson squares) weights high-stress points most heavily, nearly doubling the low-rate prediction error below $0.1\ \mathrm{s^{-1}}$ — $6.6\%$ vs. $3.5\%$ — and pushing $\hat\eta_0 = 36.06\ \mathrm{Pa\cdot s}$ outside the $95\%$ confidence interval (a $9.6\times$ larger estimation error from the true $35.00\ \mathrm{Pa\cdot s}$ plateau than log-space MLE's $34.89\ \mathrm{Pa\cdot s}$ value). Minimizing logarithmic residuals (open cobalt circles) weights every shear-rate decade equally in fractional terms.
- **Panel (b) — Extrapolation hazard into the sedimentation window:** A power law fitted over $[10, 1000]\ \mathrm{s^{-1}}$ (dashed crimson line) matches pumping rates accurately, but diverges to $156\ \mathrm{Pa\cdot s}$ at $\dot\gamma = 10^{-2}\ \mathrm{s^{-1}}$ (about $4.5$-fold too high) and $878\ \mathrm{Pa\cdot s}$ at $\dot\gamma = 10^{-3}\ \mathrm{s^{-1}}$ (about $25$-fold too high), falsely predicting suppressed particle settling in a fluid whose true zero-shear viscosity caps out at $35\ \mathrm{Pa\cdot s}$.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Industrial Limiting Cases
- **Carreau-to-Yasuda transition breadth** via $a$ in Eq. (3.4): Monodisperse entangled polymer melts exhibit a sharp knee between $\eta_0$ and power-law thinning (around $a \approx 2$, standard Carreau), whereas broad-molecular-weight-distribution (polydisperse) polyolefins thin gradually over three to four decades (around $a \approx 0.4$-$0.8$, requiring Carreau–Yasuda or Cross).
- **Small-sample information criterion** $\mathrm{AICc}$: When a flow curve contains only $N = 8$-$12$ points (for example, discrete spindle speeds), standard $\mathrm{AIC}$ under-penalizes $4$- and $5$-parameter models; `FlowFit.aicc` adds the finite-sample penalty $2 k_{\mathrm{eff}}(k_{\mathrm{eff}} + 1) / (N - k_{\mathrm{eff}} - 1)$ with $k_{\mathrm{eff}} = p + 1$.

<details>
<summary><b>Self-Check Question 1:</b> You fit a Carreau model and obtain $\eta_{\infty} = 0.004 \pm 0.011\ \mathrm{Pa\cdot s}$ with $95\%$ CI $[-0.019, 0.027]\ \mathrm{Pa\cdot s}$. Should you refit with $\eta_{\infty}$ fixed to water's viscosity $(0.001\ \mathrm{Pa\cdot s})$ or quote $0.004\ \mathrm{Pa\cdot s}$ in your specification report?</summary>

Never quote $\eta_{\infty} = 0.004\ \mathrm{Pa\cdot s}$ as an experimentally determined property when its confidence interval includes zero and spans an order of magnitude above solvent viscosity. Either report that $\eta_{\infty}$ is unidentifiable below $\dot\gamma_{\mathrm{max}}$ (quoting only $\eta_0$, $\lambda$, and $n$ over the tested rate range) or fix $\eta_{\infty} = \eta_{\mathrm{solvent}}$ (equal to $0.001\ \mathrm{Pa\cdot s}$ for dilute aqueous hydrocolloids at $25^{\circ}\mathrm{C}$ temperature) based on independent physical knowledge.
</details>

<details>
<summary><b>Self-Check Question 2:</b> Why does fitting viscosity $\eta_i$ directly with ordinary least squares — running `curve_fit` on $\eta$ values — fail in the *opposite* direction from fitting stress $\tau_i$ with ordinary least squares?</summary>

Unweighted OLS on $\tau$ overweights the **highest** shear rates (where $\tau$ is largest) and ignores $\eta_0$. Conversely, unweighted OLS on $\eta$ overweights the **lowest** shear rates (where $\eta \approx 35\ \mathrm{Pa\cdot s}$ is $1000\times$ larger than $\eta(1000) \approx 0.032\ \mathrm{Pa\cdot s}$ value) and practically ignores the entire high-rate power-law slope $n$. Remarkably, on a logarithmic scale $\ln(\tau_{\mathrm{model}}/\tau_i) \equiv \ln(\eta_{\mathrm{model}}/\eta_i)$ identically (Eq. 3.5): log-space fitting is invariant to whether the data are supplied as stress or viscosity.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify]** **Stokes Pulp-Settling Audit & Self-Consistent Plateau Check:** Fruit-pulp particles of diameter $d = 0.30\ \mathrm{mm}$ and density excess $\Delta\rho = 50\ \mathrm{kg\cdot m^{-3}}$ settle under gravity $(g = 9.81\ \mathrm{m\cdot s^{-2}})$ in the $0.5\ \mathrm{wt\%}$ xanthan beverage. Using the Stokes creeping-flow drag law $v_s = \Delta\rho\ g\ d^2 / (18\eta)$, compare the settling speed in pure water $(\mu = 1.0\ \mathrm{mPa\cdot s})$ against the Carreau zero-shear plateau $\eta_0$ fitted from `xanthan_flow_curve.csv`. Verify self-consistently that both the particle Reynolds number $Re_p = \rho v_s d / \eta_0$ and the characteristic particle Weissenberg number $Wi_p = \lambda (v_s / d)$ satisfy $Re_p \ll 1$ and $Wi_p \ll 1$ so the particle genuinely experiences $\eta_0$.
2. **[Diagnose]** **OLS-on-Viscosity versus OLS-on-Stress versus Log-Space Invariance:** Fit the Carreau model (with $\eta_{\infty}$ free) to `xanthan_flow_curve.csv` three ways: (a) unweighted OLS on $\tau$, (b) unweighted OLS on $\eta$, and (c) log-space residuals via `fitting.fit_flow_curve` supplied first with `stress=tau` and second with `viscosity=eta_obs`. Quantify the bias in $\eta_0$ (for OLS on $\tau$ residuals) and in high-rate power-law index $n$ (for OLS on $\eta$ residuals), and verify numerical equivalence between log-space `stress=` and `viscosity=` calls.
3. **[Extend — Implement It Yourself]** **Parametric Bootstrap vs. Gauss–Newton Confidence Intervals** and $\mathrm{AICc}$: Write a function `bootstrap_carreau(rate, fit_obj, n_boot=250, seed=2026)` that generates synthetic lognormal resamples $\tau^{(b)} = \hat\tau\ \exp(\varepsilon^{(b)})$ with $\varepsilon^{(b)} \sim \mathcal{N}(0, \hat\sigma^2)$, refits the Carreau model to each replicate, and compares empirical bootstrap standard deviations of $(\eta_0, \lambda, n)$ against the linearized Gauss–Newton standard errors (`fit_obj.se`), alongside computing both $\mathrm{AIC}$ and finite-sample $\mathrm{AICc}$ by hand.
"""
    ),
]
