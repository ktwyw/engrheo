"""Worked Solutions for Chapter 03: Shear-Thinning Fluids: Constitutive Fitting, Log Residuals, and AIC."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(solution_header(3)),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, fitting, models"]),
    md(
        r"""
## Exercise 1 — [Verify] Stokes Pulp-Settling Audit & Self-Consistent Plateau Check

### Engineering & Mathematical Strategy
Balancing net gravitational buoyancy force $F_g = \frac{\pi}{6} d^3 \Delta\rho\ g$ against creeping-flow Stokes drag $F_d = 3\pi \eta d v_s$ on an isolated spherical fruit-pulp particle — with $d = 0.30\ \mathrm{mm} = 3.0 \times 10^{-4}\ \mathrm{m}$, density excess $\Delta\rho = 50.0\ \mathrm{kg\cdot m^{-3}}$, liquid density $\rho_f = 1000\ \mathrm{kg\cdot m^{-3}}$, $g = 9.81\ \mathrm{m\cdot s^{-2}}$ — yields the classical terminal settling velocity:

$$v_s = \frac{\Delta\rho\ g\ d^2}{18\eta}$$

However, substituting the zero-shear viscosity $\eta = \hat\eta_0$ from a Carreau flow-curve regression is physically valid *if and only if* two dimensionless self-consistency checks pass simultaneously once $v_s$ is computed:
1. **Creeping-flow inertia check:** Particle Reynolds number $Re_p = \rho_f v_s d / \hat\eta_0$ must satisfy $Re_p \ll 1$ — specifically $Re_p < 0.1$ so Oseen inertial drag corrections remain under $2\%$. Note that in pure water $(\mu = 1.0 \times 10^{-3}\ \mathrm{Pa\cdot s})$, $v_s$ is thousands of times faster, where $Re_p$ approaches $O(1)$ and inertial drag begins to matter.
2. **Zero-shear plateau check:** As the particle settles at $v_s$, it shears the surrounding fluid at characteristic shear rate $\dot\gamma_p \sim v_s / d$. For the surrounding xanthan network to present its unthinned plateau viscosity $\hat\eta_0$, the particle Weissenberg number must satisfy $Wi_p = \hat{\lambda}\dot\gamma_p = \hat{\lambda} v_s / d \ll 1$, so that $[1 + Wi_p^2]^{(\hat{n}-1)/2} \approx 1 - \frac{1-\hat{n}}{2} Wi_p^2$ differs negligibly from unity.
"""
    ),
    code(
        r"""df = pd.read_csv(datasets.path("xanthan_flow_curve.csv"), comment="#")
rate = df["shear_rate_1_s"].to_numpy()
tau = df["shear_stress_Pa"].to_numpy()
eta_obs = tau / rate

fit_car = fitting.fit_flow_curve(rate, tau, "carreau")
d_p, drho, rho_f, g_acc = 0.30e-3, 50.0, 1000.0, 9.81

v_water = drho * g_acc * d_p**2 / (18.0 * 1.0e-3)
eta0_hat, lam_hat = fit_car.params["eta0"], fit_car.params["lam"]
v_xanthan = drho * g_acc * d_p**2 / (18.0 * eta0_hat)

gdot_p = v_xanthan / d_p
Re_p = rho_f * v_xanthan * d_p / eta0_hat
Wi_p = lam_hat * gdot_p

# Self-consistent Carreau viscosity at particle shear rate gdot_p
eta_at_p = float(fit_car.predict_viscosity(gdot_p))
plateau_shift = abs(eta_at_p - eta0_hat) / eta0_hat

print(f"Water settling speed   : {v_water:.3e} m/s ({v_water*3600*1e3:.0f} mm/h)")
print(f"Xanthan settling speed : {v_xanthan:.3e} m/s ({v_xanthan*3600*1e3:.3f} mm/h, {v_water/v_xanthan:.0f}x slower)")
print(f"Particle shear rate    : v_s / d = {gdot_p:.3e} 1/s (onset 1/lambda = {1.0/lam_hat:.3f} 1/s)")
print(f"Dimensionless checks   : Re_p = {Re_p:.3e} << 1, Wi_p = {Wi_p:.3e} << 1, |eta(gdot_p)-eta0|/eta0 = {plateau_shift:.2e}")

assert Re_p < 1.0e-7 and Wi_p < 5.0e-3
assert plateau_shift < 1.0e-4"""
    ),
    md(
        r"""
### Engineering Interpretation
Look at the practical shelf-life implications of these numbers:
- In unthickened water, Stokes velocity is $2.45\ \mathrm{mm\cdot s^{-1}}$ — with $8.83\ \mathrm{m\cdot h^{-1}}$, $Re_p \approx 0.74$ — so pulp settles to the bottom of a $200\ \mathrm{mm}$ beverage bottle in less than two minutes.
- Adding $0.5\ \mathrm{wt\%}$ xanthan gum $(\hat\eta_0 = 34.89\ \mathrm{Pa\cdot s})$ slows settling nearly $35{,}000$**-fold** to $7.03 \times 10^{-8}\ \mathrm{m\cdot s^{-1}} = 0.253\ \mathrm{mm\cdot h^{-1}} \approx 6.1\ \mathrm{mm\cdot day^{-1}}$. Both $Re_p = 6.0 \times 10^{-10} \ll 1$ and $Wi_p = 2.80 \times 10^{-3} \ll 1$ hold by huge margins [shear thinning reduces $\eta(\dot\gamma_p)$ by less than $3 \times 10^{-6}$ relative to $\hat\eta_0$].
- Equally important for formulation design: $6.1\ \mathrm{mm\cdot day^{-1}}$ still amounts to $18\ \mathrm{cm}$ of sedimentation over a $30$-day retail shelf life, explaining why multi-month *complete* suspension arrest of $300\ \mathrm{\mu m}$ particles requires a true viscoplastic yield stress $\tau_y \gtrsim \frac{1}{6}\Delta\rho\ g\ d \approx 0.025\ \mathrm{Pa}$ (Chapter 04) rather than a finite Carreau plateau $\eta_0$ alone.

---

## Exercise 2 — [Diagnose] OLS-on-Viscosity versus OLS-on-Stress versus Log-Space Invariance

### Engineering & Mathematical Strategy
Let $\delta_i(\boldsymbol{\theta}) = [\tau_{\mathrm{model}}(\dot\gamma_i; \boldsymbol{\theta}) - \tau_i] / \tau_i = [\eta_{\mathrm{model}}(\dot\gamma_i; \boldsymbol{\theta}) - \eta_i] / \eta_i$ denote the relative model discrepancy at shear rate $\dot\gamma_i$. Comparing the three objective functions reveals their implicit weighting matrices across decades:
1. **Unweighted OLS on stress:** $\Phi_{\tau}(\boldsymbol{\theta}) = \sum_{i=1}^N (\tau_{\mathrm{model},i} - \tau_i)^2 = \sum_{i=1}^N \tau_i^2 \delta_i^2$ weights fractional errors by $\tau_i^2$, giving $\sim 10^4$ times more leverage to $\dot\gamma = 1000\ \mathrm{s^{-1}}$ than to $\dot\gamma = 0.01\ \mathrm{s^{-1}}$.
2. **Unweighted OLS on viscosity:** $\Phi_{\eta}(\boldsymbol{\theta}) = \sum_{i=1}^N (\eta_{\mathrm{model},i} - \eta_i)^2 = \sum_{i=1}^N \eta_i^2 \delta_i^2$ weights fractional errors by $\eta_i^2$, giving $\sim 10^6$ times more leverage to $\dot\gamma = 0.01\ \mathrm{s^{-1}}$ than to $\dot\gamma = 1000\ \mathrm{s^{-1}}$.
3. **Log-residual MLE:** $\Phi_{\ln}(\boldsymbol{\theta}) = \sum_{i=1}^N [\ln(\tau_{\mathrm{model},i}/\tau_i)]^2 \equiv \sum_{i=1}^N [\ln(\eta_{\mathrm{model},i}/\eta_i)]^2 \approx \sum_{i=1}^N \delta_i^2$ weights every decade uniformly and is algebraically invariant to whether `stress=` or `viscosity=` is passed to `fitting.fit_flow_curve`.
"""
    ),
    code(
        r"""fit_from_tau = fitting.fit_flow_curve(rate, stress=tau, model="carreau")
fit_from_eta = fitting.fit_flow_curve(rate, viscosity=eta_obs, model="carreau")

# Machine-precision equivalence between stress= and viscosity= in log space
for k in fit_from_tau.params:
    assert np.isclose(fit_from_tau.params[k], fit_from_eta.params[k], rtol=1e-6, atol=1e-9)

p_init = list(fit_from_tau.params.values())
bounds_car = ([0.0, 0.0, 0.0, 0.01], [np.inf, np.inf, np.inf, 1.5])
p_ols_tau, _ = optimize.curve_fit(models.carreau, rate, tau, p0=p_init, bounds=bounds_car, maxfev=20000)
p_ols_eta, _ = optimize.curve_fit(
    lambda r, e0, einf, lam, n: models.viscosity("carreau", r, e0, einf, lam, n),
    rate,
    eta_obs,
    p0=p_init,
    bounds=bounds_car,
    maxfev=20000,
)

hi_err_log = float(np.max(np.abs(fit_from_tau.predict_viscosity(rate[rate > 50]) / eta_obs[rate > 50] - 1.0)))
hi_err_ols_eta = float(np.max(np.abs(models.viscosity("carreau", rate[rate > 50], *p_ols_eta) / eta_obs[rate > 50] - 1.0)))
lo_err_log = float(np.max(np.abs(fit_from_tau.predict_viscosity(rate[rate < 0.05]) / eta_obs[rate < 0.05] - 1.0)))
lo_err_ols_tau = float(np.max(np.abs(models.viscosity("carreau", rate[rate < 0.05], *p_ols_tau) / eta_obs[rate < 0.05] - 1.0)))

print(f"True generating parameters  : eta0 = 35.00 Pa s | lambda = 12.00 s | n = 0.250")
print(f"Log-space MLE (tau or eta)  : eta0 = {fit_from_tau.params['eta0']:5.2f} Pa s | lambda = {fit_from_tau.params['lam']:5.2f} s | n = {fit_from_tau.params['n']:.3f}")
print(f"Unweighted OLS on stress    : eta0 = {p_ols_tau[0]:5.2f} Pa s | lambda = {p_ols_tau[2]:5.2f} s | n = {p_ols_tau[3]:.3f} (low-rate err {100*lo_err_ols_tau:.1f}%)")
print(f"Unweighted OLS on viscosity : eta0 = {p_ols_eta[0]:5.2f} Pa s | lambda = {p_ols_eta[2]:5.2f} s | n = {p_ols_eta[3]:.3f} (high-rate err {100*hi_err_ols_eta:.1f}%)")

assert hi_err_ols_eta > 3.0 * hi_err_log
assert lo_err_ols_tau > 1.7 * lo_err_log"""
    ),
    md(
        r"""
### Engineering Interpretation
The empirical fit numbers validate the theoretical $\tau_i^2$ versus $\eta_i^2$ weighting analysis sharply:
- Passing `stress=tau` versus `viscosity=eta_obs` to `fitting.fit_flow_curve` returns identical parameters to seven significant digits — with $\hat\eta_0 = 34.89\ \mathrm{Pa\cdot s}$, $\hat{\lambda} = 11.97\ \mathrm{s}$, $\hat{n} = 0.246$ — bounding maximum relative error under $3.5\%$ at both ends of the five-decade spectrum. This exact invariance means an industrial modeling pipeline never needs separate "stress-fitting" and "viscosity-fitting" code branches once residuals are formulated in logarithmic space.
- Unweighted OLS on $\tau$ inflates $\hat\eta_0$ to $36.06\ \mathrm{Pa\cdot s}$ — doubling low-rate error to $6.6\%$ — while simultaneously pulling $\hat{\lambda}$ upward to compensate across the knee. If the sweep extended up to $10^4\ \mathrm{s^{-1}}$ $(\tau \sim 60\ \mathrm{Pa})$, unweighted stress OLS would lose control of $\eta_0$ almost completely.
- Unweighted OLS on $\eta$ fits $\hat\eta_0 = 34.93\ \mathrm{Pa\cdot s}$ accurately at $0.01\ \mathrm{s^{-1}}$ because errors at $35\ \mathrm{Pa\cdot s}$ dominate $\Phi_{\eta}$, but misses high-rate thinning severely — biasing $\hat{n}$ upward and inflating high-rate viscosity errors above $50\ \mathrm{s^{-1}}$ past $20\%$ to $30\%$. Sizing a sanitary transfer pump or plate heat exchanger from an unweighted-$\eta$ regression would overpredict high-shear viscous friction by nearly a third.

---

## Exercise 3 — [Extend] Parametric Bootstrap vs. Gauss–Newton Confidence Intervals & $\mathrm{AICc}$

### Engineering & Mathematical Strategy
First, we verify the exact closed-form definitions of $\mathrm{AIC}$ and finite-sample $\mathrm{AICc}$ — Eq. 3.7, with $k_{\mathrm{eff}} = p + 1$ total estimated statistical parameters including $\hat{\sigma}^2$ — against `FlowFit.aic` and `FlowFit.aicc`.

Second, because Carreau is nonlinear in $(\lambda, n)$, the Gauss–Newton covariance matrix $\boldsymbol{\Sigma} = s^2 (\mathbf{J}^{\mathsf{T}}\mathbf{J})^{-1}$ is an asymptotic tangent-plane approximation. To audit whether tangent-plane standard errors are trustworthy at finite sample size $N = 31$ and $2\%$ noise, we run a **parametric lognormal bootstrap** (with $B = 250$ Monte Carlo replicates, seeded deterministically at `seed=2026`):
1. At each replicate $b = 1, \dots, B$, synthesize a new noisy stress vector $\tau_i^{(b)} = \hat{\tau}(\dot\gamma_i)\exp(\varepsilon_i^{(b)})$ with $\varepsilon_i^{(b)} \sim \mathcal{N}(0, \hat{\sigma}^2)$ drawn around the fitted Carreau curve $\hat{\tau}$ using $\hat{\sigma}$ from `fit_car.sigma`.
2. Refit the bounded Carreau model to $(\dot\gamma, \tau^{(b)})$ and store $(\hat\eta_0^{(b)}, \hat{\lambda}^{(b)}, \hat{n}^{(b)})$.
3. Compare the empirical bootstrap standard deviations $SD_{\mathrm{boot}}$ against the linearized Gauss–Newton standard errors $SE_{\mathrm{GN}}$ and inspect the joint $(\hat\eta_0^{(b)}, \hat{\lambda}^{(b)})$ scatter cloud for parameter collinearity.
"""
    ),
    code(
        r"""for m_name in ("carreau", "power_law"):
    f_m = fitting.fit_flow_curve(rate, tau, m_name)
    N_m, p_m = f_m.n, len(f_m.params)
    ssr_m = float(np.sum(f_m.log_residuals**2))
    aic_m = N_m * np.log(ssr_m / N_m) + 2.0 * p_m
    k_eff = p_m + 1
    aicc_m = aic_m + (2.0 * k_eff * (k_eff + 1)) / (N_m - k_eff - 1)
    assert np.isclose(aic_m, f_m.aic, rtol=1e-12)
    assert np.isclose(aicc_m, f_m.aicc, rtol=1e-12)


def bootstrap_carreau(rate_arr, fit_obj, n_boot: int = 250, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tau_hat = fit_obj.predict_stress(rate_arr)
    p_start = list(fit_obj.params.values())
    samples = []
    for _ in range(n_boot):
        tau_b = tau_hat * np.exp(rng.normal(0.0, fit_obj.sigma, size=rate_arr.size))
        fb = fitting.fit_flow_curve(rate_arr, tau_b, "carreau", p0=p_start)
        samples.append([fb.params["eta0"], fb.params["lam"], fb.params["n"]])
    return pd.DataFrame(samples, columns=["eta0", "lam", "n"])


boot_df = bootstrap_carreau(rate, fit_car, n_boot=250, seed=2026)
for key in ("eta0", "lam", "n"):
    se_gn = fit_car.se[key]
    se_bt = float(boot_df[key].std(ddof=1))
    print(f"{key:<5} | point = {fit_car.params[key]:7.4f} | Gauss-Newton SE = {se_gn:7.4f} | Bootstrap SD = {se_bt:7.4f}")
    assert 0.65 * se_gn <= se_bt <= 1.35 * se_gn

# Diagnostic Figure: (a) Ex 2 Regression Weighting Comparison, (b) Ex 3 Bootstrap Joint (eta0, lambda) Cloud
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
r_grid = np.logspace(-2, 3, 250)
ax1.loglog(rate, eta_obs, "o", color=COLORS["ink"], mfc="white", mew=1.3, label="Synthetic observations")
ax1.loglog(r_grid, fit_from_tau.predict_viscosity(r_grid), "-", color=COLORS["cobalt"], lw=1.6, label="Log-space MLE")
ax1.loglog(r_grid, models.viscosity("carreau", r_grid, *p_ols_tau), "--", color=COLORS["crimson"], lw=1.5, label=r"OLS on $\tau$")
ax1.loglog(r_grid, models.viscosity("carreau", r_grid, *p_ols_eta), "-.", color=COLORS["cerulean"], lw=1.5, label=r"OLS on $\eta$")
ax1.set_ylim(1.8e-2, 1.4e2)
ax1.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="lower left", fontsize=7.6)
panel_label(ax1, "(a)", "Regression weighting distortion")

ax2.plot(
    boot_df["eta0"], boot_df["lam"], "o", color=COLORS["cobalt"], mfc="white", mew=1.0, ms=4.2, alpha=0.82,
    label="Bootstrap ($B = 250$)"
)
ax2.plot(35.0, 12.0, "s", color=COLORS["crimson"], mfc=COLORS["crimson"], ms=6.2, label="Truth $(35.0, 12.0)$")
ax2.axvline(fit_car.params["eta0"], color=COLORS["muted"], ls=":", lw=1.0)
ax2.axhline(fit_car.params["lam"], color=COLORS["muted"], ls=":", lw=1.0)
ax2.set_xlim(34.05, 35.85)
ax2.set_ylim(11.20, 12.85)
ax2.set_xlabel(r"Zero-shear viscosity $\hat{\eta}_0$ ($\mathrm{Pa\cdot s}$)")
ax2.set_ylabel(r"Relaxation time $\hat{\lambda}$ ($\mathrm{s}$)")
ax2.legend(loc="lower right", fontsize=7.4)
panel_label(ax2, "(b)", "Bootstrap parameter correlation")

show_figure(fig, "sol03_fig1")"""
    ),
    md(
        r"""
### Engineering Interpretation & How to Read the Solution Figure
- **AIC vs.** $\mathrm{AICc}$ **Penalty Verification:** Our manual calculation reproduces `FlowFit.aic` and `FlowFit.aicc` to $10^{-12}$. Notice that at $N = 31$ with $p = 4$ $(k_{\mathrm{eff}} = 5)$, the finite-sample correction adds $2(5)(6)/(31 - 5 - 1) = +2.40$ points on top of $2p = 8.0$, whereas for the two-parameter power law — with $p = 2$, $k_{\mathrm{eff}} = 3$ — it adds only $2(3)(4)/(31 - 3 - 1) = +0.89$ points. Whenever $N$ drops toward $10$ points (typical of step-equilibrated rotational sweeps on slow polymer melts), $\mathrm{AICc}$ prevents four- and five-parameter models from spuriously outranking two- and three-parameter models.
- **Gauss–Newton vs. Monte Carlo Bootstrap Agreement:** Across all three well-identified parameters $(\eta_0, \lambda, n)$, the empirical bootstrap standard deviations match the linearized Gauss–Newton standard errors within $3\%$ to $10\%$, confirming that Jacobian covariance intervals (`fit_car.conf_int()`) are reliable whenever the sweep brackets both the plateau knee and the power-law slope. By contrast, whenever a dataset stops *above* $1/\lambda$ (as in the high-rate capillary melt sweep of Solution 02), bootstrap clouds bend into curved ridges along $\eta_0 \lambda^{n-1} = \text{const}$ where nonlinear bootstrap percentiles outperform symmetric Gauss–Newton intervals.
- **Panel (a) — Regression weighting distortion (Exercise 2):** While `Log-space MLE` (solid cobalt) tracks the data across all five decades, `OLS on` $\eta$ (dash-dotted cerulean) bends upward away from the high-rate points above $\dot\gamma > 100\ \mathrm{s^{-1}}$ because errors at $\eta \sim 0.03\ \mathrm{Pa\cdot s}$ carry negligible weight compared to $\eta_0 \sim 35\ \mathrm{Pa\cdot s}$.
- **Panel (b) — Bootstrap parameter correlation (Exercise 3):** The tilted elliptical cloud of $B = 250$ bootstrap replicates (open cobalt circles, centered on the dotted MLE crosshairs with a solid crimson square marking the exact generating truth [$35.0\ \mathrm{Pa\cdot s}$, $12.0\ \mathrm{s}$] on the plane) exhibits clear **positive statistical correlation** between $\hat\eta_0$ and $\hat{\lambda}$. Physically, in the power-law regime $\eta(\dot\gamma) \approx \eta_0 (\lambda\dot\gamma)^{n-1}$: if random low-rate noise nudges $\hat\eta_0$ slightly higher, the optimizer increases $\hat{\lambda}$ in tandem so that $\hat\eta_0 \hat{\lambda}^{n-1}$ continues to pass squarely through the mid- and high-rate data points.
"""
    ),
]
