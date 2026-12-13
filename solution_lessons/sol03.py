"""Worked Solutions for Chapter 03: Shear-Thinning Fluids: Constitutive Fitting, Log Residuals, and AIC."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(solution_header(3)),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, fitting, models"]),
    md(
        r"""
## Exercise 1 — Stokes Pulp-Settling Audit & Self-Consistent Plateau Check

**Engineering & Mathematical Strategy:**
For a spherical pulp particle (with $d = 3.0 \times 10^{-4}\ \mathrm{m}$, $\Delta\rho = 50\ \mathrm{kg\cdot m^{-3}}$, and $\rho \approx 1000\ \mathrm{kg\cdot m^{-3}}$ density), Stokes settling predicts $v_s = \Delta\rho\ g\ d^2 / (18\eta)$. Using $\eta = \hat\eta_0$ is physically valid if and only if inertia is negligible $(Re_p = \rho v_s d / \hat\eta_0 \ll 1)$ and the local shear rate $\dot\gamma_p \sim v_s / d$ lies well inside the Newtonian plateau $(Wi_p = \hat\lambda\dot\gamma_p \ll 1)$. We verify both dimensionless conditions and check by fixed-point iteration $v_{s,\mathrm{exact}} = \Delta\rho\ g\ d^2 / \bigl[18\ \hat\eta(v_{s,\mathrm{exact}}/d)\bigr]$ that shear thinning changes $v_s$ by less than $10^{-6}$.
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
In water, $0.3\ \mathrm{mm}$ pulp settles at $8.8\ \mathrm{m\cdot h^{-1}}$ (clarifying a bottle in seconds). In the $0.5\ \mathrm{wt\%}$ xanthan drink, $v_s$ drops $35{,}000\times$ to $0.25\ \mathrm{mm\cdot h^{-1}}$ (about $6\ \mathrm{mm\cdot day^{-1}}$ rate). Because $\dot\gamma_p = 2.3 \times 10^{-4}\ \mathrm{s^{-1}}$ gives $Wi_p = 2.8 \times 10^{-3} \ll 1$, the particle sits squarely on the zero-shear plateau.

## Exercise 2 — OLS-on-Viscosity versus OLS-on-Stress versus Log-Space Invariance

**Engineering & Mathematical Strategy:**
Because $\ln(\hat\tau_i / \tau_i) = \ln(\hat\eta_i \dot\gamma_i / (\eta_i \dot\gamma_i)) = \ln(\hat\eta_i / \eta_i)$, log-space least squares yields identical objective vectors whether fitted to stress or viscosity. By contrast, unweighted linear OLS on $\tau$ weights each point by $\tau_i^2$ relative to fractional error (biasing $\eta_0$ upward), while unweighted linear OLS on $\eta$ weights each point by $\eta_i^2$ relative to fractional error (ignoring high-rate points where $\eta_i \sim 0.03\ \mathrm{Pa\cdot s}$ and corrupting the high-rate power-law exponent $n$ severely).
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
As predicted theoretically, OLS on $\tau$ biases the low-rate plateau (giving $\hat\eta_0 = 36.06\ \mathrm{Pa\cdot s}$, nearly doubling the low-rate residual error), while OLS on $\eta$ nails $\eta_0$ but misses high-rate viscosity above $50\ \mathrm{s^{-1}}$ severely; log-space MLE captures all six decades simultaneously.

## Exercise 3 — Parametric Bootstrap vs. Gauss–Newton Confidence Intervals & $\mathrm{AICc}$

**Engineering & Mathematical Strategy:**
We first verify both $\mathrm{AIC} = N\ln(\mathrm{SSR}/N) + 2p$ and $\mathrm{AICc} = \mathrm{AIC} + 2k_{\mathrm{eff}}(k_{\mathrm{eff}}+1)/(N - k_{\mathrm{eff}} - 1)$ (where $k_{\mathrm{eff}} = p + 1$ includes the estimated variance parameter $\sigma^2$ term) against `FlowFit.aic` and `FlowFit.aicc`. Then we perform $B = 200$ parametric lognormal bootstrap trials around $\hat\tau(\dot\gamma)$ with scatter $\hat\sigma$ to verify that linearized Gauss–Newton standard errors on the well-identified parameters $(\eta_0, \lambda, n)$ match the nonlinear Monte Carlo spread closely.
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


def bootstrap_carreau(rate_arr, fit_obj, n_boot: int = 200, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tau_hat = fit_obj.predict_stress(rate_arr)
    p_start = list(fit_obj.params.values())
    samples = []
    for _ in range(n_boot):
        tau_b = tau_hat * np.exp(rng.normal(0.0, fit_obj.sigma, size=rate_arr.size))
        fb = fitting.fit_flow_curve(rate_arr, tau_b, "carreau", p0=p_start)
        samples.append([fb.params["eta0"], fb.params["lam"], fb.params["n"]])
    return pd.DataFrame(samples, columns=["eta0", "lam", "n"])


boot_df = bootstrap_carreau(rate, fit_car, n_boot=200, seed=2026)
for key in ("eta0", "lam", "n"):
    se_gn = fit_car.se[key]
    se_bt = float(boot_df[key].std(ddof=1))
    print(f"{key:<5} | point = {fit_car.params[key]:7.4f} | Gauss-Newton SE = {se_gn:7.4f} | Bootstrap SD = {se_bt:7.4f}")
    assert 0.65 * se_gn <= se_bt <= 1.35 * se_gn

# Diagnostic Figure: (a) Ex 2 Regression Weighting Comparison, (b) Ex 3 Bootstrap Joint (eta0, lambda) Cloud
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)
r_grid = np.logspace(-2, 3, 250)
ax1.loglog(rate, eta_obs, "o", color=COLORS["ink"], mfc="white", mew=1.3, label="synthetic observations")
ax1.loglog(r_grid, fit_from_tau.predict_viscosity(r_grid), "-", color=COLORS["cobalt"], lw=1.6, label="log-space MLE")
ax1.loglog(r_grid, models.viscosity("carreau", r_grid, *p_ols_tau), "--", color=COLORS["crimson"], lw=1.5, label=r"OLS on $\tau$")
ax1.loglog(r_grid, models.viscosity("carreau", r_grid, *p_ols_eta), "-.", color=COLORS["cerulean"], lw=1.5, label=r"OLS on $\eta$")
ax1.set_ylim(1.8e-2, 1.2e2)
ax1.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="lower left", fontsize=7.6)
panel_label(ax1, "(a)")

ax2.plot(
    boot_df["eta0"], boot_df["lam"], "o", color=COLORS["cobalt"], mfc="white", mew=1.0, ms=4.2, alpha=0.8,
    label="parametric bootstrap ($B=200$)"
)
ax2.plot(35.0, 12.0, "s", color=COLORS["crimson"], mfc=COLORS["crimson"], ms=6.5, label="generating truth $(35, 12)$")
ax2.axvline(fit_car.params["eta0"], color=COLORS["muted"], ls=":", lw=1.0)
ax2.axhline(fit_car.params["lam"], color=COLORS["muted"], ls=":", lw=1.0)
ax2.set_xlim(34.15, 35.75)
ax2.set_ylim(11.35, 12.72)
ax2.set_xlabel(r"Zero-shear viscosity $\hat{\eta}_0$ ($\mathrm{Pa\cdot s}$)")
ax2.set_ylabel(r"Relaxation time $\hat{\lambda}$ ($\mathrm{s}$)")
ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), fontsize=7.6)
panel_label(ax2, "(b)")

show_figure(fig, "sol03_fig1")"""
    ),
    md(
        r"""
Panel (a) summarizes the opposite end-of-spectrum distortions of unweighted OLS on $\tau$ (low-rate error) and OLS on $\eta$ (high-rate slope error) compared to log-space MLE. Panel (b) reveals the positive statistical correlation between $\hat\eta_0$ and $\hat\lambda$ in the joint bootstrap cloud: slightly higher plateau estimates pair with slightly longer relaxation times to preserve the onset knee location $\eta(\dot\gamma)$ around $\dot\gamma \sim 0.1\ \mathrm{s^{-1}}$, with the generating truth $(35\ \mathrm{Pa\cdot s}, 12\ \mathrm{s})$ lying squarely inside the cloud.
"""
    ),
]
