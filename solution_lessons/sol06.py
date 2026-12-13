"""Worked Solutions for Chapter 06: Thixotropy."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(6)
        + r"""

## Exercise 1 — Pipeline Shutdown & Restart Pressure Envelope (`Verify`)

**Engineering & Mathematical Strategy:**  
To translate a laboratory vane rest-probe test into a hydraulic pump specification for a $L = 200\ \mathrm{m}$, $D = 0.050\ \mathrm{m}$ cementitious grout transfer line, we proceed in three self-consistent steps:

1. **Rest-masked kinetic parameter calibration:** We fit the five-parameter Houska-Moore vector $(\tau_y, \eta_{\infty}, \Delta\eta, k_b, k_d)$ to `cement_paste_step_test.csv` by minimizing logarithmic stress residuals $\ln[\tau_{\mathrm{model}}(t_i) / \tau_{\mathrm{obs}}(t_i)]$ exclusively across active shearing points (`active = rate_cem > 0.0`), while starting from steady pre-shear equilibrium $\lambda(0) = \lambda_{\mathrm{eq}}(10\ \mathrm{s^{-1}})$ and integrating $\lambda(t)$ continuously across the $600 \le t < 900\ \mathrm{s}$ zero-rate rest interval.
2. **Quiescent gel recovery from high-rate circulation:** During steady circulation at wall shear rate $\dot\gamma_0 = 100\ \mathrm{s^{-1}}$, Eq. (6.3) establishes initial broken structure $\lambda_0 = k_b / (k_b + k_d \dot\gamma_0)$. Once pumps trip off [$\dot\gamma = 0$], Eq. (6.3) simplifies to pure Brownian rebuild:
   $$\lambda(t_{\mathrm{rest}}) = 1 - (1 - \lambda_0)\exp(-k_b t_{\mathrm{rest}}), \qquad \tau_{y,\mathrm{eff}}(t_{\mathrm{rest}}) = \lambda(t_{\mathrm{rest}})\tau_y$$
3. **Axial force balance & SI-to-bar unit discipline:** Applying static plug equilibrium Eq. (6.4) yields $\Delta P_{\mathrm{start}}(t_{\mathrm{rest}}) = 4 \tau_{y,\mathrm{eff}}(t_{\mathrm{rest}}) (L / D)$ in pascals [$\mathrm{Pa} = \mathrm{N/m^2}$], which we divide by $10^5\ \mathrm{Pa/bar}$ to report field pump gauge pressure in $\mathrm{bar}$. Because $1 - \exp(-k_b t_{\mathrm{rest}})$ is strictly increasing and bounded above by $1$, $\Delta P_{\mathrm{start}}(t_{\mathrm{rest}})$ must climb monotonically toward the saturated static gel ceiling $\Delta P_{\max} = 4 \tau_y L / D$.
"""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, thixotropy as th"]),
    code(
        r"""cem_df = pd.read_csv(datasets.path("cement_paste_step_test.csv"), comment="#")
t_cem = cem_df["time_s"].to_numpy()
rate_cem = cem_df["shear_rate_1_s"].to_numpy()
tau_cem = cem_df["shear_stress_Pa"].to_numpy()
active = rate_cem > 0.0


def pred_cem(p_vec: np.ndarray) -> np.ndarray:
    prm_i = th.Params(*p_vec)
    return th.simulate(prm_i, t_cem, rate_cem, lam0=th.equilibrium_structure(prm_i, rate_cem[0]))["stress"]


p_fit = optimize.least_squares(
    lambda p: np.log(pred_cem(p)[active] / tau_cem[active]),
    x0=[12.0, 0.3, 1.0, 0.03, 0.03],
    bounds=(1.0e-6, np.inf),
    x_scale="jac",
).x
prm_cem = th.Params(*p_fit)

D_pipe, L_pipe = 0.050, 200.0
lam0_circ = th.equilibrium_structure(prm_cem, 100.0)
t_rest_grid = np.linspace(0.0, 3600.0, 361)
lam_rest = 1.0 - (1.0 - lam0_circ) * np.exp(-prm_cem.k_build * t_rest_grid)
tau_start_grid = th.yield_stress(prm_cem, lam_rest)
dP_bar_grid = (4.0 * tau_start_grid * L_pipe / D_pipe) / 1.0e5
dP_bar_ceiling = (4.0 * prm_cem.tau_y * L_pipe / D_pipe) / 1.0e5

dP_10min = float(np.interp(600.0, t_rest_grid, dP_bar_grid))
dP_60min = float(np.interp(3600.0, t_rest_grid, dP_bar_grid))
print(f"Initial circulating structure at 100 1/s: lambda_0 = {lam0_circ:.4f}")
print(f"Restart pressure: 10 min rest = {dP_10min:.4f} bar, 60 min rest = {dP_60min:.4f} bar, ceiling = {dP_bar_ceiling:.4f} bar")

assert np.all(np.diff(dP_bar_grid) >= 0.0)
assert np.all(dP_bar_grid <= dP_bar_ceiling + 1.0e-12)
assert abs(dP_60min - dP_bar_ceiling) / dP_bar_ceiling < 1.0e-6
assert dP_10min > 0.99 * dP_bar_ceiling
"""
    ),
    md(
        r"""
### Engineering Interpretation — Exercise 1

- **Rapid saturation within six rebuild times:** With calibrated rebuild constant $k_b \approx 0.0100\ \mathrm{s^{-1}}$ [$\tau_{\mathrm{build}} = 1/k_b \approx 100\ \mathrm{s}$], a $10\ \mathrm{min}$ [$600\ \mathrm{s} \approx 6.0 \tau_{\mathrm{build}}$] outage already recovers $1 - \exp(-6.0) = 99.75\%$ of maximum physical flocculation, demanding $\Delta P_{\mathrm{start}}(10\ \mathrm{min}) = 3.99\ \mathrm{bar}$—virtually identical to the $60\ \mathrm{min}$ ceiling of $4.00\ \mathrm{bar}$.
- **Plant operating lesson:** For reversible colloidal thixotropy with $\tau_{\mathrm{build}} \sim 100\ \mathrm{s}$, sizing a positive-displacement grout pump with a $5\ \mathrm{bar}$ relief-valve margin safely covers any physical flocculation pause from ten minutes to several hours—*provided* chemical cement hydration has not yet entered its acceleratory setting stage, which must be prevented beyond $60$ to $90\ \mathrm{min}$ via set retarders or line flushing.

---

## Exercise 2 — Locating Maximum Hysteresis Loop Distortion (`Diagnose`)

**Engineering & Mathematical Strategy:**  
In Section 4.1 we observed qualitatively that triangular ramp hysteresis loop area $\Delta A(t_{\mathrm{ramp}})$ vanishes at both $t_{\mathrm{ramp}} \to 0$ and $t_{\mathrm{ramp}} \to \infty$. Because $t_{\mathrm{ramp}}$ spans multiple orders of magnitude between the peak-shear breakdown timescale $\tau_{\mathrm{break}}(\dot\gamma_{\max}) = 1 / (k_d \dot\gamma_{\max}) = 1 / (0.08 \times 200) = 0.0625\ \mathrm{s}$ and the quiescent rebuild timescale $\tau_{\mathrm{build}} = 1 / k_b = 50.0\ \mathrm{s}$, optimizing directly over linear $t_{\mathrm{ramp}}$ is poorly scaled. Parameterizing the objective in logarithmic ramp duration $u = \log_{10} t_{\mathrm{ramp}} \in [-2, +2]$ and minimizing $-\Delta A(10^u)$ via bounded Brent search (`scipy.optimize.minimize_scalar`) pinpoints the worst-case ramp duration $t_{\mathrm{ramp}}^{\ast}$ to four significant digits.
"""
    ),
    code(
        r"""p_paint = th.Params(tau_y=3.0, eta_inf=0.08, d_eta=0.40, k_build=0.02, k_break=0.08)
rate_top = 200.0
tau_break_top = 1.0 / (p_paint.k_break * rate_top)
tau_build_paint = 1.0 / p_paint.k_build

opt_ramp = optimize.minimize_scalar(
    lambda log_tr: -th.hysteresis_loop(p_paint, rate_max=rate_top, t_ramp=float(10.0 ** log_tr))["area"],
    bounds=(-2.0, 2.0),
    method="bounded",
    options={"xatol": 1e-4},
)
t_ramp_star = float(10.0 ** opt_ramp.x)
area_star = float(-opt_ramp.fun)

print(f"Optimal single-leg ramp time t_ramp* = {t_ramp_star:.3f} s -> max loop area = {area_star:.1f} Pa/s")
print(f"Dimensionless ratios: t_ramp* / tau_break(top) = {t_ramp_star / tau_break_top:.2f}, t_ramp* / tau_build = {t_ramp_star / tau_build_paint:.4f}")

assert tau_break_top < t_ramp_star < tau_build_paint
assert 2.0 < (t_ramp_star / tau_break_top) < 12.0
assert area_star > 190.0
"""
    ),
    md(
        r"""
### Engineering Interpretation — Exercise 2

- **Physical meaning of the worst-case timescale ratios:** Maximum loop area [$\Delta A^{\ast} = 3593.6\ \mathrm{Pa\cdot s^{-1}}$] occurs at $t_{\mathrm{ramp}}^{\ast} = 0.159\ \mathrm{s}$, where $t_{\mathrm{ramp}}^{\ast} / \tau_{\mathrm{break}}(\dot\gamma_{\max}) = 2.54$ and $t_{\mathrm{ramp}}^{\ast} / \tau_{\mathrm{build}} = 0.0032$. Why there? During an upward linear ramp $\dot\gamma(t) = \dot\gamma_{\max}(t / t_{\mathrm{ramp}})$, total accumulated strain is $\gamma_{\mathrm{leg}} = \frac{1}{2}\dot\gamma_{\max} t_{\mathrm{ramp}}$, so accumulated breakdown exponent is $k_d \gamma_{\mathrm{leg}} = \frac{1}{2} t_{\mathrm{ramp}} / \tau_{\mathrm{break}}(\dot\gamma_{\max}) = 1.27$. That duration keeps $\lambda(t)$ substantially intact across wide shear rates on the upward sweep [maximizing upward stress all the way past $100\ \mathrm{s^{-1}}$] before finally rupturing the network near $\dot\gamma_{\max}$, while remaining three hundred times too short [$0.0032 \tau_{\mathrm{build}}$] for Brownian recovery to occur on the downward sweep.

---

## Exercise 3 — Stiffness & Stability of Explicit vs. Implicit Euler on Step Breakdown (`Extend`)

**Engineering & Mathematical Strategy:**  
To see why general-purpose explicit ODE steppers fail on thixotropic breakdown schedules unless tiny step sizes are enforced, linearize Eq. (6.1) on a constant-rate interval with effective decay rate $k_{\mathrm{eff}} = k_b + k_d \lvert\dot\gamma\rvert$ and steady state $\lambda_{\mathrm{eq}} = k_b / k_{\mathrm{eff}}$. Writing the deviation $e_k \equiv \lambda_k - \lambda_{\mathrm{eq}}$, let us compare the one-step amplification factor $e_{k+1} = G e_k$ of explicit forward Euler against implicit backward Euler:

1. **Explicit forward Euler:**
   $$\lambda_{k+1} = \lambda_k + \Delta t\left[k_b(1 - \lambda_k) - k_d \lvert\dot\gamma_k\rvert\lambda_k\right] \implies e_{k+1} = (1 - k_{\mathrm{eff}}\Delta t) e_k$$
   - *Monotone positivity bound:* Preserving $G_{\mathrm{exp}} \ge 0$ [no sign-flipping undershoot into $\lambda < 0$] requires $\Delta t \le 1 / k_{\mathrm{eff}}$.
   - *Absolute stability bound:* Preventing divergent oscillation [$\lvert G_{\mathrm{exp}}\rvert < 1 \iff -1 < 1 - k_{\mathrm{eff}}\Delta t < 1$] requires
     $$\Delta t < \Delta t_{\mathrm{crit}} = \frac{2}{k_b + k_d \dot\gamma_{\max}}$$
   During the $\dot\gamma_{\max} = 100\ \mathrm{s^{-1}}$ stage of our calibrated cement paste [$k_b \approx 0.0101\ \mathrm{s^{-1}}$, $k_d \approx 0.0201$], $k_{\mathrm{eff}} \approx 2.02\ \mathrm{s^{-1}}$ yields $\Delta t_{\mathrm{crit}} \approx 0.99\ \mathrm{s}$. Thus $\Delta t = 0.25\ \mathrm{s}$ decays monotonically, $\Delta t = 0.95\ \mathrm{s}$ oscillates with slowly decaying amplitude [$\lvert G_{\mathrm{exp}}\rvert \approx 0.92 < 1$], and $\Delta t = 1.05\ \mathrm{s}$ [$\lvert G_{\mathrm{exp}}\rvert \approx 1.12 > 1$] or $5.0\ \mathrm{s}$ explodes exponentially during $200 \le t < 400\ \mathrm{s}$.

2. **Implicit backward Euler:** Evaluating the right-hand side at step $k+1$, $\lambda_{k+1} = \lambda_k + \Delta t [k_b(1 - \lambda_{k+1}) - k_d \lvert\dot\gamma_k\rvert \lambda_{k+1}]$, solves explicitly in scalar closed form without Newton iteration:
   $$\lambda_{k+1} = \frac{\lambda_k + \Delta t k_b}{1 + \Delta t(k_b + k_d \lvert\dot\gamma_k\rvert)} \implies e_{k+1} = \left(\frac{1}{1 + k_{\mathrm{eff}}\Delta t}\right) e_k$$
   Because $G_{\mathrm{imp}} = 1 / (1 + k_{\mathrm{eff}}\Delta t) \in (0, 1)$ for every $\Delta t > 0$, backward Euler is **L-stable and unconditionally bounded** inside $[0, 1]$, converging globally at first order $O(\Delta t)$ toward the exact piecewise-exponential trajectory of `th.simulate`.
"""
    ),
    code(
        r"""def step_rate_schedule(ts: np.ndarray) -> np.ndarray:
    return np.where(
        ts < 200.0,
        10.0,
        np.where(ts < 400.0, 100.0, np.where(ts < 600.0, 10.0, np.where(ts < 900.0, 0.0, 1.0))),
    )


def integrate_euler_schemes(prm: th.Params, dt: float, t_end: float = 1200.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_steps = int(round(t_end / dt))
    ts = np.linspace(0.0, n_steps * dt, n_steps + 1)
    rates = step_rate_schedule(ts)
    lam0 = th.equilibrium_structure(prm, 10.0)
    lam_exp = np.empty_like(ts)
    lam_imp = np.empty_like(ts)
    lam_exp[0] = lam_imp[0] = lam0
    for i in range(n_steps):
        r_i = abs(float(rates[i]))
        k_eff = prm.k_build + prm.k_break * r_i
        lam_exp[i + 1] = lam_exp[i] + dt * (prm.k_build * (1.0 - lam_exp[i]) - prm.k_break * r_i * lam_exp[i])
        lam_imp[i + 1] = (lam_imp[i] + dt * prm.k_build) / (1.0 + dt * k_eff)
    return ts, lam_exp, lam_imp


k_eff_100 = prm_cem.k_build + prm_cem.k_break * 100.0
dt_crit = 2.0 / k_eff_100
print(f"Analytical explicit-Euler stability limit at 100 1/s: dt_crit = {dt_crit:.4f} s")

err_imp = {}
err_exp = {}
trajectories = {}
for dt_val in (0.25, 0.95, 1.05, 5.0):
    ts_d, l_exp, l_imp = integrate_euler_schemes(prm_cem, dt_val)
    l_exact = th.simulate(prm_cem, ts_d, step_rate_schedule(ts_d), lam0=th.equilibrium_structure(prm_cem, 10.0))["structure"]
    err_exp[dt_val] = float(np.max(np.abs(l_exp - l_exact)))
    err_imp[dt_val] = float(np.max(np.abs(l_imp - l_exact)))
    trajectories[dt_val] = (ts_d, l_exp, l_imp, l_exact)
    print(f"dt = {dt_val:4.2f} s: max |explicit err| = {err_exp[dt_val]:.3e}, max |implicit err| = {err_imp[dt_val]:.3e}")
    assert np.all((l_imp >= 0.0) & (l_imp <= 1.0))

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

ax1.plot(t_rest_grid / 60.0, dP_bar_grid, "-", color=COLORS["cobalt"], lw=1.8, label=r"$\Delta P_{\mathrm{start}}(t_{\mathrm{rest}})$")
ax1.axhline(dP_bar_ceiling, color=COLORS["crimson"], ls="--", lw=1.2, label=f"ceiling $4\\tau_y L/D = {dP_bar_ceiling:.2f}$ bar")
ax1.plot([10.0, 60.0], [dP_10min, dP_60min], "o", mfc="none", mec=COLORS["ink"], mew=1.3, ms=5.5, label="10 min & 60 min checks")
ax1.set(
    xlabel=r"Shutdown duration $t_{\mathrm{rest}}$ (min)",
    ylabel=r"Static restart pressure $\Delta P_{\mathrm{start}}$ (bar)",
    xlim=(0.0, 62.0),
    ylim=(-0.15, 4.55),
)
ax1.legend(loc="lower right", fontsize=7.6)
panel_label(ax1, "(a)", "Pipeline static restart envelope")

ts_105, lexp_105, limp_105, lex_105 = trajectories[1.05]
win = (ts_105 >= 195.0) & (ts_105 <= 223.0)
ax2.plot(ts_105[win], lex_105[win], "-", color=COLORS["ink"], lw=1.7, label="exact exponential")
ax2.plot(ts_105[win], limp_105[win], "o--", mfc="none", color=COLORS["cobalt"], ms=3.8, label=r"implicit Euler ($\Delta t = 1.05$ s)")
ax2.plot(ts_105[win], lexp_105[win], "s:", mfc="none", color=COLORS["crimson"], ms=3.5, label=r"explicit Euler ($\Delta t = 1.05$ s)")
ax2.set(
    xlabel=r"Time $t$ (s) around $100\ \mathrm{s^{-1}}$ step",
    ylabel=r"Structure $\lambda(t)$ (-)",
    xlim=(195.0, 223.0),
    ylim=(-0.48, 0.62),
)
ax2.legend(loc="upper left", fontsize=7.2)
panel_label(ax2, "(b)", "Explicit vs. implicit Euler step")

show_figure(fig, "sol06_fig1")

assert dt_crit < 1.05 and dt_crit > 0.95
assert err_exp[1.05] > 10.0, "Explicit Euler must diverge above dt_crit"
assert err_imp[0.25] < err_imp[0.95] < err_imp[5.0] < 0.20
"""
    ),
    md(
        r"""
### Engineering Interpretation — Exercise 3

- **Sharp stability bifurcation across** $\Delta t_{\mathrm{crit}} = 0.997\ \mathrm{s}$: Stepping from $\Delta t = 0.95\ \mathrm{s}$ [just below $\Delta t_{\mathrm{crit}}$, bounded error $4.49\times 10^{-2}$] to $\Delta t = 1.05\ \mathrm{s}$ [just $5.3\%$ above $\Delta t_{\mathrm{crit}}$] amplifies explicit-Euler truncation error by *eight orders of magnitude* to $1.02\times 10^7$ by the end of the $200\ \mathrm{s}$ high-shear stage, and at $\Delta t = 5.0\ \mathrm{s}$ explicit Euler overflows past $7\times 10^{36}$. In contrast, implicit backward Euler stays rigorously inside $[0, 1]$ even at $\Delta t = 5.0\ \mathrm{s}$ [maximum discrepancy $0.0147$, shrinking to $0.0033$ at $\Delta t = 0.25\ \mathrm{s}$], and exact interval updating in `th.simulate` eliminates time-step truncation error altogether. Whenever coupling thixotropic kinetics into 2D/3D CFD solvers where local nozzle shear rates reach $10^4\ \mathrm{s^{-1}}$ [$\Delta t_{\mathrm{crit}} < 0.01\ \mathrm{s}$], always update $\lambda$ implicitly or exponentially per cell.

### How to Read the Solution Figure (`sol06_fig1`)

- **Panel (a) — Pipeline static restart envelope:** Static restart pressure $\Delta P_{\mathrm{start}}(t_{\mathrm{rest}})$ in $\mathrm{bar}$ rises exponentially from near zero [$0.02\ \mathrm{bar}$] at shutdown onset across the first $5$ to $8\ \mathrm{min}$ before flattening onto the dashed crimson horizontal ceiling $4\tau_y L/D = 4.00\ \mathrm{bar}$. Open black circles highlight the $10\ \mathrm{min}$ and $60\ \mathrm{min}$ checkpoints, confirming complete saturation of physical flocculation well before one hour.
- **Panel (b) — Explicit vs. implicit Euler step:** Zooming onto $195 \le t \le 223\ \mathrm{s}$ captures the exact instant [$t = 200\ \mathrm{s}$] where shear rate jumps from $10\ \mathrm{s^{-1}}$ [$\lambda \approx 0.048$] to $100\ \mathrm{s^{-1}}$ [$\lambda_{\mathrm{eq}} \approx 0.005$]. The solid black exact exponential curve and dashed cobalt implicit-Euler markers decay smoothly and positively onto $\lambda_{\mathrm{eq}} \approx 0.005$ within two steps. Meanwhile, the dotted crimson explicit-Euler trajectory overshoots below $\lambda = 0$ on its very first step past $t = 200\ \mathrm{s}$ and flip-flops with growing unphysical negative and positive excursions at every subsequent $1.05\ \mathrm{s}$ step.
"""
    ),
]
