"""Chapter 10: Nonlinear Viscoelasticity — Start-Up Overshoot, Normal Stresses, and Giesekus/PTT."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(10)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Linear viscoelasticity from Chapters 07 to 09 governs small perturbations around equilibrium where polymer coils remain nearly isotropic. Industrial processing flows violate that small-strain assumption within milliseconds: inside an extruder screw channel, coating slot die, or agitated polymerization vessel, total strains reach hundreds of units while the Weissenberg number $\mathrm{Wi} = \lambda \dot\gamma$ exceeds unity. Under fast deformation, polymer liquids exhibit three hallmark phenomena absent from every linear Maxwell model: **shear thinning** of the steady viscosity $\eta(\dot\gamma)$, **transient stress overshoot** during start-up of shear before chain disentanglement or alignment settles, and **normal-stress differences** $N_1 = \tau_{xx} - \tau_{yy} > 0$ and $N_2 = \tau_{yy} - \tau_{zz} \le 0$.

These normal stresses drive major plant and laboratory phenomena. A large positive $N_1$ creates circumferential hoop tension along curved streamlines, causing polymer solutions to climb a rotating shaft—the Weissenberg rod-climbing effect—generating downward axial thrust $F_z = \pi R^2 N_1 / 2$ on cone-plate rheometer transducers and driving extrudate die swell at a die exit. Meanwhile, a negative second normal-stress difference $N_2 < 0$ places the free rim of a cone-plate or parallel-plate sample under compressive radial jump against surface tension, triggering **free-surface edge fracture** above a critical $|N_2|$ threshold and corrupting high-rate rotational torque readings. Differential constitutive models—most notably **upper-convected Maxwell (UCM)**, **Giesekus**, and **linear or exponential Phan-Thien-Tanner (PTT)**—extend the linear Prony spectrum $(g_k, \tau_k)$ of Chapter 09 to large deformations by adding just one physically interpretable nonlinear parameter per spectrum.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate the upper-convected frame-invariant differential stress equations for multi-mode UCM, Giesekus, and linear/exponential PTT fluids, explain the physical mechanisms behind start-up stress overshoot, quadratic low-rate $N_1$ scaling, Weissenberg rod climbing, and $N_2$-driven cone-plate edge fracture, and identify physical admissibility bounds $0 \le \alpha \le 0.5$ and $\varepsilon \ge 0$.
- **Algorithmic & Practical:** Integrate the coupled componentwise start-up shear ODEs transparently in NumPy, calibrate a single nonlinear parameter against multi-rate start-up transient data while holding the SAOS Prony spectrum fixed, and compare steady shear viscosity and normal-stress predictions across Giesekus and linear/exponential PTT closures.
- **Verification:** Verify steady-state ODE integration to better than $10^{-8}$ relative error against the exact closed-form Bird-Armstrong-Hassager analytical Giesekus viscosity, verify odd/even sign parity across signed shear rates $\dot\gamma \in \{-5, 0, +5\}\ \mathrm{s}^{-1}$, and recover the generating mobility factor on `polymer_solution_startup.csv`."""
    ),
    md(
        r"""## 2. Physical Principles & Governing Equations

Consider simple shear flow with velocity $v_x = \dot\gamma(t) y$ and $v_y = v_z = 0$, where $x$ is the flow direction, $y$ is the velocity-gradient direction, and $z$ is the neutral vorticity direction. Using the polymeric extra-stress sign convention where $\tau_{xy} > 0$ for $\dot\gamma > 0$, the total extra-stress tensor $\boldsymbol{\tau}$ decomposes into a Newtonian solvent contribution of viscosity $\eta_s \ge 0$ and $N$ polymeric modes $\boldsymbol{\tau}^{(k)}$ of zero-shear viscosities $\eta_{p,k} = g_k \lambda_k$ and relaxation times $\lambda_k = \tau_k$:

$$
\boldsymbol{\tau}(t) = \eta_s \dot{\boldsymbol{\gamma}}(t) + \sum_{k=1}^{N} \boldsymbol{\tau}_k(t), \qquad N_1 = \tau_{xx} - \tau_{yy}, \qquad N_2 = \tau_{yy} - \tau_{zz}. \tag{10.1}
$$

To guarantee material frame indifference under rigid-body rotation, time differentiation of each mode tensor $\boldsymbol{\tau}^{(k)}$ must use an objective convected rate such as Oldroyd's upper-convected derivative $\overset{\nabla}{\boldsymbol{\tau}} = \mathrm{D}\boldsymbol{\tau}/\mathrm{D}t - (\nabla\mathbf{v})^{\mathsf{T}}\cdot\boldsymbol{\tau} - \boldsymbol{\tau}\cdot(\nabla\mathbf{v})$. The UCM, Giesekus (1982), and affine Phan-Thien-Tanner (1977, with $\xi = 0$ slip) models share the unified single-mode differential structure

$$
\lambda_k \overset{\nabla}{\boldsymbol{\tau}}_k + f_k(\operatorname{tr}\boldsymbol{\tau}_k)\ \boldsymbol{\tau}_k + \frac{\alpha_k \lambda_k}{\eta_{p,k}} \boldsymbol{\tau}_k \cdot \boldsymbol{\tau}_k = \eta_{p,k}\dot{\boldsymbol{\gamma}}, \tag{10.2}
$$

where the scalar relaxation-enhancement function $f_k$ and anisotropic drag mobility $\alpha_k$ distinguish the closures:
- **Upper-Convected Maxwell (UCM):** $f_k = 1$ and $\alpha_k = 0$. Predicts constant steady shear viscosity $\eta = \sum \eta_{p,k}$, quadratic $N_1 = 2\sum \eta_{p,k}\lambda_k \dot\gamma^2$, zero $N_2 = 0$, and no shear-stress overshoot.
- **Giesekus Model:** $f_k = 1$ and $0 < \alpha_k \le 0.5$, since thermodynamic stability and monotonic shear stress require $\alpha_k \le 0.5$. Quadratic stress coupling $\boldsymbol{\tau}^{(k)} \cdot \boldsymbol{\tau}^{(k)}$ represents anisotropic hydrodynamic drag among aligned chains, producing realistic shear thinning, start-up overshoot, and a negative second normal-stress difference $N_2 < 0$ with limiting low-rate ratio $-N_2 / N_1 \to \alpha_k / 2$.
- **Linear and Exponential PTT Models** with affine slip $\xi = 0$: $\alpha_k = 0$ with trace-accelerated network destruction $f_k = 1 + (\varepsilon_k \lambda_k / \eta_{p,k}) I_{1,k}$ for **linear PTT** or $f_k = \exp[(\varepsilon_k \lambda_k / \eta_{p,k}) I_{1,k}]$ for **exponential PTT**, where $I_{1,k} = \tau_{xx,k} + \tau_{yy,k} + \tau_{zz,k}$ is the mode stress trace and $\varepsilon_k \ge 0$ controls high-rate thinning and extensional stress saturation while keeping $N_2 = 0$.

Starting from an isotropic rest state with $\tau_{zz,k} \equiv 0$, Eq. 10.2 reduces in simple shear to three coupled ODEs per mode:

$$
\begin{aligned}
\lambda_k \frac{\mathrm{d}\tau_{xx,k}}{\mathrm{d}t} &= -f_k \tau_{xx,k} + 2\lambda_k \dot\gamma \tau_{xy,k} - \frac{\alpha_k \lambda_k}{\eta_{p,k}}\left(\tau_{xx,k}^2 + \tau_{xy,k}^2\right), \\
\lambda_k \frac{\mathrm{d}\tau_{yy,k}}{\mathrm{d}t} &= -f_k \tau_{yy,k} - \frac{\alpha_k \lambda_k}{\eta_{p,k}}\left(\tau_{xy,k}^2 + \tau_{yy,k}^2\right), \\
\lambda_k \frac{\mathrm{d}\tau_{xy,k}}{\mathrm{d}t} &= -f_k \tau_{xy,k} + \lambda_k \dot\gamma \tau_{yy,k} + \eta_{p,k}\dot\gamma - \frac{\alpha_k \lambda_k}{\eta_{p,k}}\tau_{xy,k}\left(\tau_{xx,k} + \tau_{yy,k}\right),
\end{aligned} \tag{10.3}
$$

with mode trace $I_{1,k} = \tau_{xx,k} + \tau_{yy,k}$. For a single Giesekus mode at steady Weissenberg number $Wi = \lambda \dot\gamma$, Bird, Armstrong, and Hassager (1987, §7.3) derived the exact closed-form steady shear viscosity

$$
\frac{\eta(\mathrm{Wi})}{\eta_p} = \frac{(1 - f_{\mathrm{G}})^2}{1 + (1 - 2\alpha)f_{\mathrm{G}}}, \qquad f_{\mathrm{G}} = \frac{1 - \chi}{1 + (1 - 2\alpha)\chi}, \qquad \chi^2 = \frac{\sqrt{1 + 16\alpha(1-\alpha)\mathrm{Wi}^2} - 1}{8\alpha(1-\alpha)\mathrm{Wi}^2}. \tag{10.4}
$$

In rotational cone-plate rheometry of radius $R$ and rim gap $h_{\mathrm{rim}}$, positive $N_1$ generates a total axial separating force $F_z = \frac{1}{2}\pi R^2 N_1$, whereas negative $N_2$ triggers Tanner-Keentok free-surface edge fracture once $|N_2| \gtrsim 5\ \Gamma / h_{\mathrm{rim}}$ for surface tension $\Gamma$.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Typical Range |
| :--- | :--- | :--- | :--- |
| $\eta_{p,k} = g_k\lambda_k,\ \lambda_k$ | Mode polymer viscosity and relaxation time | $\mathrm{Pa\cdot s}$, $\mathrm{s}$ | $10^{-1} - 10^6\ \mathrm{Pa\cdot s}$, $10^{-3} - 10^2\ \mathrm{s}$ |
| $Wi = \lambda \dot\gamma$ | Weissenberg number in steady or start-up shear | $-$ | $0 - 10^3$ |
| $\eta^+(t, \dot\gamma) = \tau_{xy}/\dot\gamma$ | Start-up shear stress growth coefficient | $\mathrm{Pa\cdot s}$ | $10^{-2} - 10^6\ \mathrm{Pa\cdot s}$ |
| $N_1, N_2$ | First, $\tau_{xx} - \tau_{yy}$, and second, $\tau_{yy} - \tau_{zz}$, normal-stress differences | $\mathrm{Pa}$ | $N_1 \ge 0,\ N_2 \le 0$ |
| $\Psi_1 = N_1/\dot\gamma^2,\ \Psi_2 = N_2/\dot\gamma^2$ | First and second normal-stress coefficients | $\mathrm{Pa\cdot s^2}$ | $10^{-3} - 10^5\ \mathrm{Pa\cdot s^2}$ |
| $\alpha$ | Giesekus anisotropic mobility parameter | $-$ | $0 \le \alpha \le 0.5$ |
| $\varepsilon$ | Phan-Thien-Tanner extensibility / destruction parameter | $-$ | $0.01 - 0.5$ |"""
    ),
    md(
        r"""## 3. Inside the Algorithm

In `engrheo.constitutive`, multi-mode shear histories are integrated simultaneously as a $3N$-component state vector $y = [\tau_{xx,1}, \tau_{yy,1}, \tau_{xy,1}, \dots, \tau_{xy,N}]^{\mathsf{T}}$ using `scipy.integrate.solve_ivp(..., method="LSODA", rtol=1e-10, atol=1e-12)`, which switches automatically between non-stiff Adams-Bashforth-Moulton steps and stiff BDF steps when fast modes with $\lambda_1 = 0.02\ \mathrm{s}$ and slow modes with $\lambda_3 = 2.0\ \mathrm{s}$ coexist.

Below, we verify two independent algorithmic pillars before touching experimental data:
1. **Tier 1 Analytical Verification:** Compare the long-time ODE steady state of `cm.steady_shear` against Bird, Armstrong, and Hassager's exact algebraic solution in Eq. 10.4 across four decades of $Wi$, including the $Wi \to 0$ removable limit via rationalized $\chi^2 = 2 / [1 + \sqrt{1 + 16\alpha(1-\alpha)Wi^2}]$ to prevent $0/0$ cancellation.
2. **Transparent RK4 Start-Up & Signed-Rate Parity Check:** Integrate Eq. 10.3 from scratch with fourth-order Runge-Kutta for a Giesekus mode and verify exact odd shear-stress parity $\tau_{xy}(-\dot\gamma) = -\tau_{xy}(+\dot\gamma)$ and even normal-stress parity $N_1(-\dot\gamma) = +N_1(+\dot\gamma)$, $N_2(-\dot\gamma) = +N_2(+\dot\gamma)$.

> **Numerical & Experimental Watch-Outs:**
> - **Stiffness Across Multi-Decade Prony Spectra:** Explicit time-stepping schemes are stability-limited by the *shortest* mode $\Delta t \lesssim \lambda_{\mathrm{min}}$, whereas steady state is governed by the *longest* mode $t_{\mathrm{end}} \gtrsim 10\ \lambda_{\mathrm{max}}$. Over a 6-decade melt spectrum, explicit integration requires $> 10^7$ steps, making adaptive stiff solvers (`LSODA` or `Radau`) mandatory.
> - **Giesekus Admissibility Bound** for $\alpha \le 0.5$: Setting $\alpha > 0.5$ creates non-monotonic steady shear stress $\mathrm{d}\tau_{xy}/\mathrm{d}\dot\gamma < 0$ at high $Wi$, triggering physically spurious constitutive shear banding unless stress diffusion is included. `cm.Mode` enforces $0 \le \alpha \le 0.5$.
> - **Cone-Plate Edge Fracture & Transducer Compliance:** When start-up data show a secondary stress decay after $10 - 30$ strain units at high $\dot\gamma$, inspect the sample rim visually: negative $N_2$ frequently indents the meniscus inward, reducing effective wetted radius $R_{\mathrm{eff}}^3$ and mimicking excessive shear thinning."""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, constitutive as cm"]),
    code(
        r"""def giesekus_viscosity_exact(wi, eta_p, alpha):
    # Rationalized chi^2 avoids 0/0 catastrophic cancellation as Wi -> 0
    wi_arr = np.asarray(wi, dtype=float)
    c = 16.0 * alpha * (1.0 - alpha) * (wi_arr**2)
    chi = np.sqrt(2.0 / (1.0 + np.sqrt(1.0 + c)))
    f_g = (1.0 - chi) / (1.0 + (1.0 - 2.0 * alpha) * chi)
    return eta_p * ((1.0 - f_g) ** 2) / (1.0 + (1.0 - 2.0 * alpha) * f_g)


def rk4_single_giesekus_startup(eta_p, lam, alpha, rate, t_grid):
    y = np.zeros((t_grid.size, 3))  # columns: tau_xx, tau_yy, tau_xy
    a_fac = alpha * lam / eta_p

    def rhs(state):
        xx, yy, xy = state
        return np.array([
            (-xx + 2.0 * lam * rate * xy - a_fac * (xx * xx + xy * xy)) / lam,
            (-yy - a_fac * (xy * xy + yy * yy)) / lam,
            (-xy + lam * rate * yy + eta_p * rate - a_fac * xy * (xx + yy)) / lam,
        ])

    for i in range(t_grid.size - 1):
        dt = t_grid[i + 1] - t_grid[i]
        k1 = rhs(y[i])
        k2 = rhs(y[i] + 0.5 * dt * k1)
        k3 = rhs(y[i] + 0.5 * dt * k2)
        k4 = rhs(y[i] + dt * k3)
        y[i + 1] = y[i] + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return {"stress": y[:, 2], "N1": y[:, 0] - y[:, 1], "N2": y[:, 1]}


# 1. Tier-1 analytical verification against Bird-Armstrong-Hassager closed form
eta_p_1, lam_1, alpha_1 = 12.0, 0.25, 0.30
wi_check = np.array([0.0, 1e-3, 0.2, 1.0, 5.0, 25.0])
ode_steady = cm.steady_shear([cm.Mode(eta_p_1, lam_1, "giesekus", alpha=alpha_1)], wi_check / lam_1)
eta_exact = giesekus_viscosity_exact(wi_check, eta_p_1, alpha_1)
rel_l2_bah = float(np.linalg.norm(ode_steady["eta"] - eta_exact) / np.linalg.norm(eta_exact))
print(f"Tier-1 Bird-Armstrong-Hassager steady viscosity relative L2 error: {rel_l2_bah:.3e}")
assert rel_l2_bah < 1e-8

# 2. From-scratch RK4 verification and signed shear-rate parity check
t_rk = np.linspace(0.0, 2.5, 1001)
rk_pos = rk4_single_giesekus_startup(eta_p_1, lam_1, alpha_1, +5.0, t_rk)
lib_pos = cm.startup_shear([cm.Mode(eta_p_1, lam_1, "giesekus", alpha=alpha_1)], +5.0, t_rk)
lib_neg = cm.startup_shear([cm.Mode(eta_p_1, lam_1, "giesekus", alpha=alpha_1)], -5.0, t_rk)
lib_zero = cm.startup_shear([cm.Mode(eta_p_1, lam_1, "giesekus", alpha=alpha_1)], 0.0, t_rk)

assert np.allclose(rk_pos["stress"], lib_pos["stress"], rtol=1e-7, atol=1e-9)
assert np.allclose(lib_neg["stress"], -lib_pos["stress"], rtol=1e-11, atol=1e-12)
assert np.allclose(lib_neg["N1"], lib_pos["N1"], rtol=1e-11, atol=1e-12)
assert np.allclose(lib_neg["N2"], lib_pos["N2"], rtol=1e-11, atol=1e-12)
assert np.all(np.isfinite(lib_zero["eta_plus"])) and np.allclose(lib_zero["stress"], 0.0)
print("RK4 start-up trajectory and signed-rate odd/even tensor parity verified.")"""
    ),
    md(
        r"""## 4. Analysis, Visualization & Benchmark Verification

We now calibrate the Giesekus mobility $\alpha$ on `polymer_solution_startup.csv`, a **Tier 2 — Synthetic Teaching Dataset** modeled after a semi-dilute polyacrylamide solution in cone-plate start-up shear at $\dot\gamma \in \{0.1, 1, 10, 100\}\ \mathrm{s}^{-1}$. Its linear viscoelastic Prony spectrum is fixed independently from SAOS at $g = [60, 25, 8]\ \mathrm{Pa}$ and $\tau = [0.02, 0.2, 2.0]\ \mathrm{s}$, giving $\eta_0 = \sum g_k \tau_k = 22.2\ \mathrm{Pa\cdot s}$ and $\Psi_{1,0} = 2\sum g_k \tau_k^2 = 66.05\ \mathrm{Pa\cdot s^2}$, while the generating nonlinear mobility is $\alpha_{\mathrm{true}} = 0.25$ with $1\%$ shear-stress and $3\%$ $N_1$ scatter.

Notice the strict **separation of linear and nonlinear calibration**: $(g_k, \tau_k)$ are never re-fitted during nonlinear regression; only the single scalar $\alpha$ is adjusted across all four start-up shear-stress trajectories."""
    ),
    code(
        r"""startup_df = pd.read_csv(datasets.path("polymer_solution_startup.csv"), comment="#")
g_spec = np.array([60.0, 25.0, 8.0])
tau_spec = np.array([0.02, 0.2, 2.0])
rate_groups = list(startup_df.groupby("shear_rate_1_s"))


def log_stress_mse(alpha_val: float) -> float:
    modes = cm.modes_from_spectrum(g_spec, tau_spec, "giesekus", alpha=float(alpha_val))
    sq_err = []
    for rate_val, grp in rate_groups:
        t_obs = grp["time_s"].to_numpy()
        sim = cm.startup_shear(modes, float(rate_val), np.r_[0.0, t_obs])
        sq_err.append(np.log(sim["stress"][1:] / grp["shear_stress_Pa"].to_numpy()) ** 2)
    return float(np.mean(np.concatenate(sq_err)))


opt_res = optimize.minimize_scalar(log_stress_mse, bounds=(0.01, 0.49), method="bounded", options={"xatol": 1e-5})
alpha_fit = float(opt_res.x)
rms_pct = 100.0 * np.sqrt(log_stress_mse(alpha_fit))
print(f"Calibrated Giesekus alpha = {alpha_fit:.4f} (generating truth 0.2500), log-stress RMS = {rms_pct:.2f}%")
assert abs(alpha_fit - 0.25) < 0.01
assert rms_pct < 2.0

gie_fit = cm.modes_from_spectrum(g_spec, tau_spec, "giesekus", alpha=alpha_fit)
ucm_modes = cm.modes_from_spectrum(g_spec, tau_spec, "ucm")

t_smooth = np.r_[0.0, np.logspace(-3, 1.35, 220)]
lve_envelope = cm.startup_shear(ucm_modes, 0.0, t_smooth)["eta_plus"]

cols = palette(len(rate_groups))
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.1)

ax1.loglog(t_smooth[1:], lve_envelope[1:], "--", color=COLORS["ink"], lw=1.4, label=r"LVE envelope $\eta^+(t, 0)$")
for (rate_val, grp), col in zip(rate_groups, cols):
    t_obs = grp["time_s"].to_numpy()
    eta_obs = grp["shear_stress_Pa"].to_numpy() / float(rate_val)
    n1_obs = grp["N1_Pa"].to_numpy()
    sim = cm.startup_shear(gie_fit, float(rate_val), t_smooth)

    lbl_obs = f"{rate_val:g} 1/s (synthetic obs.)" if rate_val in (0.1, 100.0) else f"{rate_val:g} 1/s"
    ax1.loglog(t_obs[::2], eta_obs[::2], "o", ms=3.5, mfc="none", mec=col, mew=0.9, label=lbl_obs)
    ax1.loglog(t_smooth[1:], sim["eta_plus"][1:], "-", color=col, lw=1.5)

    ax2.loglog(t_obs[::2], n1_obs[::2], "o", ms=3.5, mfc="none", mec=col, mew=0.9, label=f"{rate_val:g} 1/s")
    ax2.loglog(t_smooth[1:], sim["N1"][1:], "-", color=col, lw=1.5)

ax1.set_xlabel("Time after shear onset, $t$ (s)")
ax1.set_ylabel(r"Transient viscosity, $\eta^+(t, \dot\gamma)$ (Pa s)")
ax1.legend(loc="lower right", fontsize=7.2)
panel_label(ax1, "(a)")

ax2.set_xlabel("Time after shear onset, $t$ (s)")
ax2.set_ylabel(r"First normal-stress difference, $N_1^+$ (Pa)")
ax2.legend(loc="lower right", fontsize=7.5, title="Shear rate (open = obs.)")
panel_label(ax2, "(b)")

show_figure(fig, "ch10_startup_overshoot_and_n1")"""
    ),
    md(
        r"""### How to Read Figure 10.1

- **Panel (a) — Linear Envelope at Short Times, Overshoot & Thinning at Large Strain:** At short times where $t \ll \dot\gamma^{-1}$ and total strain $\gamma = \dot\gamma t$ remains below unity, all four start-up curves collapse onto the dashed black linear viscoelastic envelope $\eta^+(t, 0) = \sum g_k\tau_k(1 - e^{-t/\tau_k})$. At $\dot\gamma = 0.1\ \mathrm{s}^{-1}$, where $Wi_{\mathrm{max}} = \tau_3\dot\gamma = 0.2 < 1$, the fluid follows the LVE envelope monotonically to $\eta_0 = 22.2\ \mathrm{Pa\cdot s}$. At $\dot\gamma = 10$ and $100\ \mathrm{s}^{-1}$, where $Wi_{\mathrm{max}} = 20$ and $200$, $\eta^+$ departs from the LVE curve near $\gamma \approx 2 - 4$, peaks in a distinct stress overshoot, and relaxes to a shear-thinned steady plateau.
- **Panel (b) — Predictive Zero-Parameter Validation** on $N_1^+(t)$: Although $\alpha = 0.25$ was calibrated *solely* on shear stress $\tau_{xy}(t)$ in Panel (a), the 3-mode Giesekus solid curves predict the transient $N_1^+(t)$ open-circle observations across seven orders of magnitude in stress without any adjustable normal-stress parameter.

Next, we compare the steady-shear flow curves and normal stresses predicted by **UCM**, **Giesekus** with $\alpha = 0.25$, **linear PTT** (`ptt_form="linear"` with $\varepsilon = 0.25$ parameter), and **exponential PTT** (`ptt_form="exponential"` with $\varepsilon = 0.25$ parameter) built on the exact same 3-mode SAOS spectrum, and evaluate the cone-plate edge-fracture limit."""
    ),
    code(
        r"""ptt_lin = cm.modes_from_spectrum(g_spec, tau_spec, "ptt", eps=0.25, ptt_form="linear")
ptt_exp = cm.modes_from_spectrum(g_spec, tau_spec, "ptt", eps=0.25, ptt_form="exponential")

rates_grid = np.logspace(-2.5, 2.5, 35)
st_ucm = cm.steady_shear(ucm_modes, rates_grid)
st_gie = cm.steady_shear(gie_fit, rates_grid)
st_pttl = cm.steady_shear(ptt_lin, rates_grid)
st_ptte = cm.steady_shear(ptt_exp, rates_grid)

eta0_spec = float(np.sum(g_spec * tau_spec))
psi10_spec = float(2.0 * np.sum(g_spec * (tau_spec**2)))

# Low-rate asymptotic checks and constitutive signature checks
assert np.isclose(st_gie["eta"][0], eta0_spec, rtol=2e-3)
assert np.isclose(st_pttl["eta"][0], eta0_spec, rtol=2e-3)
assert np.isclose(st_ptte["eta"][0], eta0_spec, rtol=2e-3)
assert np.isclose(st_gie["N1"][0] / (rates_grid[0] ** 2), psi10_spec, rtol=1e-2)
# Exponential PTT thins more steeply at high Wi than linear PTT at equal eps; affine PTT has N2 == 0
assert st_ptte["eta"][-1] < st_pttl["eta"][-1] < st_ucm["eta"][-1]
assert np.allclose(st_pttl["N2"], 0.0, atol=1e-12) and np.all(st_gie["N2"] < 0.0)

# Cone-plate edge-fracture threshold estimate: |N2| >= 2.5 * Gamma / h_rim (50 mm, 4 deg cone, Gamma = 0.035 N/m)
R_cone, theta_rad, gamma_surf = 25.0e-3, np.deg2rad(4.0), 0.035
h_rim = R_cone * np.tan(theta_rad)
n2_crit = 2.5 * gamma_surf / h_rim
rate_ef = float(np.exp(np.interp(np.log(n2_crit), np.log(-st_gie["N2"]), np.log(rates_grid))))
print(
    f"Zero-shear benchmarks : eta0 = {eta0_spec:.2f} Pa s, Psi_1,0 = {psi10_spec:.2f} Pa s^2\n"
    f"Viscosity at 316 1/s  : Giesekus {st_gie['eta'][-1]:.3f}, linear PTT {st_pttl['eta'][-1]:.3f}, "
    f"exp PTT {st_ptte['eta'][-1]:.3f} Pa s\n"
    f"Cone-plate edge fracture (h_rim = {h_rim*1e3:.2f} mm, |N2|_crit = {n2_crit:.0f} Pa) "
    f"predicted near rate = {rate_ef:.1f} 1/s"
)

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.15)

ax1.loglog(rates_grid, st_ucm["eta"], ":", color=COLORS["muted"], lw=1.4, label="UCM (no thinning)")
ax1.loglog(rates_grid, st_gie["eta"], "-", color=COLORS["cobalt"], lw=1.7, label=f"Giesekus (alpha = {alpha_fit:.2f})")
ax1.loglog(rates_grid, st_pttl["eta"], "--", color=COLORS["crimson"], lw=1.5, label="Linear PTT (eps = 0.25)")
ax1.loglog(rates_grid, st_ptte["eta"], "-.", color=COLORS["plum"], lw=1.5, label="Exp. PTT (eps = 0.25)")
ax1.set_xlabel(r"Steady shear rate, $\dot\gamma$ (1/s)")
ax1.set_ylabel(r"Steady shear viscosity, $\eta(\dot\gamma)$ (Pa s)")
ax1.set_ylim(0.1, 50.0)
ax1.legend(loc="lower left", fontsize=7.5)
panel_label(ax1, "(a)")

ax2.loglog(rates_grid, st_gie["N1"], "-", color=COLORS["cobalt"], lw=1.7, label=r"Giesekus $N_1$")
ax2.loglog(rates_grid, -st_gie["N2"], "-", color=COLORS["cerulean"], lw=1.5, label=r"Giesekus $-N_2$")
ax2.loglog(rates_grid, st_pttl["N1"], "--", color=COLORS["crimson"], lw=1.4, label=r"Linear PTT $N_1$")
ax2.loglog(rates_grid, st_ptte["N1"], "-.", color=COLORS["plum"], lw=1.4, label=r"Exp. PTT $N_1$")
ax2.axhline(n2_crit, color=COLORS["carmine"], ls=":", lw=1.1, label=r"Edge-fracture $|N_2|_{\mathrm{crit}}$")
slope_triangle(ax2, 8e-3, 4e-3, slope=2.0, width_decades=0.6, label="slope 2", above=True)
ax2.set_xlabel(r"Steady shear rate, $\dot\gamma$ (1/s)")
ax2.set_ylabel(r"Normal stresses, $N_1, -N_2$ (Pa)")
ax2.legend(loc="lower right", fontsize=7.1)
panel_label(ax2, "(b)")

show_figure(fig, "ch10_steady_constitutive_comparison")"""
    ),
    md(
        r"""### How to Read Figure 10.2

- **Panel (a) — Low-Rate Convergence and High-Rate Constitutive Divergence:** All four models share the identical SAOS Prony spectrum, so all four converge to $\eta_0 = 22.2\ \mathrm{Pa\cdot s}$ for $\dot\gamma \ll 0.5\ \mathrm{s}^{-1}$ where $Wi_{\mathrm{max}} \ll 1$. Above $\dot\gamma \approx 1\ \mathrm{s}^{-1}$, UCM remains flat, linear PTT thins moderately, and Giesekus and exponential PTT thin more strongly as anisotropic drag or exponential network destruction accelerates stress relaxation.
- **Panel (b) — Terminal Quadratic Normal Stresses & Edge-Fracture Limit:** At low shear rates, every model follows the universal second-order-fluid asymptote $N_1 \simeq \Psi_{1,0}\dot\gamma^2$, verified by the slope-2 reference triangle. Only Giesekus predicts a non-zero negative second normal-stress difference with $-N_2 > 0$ along the light-blue curve, whereas affine PTT with $\xi = 0$ gives $N_2 \equiv 0$. Once $-N_2$ crosses the dotted carmine capillary threshold $N_{2,\mathrm{crit}} \approx 50\ \mathrm{Pa}$ around $\dot\gamma \approx 195\ \mathrm{s}^{-1}$ in a wide-gap $50\ \mathrm{mm}$, $4^{\circ}$ cone-plate fixture with $h_{\mathrm{rim}} = 1.75\ \mathrm{mm}$, free-surface edge fracture will indent the meniscus; switching to a $25\ \mathrm{mm}$, $1^{\circ}$ cone with $h_{\mathrm{rim}} = 0.22\ \mathrm{mm}$ raises $N_{2,\mathrm{crit}} \propto 1/h_{\mathrm{rim}}$ eightfold above the Giesekus high-rate plateau and eliminates edge fracture completely.

---

## 5. Conceptual Exploration & Self-Check Questions

<details>
<summary><b>Self-Check Question 1:</b> Why does reversing the rotation direction of a cone-plate rheometer from $+\dot\gamma$ to $-\dot\gamma$ reverse the torque sign from $+\tau_{xy}$ to $-\tau_{xy}$ while leaving the downward axial force $F_z = \frac{1}{2}\pi R^2 N_1$ unchanged in sign?</summary>

Reversing the velocity gradient flips the sign of off-diagonal shear components while leaving streamline tension $\tau_{xx}$ and gradient normal stress $\tau_{yy}$ invariant under $180^{\circ}$ reflection of the flow direction from $+x$ to $-x$. Mathematically, in Eq. 10.3 the production term $2\lambda_k \dot\gamma \tau_{xy,k}$ in the $\tau_{xx,k}$ equation is the product of two odd quantities, namely $\dot\gamma$ and $\tau_{xy,k}$, which is strictly **even** in $\dot\gamma$. Polymer chains stretched along streamlines pull inward like tensioned rubber bands regardless of whether the cone rotates clockwise or counterclockwise.
</details>

<details>
<summary><b>Self-Check Question 2:</b> An engineer fits linear PTT with $\xi = 0$ to steady $\eta(\dot\gamma)$ and $N_1(\dot\gamma)$ data and uses it in a 3-D CFD simulation of a square-duct extrusion profile. What secondary flow phenomenon will this simulation miss completely, and why?</summary>

In non-circular straight ducts (square, rectangular, or keyhole profile dies), transverse secondary recirculation vortices in the cross-sectional plane are driven specifically by spatial gradients of the **second normal-stress difference** $N_2$. Because affine PTT with $\xi = 0$ predicts $N_2 \equiv 0$ identically, it predicts purely rectilinear flow in a square duct with zero secondary cross-flow. Capturing transverse die recirculation requires either Giesekus with $\alpha > 0$ (which predicts $N_2 < 0$ in shear) or non-affine Gordon-Schowalter PTT with $\xi > 0$.
</details>

---

## 6. Exercises

1. **[Verify] Zero-Shear Normal-Stress Coefficient** $\Psi_{1,0}$ **& Cone-Plate Axial Thrust Limit:** Prove numerically across Giesekus with $\alpha = 0.25$, linear PTT with $\varepsilon = 0.25$, and exponential PTT with $\varepsilon = 0.25$ on the 3-mode spectrum $g = [60, 25, 8]\ \mathrm{Pa}$, $\tau = [0.02, 0.2, 2.0]\ \mathrm{s}$ that $\lim_{\dot\gamma \to 0} N_1(\dot\gamma)/\dot\gamma^2 = 2\sum g_k\tau_k^2$. Compare against the `polymer_solution_startup.csv` datum at $\dot\gamma = 0.1\ \mathrm{s}^{-1}$, and calculate the shear rate at which axial thrust $F_z = \frac{1}{2}\pi R^2 N_1$ reaches a $2.0\ \mathrm{N}$ normal-force operating threshold on a commercial air-bearing rheometer equipped with a $50\ \mathrm{mm}$ cone.
2. **[Diagnose] Strain Scaling of Start-Up Stress Overshoot:** Evaluate both the coarse synthetic observations at $\dot\gamma \in \{10, 100\}\ \mathrm{s}^{-1}$ and fine-grid 3-mode Giesekus simulations across $\dot\gamma \in \{2, 5, 10, 25, 50, 100, 200\}\ \mathrm{s}^{-1}$. Compare the clock times $t_{\mathrm{peak}}$ of maximum shear stress against the corresponding shear strains $\gamma_{\mathrm{peak}} = \dot\gamma t_{\mathrm{peak}}$, explaining why $\gamma_{\mathrm{peak}}$ varies weakly around $2 - 5$ strain units while $t_{\mathrm{peak}}$ spans nearly two orders of magnitude.
3. **[Extend — Implement It Yourself] Explicit Euler Convergence & Stability Breakdown on Start-Up Shear:** Write a from-scratch explicit forward-Euler integrator for a single-mode Giesekus fluid with $\eta_p = 100\ \mathrm{Pa\cdot s}$, $\lambda = 0.5\ \mathrm{s}$, and $\alpha = 0.20$ at $\dot\gamma = 2.0\ \mathrm{s}^{-1}$ over $t \in [0, 3]\ \mathrm{s}$. Quantify the global relative $L_2$ error against `cm.startup_shear` across step sizes $\Delta t \in \{4\times 10^{-3}, 1\times 10^{-3}, 2.5\times 10^{-4}\}\ \mathrm{s}$ to confirm first-order $O(\Delta t^1)$ convergence, and demonstrate numerically why choosing $\Delta t > 2\lambda$ triggers oscillatory instability."""
    ),
]
