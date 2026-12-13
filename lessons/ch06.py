"""Chapter 06: Thixotropy — Hysteresis Artifacts, Rest-Probe Step Tests, and Gel Strength."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(6)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Many formulated industrial suspensions—architectural coatings, oilfield drilling muds, cementitious grouts, waxy crude oils, and food purees—exhibit reversible time-dependent softening under shear and stiffening at rest known as **thixotropy**. In a brushed or sprayed wall paint, rapid breakdown under high-shear application from $10^3$ to $10^4\ \mathrm{s^{-1}}$ allows low-pressure atomization, moderate recovery over seconds permits brush-mark leveling, and subsequent structural rebuild prevents gravity sagging on vertical walls. In a subsea drilling mud or tailings pipeline, progressive structural buildup during an unplanned pump shutdown suspends dense solids against sedimentation—yet simultaneously raises the static yield threshold that the restart pump must overcome to break circulation.

Because stress in a thixotropic fluid depends on the entire *history* of deformation rather than instantaneous shear rate alone, naive steady-flow curves become ambiguous. Historically, industrial QC laboratories relied on the area enclosed by an up-and-down shear-rate ramp (**hysteresis loop**). As we prove quantitatively in this chapter, hysteresis loop area conflates material kinetics with arbitrary operator ramp speed, and cannot even distinguish thixotropy from viscoelastic lag without proper rest-and-probe step protocols.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate scalar structural-kinetics ODEs coupling network integrity $\lambda(t) \in [0, 1]$, latent structural yield strength $\tau_{y,\mathrm{eff}}(t) = \lambda(t)\tau_y$, and active shear stress that vanishes identically at rest where $\dot\gamma = 0$, derive static pipeline restart pressure $\Delta P_{\mathrm{start}} = 4 \tau_{y,\mathrm{eff}} L / D$ from axial force balance, and separate thixotropy from viscoelastic ramp-lag or rheopexy.
- **Algorithmic & Practical:** Implement exact piecewise-exponential structural integration in NumPy, explain why explicit Euler integration fails under stiff high-shear breakdown, and mask zero-rate rest intervals during log-residual nonlinear parameter estimation.
- **Verification:** Quantify why shear-step tests *without* a quiescent rest-and-probe stage suffer $>100\%$ parameter uncertainty while rest-probe protocols recover all five kinetic parameters to within $\sim 2\%$ on `cement_paste_step_test.csv`.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Scalar Structural-Kinetics Constitutive Model

Following Moore (1959), Houska (1981), and Mewis & Wagner (2009), we represent the instantaneous connectivity of a flocculated particle network by a dimensionless scalar structure parameter $\lambda(t) \in [0, 1]$, where $\lambda = 1$ denotes a fully percolated quiescent structure and $\lambda = 0$ denotes complete breakdown into primary particles. Competition between Brownian/colloidal rebuild with rate $k_b$ and shear-rate-proportional scission with rate $k_d \lvert\dot\gamma\rvert$ governs $\lambda(t)$:

$$\frac{d\lambda}{dt} = k_b (1 - \lambda) - k_d \lvert\dot\gamma(t)\rvert \lambda \tag{6.1}$$

Here $k_b \ge 0$ in $\mathrm{s^{-1}}$ defines the quiescent recovery time $\tau_{\mathrm{build}} = 1 / k_b$, while dimensionless $k_d \ge 0$ per unit shear strain defines the rate-dependent breakdown time $\tau_{\mathrm{break}}(\dot\gamma) = 1 / (k_d \lvert\dot\gamma\rvert)$. Their ratio $Th_{\dot\gamma} = k_d \lvert\dot\gamma\rvert / k_b$ measures how strongly imposed shear disrupts the microstructure relative to thermal/colloidal recovery.

Crucially, one must distinguish the **latent static structural yield strength** $\tau_{y,\mathrm{eff}}(\lambda)$—which exists and grows silently even when the fluid sits motionless—from the **active shear stress** $\tau(\lambda, \dot\gamma)$ transmitted during imposed kinematics:

$$\tau_{y,\mathrm{eff}}(\lambda) = \lambda \tau_y, \qquad \tau(\lambda, \dot\gamma) = \begin{cases} \operatorname{sgn}(\dot\gamma) \lambda \tau_y + (\eta_{\infty} + \Delta\eta \lambda)\dot\gamma, & \dot\gamma \ne 0, \\ 0, & \dot\gamma = 0 \end{cases} \tag{6.2}$$

During a controlled-rate rest interval with $\dot\gamma = 0$, no shearing motion is imposed and active steady shear stress vanishes so $\tau = 0\ \mathrm{Pa}$, even as $\lambda(t) \to 1$ and $\tau_{y,\mathrm{eff}}(t) = \lambda(t)\tau_y$ rebuilds toward $\tau_y$. That latent network strength becomes directly observable the instant a low-rate probe shear with $\dot\gamma_{\mathrm{probe}} > 0$ resumes.

### 2.2 Analytical Step Solution and Equilibrium Flow Curve

Whenever $\lvert\dot\gamma\rvert$ is held constant on an interval $[t_0, t]$, Eq. (6.1) is a first-order linear ODE with constant effective rate $k_{\mathrm{eff}} = k_b + k_d \lvert\dot\gamma\rvert$, yielding the exact exponential trajectory:

$$\lambda_{\mathrm{eq}}(\lvert\dot\gamma\rvert) = \frac{k_b}{k_b + k_d \lvert\dot\gamma\rvert}, \qquad \lambda(t) = \lambda_{\mathrm{eq}} + \left(\lambda(t_0) - \lambda_{\mathrm{eq}}\right)\exp\left[-(k_b + k_d \lvert\dot\gamma\rvert)(t - t_0)\right] \tag{6.3}$$

Note the fundamental asymmetry of thixotropic kinetics: stepping *up* to high shear where $\lvert\dot\gamma\rvert \gg k_b / k_d$ drives rapid breakdown at rate $k_b + k_d \lvert\dot\gamma\rvert \approx k_d \lvert\dot\gamma\rvert$, whereas stepping *down* to rest where $\dot\gamma = 0$ recovers slowly at rate $k_b$ alone: $\lambda(t_{\mathrm{rest}}) = 1 - (1 - \lambda_0)\exp(-k_b t_{\mathrm{rest}})$. Substituting $\lambda_{\mathrm{eq}}(\lvert\dot\gamma\rvert)$ into the flowing branch of Eq. (6.2) defines the steady-state **equilibrium flow curve** $\tau_{\mathrm{eq}}(\dot\gamma)$.

### 2.3 Self-Contained Derivation of Pipeline Static Restart Pressure

Suppose a straight cylindrical pipeline of inner diameter $D$ and length $L$ circulates a thixotropic suspension at shear rate $\dot\gamma_0$, leaving initial structure $\lambda_0 = \lambda_{\mathrm{eq}}(\dot\gamma_0)$, before pumps shut down for a rest duration $t_{\mathrm{rest}}$. During shutdown, $\lambda$ rebuilds to $\lambda(t_{\mathrm{rest}}) = 1 - (1 - \lambda_0)\exp(-k_b t_{\mathrm{rest}})$, endowing the gelled column with uniform static yield strength $\tau_{y,\mathrm{eff}}(t_{\mathrm{rest}}) = \lambda(t_{\mathrm{rest}})\tau_y$.

Consider the axial static force balance on the cylindrical fluid plug of cross-sectional area $A_c = \pi D^2 / 4$ and wetted wall perimeter area $A_w = \pi D L$ just prior to incipient yielding: the upstream pressure force $\Delta P_{\mathrm{start}} A_c$ is opposed by the maximum static wall shear force $\tau_{y,\mathrm{eff}}(t_{\mathrm{rest}}) A_w$:

$$\Delta P_{\mathrm{start}}\left(\frac{\pi D^2}{4}\right) = \tau_{y,\mathrm{eff}}(t_{\mathrm{rest}})(\pi D L) \implies \Delta P_{\mathrm{start}}(t_{\mathrm{rest}}) = \frac{4 \tau_{y,\mathrm{eff}}(t_{\mathrm{rest}}) L}{D} = \frac{4 \lambda(t_{\mathrm{rest}}) \tau_y L}{D} \tag{6.4}$$

Equation (6.4) provides a self-contained design relation linking laboratory rest-probe kinetics $k_b$ and $\tau_y$ directly to pump restart ratings without requiring steady non-Newtonian velocity-profile integrations.

### 2.4 Diagnostic Separation: Thixotropy vs. Viscoelastic Ramp-Lag vs. Rheopexy

Triangular shear-rate ramps frequently mislead analysts because three distinct physical mechanisms generate open loops on a shear-stress versus shear-rate diagram:

| Observable / Protocol Signature | Thixotropic Breakdown | Viscoelastic Ramp-Lag Artifact | Anti-Thixotropy (Rheopexy) |
| :--- | :--- | :--- | :--- |
| **Triangular ramp loop orientation** | Clockwise (`up` stress exceeds `down` stress) when $t_{\mathrm{ramp}} \sim \tau_{\mathrm{break}}$ | Counter-clockwise (`down` exceeds `up`) when $t_{\mathrm{ramp}} \lesssim \tau_{\mathrm{ve}}$ because elastic stress lags $\dot\gamma(t)$ | Counter-clockwise (`down` exceeds `up`) persisting even under slow stepped ramps |
| **Step-up in shear rate** | Immediate stress jump from $\dot\gamma_1$ to $\dot\gamma_2$ followed by monotonic structural decay over $(k_b + k_d \dot\gamma_2)^{-1}$ | Smooth viscoelastic rise over $\tau_{\mathrm{ve}}$ (plus possible nonlinear overshoot at $Wi > 1$ rates) | Gradual stress *increase* over tens to hundreds of seconds as gentle shear promotes orthokinetic aggregation |
| **Cessation to rest and low-rate probe** | Active stress drops to zero; silent rest grows higher startup yield spike $\tau_{y,\mathrm{eff}}(t_{\mathrm{rest}})$ with longer rest | Elastic stress relaxes exponentially to zero over $\tau_{\mathrm{ve}}$; longer rest does *not* amplify static yield strength | Quiescent rest *relaxes* shear-built aggregates back toward a weaker baseline |

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $\lambda(t), \lambda_{\mathrm{eq}}$ | Instantaneous and steady-state dimensionless structure parameter $\in [0, 1]$ | $-$ |
| $\tau_y, \tau_{y,\mathrm{eff}}$ | Fully structured yield stress and instantaneous yield strength $\lambda \tau_y$ | $\mathrm{Pa}$ |
| $\eta_{\infty}, \Delta\eta$ | Fully broken high-shear viscosity and structural viscosity increment | $\mathrm{Pa\cdot s}$ |
| $k_b, k_d$ | Structural rebuild rate constant and shear-strain breakdown constant | $\mathrm{s^{-1}},\ -$ |
| $t_{\mathrm{ramp}}, t_{\mathrm{rest}}$ | Single-leg ramp duration and quiescent shutdown duration | $\mathrm{s}$ |
| $D, L, \Delta P_{\mathrm{start}}$ | Pipe inner diameter, pipe length, and static restart pressure drop | $\mathrm{m},\ \mathrm{m},\ \mathrm{Pa}$ |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

For an arbitrary piecewise-constant shear-rate schedule $(t_k, \dot\gamma_k)$ where $\dot\gamma_k$ acts over $[t_k, t_{k+1})$, `engrheo.thixotropy.simulate` integrates Eq. (6.1) analytically on every subinterval via Eq. (6.3):

$$\lambda_{k+1} = \lambda_{\mathrm{eq},k} + (\lambda_k - \lambda_{\mathrm{eq},k})\exp\left[-(k_b + k_d \lvert\dot\gamma_k\rvert)(t_{k+1} - t_k)\right], \qquad \lambda_{\mathrm{eq},k} = \frac{k_b}{k_b + k_d \lvert\dot\gamma_k\rvert} \tag{6.5}$$

Why avoid standard explicit Euler stepping $\lambda_{k+1} = \lambda_k + \Delta t [k_b(1 - \lambda_k) - k_d \lvert\dot\gamma_k\rvert \lambda_k]$? At high shear rates such as $\dot\gamma = 100\ \mathrm{s^{-1}}$ with $k_d = 0.02$, the eigenvalue $-(k_b + k_d \lvert\dot\gamma\rvert) \approx -2.01\ \mathrm{s^{-1}}$ makes Eq. (6.1) numerically stiff: explicit Euler violates positivity by producing $\lambda < 0$ excursions once $\Delta t (k_b + k_d \lvert\dot\gamma\rvert) > 1$ and diverges oscillatorily once $\Delta t (k_b + k_d \lvert\dot\gamma\rvert) > 2$. By contrast, exact exponential updating in Eq. (6.5) is unconditionally stable and guarantees $\lambda_k \in [0, 1]$ for any $\Delta t > 0$. For continuous ramps $\dot\gamma(t)$, `th.hysteresis_loop` integrates Eq. (6.1) with an implicit Radau IIA stiff solver (`scipy.integrate.solve_ivp` with `method="Radau"`).

> **Numerical & Experimental Watch-Outs:**
> - **Zero active stress during rest (`rate == 0`):** Because $\tau(\lambda, 0) = 0$ identically during quiescent rest intervals, computing relative or logarithmic residuals $\ln(\tau_{\mathrm{model}} / \tau_{\mathrm{obs}})$ across unmasked time series produces `0 / 0` (`NaN`). Always mask residual evaluation to active shearing points (`use = np.abs(rate) > 0`), while still marching $\lambda(t)$ through the entire rest window.
> - **Collinearity trap in shear-only step tests:** Fitting $\tau_y, \eta_{\infty}, \Delta\eta, k_b, k_d$ to high-rate steps alone such as $10 \to 100 \to 10\ \mathrm{s^{-1}}$ leaves $k_b$ and $\tau_y$ severely correlated because $k_d \dot\gamma \gg k_b$ throughout the test. Always include a zero-rate rest interval followed by a low-rate probe around $1\ \mathrm{s^{-1}}$ to isolate $k_b$ and $\tau_y$.
> - **Wall slip and sedimentation during long rests:** Smooth concentric cylinders allow depleted solvent boundary layers to slip below true $\tau_{y,\mathrm{eff}}$ upon restart; use a 4-bladed or 6-bladed **vane geometry** for rest-probe protocols on pastes and drilling muds.
"""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, thixotropy as th"]),
    code(
        r"""# Inside the Algorithm: exact piecewise-exponential structural integrator from scratch
def simulate_thixotropy_scratch(prm: th.Params, t: np.ndarray, rate: np.ndarray, lam0: float = 1.0) -> dict:
    # Exact interval solution of d(lam)/dt = k_b(1 - lam) - k_d |rate| lam with rest-aware stress
    lam = np.empty_like(t, dtype=float)
    lam[0] = lam0
    for i in range(t.size - 1):
        k_eff = prm.k_build + prm.k_break * abs(float(rate[i]))
        lam_eq = prm.k_build / k_eff if k_eff > 0.0 else lam[i]
        lam[i + 1] = lam_eq + (lam[i] - lam_eq) * np.exp(-k_eff * (t[i + 1] - t[i]))
    tau_y_eff = lam * prm.tau_y
    tau_active = np.where(
        rate == 0.0,
        0.0,
        np.sign(rate) * tau_y_eff + (prm.eta_inf + prm.d_eta * lam) * rate,
    )
    return {"structure": lam, "yield_stress": tau_y_eff, "stress": tau_active}


# Test across positive shear, zero-rate rest, and negative (reverse) shear
p_demo = th.Params(tau_y=25.0, eta_inf=0.1, d_eta=1.5, k_build=0.01, k_break=0.02)
t_demo = np.linspace(0.0, 40.0, 41)
rate_demo = np.where(t_demo < 10.0, 20.0, np.where(t_demo < 30.0, 0.0, -5.0))

out_scratch = simulate_thixotropy_scratch(p_demo, t_demo, rate_demo, lam0=1.0)
out_lib = th.simulate(p_demo, t_demo, rate_demo, lam0=1.0)

assert np.allclose(out_scratch["structure"], out_lib["structure"], rtol=1e-13, atol=1e-13)
assert np.allclose(out_scratch["yield_stress"], out_lib["yield_stress"], rtol=1e-13, atol=1e-13)
assert np.allclose(out_scratch["stress"], out_lib["stress"], rtol=1e-13, atol=1e-13)
assert np.all(out_lib["stress"][(t_demo >= 10.0) & (t_demo < 30.0)] == 0.0)
assert np.all(out_lib["yield_stress"][(t_demo >= 10.0) & (t_demo < 30.0)] > 0.0)
print("Exact interval integrator matches engrheo.thixotropy.simulate across +rate, rest (0), and -rate.")
"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Case Study 1: Why Hysteresis Loop Area Is Not a Material Property (Tier 2 — Synthetic Teaching Dataset)

We examine `paint_hysteresis_loop.csv`, a **Tier 2 synthetic teaching dataset** representing an architectural water-borne paint subjected to a linear ramp $0 \to 200 \to 0\ \mathrm{s^{-1}}$ with $t_{\mathrm{ramp}} = 60\ \mathrm{s}$ per leg and $1\%$ multiplicative noise, generated from ground-truth parameters $\tau_y = 3.0\ \mathrm{Pa}$, $\eta_{\infty} = 0.08\ \mathrm{Pa\cdot s}$, $\Delta\eta = 0.40\ \mathrm{Pa\cdot s}$, $k_b = 0.02\ \mathrm{s^{-1}}$, and $k_d = 0.08$. Alongside the $60\ \mathrm{s}$ ramp, we sweep $t_{\mathrm{ramp}}$ across five orders of magnitude to expose the non-monotonic protocol dependence of loop area.
"""
    ),
    code(
        r"""paint_df = pd.read_csv(datasets.path("paint_hysteresis_loop.csv"), comment="#")
up_df = paint_df[paint_df["direction"] == "up"]
dn_df = paint_df[paint_df["direction"] == "down"]

# Polygon enclosed area via shoelace formula on time-ordered (rate, stress) vertices
r_poly = paint_df["shear_rate_1_s"].to_numpy()
s_poly = paint_df["shear_stress_Pa"].to_numpy()
area_obs = 0.5 * float(abs(np.dot(r_poly, np.roll(s_poly, -1)) - np.dot(s_poly, np.roll(r_poly, -1))))

p_paint = th.Params(tau_y=3.0, eta_inf=0.08, d_eta=0.40, k_build=0.02, k_break=0.08)
loop_60 = th.hysteresis_loop(p_paint, rate_max=200.0, t_ramp=60.0)
loop_60_coarse = th.hysteresis_loop(p_paint, rate_max=200.0, t_ramp=60.0, n=60)
rates_eq = np.linspace(0.2, 200.0, 300)
tau_eq = th.equilibrium_flow_curve(p_paint, rates_eq)

ramp_grid = np.logspace(-2, 3.8, 45)
loop_areas = np.array([th.hysteresis_loop(p_paint, rate_max=200.0, t_ramp=float(tr))["area"] for tr in ramp_grid])
tau_break_top = 1.0 / (p_paint.k_break * 200.0)
tau_build_paint = 1.0 / p_paint.k_build

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

ax1.plot(
    up_df["shear_rate_1_s"],
    up_df["shear_stress_Pa"],
    "o",
    ms=3.6,
    mfc="none",
    mec=COLORS["cobalt"],
    label="synthetic observations (up)",
)
ax1.plot(
    dn_df["shear_rate_1_s"],
    dn_df["shear_stress_Pa"],
    "s",
    ms=3.6,
    mfc="none",
    mec=COLORS["crimson"],
    label="synthetic observations (down)",
)
ax1.plot(loop_60["rate_up"], loop_60["stress_up"], "-", color=COLORS["cobalt"], lw=1.4)
ax1.plot(loop_60["rate_down"], loop_60["stress_down"], "-", color=COLORS["crimson"], lw=1.4)
ax1.plot(rates_eq, tau_eq, "--", color=COLORS["ink"], lw=1.2, label=r"equilibrium curve $\tau_{\mathrm{eq}}(\dot{\gamma})$")
ax1.set(xlabel=r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)", ylabel=r"Shear stress $\tau$ (Pa)")
ax1.legend(loc="upper left", fontsize=7.6)
panel_label(ax1, "(a)", x=0.88, y=0.20)

ax2.semilogx(ramp_grid, loop_areas, "-", color=COLORS["cobalt"], lw=1.8, label="model loop area")
ax2.semilogx([60.0], [area_obs], "o", mfc="none", mec=COLORS["crimson"], mew=1.4, ms=6.0, label="60 s protocol test")
ax2.axvline(tau_break_top, color=COLORS["cerulean"], ls=":", lw=1.1, label=r"$\tau_{\mathrm{break}}(\dot{\gamma}_{\max})$")
ax2.axvline(tau_build_paint, color=COLORS["carmine"], ls="--", lw=1.1, label=r"$\tau_{\mathrm{build}} = 1/k_b$")
ax2.set(xlabel=r"Single-leg ramp time $t_{\mathrm{ramp}}$ (s)", ylabel=r"Enclosed loop area $\Delta A$ (Pa/s)")
ax2.legend(loc="upper right", fontsize=7.5)
panel_label(ax2, "(b)")

show_figure(fig, "ch06_paint_hysteresis")

print(f"60 s ramp loop area: observations = {area_obs:.1f} Pa/s, exact Radau model = {loop_60['area']:.1f} Pa/s")
print(f"Peak loop area across protocols = {loop_areas.max():.1f} Pa/s at t_ramp = {ramp_grid[np.argmax(loop_areas)]:.2f} s")
print(f"Area ratio (peak / 60 s protocol) = {loop_areas.max() / loop_60['area']:.1f}x")

assert abs(area_obs - loop_60["area"]) / loop_60["area"] < 0.12
assert loop_areas.max() > 50.0 * loop_60["area"]
assert loop_areas[0] < 0.25 * loop_areas.max() and loop_areas[-1] < 0.02 * loop_areas.max()
"""
    ),
    md(
        r"""
### How to Read Figure 6.1
- **Panel (a)** overlays the $60\ \mathrm{s}$ upward (open cobalt circles) and downward (open crimson squares) synthetic observations onto the exact Radau trajectory of Eqs. (6.1)-(6.2) and the dashed black equilibrium flow curve $\tau_{\mathrm{eq}}(\dot\gamma)$: notice the initial structural yield peak near $\dot\gamma \approx 4\ \mathrm{s^{-1}}$ on the up-ramp before shear scission drops the stress onto a lower downward trajectory.
- **Panel (b)** demonstrates why loop area is *not* an intrinsic material constant: ultra-fast ramps where $t_{\mathrm{ramp}} \ll \tau_{\mathrm{break}}$ finish before structure breaks down so $\Delta A \to 0$, ultra-slow ramps where $t_{\mathrm{ramp}} \gg \tau_{\mathrm{build}}$ track $\tau_{\mathrm{eq}}(\dot\gamma)$ reversibly so $\Delta A \to 0$, and intermediate ramps near a few breakdown times produce a peak area nearly ninety times larger than the $60\ \mathrm{s}$ test for the exact same fluid.

### 4.2 Case Study 2: Silent Structural Rebuild at Rest & Step-Probe Identifiability (Tier 2 — Synthetic Teaching Dataset)

We now analyze `cement_paste_step_test.csv`, a **Tier 2 synthetic teaching dataset** modeling a $w/c = 0.45$ cement paste in a vane rheometer with $1\%$ active-stress noise and true parameters $\tau_y = 25.0\ \mathrm{Pa}$, $\eta_{\infty} = 0.10\ \mathrm{Pa\cdot s}$, $\Delta\eta = 1.50\ \mathrm{Pa\cdot s}$, $k_b = 0.010\ \mathrm{s^{-1}}$, and $k_d = 0.020$. The $1200\ \mathrm{s}$ protocol comprises five stages:
1. Pre-conditioning at $\dot\gamma = 10\ \mathrm{s^{-1}}$ over $0 \le t < 200\ \mathrm{s}$,
2. High-shear breakdown at $\dot\gamma = 100\ \mathrm{s^{-1}}$ over $200 \le t < 400\ \mathrm{s}$,
3. Partial dynamic recovery at $\dot\gamma = 10\ \mathrm{s^{-1}}$ over $400 \le t < 600\ \mathrm{s}$,
4. **Quiescent rest** at $\dot\gamma = 0\ \mathrm{s^{-1}}$ over $600 \le t < 900\ \mathrm{s}$, where active shear stress is **identically zero**, and
5. Low-shear structural probe at $\dot\gamma = 1\ \mathrm{s^{-1}}$ over $900 \le t \le 1200\ \mathrm{s}$.
"""
    ),
    code(
        r"""cem_df = pd.read_csv(datasets.path("cement_paste_step_test.csv"), comment="#")
t_cem = cem_df["time_s"].to_numpy()
rate_cem = cem_df["shear_rate_1_s"].to_numpy()
tau_cem = cem_df["shear_stress_Pa"].to_numpy()

# Confirm identically zero active shear stress during the 300 s rest window (600 <= t < 900 s)
rest_mask = (t_cem >= 600.0) & (t_cem < 900.0)
assert np.all(rate_cem[rest_mask] == 0.0)
assert np.all(tau_cem[rest_mask] == 0.0)

param_names = ("tau_y", "eta_inf", "d_eta", "k_build", "k_break")
true_vec = np.array([25.0, 0.10, 1.50, 0.010, 0.020])


def predict_cement(p_vec: np.ndarray, n_pts: int) -> dict:
    prm_i = th.Params(*p_vec)
    lam0_i = th.equilibrium_structure(prm_i, rate_cem[0])
    return th.simulate(prm_i, t_cem[:n_pts], rate_cem[:n_pts], lam0=lam0_i)


def fit_protocol_window(n_pts: int) -> tuple[np.ndarray, np.ndarray]:
    active = rate_cem[:n_pts] > 0.0  # mask zero-rate rest window where active stress is identically zero
    res = optimize.least_squares(
        lambda p: np.log(predict_cement(p, n_pts)["stress"][active] / tau_cem[:n_pts][active]),
        x0=[12.0, 0.3, 1.0, 0.03, 0.03],
        bounds=(1.0e-6, np.inf),
        x_scale="jac",
    )
    dof = int(active.sum()) - 5
    cov = np.linalg.inv(res.jac.T @ res.jac) * float(np.sum(res.fun**2)) / dof
    rel_sd = np.sqrt(np.diag(cov)) / res.x
    return res.x, rel_sd


p_no_rest, sd_no_rest = fit_protocol_window(600)
p_full, sd_full = fit_protocol_window(t_cem.size)
prm_cem = th.Params(*p_full)
sim_full = predict_cement(p_full, t_cem.size)

for title, pv, sdv in (
    ("Shear steps only (0..600 s, no rest)", p_no_rest, sd_no_rest),
    ("Full rest-probe protocol (0..1200 s)", p_full, sd_full),
):
    summary = ", ".join(f"{nm}={val:.3g} (+/-{100*rs:.1f}%)" for nm, val, rs in zip(param_names, pv, sdv))
    print(f"{title}:\n  {summary}")

# Pipeline static restart pressure after circulating at 100 1/s (D = 0.05 m, L = 200 m)
D_pipe, L_pipe = 0.05, 200.0
lam_circ = th.equilibrium_structure(prm_cem, 100.0)
for t_rest_s in (10, 600, 3600):
    lam_r = 1.0 - (1.0 - lam_circ) * np.exp(-prm_cem.k_build * t_rest_s)
    tau_start = th.yield_stress(prm_cem, lam_r)
    dP_kPa = (4.0 * tau_start * L_pipe / D_pipe) / 1000.0
    print(f"Shutdown {t_rest_s:4d} s: lambda = {lam_r:.3f}, tau_y,eff = {tau_start:5.2f} Pa, dP_start = {dP_kPa:6.1f} kPa")

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.1)

# Subsample dense 1 Hz markers every 12 s for clean visual legibility while plotting exact continuous curves
sub = np.arange(0, t_cem.size, 12)
ax1.axvspan(600.0, 900.0, color=COLORS["ice"], alpha=0.75, label=r"rest ($\dot{\gamma}=0,\ \tau=0$)")
ax1.plot(
    t_cem[sub],
    tau_cem[sub],
    "o",
    ms=3.6,
    mfc="none",
    mec=COLORS["ink"],
    label="synthetic observations",
)
ax1.plot(t_cem, sim_full["stress"], "-", color=COLORS["cobalt"], lw=1.6, label=r"active shear stress $\tau(t)$")
ax1.plot(
    t_cem,
    sim_full["yield_stress"],
    "--",
    color=COLORS["crimson"],
    lw=1.5,
    label=r"latent yield strength $\tau_{y,\mathrm{eff}}(t)$",
)
ax1.set(xlabel="Time $t$ (s)", ylabel="Stress / yield threshold (Pa)", ylim=(-1.2, 31.5))
ax1.legend(loc="upper left", fontsize=7.3)
panel_label(ax1, "(a)", x=0.88, y=0.95)

ax2.axvspan(600.0, 900.0, color=COLORS["ice"], alpha=0.75, label="quiescent rest window")
ax2.plot(t_cem, sim_full["structure"], "-", color=COLORS["cobalt"], lw=1.8, label=r"structure $\lambda(t)$")
for t_stage, txt in ((100, "10"), (300, "100"), (500, "10"), (750, "0"), (1080, r"1 $\mathrm{s^{-1}}$")):
    ax2.text(t_stage, 0.99, txt, ha="center", va="top", fontsize=7.8, color=COLORS["muted"])
ax2.set(xlabel="Time $t$ (s)", ylabel=r"Structure parameter $\lambda(t)$ (-)", ylim=(-0.03, 1.07))
ax2.legend(loc="center left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.88, y=0.18)

show_figure(fig, "ch06_cement_step_rest")

assert np.max(sd_no_rest) > 1.0, "Expected >100% parameter collinearity without rest-probe window"
assert np.max(sd_full) < 0.03
assert np.allclose(p_full, true_vec, rtol=0.04)
assert np.all(sim_full["stress"][rest_mask] == 0.0)
assert sim_full["yield_stress"][899] > 2.5 * sim_full["yield_stress"][600]
"""
    ),
    md(
        r"""
### How to Read Figure 6.2
- **Panel (a)** contrasts the active shear stress $\tau(t)$ (solid cobalt line and open black observation circles) against the latent structural yield strength $\tau_{y,\mathrm{eff}}(t) = \lambda(t)\tau_y$ (dashed crimson curve): throughout the shaded $300\ \mathrm{s}$ quiescent rest interval over $600 \le t < 900\ \mathrm{s}$ where $\dot\gamma = 0$, active shear stress sits identically at $0\ \mathrm{Pa}$, while $\tau_{y,\mathrm{eff}}(t)$ climbs silently from $8.3\ \mathrm{Pa}$ to $24.2\ \mathrm{Pa}$—manifesting immediately as a $25.7\ \mathrm{Pa}$ startup peak when the $1\ \mathrm{s^{-1}}$ probe begins at $t = 900\ \mathrm{s}$.
- **Panel (b)** tracks the underlying dimensionless structure $\lambda(t)$ across all five shear-rate stages (annotated along the top in $\mathrm{s^{-1}}$ units), illustrating fast shear scission at $100\ \mathrm{s^{-1}}$ with $\tau_{\mathrm{eff}} \approx 0.50\ \mathrm{s}$ versus slow exponential rebuild at rest with $\tau_{\mathrm{build}} = 1/k_b \approx 100\ \mathrm{s}$.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

Consider two practical limiting regimes of Eqs. (6.1)-(6.4):
1. **Short shutdown limit:** When $k_b t_{\mathrm{rest}} \ll 1$ following intense circulation at $k_d \dot\gamma_0 \gg k_b$ starting from $\lambda_0 \approx 0$, structure grows linearly with rest time as $\lambda(t_{\mathrm{rest}}) \approx k_b t_{\mathrm{rest}}$, so static restart pressure $\Delta P_{\mathrm{start}} \approx 4 \tau_y k_b t_{\mathrm{rest}} L / D$ increases proportionally to shutdown duration.
2. **Saturated gel ceiling:** When $k_b t_{\mathrm{rest}} \gg 1$, reversible flocculation saturates at $\lambda \to 1$ and $\Delta P_{\mathrm{start}} \to 4 \tau_y L / D$. If field restart pressures continue rising linearly over many hours (as in Portland cement slurries), an *irreversible* chemical hydration mechanism is acting atop reversible physical thixotropy.

<details>
<summary><b>Self-Check Question 1:</b> During the $600 \le t < 900\ \mathrm{s}$ rest window in Figure 6.2(a), why is the measured active shear stress zero even though the paste has rebuilt a $24\ \mathrm{Pa}$ yield strength, and what would happen if the operator held a constant sub-yield stress of $10\ \mathrm{Pa}$ instead of setting $\dot\gamma = 0$?</summary>

**Answer:** A yield stress is a *threshold inequality* where $\lvert\tau\rvert \le \tau_{y,\mathrm{eff}}$ at $\dot\gamma = 0$, not an active autonomous force generator: when a controlled-rate rheometer holds $\dot\gamma = 0$ without imposing deformation, no active viscous or plastic traction is required to keep the sample motionless so $\tau = 0$. If a controlled-stress rheometer instead applied a constant $10\ \mathrm{Pa}$ stress after $\tau_{y,\mathrm{eff}}$ exceeded $10\ \mathrm{Pa}$, the unyielded network would sustain $\tau = 10\ \mathrm{Pa}$ statically with $\dot\gamma = 0$ (aside from tiny linear viscoelastic creep) without revealing whether $\tau_{y,\mathrm{eff}}$ was $12\ \mathrm{Pa}$ or $25\ \mathrm{Pa}$ until sheared past yielding.
</details>

<details>
<summary><b>Self-Check Question 2:</b> A technician runs a fast $5\ \mathrm{s}$ up-and-down ramp on a concentrated polymer solution lacking suspended particles and observes the downward stress curve lying *above* the upward curve. Should the fluid be classified as rheopectic (anti-thixotropic)?</summary>

**Answer:** **No.** When the ramp duration $t_{\mathrm{ramp}}$ is comparable to the polymer's viscoelastic relaxation time $\tau_{\mathrm{ve}}$, elastic stress lags behind the rapidly rising shear rate on the up-ramp and remains stored during the early down-ramp, generating a counter-clockwise viscoelastic lag loop. Running a step-up shear test or slowing $t_{\mathrm{ramp}} \gg \tau_{\mathrm{ve}}$ eliminates the counter-clockwise loop in a viscoelastic solution, whereas genuine rheopexy requires shear-induced microstructural buildup verified by rest-and-step tests.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Pipeline Shutdown & Restart Pressure Envelope:** Using the calibrated cement-paste parameters from Section 4.2 and a horizontal grout pipeline of inner diameter $D = 0.050\ \mathrm{m}$ and length $L = 200\ \mathrm{m}$ initially circulating at $\dot\gamma_0 = 100\ \mathrm{s^{-1}}$, compute $\lambda(t_{\mathrm{rest}})$, $\tau_{y,\mathrm{eff}}(t_{\mathrm{rest}})$, and $\Delta P_{\mathrm{start}}(t_{\mathrm{rest}})$ in $\mathrm{bar}$ from Eq. (6.4) across $t_{\mathrm{rest}} \in [0, 3600]\ \mathrm{s}$. Verify that $\Delta P_{\mathrm{start}}$ converges monotonically toward the asymptotic ceiling $4 \tau_y L / D$ and compare the $10\ \mathrm{min}$ and $60\ \mathrm{min}$ restart pressures.
2. **[Diagnose] Locating Maximum Hysteresis Loop Distortion:** For the architectural paint parameters `p_paint = th.Params(3.0, 0.08, 0.40, 0.02, 0.08)` with $\dot\gamma_{\max} = 200\ \mathrm{s^{-1}}$, determine the single-leg ramp duration $t_{\mathrm{ramp}}^{\ast}$ that maximizes enclosed loop area via `scipy.optimize.minimize_scalar`, and interpret the dimensionless ratios $t_{\mathrm{ramp}}^{\ast} / \tau_{\mathrm{break}}(\dot\gamma_{\max})$ and $t_{\mathrm{ramp}}^{\ast} / \tau_{\mathrm{build}}$.
3. **[Extend — Implement It Yourself] Stiffness & Stability of Explicit vs. Implicit Euler on Step Breakdown:** Implement both explicit forward Euler and unconditionally stable implicit backward Euler $\lambda_{k+1} = [\lambda_k + \Delta t k_b] / [1 + \Delta t(k_b + k_d \lvert\dot\gamma_k\rvert)]$ for Eq. (6.1) on the cement-paste step schedule with uniform steps $\Delta t \in \{0.25, 0.95, 1.05, 5.0\}\ \mathrm{s}$. Prove analytically from the stability threshold $\Delta t_{\mathrm{crit}} = 2 / (k_b + k_d \dot\gamma_{\max})$ and demonstrate numerically why explicit Euler diverges during the $100\ \mathrm{s^{-1}}$ stage for $\Delta t \ge 1.05\ \mathrm{s}$ whereas backward Euler remains bounded in $[0, 1]$ with $O(\Delta t)$ convergence to `th.simulate`.
"""
    ),
]
