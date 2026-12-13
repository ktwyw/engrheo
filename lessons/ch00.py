"""Chapter 00: Python for Rheology Data and Unit Discipline."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(0)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Every industrial rheology workflow begins with an exported text file from a rotational or capillary instrument and ends with a formulation, quality-control, or process-design decision. Between those two points lie silent failure modes that invalidate engineering calculations before any constitutive model is fitted: millipascal-seconds mistaken for pascal-seconds, revolutions per minute substituted for radians per second, linear interpolation applied across logarithmic decades, or low-torque noise treated as a zero-shear plateau.

In this opening chapter we establish repeatable Python data-hygiene habits on a realistic rotational-rheometry export for an aqueous $0.5\ \mathrm{wt\%}$ xanthan gum thickener. In accordance with our four-tier verification taxonomy, we explicitly note that `xanthan_flow_curve.csv` is a **Tier 2 — Synthetic Teaching Dataset** generated from a known Carreau fluid — with $\eta_0 = 35\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$, $\lambda = 12\ \mathrm{s}$, and $n = 0.25$ — sheared in a cone-and-plate fixture of radius $R = 25\ \mathrm{mm}$ and cone angle $\beta = 1.0^{\circ}$ with $2\%$ lognormal torque scatter. Working with a known ground truth allows us to separate physical material behavior from numerical differentiation and interpolation errors.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Convert raw rotational instrument signals $(M, \Omega)$ into strict SI shear stress $\tau$ and shear rate $\dot\gamma$, explain why multi-decade viscosity data require logarithmic coordinates, and relate the local logarithmic slope $d\ln\eta / d\ln\dot\gamma$ to the power-law exponent $n$.
- **Algorithmic & Practical:** Implement uneven-grid second-order logarithmic differentiation, log-linear power-law regression, and log-log interpolation from scratch in NumPy and pandas.
- **Verification:** Audit exported CSV columns for internal mechanical consistency — checking $\eta = \tau / \dot\gamma$ and $\tau = 3M / (2\pi R^3)$ — and verify custom numerical routines against `np.gradient` and `engrheo.fitting.fit_flow_curve`.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Cone-and-Plate Signal Conversion and Unit Consistency

A rotational rheometer does not directly sense stress or strain rate; its transducer records shaft torque $M$ and angular speed $\Omega$. For a cone of radius $R$ making a small angle $\beta$ (in radians, typically $\beta \le 4^{\circ}$ in practice) against a flat stationary plate, the local gap grows linearly with radial coordinate $r$ as $h(r) = r\tan\beta \approx r\beta$. Consequently, the local tangential speed $\Omega r$ divided by the local gap $r\beta$ produces a spatially uniform shear rate across the entire sample:

$$\dot\gamma = \frac{\Omega}{\beta} \tag{0.1}$$

Integrating the shear traction $\tau$ over differential rings of area $2\pi r\ dr$ with moment arm $r$ yields total torque $M = \int_0^R \tau \cdot 2\pi r^2\ dr = \frac{2}{3}\pi R^3 \tau$, so the uniform shear stress and apparent shear viscosity are:

$$\tau = \frac{3M}{2\pi R^3}, \qquad \eta(\dot\gamma) = \frac{\tau}{\dot\gamma} \tag{0.2}$$

Equations (0.1)-(0.2) provide two mandatory consistency checks on every exported CSV table before plotting or curve fitting:
1. **Kinematic-constitutive ratio:** Does the tabulated viscosity column satisfy $\eta = \tau / \dot\gamma$ in strict SI units $(\mathrm{Pa\cdot s} = \mathrm{Pa} / \mathrm{s^{-1}})$, or was viscosity exported in $\mathrm{mPa\cdot s}$ (centipoise, where $1\ \mathrm{cP} = 1\ \mathrm{mPa\cdot s} = 10^{-3}\ \mathrm{Pa\cdot s}$ holds)?
2. **Torque-stress factor:** Does the tabulated shear stress match Eq. (0.2) given the header geometry $R$ and raw torque $M$ (often exported in $\mathrm{\mu N\cdot m}$ or $\mathrm{mN\cdot m}$ rather than $\mathrm{N\cdot m}$ units)?

### 2.2 Logarithmic Coordinates, Local Slopes, and Log-Log Interpolation

Formulated fluids routinely experience shear rates from $\dot\gamma \sim 10^{-2}\ \mathrm{s^{-1}}$ (sedimentation and storage) to $\dot\gamma \sim 10^{3}\ \mathrm{s^{-1}}$ (pumping and dosing). In a power-law shear-thinning regime where $\tau = K\dot\gamma^n$ and $\eta = K\dot\gamma^{n-1}$, taking natural logarithms linearizes both curves:

$$\ln\tau = \ln K + n\ln\dot\gamma, \qquad \frac{d\ln\eta}{d\ln\dot\gamma} = \frac{d\ln\tau}{d\ln\dot\gamma} - 1 = n - 1 \tag{0.3}$$

Near the zero-shear Newtonian plateau $(\eta \to \eta_0)$, the logarithmic viscosity slope approaches $0$; deep in the shear-thinning regime, it settles near $n - 1 < 0$. For the same reason, estimating viscosity between discrete test rates $(\dot\gamma_k, \eta_k)$ and $(\dot\gamma_{k+1}, \eta_{k+1})$ by linear interpolation in $(\dot\gamma, \eta)$ introduces systematic positive chord bias because $\eta(\dot\gamma)$ is convex on linear axes, whereas linear interpolation in $(\ln\dot\gamma, \ln\eta)$ is exact for any local power law:

$$\ln\eta_{\mathrm{log}}(\dot\gamma_{\ast}) = \ln\eta_k + \frac{\ln\dot\gamma_{\ast} - \ln\dot\gamma_k}{\ln\dot\gamma_{k+1} - \ln\dot\gamma_k}\left(\ln\eta_{k+1} - \ln\eta_k\right) \tag{0.4}$$

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Common Instrument Export Unit |
| :--- | :--- | :--- | :--- |
| $M$ | Shaft torque | $\mathrm{N\cdot m}$ | $\mathrm{\mu N\cdot m} = 10^{-6}\ \mathrm{N\cdot m}$, $\mathrm{mN\cdot m} = 10^{-3}\ \mathrm{N\cdot m}$ |
| $\Omega$ | Angular velocity | $\mathrm{rad\cdot s^{-1}}$ | $\mathrm{rpm}$, via $\Omega = 2\pi N_{\mathrm{rpm}} / 60$ |
| $R, \beta$ | Cone radius and cone angle | $\mathrm{m}$, $\mathrm{rad}$ | $\mathrm{mm}$, degrees via $\beta = \beta_{\mathrm{deg}}\pi / 180$ |
| $\dot\gamma$ | Shear rate | $\mathrm{s^{-1}}$ | $\mathrm{1/s}$ |
| $\tau$ | Shear stress | $\mathrm{Pa}$ | $\mathrm{Pa}$, $\mathrm{dyn\cdot cm^{-2}} = 0.1\ \mathrm{Pa}$ |
| $\eta$ | Apparent shear viscosity $\tau/\dot\gamma$ | $\mathrm{Pa\cdot s}$ | $\mathrm{mPa\cdot s}$ or $\mathrm{cP}$ |
| $K, n$ | Power-law consistency and flow index | $\mathrm{Pa\cdot s^n}$, $-$ | $-$ |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### 3.1 Second-Order Logarithmic Differentiation on Uneven Grids

Rheometers usually sweep shear rate on a geometric grid (for instance, $5$ or $6$ points per decade), which is uniform in $x = \ln\dot\gamma$ until points are dropped due to low-torque filtering or unsteady-state flags. To evaluate the local slope $d y / d x$ where $y = \ln\eta$ on an arbitrary strictly increasing grid $x_0 < x_1 < \dots < x_{N-1}$, `np.gradient(y, x)` fits a three-point Lagrange parabola through $(x_{i-1}, y_{i-1})$, $(x_i, y_i)$, and $(x_{i+1}, y_{i+1})$. Let $h_1 = x_i - x_{i-1}$ and $h_2 = x_{i+1} - x_i$. Differentiating the Lagrange interpolant at $x_i$ yields the non-uniform central-difference stencil:

$$\left.\frac{dy}{dx}\right|_{x_i} \approx \frac{h_1^2 y_{i+1} + (h_2^2 - h_1^2) y_i - h_2^2 y_{i-1}}{h_1 h_2 (h_1 + h_2)} \tag{0.5}$$

When the logarithmic grid is uniform $(h_1 = h_2 = h)$, Eq. (0.5) reduces immediately to $(y_{i+1} - y_{i-1}) / (2h)$.

> **Numerical & Experimental Watch-Outs:**
> - **Always inspect header comment lines before parsing:** Ignoring `#` metadata rows hides fixture radius, cone angle, temperature, and unit prefixes (`mPa s` vs. `Pa s`).
> - **Noise amplification in local slopes:** Numerical differentiation multiplies relative torque scatter $\sigma_{\ln\tau}$ by $O(1/h)$. With $6$ points per decade $(h = \ln(10)/6 \approx 0.38)$ and $2\%$ stress noise, pointwise slopes fluctuate by $\pm 0.04$; report regime exponents by regression over a multi-point window rather than a single finite-difference point.
> - **Never apply linear `np.interp` across logarithmic spacing:** Between $\dot\gamma = 46.4\ \mathrm{s^{-1}}$ and $68.1\ \mathrm{s^{-1}}$, linear interpolation overpredicts shear-thinning viscosity systematically; across a full decade gap, the error exceeds $25\%$.
"""
    ),
    setup_cell(["from engrheo import datasets, fitting, geometry, models"]),
    code(
        r"""# 1. Inspect raw file header comments and load the Tier 2 synthetic dataset
csv_path = datasets.path("xanthan_flow_curve.csv")
with open(csv_path, encoding="utf-8") as fh:
    header_preview = "".join(fh.readlines()[:5])
print(header_preview.strip())

df = pd.read_csv(csv_path, comment="#")
rate = df["shear_rate_1_s"].to_numpy()
tau = df["shear_stress_Pa"].to_numpy()
eta = df["viscosity_Pa_s"].to_numpy()
torque = df["torque_Nm"].to_numpy()

# 2. Audit internal SI mechanical consistency (Tier 1 algebraic identity check up to CSV rounding)
R_cone = 25.0e-3
beta_rad = np.radians(1.0)
omega_rad_s = rate * beta_rad
tau_from_M, rate_from_omega = geometry.cone_plate(torque, omega_rad_s, R=R_cone, theta=beta_rad)

rel_eta_err = float(np.max(np.abs(eta - tau / rate) / eta))
rel_tau_err = float(np.max(np.abs(tau_from_M - tau) / tau))
print(f"Loaded {len(df)} points spanning [{rate.min():.3g}, {rate.max():.3g}] 1/s")
print(f"Max relative |eta - tau/rate| / eta      : {rel_eta_err:.3e}")
print(f"Max relative |3M/(2 pi R^3) - tau| / tau : {rel_tau_err:.3e}")
assert rel_eta_err < 1.0e-4
assert rel_tau_err < 1.0e-4

# 3. Transparent uneven-grid 3-point Lagrange slope vs np.gradient (Tier 1 exact stencil match)
x_ln = np.log(rate)
y_ln = np.log(eta)
h1 = x_ln[1:-1] - x_ln[:-2]
h2 = x_ln[2:] - x_ln[1:-1]
slope_manual = (h1**2 * y_ln[2:] + (h2**2 - h1**2) * y_ln[1:-1] - h2**2 * y_ln[:-2]) / (
    h1 * h2 * (h1 + h2)
)
slope_np = np.gradient(y_ln, x_ln)
stencil_diff = float(np.max(np.abs(slope_manual - slope_np[1:-1])))
print(f"Max |manual Lagrange slope - np.gradient| : {stencil_diff:.3e}")
assert np.allclose(slope_manual, slope_np[1:-1], rtol=1e-13, atol=1e-13)"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

We now perform two quantitative analyses on the Tier 2 synthetic xanthan gum flow curve:
1. **High-rate power-law regression** for $\dot\gamma > 10\ \mathrm{s^{-1}}$: Comparing ordinary least squares in $(\ln\dot\gamma, \ln\tau)$ via `np.polyfit` against `fitting.fit_flow_curve(..., "power_law")` and checking recovery of the generating Carreau high-rate exponent $n_{\mathrm{true}} = 0.25$.
2. **Scale-consistent interpolation:** Comparing linear-axis chord interpolation against log-log interpolation (Eq. 0.4) against the exact underlying Carreau viscosity curve at intermediate and decimated grids.
"""
    ),
    code(
        r"""# High-rate power-law window (rate > 10 1/s, deep in the shear-thinning regime: lambda * rate > 120)
high_mask = rate > 10.0
n_poly, lnK_poly = np.polyfit(np.log(rate[high_mask]), np.log(tau[high_mask]), 1)
K_poly = float(np.exp(lnK_poly))
pl_fit = fitting.fit_flow_curve(rate[high_mask], tau[high_mask], "power_law")

print(pl_fit)
assert np.isclose(n_poly, pl_fit.params["n"], rtol=1e-10)
assert np.isclose(K_poly, pl_fit.params["K"], rtol=1e-10)
# Tier 2 synthetic recovery check against ground-truth Carreau exponent n = 0.25
assert abs(pl_fit.params["n"] - 0.25) < 0.03

# Compare linear vs log-log interpolation on a decimated 1-point-per-decade subgrid
sub_idx = np.arange(0, rate.size, 6)  # 0.01, 0.1, 1, 10, 100, 1000 1/s
target_rate = 30.0
eta_true_30 = float(models.viscosity("carreau", target_rate, 35.0, 0.002, 12.0, 0.25))
eta_lin_30 = float(np.interp(target_rate, rate[sub_idx], eta[sub_idx]))
eta_log_30 = float(np.exp(np.interp(np.log(target_rate), np.log(rate[sub_idx]), np.log(eta[sub_idx]))))

err_lin = abs(eta_lin_30 - eta_true_30) / eta_true_30
err_log = abs(eta_log_30 - eta_true_30) / eta_true_30
print(f"\nAt 30 1/s (1-decade grid): true = {eta_true_30:.4f} Pa s")
print(f"  Linear interpolation : {eta_lin_30:.4f} Pa s (relative error {100*err_lin:.1f}%)")
print(f"  Log-log interpolation: {eta_log_30:.4f} Pa s (relative error {100*err_log:.1f}%)")
assert err_log < 0.04 and err_lin > 5.0 * err_log

# Figure 0.1: Linear vs Log-Log Viscosity Representation
rate_fine = np.logspace(-2, 3, 300)
eta_true_fine = models.viscosity("carreau", rate_fine, 35.0, 0.002, 12.0, 0.25)

fig1, (ax1a, ax1b) = figure(1, 2, width=7.2, height=3.0)
ax1a.plot(
    rate, eta, "o", color=COLORS["cobalt"], mfc="white", mew=1.3,
    label="synthetic observations (Tier 2)"
)
ax1a.plot(rate_fine, eta_true_fine, "-", color=COLORS["ink"], lw=1.3, label="generating Carreau truth")
ax1a.set_ylim(-1.5, 41.0)
ax1a.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1a.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1a.legend(loc="upper right")
panel_label(ax1a, "(a)", x=0.10, y=0.95)

ax1b.loglog(
    rate, eta, "o", color=COLORS["cobalt"], mfc="white", mew=1.3,
    label="synthetic observations (Tier 2)"
)
ax1b.loglog(rate_fine, eta_true_fine, "-", color=COLORS["ink"], lw=1.3, label="generating Carreau truth")
ax1b.loglog(
    rate_fine[rate_fine >= 5.0],
    pl_fit.predict_viscosity(rate_fine[rate_fine >= 5.0]),
    "--", color=COLORS["crimson"], lw=1.6,
    label=f"power-law fit ($n = {pl_fit.params['n']:.2f}$)"
)
slope_triangle(ax1b, x0=40.0, y0=0.35, slope=pl_fit.params["n"] - 1.0, label=r"$n - 1$", above=True)
ax1b.set_ylim(1.8e-2, 1.1e2)
ax1b.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1b.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1b.legend(loc="lower left")
panel_label(ax1b, "(b)")

show_figure(fig1, "ch00_fig1_coordinates")"""
    ),
    md(
        r"""
### How to Read Figure 0.1
- **Panel (a) — Linear coordinates:** Open blue circles represent the **Tier 2 synthetic observations** (`xanthan_flow_curve.csv`, with $2\%$ lognormal torque noise), and the solid dark curve shows the exact generating Carreau law. On linear axes, the four decades below $\dot\gamma = 100\ \mathrm{s^{-1}}$ collapse against the vertical axis, hiding both the zero-shear plateau and the transition onset.
- **Panel (b) — Logarithmic coordinates:** Plotting $\log_{10}\eta$ against $\log_{10}\dot\gamma$ reveals the low-rate Newtonian plateau (around $\eta_0 \approx 35\ \mathrm{Pa\cdot s}$ for $\dot\gamma \lesssim 0.03\ \mathrm{s^{-1}}$ rates), the onset knee near $\dot\gamma \approx 1/\lambda = 0.083\ \mathrm{s^{-1}}$, and the high-rate power-law asymptote (dashed crimson line, fitted over $\dot\gamma > 10\ \mathrm{s^{-1}}$, recovering slope $n - 1 \approx -0.75$ cleanly).
"""
    ),
    code(
        r"""# Figure 0.2: Local Logarithmic Slope Diagnostic and Interpolation Bias
eta_true_slope = np.gradient(np.log(eta_true_fine), np.log(rate_fine))
rate_chord = np.linspace(rate[sub_idx[-3]], rate[sub_idx[-2]], 80)  # 10 to 100 1/s
eta_chord_lin = np.interp(rate_chord, rate[sub_idx], eta[sub_idx])
eta_chord_log = np.exp(np.interp(np.log(rate_chord), np.log(rate[sub_idx]), np.log(eta[sub_idx])))

fig2, (ax2a, ax2b) = figure(1, 2, width=7.2, height=3.0)
ax2a.semilogx(
    rate, slope_np, "o", color=COLORS["cerulean"], mfc="white", mew=1.3,
    label="finite-difference slope (Tier 2)"
)
ax2a.semilogx(rate_fine, eta_true_slope, "-", color=COLORS["ink"], lw=1.4, label="exact Carreau slope")
ax2a.axhline(0.0, color=COLORS["muted"], ls=":", lw=1.0)
ax2a.axhline(-0.75, color=COLORS["crimson"], ls="--", lw=1.2, label=r"asymptote $n - 1 = -0.75$")
ax2a.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2a.set_ylabel(r"Local slope $d\ln\eta / d\ln\dot{\gamma}$ ($-$)")
ax2a.set_ylim(-1.12, 0.20)
ax2a.legend(loc="lower left", fontsize=7.8)
panel_label(ax2a, "(a)")

ax2b.loglog(
    rate[sub_idx[-3:]], eta[sub_idx[-3:]], "s", color=COLORS["ink"], mfc="white", mew=1.4,
    ms=6, label="1-decade subgrid nodes"
)
ax2b.loglog(
    rate_fine[rate_fine >= 8.0], eta_true_fine[rate_fine >= 8.0],
    "-", color=COLORS["ink"], lw=1.3, label="generating Carreau truth"
)
ax2b.loglog(rate_chord, eta_chord_lin, "--", color=COLORS["crimson"], lw=1.6, label="linear-axis chord")
ax2b.loglog(rate_chord, eta_chord_log, "-.", color=COLORS["cobalt"], lw=1.6, label="log-log chord (Eq. 0.4)")
ax2b.set_ylim(2.0e-2, 2.2)
ax2b.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2b.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax2b.legend(loc="upper right", fontsize=7.8)
panel_label(ax2b, "(b)")

show_figure(fig2, "ch00_fig2_slopes_interp")"""
    ),
    md(
        r"""
### How to Read Figure 0.2
- **Panel (a) — Local logarithmic slope diagnostic:** Open cerulean circles show the discrete second-order derivative $d\ln\eta / d\ln\dot\gamma$ computed from the **Tier 2 synthetic observations**, while the solid curve shows the exact analytical derivative of the generating Carreau model (**Tier 1 reference**). Notice how $2\%$ stress scatter becomes visible oscillation around the $n - 1 = -0.75$ asymptote, illustrating why finite differences serve as visual regime diagnostics whereas regression determines parameter values.
- **Panel (b) — Scale-consistent interpolation:** Between sparse decade nodes — at $\dot\gamma = 10\ \mathrm{s^{-1}}$ and $100\ \mathrm{s^{-1}}$ — linear-axis interpolation (dashed crimson arc) bows sharply upward on log-log axes, overpredicting $\eta(30\ \mathrm{s^{-1}})$ by more than $45\%$, whereas log-log interpolation (dash-dotted cobalt line, Eq. 0.4) tracks the Carreau curve within $2\%$.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Industrial Limiting Cases
- **Low-rate Newtonian limit** $(\lambda\dot\gamma \ll 1)$: Thermal Brownian motion relaxes polymer chains faster than shear deforms them, so $\tau \propto \dot\gamma$, $\eta \to \eta_0$, and $d\ln\eta / d\ln\dot\gamma \to 0$. In this regime, torque $M \propto \dot\gamma$ drops rapidly toward the transducer's minimum torque floor $M_{\mathrm{min}}$.
- **High-rate power-law limit** $(\lambda\dot\gamma \gg 1,\ \eta \gg \eta_{\infty})$: Entanglements align and disentangle under shear, producing $\eta \propto \dot\gamma^{n-1}$. Even though viscosity drops by three orders of magnitude across our xanthan sweep, shear stress $\tau = \eta\dot\gamma \propto \dot\gamma^n$ (where $n = 0.25 > 0$ holds) still *increases* monotonically with shear rate. If an exported flow curve exhibits $d\ln\tau / d\ln\dot\gamma < 0$ $(d\ln\eta / d\ln\dot\gamma < -1)$, the sample is undergoing shear banding, edge fracture, or wall slip rather than homogeneous steady shear.

<details>
<summary><b>Self-Check Question 1:</b> A supplier datasheet quotes a xanthan gum concentrate viscosity as "1,850 cP at 20 rpm" without naming the spindle or gap. Why can you not use this number directly in a pipeline pressure-drop calculation, and what is the SI value of 1,850 cP?</summary>

First, $1\ \mathrm{cP} = 1\ \mathrm{mPa\cdot s} = 10^{-3}\ \mathrm{Pa\cdot s}$, so $1{,}850\ \mathrm{cP} = 1.85\ \mathrm{Pa\cdot s}$. Second, $20\ \mathrm{rpm}$ is a shaft rotation speed $(\Omega = 2\pi \times 20/60 = 2.094\ \mathrm{rad\cdot s^{-1}})$, not a shear rate $\dot\gamma$ in $\mathrm{s^{-1}}$. Without the fixture geometry (such as cone angle $\beta$ or bob/cup radii), $\dot\gamma$ is unknown—and because xanthan viscosity varies by nearly four decades across process shear rates, $1.85\ \mathrm{Pa\cdot s}$ applies only at whatever unstated shear rate that spindle happened to generate.
</details>

<details>
<summary><b>Self-Check Question 2:</b> On a log-log plot of viscosity $\eta$ versus shear rate $\dot\gamma$, a QC engineer observes a straight line with slope $-1.0$ at the lowest shear rates $(\dot\gamma < 0.05\ \mathrm{s^{-1}})$. Does this indicate a physical yield stress, or could it be an instrument artifact?</summary>

Both produce the exact same slope $d\ln\eta / d\ln\dot\gamma = -1$, because $\eta = \tau / \dot\gamma$ scales as $\dot\gamma^{-1}$ whenever $\tau$ becomes constant. A genuine viscoplastic material approaches a material yield stress $\tau \to \tau_y$, whereas a rheometer hitting its transducer noise floor records a constant minimum torque $M \approx M_{\mathrm{min}}$ (and thus a constant apparent stress $\tau_{\mathrm{min}} = 3M_{\mathrm{min}} / (2\pi R^3)$ level). Always overlay the instrument low-torque floor $\eta_{\mathrm{min}}(\dot\gamma) = \tau_{\mathrm{min}} / \dot\gamma$ before interpreting a $-1$ viscosity slope as a yield stress.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify]** **Transducer Low-Torque Audit:** Suppose a QC laboratory runs the $R = 25\ \mathrm{mm}$, $\beta = 1.0^{\circ}$ cone-and-plate fixture on a routine benchtop viscometer whose minimum reliable torque is $M_{\mathrm{min}} = 1.0\ \mathrm{\mu N\cdot m}$ $(10^{-6}\ \mathrm{N\cdot m})$, and considers switching to a smaller $R = 12.5\ \mathrm{mm}$, $\beta = 1.0^{\circ}$ cone to save sample volume. Compute the minimum measurable stress $\tau_{\mathrm{min}}$ for both cones, overlay both low-torque viscosity floors $\eta_{\mathrm{min}}(\dot\gamma) = \tau_{\mathrm{min}}/\dot\gamma$ against `xanthan_flow_curve.csv`, and determine the minimum safety factor $\min(\eta / \eta_{\mathrm{min}})$ for each cone.
2. **[Diagnose]** **Unit-Prefix & Column-Order Corruption Audit:** Raw numerical arrays loaded via `np.loadtxt(..., skiprows=3)` strip column headers. Verify `np.loadtxt` agreement against `pandas.read_csv`, then diagnose a corrupted vendor export where torque was recorded in $\mathrm{\mu N\cdot m}$, rotational speed in $\mathrm{rpm}$ (for a $\beta = 1.0^{\circ}$ cone), and viscosity in $\mathrm{mPa\cdot s}$ without updating column labels. Write an automated unit-ratio diagnostic that detects all three scaling factors from mechanical identities.
3. **[Extend — Implement It Yourself]** **Piecewise Log-Log Interpolator & Quadrature Error Study:** Write a reusable function `loglog_interp(rate_query, rate_data, y_data)` implementing Eq. (0.4) with bounds validation (raising `ValueError` for non-positive inputs or out-of-range extrapolation). Quantify the maximum relative viscosity interpolation error on $[0.02, 500]\ \mathrm{s^{-1}}$ for both linear and log-log interpolation as a noiseless Carreau grid is refined from $2$, $4$, $8$, to $16$ points per decade, and verify second-order $O(\Delta(\ln\dot\gamma)^2)$ convergence.
"""
    ),
]
