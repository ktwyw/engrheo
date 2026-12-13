"""Chapter 00: Python for Rheology Data and Unit Discipline."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(0)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

In an undergraduate fluid-mechanics course, viscosity is introduced as a single thermodynamic lookup constant: water at $20^{\circ}\mathrm{C}$ has $\mu \approx 1.00 \times 10^{-3}\ \mathrm{Pa\cdot s}$, glycerol has $\mu \approx 1.4\ \mathrm{Pa\cdot s}$, and once that scalar enters the Reynolds number $Re = \rho V D / \mu$, friction-factor charts and pump-head equations follow immediately. That Newtonian mental model breaks down the moment an engineer steps onto a chemical, food, coatings, battery-slurry, or polymer-processing floor. Formulated industrial fluids contain dissolved macromolecules, colloidal aggregates, emulsion droplets, or suspended solids whose internal microstructure reorganizes continuously under shear. Across the range of deformation rates encountered between a quiet storage tank and a high-speed transfer pump or spray nozzle, the apparent viscosity of a single batch routinely changes by three to five orders of magnitude.

Before any constitutive equation can be selected or any pipeline sized, every industrial rheology workflow must pass through an unglamorous but decisive bottleneck: translating a raw exported text file from a rotational or capillary instrument into verified SI physical variables. In plant and quality-control laboratories, four silent data-hygiene failures invalidate engineering calculations before modeling even begins:

1. **Unit-prefix and angular-measure mismatches:** Instrument exports routinely mix centipoise or millipascal-seconds with pascal-seconds, micro-newton-meters with newton-meters, revolutions per minute with radians per second, and cone angles in degrees with radians. A silent factor of $10^3$ or $\pi / 180 \approx 0.01745$ propagates directly into pressure-drop and mixer-power specifications.
2. **Linear-axis inspection and chord interpolation across logarithmic decades:** Plotting a five-decade viscosity sweep on linear axes compresses the first four decades against the vertical spine, concealing both the zero-shear plateau and the onset of shear thinning. Worse, calling linear interpolation (`np.interp`) between logarithmically spaced test rates introduces large systematic positive bias because shear-thinning curves are strongly convex on linear axes.
3. **Unfiltered finite-difference differentiation of noisy torque signals:** Local logarithmic slopes $d\ln\eta / d\ln\dot\gamma$ diagnose flow regimes, yet pointwise numerical differentiation amplifies relative transducer scatter inversely with grid spacing.
4. **Mistaking low-torque transducer floors for material plateaus or yield stresses:** At low rotation speeds, shaft torque approaches the instrument noise floor $M_{\mathrm{min}}$, generating artificial scatter or a spurious $-1$ slope on a log-log viscosity plot.

In this opening chapter we establish repeatable, self-auditing Python habits on a realistic rotational-rheometry export for an aqueous $0.5\ \mathrm{wt\%}$ xanthan gum thickener. Following our strict four-tier verification taxonomy, we note explicitly that `xanthan_flow_curve.csv` is a **Tier 2 — Synthetic Teaching Dataset** generated from an exact Carreau constitutive law — with zero-shear viscosity $\eta_0 = 35.0\ \mathrm{Pa\cdot s}$, infinite-shear viscosity $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$, relaxation time $\lambda = 12.0\ \mathrm{s}$, and power-law index $n = 0.25$ — sheared in a cone-and-plate fixture of radius $R = 25.0\ \mathrm{mm}$ and cone angle $\beta = 1.0^{\circ}$ with $2\%$ lognormal torque scatter across $31$ shear rates from $0.01$ to $1000\ \mathrm{s^{-1}}$. Working first with a known ground truth allows you to separate genuine material behavior from unit, differentiation, and interpolation errors.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Derive the exact cone-and-plate conversions mapping raw shaft signals $(M, \Omega)$ into strict SI shear stress $\tau$ and shear rate $\dot\gamma$, explain why multi-decade rheological data require logarithmic coordinates, and connect the local logarithmic viscosity slope $d\ln\eta / d\ln\dot\gamma$ to the stress exponent $n$.
- **Algorithmic & Practical:** Implement uneven-grid second-order Lagrange logarithmic differentiation, log-linear power-law regression, and scale-consistent log-log interpolation from scratch in NumPy and pandas without black-box wrappers.
- **Verification:** Audit exported CSV tables for internal mechanical consistency — testing $\eta = \tau / \dot\gamma$ and $\tau = 3M / (2\pi R^3)$ — and verify custom numerical routines against `np.gradient`, `engrheo.geometry.cone_plate`, and `engrheo.fitting.fit_flow_curve`.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Cone-and-Plate Signal Conversion and Mechanical Audit Identities

A rotational rheometer never senses shear stress or shear rate directly. Its optical encoder controls or records the shaft angular velocity $\Omega$ (in $\mathrm{rad\cdot s^{-1}}$ units), while its drag-cup motor or torque transducer measures the net shaft torque $M$ (in $\mathrm{N\cdot m}$ units). Converting $(M, \Omega)$ into material functions $(\tau, \dot\gamma, \eta)$ requires solving the kinematics and torque balance of the confining test geometry.

Consider a truncated cone of outer radius $R$ whose conical surface makes a small angle $\beta$ (measured in radians, restricted in practice to $\beta \le 4^{\circ} \approx 0.070\ \mathrm{rad}$ to suppress secondary radial circulation) against a stationary flat lower plate. At radial distance $r \in [0, R]$ from the rotation axis, two geometric relations combine cleanly:
- The upper conical surface moves azimuthally at tangential speed $u_{\theta}(r, h) = \Omega r$.
- The local vertical gap height separating the cone from the flat plate grows linearly with radius: $h(r) = r\tan\beta \approx r\beta$, where $\tan\beta / \beta = 1 + \beta^2 / 3 + \cdots = 1.00010$ at $\beta = 1.0^{\circ}$.

Dividing the local wall speed by the local gap height cancels the radial coordinate $r$ identically across the entire wetted disk:

$$\dot\gamma(r) = \frac{u_{\theta}(r)}{h(r)} = \frac{\Omega r}{r\beta} = \frac{\Omega}{\beta} \tag{0.1}$$

Because the shear rate $\dot\gamma$ is spatially uniform throughout the gap, any homogeneous simple-shear fluid develops a spatially uniform shear stress $\tau(\dot\gamma)$ across every radial ring. To link $\tau$ to the measured shaft torque $M$, partition the flat plate into differential concentric rings of radius $r$, radial width $dr$, and wetted area $dA = 2\pi r\ dr$. The tangential traction $\tau$ acting on area $dA$ exerts differential tangential force $dF = \tau\ dA = 2\pi \tau r\ dr$ at lever arm $r$ from the rotation axis, contributing differential torque $dM = r\ dF = 2\pi \tau r^2\ dr$. Integrating from the centerline $r = 0$ to the outer rim $r = R$ gives:

$$M = \int_0^R 2\pi \tau r^2\ dr = 2\pi \tau \left[\frac{r^3}{3}\right]_0^R = \frac{2}{3}\pi R^3 \tau$$

Inverting for shear stress $\tau$ and dividing by shear rate $\dot\gamma$ defines the apparent steady-shear viscosity $\eta(\dot\gamma)$:

$$\tau = \frac{3M}{2\pi R^3}, \qquad \eta(\dot\gamma) = \frac{\tau}{\dot\gamma} \tag{0.2}$$

Notice the cubic radius sensitivity $R^{-3}$ in Eq. (0.2): misreading fixture diameter $D = 50\ \mathrm{mm}$ as radius $R = 50\ \mathrm{mm}$ underpredicts shear stress by a factor of $2^3 = 8$. Furthermore, Eqs. (0.1)-(0.2) supply two deterministic mechanical audits that every exported dataset must pass before curve fitting:
1. **Constitutive ratio audit:** Does the exported viscosity column satisfy $\eta = \tau / \dot\gamma$ in strict SI units where $\mathrm{Pa\cdot s} = \mathrm{Pa} / \mathrm{s^{-1}}$, or was viscosity exported in centipoise where $1\ \mathrm{cP} = 1\ \mathrm{mPa\cdot s} = 10^{-3}\ \mathrm{Pa\cdot s}$ holds?
2. **Torque-stress factor audit:** Does the exported stress column match $3M / (2\pi R^3)$ given the header radius $R$ and torque column $M$, or was torque exported in $\mathrm{\mu N\cdot m} = 10^{-6}\ \mathrm{N\cdot m}$ or $\mathrm{mN\cdot m} = 10^{-3}\ \mathrm{N\cdot m}$ without updating the column header?

### 2.2 Multi-Decade Logarithmic Scaling, Local Slopes, and Chord Bias

Industrial unit operations subject the same formulation to shear rates spanning six or more orders of magnitude: gravitational particle settling occurs around $\dot\gamma \sim 10^{-3}$ to $10^{-2}\ \mathrm{s^{-1}}$, agitated tank mixing around $10^{1}$ to $10^{2}\ \mathrm{s^{-1}}$, pipeline pumping around $10^{2}$ to $10^{3}\ \mathrm{s^{-1}}$, and spray atomization above $10^{4}\ \mathrm{s^{-1}}$. Across an intermediate-to-high shear-rate regime where polymer chains align and disentangle, many fluids follow the two-parameter Ostwald–de Waele power law $\tau = K\dot\gamma^n$ and $\eta = \tau / \dot\gamma = K\dot\gamma^{n-1}$, with consistency index $K$ (in $\mathrm{Pa\cdot s^n}$ units) and dimensionless flow behavior index $n > 0$. Taking natural logarithms transforms multiplicative power laws into straight lines:

$$\ln\tau = \ln K + n\ln\dot\gamma, \qquad \ln\eta = \ln K + (n - 1)\ln\dot\gamma \tag{0.3a}$$

For a general flow curve whose slope varies smoothly across shear-rate regimes — such as the four-parameter Carreau (1972) law $\eta(\dot\gamma) = \eta_{\infty} + (\eta_0 - \eta_{\infty})[1 + (\lambda\dot\gamma)^2]^{(n-1)/2}$ — differentiating $\ln\eta = \ln\tau - \ln\dot\gamma$ with respect to $\ln\dot\gamma$ links the local logarithmic viscosity slope to the local logarithmic stress slope at every point:

$$\frac{d\ln\eta}{d\ln\dot\gamma} = \frac{d\ln\tau}{d\ln\dot\gamma} - 1 \tag{0.3b}$$

Evaluating Eq. (0.3b) across a flow curve immediately diagnoses the active microstructural regime:
- **Zero-shear Newtonian plateau** where $\lambda\dot\gamma \ll 1$: viscosity is constant at $\eta \approx \eta_0$, stress grows linearly as $\tau \propto \dot\gamma$, so $d\ln\tau / d\ln\dot\gamma \to 1$ and $d\ln\eta / d\ln\dot\gamma \to 0$.
- **Shear-thinning power-law regime** where $\lambda\dot\gamma \gg 1$ and $\eta \gg \eta_{\infty}$: $d\ln\tau / d\ln\dot\gamma \to n \in (0, 1)$ and $d\ln\eta / d\ln\dot\gamma \to n - 1 \in (-1, 0)$. For xanthan gum with $n = 0.25$, the asymptotic log-log viscosity slope is $0.25 - 1 = -0.75$.
- **Thermodynamic monotonicity limit:** Because mechanical stability of steady homogeneous simple shear requires shear stress to increase with shear rate $(d\tau / d\dot\gamma > 0)$, we must have $d\ln\tau / d\ln\dot\gamma > 0$ and therefore $d\ln\eta / d\ln\dot\gamma > -1$. A slope equal to $-1$ indicates constant stress (with $\tau = \text{const}$, either a yield stress threshold or an instrument minimum-torque floor), while a slope steeper than $-1$ warns of unsteady shear banding, edge fracture, or sample expulsion.

The power-law scaling of Eq. (0.3a) also dictates how tabular viscosity data must be interpolated when a process simulator queries an intermediate shear rate $\dot\gamma_{\ast} \in [\dot\gamma_k, \dot\gamma_{k+1}]$. Because $\eta(\dot\gamma) = K\dot\gamma^{n-1}$ with $0 < n < 1$ has strictly positive second derivative $d^2\eta / d\dot\gamma^2 = K(n-1)(n-2)\dot\gamma^{n-3} > 0$, the curve is convex on linear $(\dot\gamma, \eta)$ axes. By Jensen's inequality, any straight linear chord connecting $(\dot\gamma_k, \eta_k)$ and $(\dot\gamma_{k+1}, \eta_{k+1})$ lies strictly *above* the true viscosity curve. Interpolating linearly in $(\ln\dot\gamma, \ln\eta)$ coordinates instead is exact for any local power law:

$$\ln\eta_{\mathrm{log}}(\dot\gamma_{\ast}) = \ln\eta_k + \frac{\ln\dot\gamma_{\ast} - \ln\dot\gamma_k}{\ln\dot\gamma_{k+1} - \ln\dot\gamma_k}\left(\ln\eta_{k+1} - \ln\eta_k\right) \tag{0.4}$$

### 2.3 Worked Engineering Hand Calculation

Before running a single line of Python, an industrial engineer verifies formulas and orders of magnitude with a pocket-calculator check in strict SI units.

**Part A — Raw Instrument Signal Conversion:** Suppose our $R = 25.0\ \mathrm{mm}$, $\beta_{\mathrm{deg}} = 1.00^{\circ}$ cone-and-plate fixture rotates at $N = 10.0\ \mathrm{rpm}$ and registers raw torque $M_{\mathrm{raw}} = 145.0\ \mathrm{\mu N\cdot m}$. What are $\dot\gamma$, $\tau$, and $\eta$ in SI units and in centipoise?

1. Convert geometric dimensions and shaft speed to base SI — $\mathrm{m}$, $\mathrm{rad}$, $\mathrm{rad\cdot s^{-1}}$, $\mathrm{N\cdot m}$:

$$R = 25.0 \times 10^{-3}\ \mathrm{m} = 0.0250\ \mathrm{m}, \qquad \beta = 1.00^{\circ} \times \frac{\pi}{180^{\circ}} = 0.017453\ \mathrm{rad}$$

$$\Omega = \frac{2\pi N}{60} = \frac{2\pi (10.0)}{60} = 1.0472\ \mathrm{rad\cdot s^{-1}}, \qquad M = 145.0 \times 10^{-6}\ \mathrm{N\cdot m} = 1.450 \times 10^{-4}\ \mathrm{N\cdot m}$$

2. Evaluate uniform shear rate from Eq. (0.1) and shear stress from Eq. (0.2), noting $R^3 = (0.0250)^3 = 1.5625 \times 10^{-5}\ \mathrm{m^3}$:

$$\dot\gamma = \frac{\Omega}{\beta} = \frac{1.0472}{0.017453} = 60.00\ \mathrm{s^{-1}}, \qquad \tau = \frac{3(1.450 \times 10^{-4})}{2\pi (1.5625 \times 10^{-5})} = \frac{4.350 \times 10^{-4}}{9.8175 \times 10^{-5}} = 4.431\ \mathrm{Pa}$$

3. Compute apparent viscosity:

$$\eta = \frac{\tau}{\dot\gamma} = \frac{4.431\ \mathrm{Pa}}{60.00\ \mathrm{s^{-1}}} = 0.07385\ \mathrm{Pa\cdot s} = 73.85\ \mathrm{mPa\cdot s} = 73.85\ \mathrm{cP}$$

**Part B — Linear vs. Log-Log Interpolation Hand Check:** Suppose a sparse QC datasheet lists only decade points $\eta(10\ \mathrm{s^{-1}}) = 0.992\ \mathrm{Pa\cdot s}$ and $\eta(100\ \mathrm{s^{-1}}) = 0.177\ \mathrm{Pa\cdot s}$ for our xanthan fluid — whose exact Carreau viscosity at $\dot\gamma_{\ast} = 30\ \mathrm{s^{-1}}$ is $\eta_{\mathrm{true}} = 0.436\ \mathrm{Pa\cdot s}$.
- **Naive linear interpolation:** Fraction across $[10, 100]$ is $(30 - 10)/(100 - 10) = 2/9 = 0.2222$, yielding $\eta_{\mathrm{lin}} = 0.992 + 0.2222(0.177 - 0.992) = 0.811\ \mathrm{Pa\cdot s}$ — an **86% overestimate** that would nearly double a laminar pressure-drop estimate.
- **Scale-consistent log-log interpolation (Eq. 0.4):** Logarithmic fraction is $(\ln 30 - \ln 10)/(\ln 100 - \ln 10) = \log_{10}(3) = 0.4771$, yielding $\ln\eta_{\mathrm{log}} = \ln(0.992) + 0.4771[\ln(0.177) - \ln(0.992)] = -0.00803 + 0.4771(-1.7237) = -0.8304$, so $\eta_{\mathrm{log}} = e^{-0.8304} = 0.436\ \mathrm{Pa\cdot s}$ — agreeing with the exact Carreau value to three significant digits.

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Common Instrument Export Unit |
| :--- | :--- | :--- | :--- |
| $M$ | Shaft torque | $\mathrm{N\cdot m}$ | $\mathrm{\mu N\cdot m} = 10^{-6}\ \mathrm{N\cdot m}$, $\mathrm{mN\cdot m} = 10^{-3}\ \mathrm{N\cdot m}$ |
| $\Omega$ | Shaft angular velocity | $\mathrm{rad\cdot s^{-1}}$ | $\mathrm{rpm}$, via $\Omega = 2\pi N_{\mathrm{rpm}} / 60$ |
| $R, \beta$ | Cone radius and cone angle | $\mathrm{m}$, $\mathrm{rad}$ | $\mathrm{mm}$, degrees via $\beta = \beta_{\mathrm{deg}}\pi / 180$ |
| $\dot\gamma$ | Simple-shear rate | $\mathrm{s^{-1}}$ | $\mathrm{1/s}$ |
| $\tau$ | Shear stress | $\mathrm{Pa}$ | $\mathrm{Pa}$, $\mathrm{dyn\cdot cm^{-2}} = 0.1\ \mathrm{Pa}$ |
| $\eta$ | Apparent shear viscosity $\tau/\dot\gamma$ | $\mathrm{Pa\cdot s}$ | $\mathrm{mPa\cdot s}$ or $\mathrm{cP} = 10^{-3}\ \mathrm{Pa\cdot s}$ |
| $K, n$ | Power-law consistency and flow behavior index | $\mathrm{Pa\cdot s^n}$, $-$ | $-$ |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### 3.1 Second-Order Logarithmic Differentiation on Uneven Grids

Rheometers typically program steady-shear sweeps on a geometric grid — such as $6$ points per decade, $\dot\gamma_i = \dot\gamma_0 \cdot 10^{i/6}$ — which produces uniform spacing $h = \ln(10)/6 \approx 0.3838$ in the logarithmic coordinate $x_i = \ln\dot\gamma_i$. In real experimental files, however, low-torque filtering, skipped unstable points, or merged low-rate and high-rate sub-sweeps routinely produce *uneven* spacing $h_1 = x_i - x_{i-1} \ne h_2 = x_{i+1} - x_i$.

To evaluate the local logarithmic slope $dy/dx\rvert_{x_i}$ where $y_i = \ln\eta_i$ at any interior node $1 \le i \le N - 2$ without assuming uniform grid steps, `np.gradient(y, x)` constructs the unique second-degree Lagrange interpolating polynomial passing through the triplet $(x_{i-1}, y_{i-1})$, $(x_i, y_i)$, and $(x_{i+1}, y_{i+1})$:

$$P_2(x) = y_{i-1}\frac{(x - x_i)(x - x_{i+1})}{(-h_1)(-h_1 - h_2)} + y_i\frac{(x - x_{i-1})(x - x_{i+1})}{h_1(-h_2)} + y_{i+1}\frac{(x - x_{i-1})(x - x_i)}{(h_1 + h_2)h_2}$$

Differentiating $P_2(x)$ analytically with respect to $x$ and evaluating at $x = x_i$ annihilates one linear factor in the first and third numerators, leaving the exact second-order uneven-grid central-difference stencil:

$$\left.\frac{dy}{dx}\right|_{x_i} \approx P_2'(x_i) = \frac{h_1^2 y_{i+1} + (h_2^2 - h_1^2) y_i - h_2^2 y_{i-1}}{h_1 h_2 (h_1 + h_2)} \tag{0.5}$$

Check two immediate sanity limits of Eq. (0.5):
1. **Uniform logarithmic step** $(h_1 = h_2 = h)$: The middle term $(h^2 - h^2)y_i$ vanishes identically and $h^2(y_{i+1} - y_{i-1}) / (2h^3)$ reduces to the familiar central difference $(y_{i+1} - y_{i-1}) / (2h)$ with $O(h^2)$ truncation error.
2. **Noise amplification budget:** If independent lognormal torque fluctuations perturb each log-viscosity value by $\mathrm{Var}(y_i) = \sigma_{\ln\tau}^2$, then on a uniform grid $\mathrm{Var}[(y_{i+1} - y_{i-1})/(2h)] = 2\sigma_{\ln\tau}^2 / (4h^2) = \sigma_{\ln\tau}^2 / (2h^2)$, giving standard deviation $\sigma_{\mathrm{slope}} = \sigma_{\ln\tau} / (\sqrt{2}\ h)$. For $\sigma_{\ln\tau} = 0.02$ (with $2\%$ scatter) and $6$ points per decade $(h = 0.3838)$, pointwise finite-difference slopes jitter with standard deviation $0.02 / (1.414 \times 0.3838) \approx 0.037$, or roughly $\pm 0.07$ at the $95\%$ level. Sampling more densely — say $20$ points per decade, $h = 0.115$ — actually *inflates* pointwise derivative noise past $\pm 0.24$. Finite differences therefore locate regime boundaries visually, whereas multi-point regression estimates constitutive exponents.

### 3.2 Computational Roadmap

The two code blocks below execute a disciplined four-stage audit and analysis pipeline:
1. **Metadata inspection and mechanical audit (Cell 1):** Read the `#` header comment lines of `xanthan_flow_curve.csv` before parsing tabular columns, reconstruct stress and rate independently from shaft torque via `engrheo.geometry.cone_plate`, and assert SI consistency within CSV rounding $(10^{-4})$.
2. **Transparent stencil verification (Cell 1):** Evaluate the uneven-grid three-point Lagrange formula (Eq. 0.5) directly with vectorized NumPy slicing and assert machine-precision agreement $(10^{-13})$ against `np.gradient`.
3. **High-rate power-law regression and interpolation test (Cell 2):** Compare closed-form log-linear regression (`np.polyfit`) against `engrheo.fitting.fit_flow_curve` over $\dot\gamma > 10\ \mathrm{s^{-1}}$, verify Tier 2 recovery of $n_{\mathrm{true}} = 0.25$, and quantify linear versus log-log interpolation errors at $\dot\gamma_{\ast} = 30\ \mathrm{s^{-1}}$ on a decimated $1$-point-per-decade subgrid.
4. **Diagnostic visualization (Cells 2 and 3):** Render Figure 0.1 (linear vs. log-log viscosity coordinates) and Figure 0.2 (pointwise logarithmic slope scatter vs. analytical Carreau derivative, paired with chord interpolation bias).

> **Numerical & Experimental Watch-Outs:**
> - **Always inspect `#` header lines before calling `pd.read_csv`:** Skipping metadata rows blindly hides fixture radius, cone angle, test temperature, and unit prefixes (`mPa s` vs. `Pa s`, `uN m` vs. `N m`).
> - **Noise amplification in pointwise derivatives:** Because $\sigma_{\mathrm{slope}} \propto \sigma_{\ln\tau} / h$, never estimate the power-law exponent $n$ from a single pair of adjacent points; fit an ordinary least-squares line over at least one full decade where the local slope has flattened.
> - **Never apply linear `np.interp` across logarithmic spacing:** Even across moderate gaps in a shear-thinning sweep, linear chord interpolation systematically overpredicts viscosity; across a one-decade interval it exceeds $40$-$85\%$ bias.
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

With mechanical unit consistency verified to four significant figures (with $< 5 \times 10^{-5}$, reflecting six-digit rounding in the stored CSV file) and our three-point Lagrange derivative matching `np.gradient` to $10^{-16}$, we now carry out two quantitative benchmark studies on `xanthan_flow_curve.csv`:

1. **High-rate power-law regression** over $\dot\gamma > 10\ \mathrm{s^{-1}}$: At $\dot\gamma > 10\ \mathrm{s^{-1}}$, the dimensionless product $\lambda\dot\gamma > 120 \gg 1$ places the Carreau fluid deep inside its power-law thinning regime while remaining well above $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$. We compare ordinary least squares on $(\ln\dot\gamma, \ln\tau)$ via `np.polyfit` against `fitting.fit_flow_curve(..., "power_law")` and test recovery of the generating exponent $n_{\mathrm{true}} = 0.25$.
2. **Scale-consistent interpolation audit:** Decimating the dataset to a coarse $1$-point-per-decade QC grid $(\dot\gamma \in \{0.01, 0.1, 1, 10, 100, 1000\}\ \mathrm{s^{-1}})$, we evaluate both linear-axis interpolation and log-log interpolation (Eq. 0.4) at $\dot\gamma_{\ast} = 30\ \mathrm{s^{-1}}$ against the noiseless generating Carreau viscosity.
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

fig1, (ax1a, ax1b) = figure(1, 2, width=7.6, height=3.3)
ax1a.plot(
    rate, eta, "o", color=COLORS["cobalt"], mfc="white", mew=1.3,
    label="Synthetic observations (Tier 2)"
)
ax1a.plot(rate_fine, eta_true_fine, "-", color=COLORS["ink"], lw=1.3, label="Generating Carreau truth")
ax1a.set_ylim(-1.5, 41.0)
ax1a.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1a.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1a.legend(loc="upper right")
panel_label(ax1a, "(a)", "Linear viscosity scale")

ax1b.loglog(
    rate, eta, "o", color=COLORS["cobalt"], mfc="white", mew=1.3,
    label="Synthetic observations (Tier 2)"
)
ax1b.loglog(rate_fine, eta_true_fine, "-", color=COLORS["ink"], lw=1.3, label="Generating Carreau truth")
ax1b.loglog(
    rate_fine[rate_fine >= 5.0],
    pl_fit.predict_viscosity(rate_fine[rate_fine >= 5.0]),
    "--", color=COLORS["crimson"], lw=1.6,
    label=f"Power-law fit ($n = {pl_fit.params['n']:.2f}$)"
)
slope_triangle(ax1b, x0=45.0, y0=0.85, slope=pl_fit.params["n"] - 1.0, label=r"$n - 1$", above=True)
ax1b.set_ylim(1.5e-2, 1.4e2)
ax1b.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1b.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1b.legend(loc="lower left")
panel_label(ax1b, "(b)", "Log-log viscosity scale")

show_figure(fig1, "ch00_fig1_coordinates")"""
    ),
    md(
        r"""
### How to Read Figure 0.1
- **Panel (a) — Linear viscosity scale:** Open cobalt circles plot the $31$ **Tier 2 synthetic observations** from `xanthan_flow_curve.csv` (carrying $2\%$ lognormal torque scatter), overlaid on the solid dark curve of the generating Carreau constitutive law. Because $\dot\gamma$ spans $[0.01, 1000]\ \mathrm{s^{-1}}$ and $\eta$ spans $[0.032, 35]\ \mathrm{Pa\cdot s}$, linear axes crush every measurement below $\dot\gamma = 50\ \mathrm{s^{-1}}$ into an unreadable vertical spike along the left spine while flattening every high-rate point above $100\ \mathrm{s^{-1}}$ onto the bottom axis. An engineer inspecting Panel (a) alone cannot tell whether the fluid possesses a finite zero-shear plateau $\eta_0$ or diverges like a yield-stress paste, nor can $20\%$ high-rate deviations be seen at $\eta \approx 0.03\ \mathrm{Pa\cdot s}$.
- **Panel (b) — Log-log viscosity scale:** Plotting the identical array on logarithmic axes allocates equal geometric width to every shear-rate and viscosity decade. Three distinct physical regions separate immediately: (i) the low-rate Newtonian plateau $\eta_0 \approx 35\ \mathrm{Pa\cdot s}$ for $\dot\gamma \lesssim 0.03\ \mathrm{s^{-1}}$, (ii) the curved relaxation knee centered near $\dot\gamma \approx 1/\lambda = 0.083\ \mathrm{s^{-1}}$, and (iii) the straight high-rate power-law regime above $10\ \mathrm{s^{-1}}$. As printed in the console output above, log-linear regression over the $12$ points with $\dot\gamma > 10\ \mathrm{s^{-1}}$ recovers $\hat{n} \approx 0.25$ and $\hat{K} \approx 5.4\ \mathrm{Pa\cdot s^n}$ (matching the theoretical Carreau high-rate prefactor $\eta_0 \lambda^{n-1} = 35 \times 12^{-0.75} = 5.43\ \mathrm{Pa\cdot s^{0.25}}$ closely), giving the dashed crimson line of logarithmic slope $n - 1 \approx -0.75$ indicated by the offset reference triangle.
"""
    ),
    code(
        r"""# Figure 0.2: Local Logarithmic Slope Diagnostic and Interpolation Bias
eta_true_slope = np.gradient(np.log(eta_true_fine), np.log(rate_fine))
rate_chord = np.linspace(rate[sub_idx[-3]], rate[sub_idx[-2]], 80)  # 10 to 100 1/s
eta_chord_lin = np.interp(rate_chord, rate[sub_idx], eta[sub_idx])
eta_chord_log = np.exp(np.interp(np.log(rate_chord), np.log(rate[sub_idx]), np.log(eta[sub_idx])))

fig2, (ax2a, ax2b) = figure(1, 2, width=7.6, height=3.3)
ax2a.semilogx(
    rate, slope_np, "o", color=COLORS["cerulean"], mfc="white", mew=1.3,
    label="Finite-difference slope (Tier 2)"
)
ax2a.semilogx(rate_fine, eta_true_slope, "-", color=COLORS["ink"], lw=1.4, label="Exact Carreau slope")
ax2a.axhline(0.0, color=COLORS["muted"], ls=":", lw=1.0)
ax2a.axhline(-0.75, color=COLORS["crimson"], ls="--", lw=1.2, label=r"Asymptote $n - 1 = -0.75$")
ax2a.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2a.set_ylabel(r"Local slope $d\ln\eta / d\ln\dot{\gamma}$ ($-$)")
ax2a.set_ylim(-1.12, 0.24)
ax2a.legend(loc="lower left", fontsize=7.8)
panel_label(ax2a, "(a)", "Local logarithmic slope")

ax2b.loglog(
    rate[sub_idx[-3:]], eta[sub_idx[-3:]], "s", color=COLORS["ink"], mfc="white", mew=1.4,
    ms=6, label="1-decade subgrid nodes"
)
ax2b.loglog(
    rate_fine[rate_fine >= 8.0], eta_true_fine[rate_fine >= 8.0],
    "-", color=COLORS["ink"], lw=1.3, label="Generating Carreau truth"
)
ax2b.loglog(rate_chord, eta_chord_lin, "--", color=COLORS["crimson"], lw=1.6, label="Linear-axis chord")
ax2b.loglog(rate_chord, eta_chord_log, "-.", color=COLORS["cobalt"], lw=1.6, label="Log-log chord (Eq. 0.4)")
ax2b.set_ylim(2.0e-2, 2.8)
ax2b.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2b.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax2b.legend(loc="upper right", fontsize=7.8)
panel_label(ax2b, "(b)", "Chord interpolation bias")

show_figure(fig2, "ch00_fig2_slopes_interp")"""
    ),
    md(
        r"""
### How to Read Figure 0.2
- **Panel (a) — Local logarithmic slope diagnostic:** Open cerulean circles plot the discrete uneven-grid derivative $d\ln\eta / d\ln\dot\gamma$ computed from the noisy **Tier 2 observations**, compared against the smooth analytical Carreau slope (solid dark curve, **Tier 1 reference**). Visually, this plot tells an experimentalist where the plateau ends and where true power-law behavior begins: at $\dot\gamma = 0.1\ \mathrm{s^{-1}}$ the slope is only $-0.45$ (still midway through the transition knee), whereas only above $\dot\gamma \ge 3\ \mathrm{s^{-1}}$ does the underlying curve settle within $0.02$ of the horizontal dashed crimson asymptote $n - 1 = -0.75$. Equally important, notice how modest $2\%$ torque noise (barely perceptible as circle jitter in Figure 0.1b) produces $\pm 0.06$ point-to-point oscillations in Panel (a), confirming our error-propagation estimate $\sigma_{\mathrm{slope}} \approx \sigma_{\ln\tau} / (\sqrt{2}\ h)$ and demonstrating why multi-point regression rather than two-point differencing must be used to report $n$.
- **Panel (b) — Scale-consistent chord interpolation:** Open dark squares show coarse $1$-point-per-decade readings at $10$, $100$, and $1000\ \mathrm{s^{-1}}$. A straight linear-axis chord between $10$ and $100\ \mathrm{s^{-1}}$ transforms into a strongly upward-bowed dashed crimson arc on log-log axes: as printed in the output cell above, at $\dot\gamma_{\ast} = 30\ \mathrm{s^{-1}}$ linear interpolation predicts $\approx 0.80\ \mathrm{Pa\cdot s}$ instead of the true $0.436\ \mathrm{Pa\cdot s}$ (exceeding $80\%$ error, matching our Section 2.3 hand calculation up to the $2\%$ node noise). By contrast, log-log interpolation (dash-dotted cobalt line, Eq. 0.4) remains collinear with the power-law slope and matches the true Carreau viscosity within $2\%$.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Industrial Limiting Cases
- **Low-rate Brownian plateau limit** $(\lambda\dot\gamma \ll 1)$: Thermal agitation relaxes entangled xanthan chains much faster than shear convects them, preserving an isotropic equilibrium microstructure with constant viscosity $\eta \to \eta_0$ and logarithmic slope $d\ln\eta / d\ln\dot\gamma \to 0$. Because torque scales linearly with shear rate $(M \propto \eta_0 \dot\gamma)$ in this regime, every decade step downward in shear rate costs a full decade of shaft torque, rapidly driving the measurement toward the transducer's minimum torque threshold $M_{\mathrm{min}}$.
- **High-rate shear-thinning power-law limit** — $\lambda\dot\gamma \gg 1$ with $\eta \gg \eta_{\infty}$: Flow stretches and aligns macromolecular chains along streamlines, reducing entanglement density so that $\eta \propto \dot\gamma^{n-1}$. Even though viscosity falls by three orders of magnitude across our xanthan sweep, shear stress $\tau = \eta\dot\gamma \propto \dot\gamma^n$ — with $n = 0.25 > 0$ — still rises monotonically with shear rate. Whenever an exported laboratory table exhibits decreasing stress with increasing shear rate — with $d\ln\tau / d\ln\dot\gamma < 0$, equivalent to $d\ln\eta / d\ln\dot\gamma < -1$ — steady viscometric kinematics have broken down through edge fracture, wall slip, or shear banding.

### Key Takeaways for Industrial Practice
- **Audit raw files mechanically before modeling:** Verify $\eta = \tau / \dot\gamma$ and $\tau = 3M / (2\pi R^3)$ (or the corresponding fixture factor from Chapter 02) on every imported CSV so `cP`, `rpm`, degree, and `uN m` scaling discrepancies are caught deterministically.
- **Inspect and interpolate in logarithmic space:** Always plot multi-decade flow curves on log-log axes and interpolate tabular viscosities linearly in $(\ln\dot\gamma, \ln\eta)$ rather than $(\dot\gamma, \eta)$.
- **Separate regime diagnostics from parameter estimation:** Use $d\ln\eta / d\ln\dot\gamma$ plots to identify where plateau knees end, then determine constitutive parameters by regression across the verified regime window.
- **Overlay instrument torque floors on low-rate data:** Before interpreting a low-rate Upturn in viscosity as a physical yield stress, compare the measured torque $M$ against the rheometer's rated $M_{\mathrm{min}}$.

<details>
<summary><b>Self-Check Question 1:</b> A raw-material supplier datasheet quotes a xanthan gum concentrate viscosity as "1,850 cP at 20 rpm" without naming the spindle or gap. Why can you not plug this number directly into a pipeline pressure-drop equation, and what is the strict SI value of 1,850 cP?</summary>

First, convert centipoise to SI pascal-seconds: because $1\ \mathrm{P} = 0.1\ \mathrm{Pa\cdot s}$, one centipoise equals $1\ \mathrm{cP} = 10^{-2}\ \mathrm{P} = 10^{-3}\ \mathrm{Pa\cdot s} = 1\ \mathrm{mPa\cdot s}$, so $1{,}850\ \mathrm{cP} = 1.850\ \mathrm{Pa\cdot s}$. Second, $20\ \mathrm{rpm}$ is a shaft rotation frequency $(\Omega = 2\pi \times 20 / 60 = 2.094\ \mathrm{rad\cdot s^{-1}})$, not a kinematic shear rate $\dot\gamma$ in $\mathrm{s^{-1}}$. In a $1^{\circ}$ cone-and-plate fixture, $20\ \mathrm{rpm}$ generates $\dot\gamma = 2.094 / 0.01745 = 120\ \mathrm{s^{-1}}$, whereas an open-beaker Brookfield disk spindle at $20\ \mathrm{rpm}$ typically generates an effective shear rate around $4$ to $10\ \mathrm{s^{-1}}$. Because xanthan viscosity varies by a factor of $(120 / 5)^{0.25 - 1} \approx 0.09$ across that rate difference alone, $1.850\ \mathrm{Pa\cdot s}$ is physically undefined for process design until paired with its true shear rate $\dot\gamma$ — and test temperature $T$.
</details>

<details>
<summary><b>Self-Check Question 2:</b> On a log-log plot of viscosity $\eta$ versus shear rate $\dot\gamma$, a quality-control technician sees a straight line with slope $-1.0$ below $\dot\gamma = 0.05\ \mathrm{s^{-1}}$ and reports that the batch has developed a yield stress. How do you test whether this $-1.0$ slope is a real yield stress or an instrument artifact?</summary>

Both mechanisms produce the exact same logarithmic viscosity slope $d\ln\eta / d\ln\dot\gamma = -1$, because $\eta = \tau / \dot\gamma \propto \dot\gamma^{-1}$ whenever shear stress $\tau$ stops varying with $\dot\gamma$. In a true yield-stress fluid, stress approaches a finite material threshold $\tau \to \tau_y$ well above transducer noise. In an under-ranged viscometer, shaft torque hits a constant electronic or bearing friction floor $M \approx M_{\mathrm{min}}$, locking apparent stress at $\tau_{\mathrm{min}} = 3M_{\mathrm{min}} / (2\pi R^3)$ so $\eta_{\mathrm{app}}(\dot\gamma) \approx \tau_{\mathrm{min}} / \dot\gamma$. To distinguish them, check the raw torque column $M$ directly (requiring $M \ge 5\text{ to }10\ M_{\mathrm{min}}$ for quantitative trust) or repeat the sweep with a larger-radius cone $R_2 > R_1$: a true material yield stress gives the same $\tau_y$ on both fixtures, whereas a torque-floor artifact shifts downward by $(R_1 / R_2)^3$.
</details>

<details>
<summary><b>Self-Check Question 3:</b> During an automated CSV import, an engineer mistakes a cone diameter label "CP50-2" — with $D = 50\ \mathrm{mm}$, $\beta = 2.0^{\circ}$ — for radius $R = 50\ \mathrm{mm}$ and forgets to convert $\beta = 2.0^{\circ}$ to radians when computing $\dot\gamma = \Omega / \beta$ and $\tau = 3M / (2\pi R^3)$ from raw $(M, \Omega)$. By what combined numerical factor is the computed viscosity $\eta = \tau / \dot\gamma$ corrupted?</summary>

Track the two multiplicative factors independently. First, using $R_{\mathrm{wrong}} = 2 R_{\mathrm{true}}$ makes $R_{\mathrm{wrong}}^3 = 8 R_{\mathrm{true}}^3$, so computed stress is $\tau_{\mathrm{wrong}} = \frac{1}{8}\tau_{\mathrm{true}}$. Second, dividing $\Omega$ by $\beta_{\mathrm{deg}} = 2.0$ instead of $\beta_{\mathrm{rad}} = 2.0 \times (\pi / 180)$ makes the denominator $180 / \pi = 57.296$ times too large, so computed shear rate is $\dot\gamma_{\mathrm{wrong}} = (\pi / 180)\dot\gamma_{\mathrm{true}} = 0.017453\ \dot\gamma_{\mathrm{true}}$. Dividing the two corrupted quantities gives $\eta_{\mathrm{wrong}} = \tau_{\mathrm{wrong}} / \dot\gamma_{\mathrm{wrong}} = \frac{1/8}{\pi / 180}\eta_{\mathrm{true}} = \frac{180}{8\pi}\eta_{\mathrm{true}} \approx 7.162\ \eta_{\mathrm{true}}$ — overpredicting viscosity by more than sevenfold while shifting the entire flow curve $57.3\times$ to the left in shear rate.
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
