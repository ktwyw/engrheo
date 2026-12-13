"""Chapter 02: Rheometers, Measurable Windows, and Experimental Artifacts."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(2)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Every commercial rheometer reports columns labeled "shear stress" and "shear rate," yet no instrument measures either quantity directly. Rotational rheometers record shaft torque $M$ and angular velocity $\Omega$; capillary rheometers record barrel pressure drop $\Delta P$ and volumetric flow rate $Q$. The firmware converts those raw signals into $(\tau, \dot\gamma)$ using idealized viscometric formulas that assume homogeneous or Newtonian kinematics, strict no-slip boundary conditions, negligible entrance pressure losses, and purely laminar azimuthal motion free of secondary inertia or transducer noise.

In industrial formulations—filled polymer melts, toothpastes, drilling muds, coarse suspensions, and low-viscosity aqueous coatings—at least one of those assumptions routinely fails. An experienced rheometry engineer designs experiments around two pillars:
1. **Fixture & operating-window selection:** Matching geometry gap to maximum particle size $(h \ge 10 d_{\mathrm{max}})$ and plotting transducer torque limits alongside sample-inertia boundaries (Ewoldt, Johnston & Caretta, 2015) *before* fitting models.
2. **Exact non-Newtonian & boundary corrections:** Applying Soskey–Winter (1984) parallel-plate rim corrections, Krieger–Elrod (1953, 1968) Couette curvature inversions, Bagley (1957) + Weissenberg–Rabinowitsch capillary corrections, and multi-gap Mooney (1931) wall-slip diagnostics.

In this chapter we combine **Tier 1 exact analytical/quadrature verifications** with two **Tier 2 — Synthetic Teaching Datasets**: `polymer_melt_capillary.csv` (four-die capillary extrusion of a Carreau polymer melt with entrance losses and $1\%$ pressure scatter) and `toothpaste_plates_slip.csv` (three-gap smooth parallel-plate sweeps of a Herschel–Bulkley paste undergoing Navier wall slip with $2\%$ rate scatter).

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Select the appropriate industrial rheometer fixture for a target formulation, map rotational measurable windows (low-torque floor, high-torque ceiling, secondary-flow inertia floor), and derive non-Newtonian kinematic corrections for parallel plates, Couette cells, and capillary dies.
- **Algorithmic & Practical:** Implement Soskey–Winter, Krieger–Elrod (`order=2`), Bagley, Weissenberg–Rabinowitsch, and Mooney slip algorithms from scratch in NumPy/SciPy and compare them with `engrheo.geometry`.
- **Verification:** Quantify uncorrected single-die and Newtonian-factor biases against exact constitutive laws (**Tier 1**) and recover true bulk flow curves and slip laws from noisy multi-die and multi-gap synthetic exports (**Tier 2**).
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Industrial Fixture Selection Matrix

Choosing the wrong fixture introduces experimental artifacts that no post-processing algorithm can rescue—most commonly particle jamming when the minimum gap violates $h \ge 10 d_{\mathrm{max}}$, apparent yielding due to smooth-wall slip, or edge fracture in elastic melts.

| Fixture Geometry | Typical $\eta$ & $\dot\gamma$ Window | Particle-Size Rule $h \ge 10 d_{\mathrm{max}}$ | Primary Artifacts & Failure Modes | First Normal Stress $N_1$? |
| :--- | :--- | :--- | :--- | :--- |
| **Cone-and-Plate** with $R = 12$-$30\ \mathrm{mm}$, $\beta = 0.5^{\circ}$-$4^{\circ}$ | $10^{-2}$ to $10^{5}\ \mathrm{Pa\cdot s}$; $10^{-3}$ to $10^{3}\ \mathrm{s^{-1}}$ | **Unsuitable** for $d_{\mathrm{max}} > 5$-$10\ \mathrm{\mu m}$ (truncation gap around $25$-$50\ \mathrm{\mu m}$ height) | Edge fracture at high $N_1$; rim solvent evaporation; secondary radial flow | **Yes**, via direct axial thrust $F_N = \frac{1}{2}\pi R^2 N_1$ |
| **Parallel Plates** with $R = 10$-$30\ \mathrm{mm}$, $h = 0.3$-$3\ \mathrm{mm}$ | $10^{-1}$ to $10^{7}\ \mathrm{Pa\cdot s}$; $10^{-3}$ to $10^{3}\ \mathrm{s^{-1}}$ | Adjustable gap handles $d_{\mathrm{max}}$ up to $200\ \mathrm{\mu m}$; easy to serrate/sandblast | Non-uniform $\dot\gamma(r)$ requires Soskey–Winter correction; rim trim sensitivity $(\propto R^4)$ | Indirect, measuring $N_1 - N_2$ via $d F_N / d\ln\dot\gamma_R$ |
| **Concentric Cylinders / Double-Gap** with $R_o - R_i \approx 0.4$-$1.5\ \mathrm{mm}$ | $10^{-4}$ to $10^{4}\ \mathrm{Pa\cdot s}$; $10^{-2}$ to $3\times 10^{3}\ \mathrm{s^{-1}}$ | Moderate, for $d_{\mathrm{max}} \lesssim 100\ \mathrm{\mu m}$ in standard cup | Taylor vortices at high $\Omega$; partial gap yielding when $\tau(R_o) < \tau_y$; end-drag | No |
| **Vane-in-Cup** (4- or 6-blade rotor in wide baffled cup) | Yield-stress pastes, gels, slurries from $1$ to $10^{5}\ \mathrm{Pa}$ | Handles coarse particles & aggregates with $d_{\mathrm{max}}$ up to several $\mathrm{mm}$ | Non-viscometric stress concentration at blade tips at high speeds | No |
| **High-Pressure Capillary / Slit Die** with $R = 0.25$-$1\ \mathrm{mm}$ | Melts & coatings at high rates from $10^{1}$ to $10^{5}\ \mathrm{s^{-1}}$ | Fine fillers only, requiring $d_{\mathrm{max}} \le 0.1 R_{\mathrm{die}}$ | Entrance pressure drop (Bagley); viscous heating $(Br \gtrsim 0.1)$; melt fracture | Indirect (exit pressure / swell correlation) |

### 2.2 Non-Uniform Shear Corrections in Rotational Fixtures

1. **Parallel Plates (Soskey & Winter, 1984):** At angular speed $\Omega$ and gap $h$, shear rate grows linearly with radius, $\dot\gamma(r) = \Omega r / h = \dot\gamma_R (r/R)$. Changing integration variable from $r$ to $\dot\gamma$ in Eq. (1.5) gives $M = \frac{2\pi R^3}{\dot\gamma_R^3}\int_0^{\dot\gamma_R} \tau(\dot\gamma)\dot\gamma^2\ d\dot\gamma$. Differentiating $\dot\gamma_R^3 M$ with respect to $\dot\gamma_R$ yields the exact rim shear stress for *any* simple-shear fluid:

$$\tau_R = \frac{M}{2\pi R^3}\left(3 + \frac{d\ln M}{d\ln\dot\gamma_R}\right), \qquad \dot\gamma_R = \frac{\Omega R}{h} \tag{2.1}$$

For a Newtonian fluid, $d\ln M / d\ln\dot\gamma_R = 1$ and $\tau_{R,\mathrm{N}} = 2M / (\pi R^3)$. For a power-law fluid with $n < 1$, the Newtonian factor $2/(\pi R^3)$ overpredicts $\tau_R$ by the factor $4/(3 + n)$ — for example, $+16\%$ bias at $n = 0.45$.

2. **Concentric Cylinders (Krieger–Elrod Curvature Series & Partial Yielding):** Radial torque balance across an immersed bob of radius $R_i$ and length $L$ inside a cup of radius $R_o$ mandates $\tau(r) = M / (2\pi r^2 L) = \tau_b (R_i / r)^2$. Let $s = R_i / R_o < 1$ and $n' = d\ln M / d\ln\Omega$. When the entire annulus yields and shears, Krieger & Elrod (1953) and Krieger (1968) expanded the bob shear rate in powers of $\ln(1/s)$:

$$\dot\gamma_b^{(1)} = \frac{2\Omega}{n'\bigl(1 - s^{2/n'}\bigr)}, \qquad \dot\gamma_b^{(2)} = \dot\gamma_b^{(1)}\left[1 - \frac{dn'}{d\ln\tau_b}\ \frac{x s^{2/n'}}{1 - s^{2/n'}}\left(\frac{x/2}{\tanh(x/2)} - 1\right)\right] \tag{2.2}$$

where $x = (2/n')\ln(R_o/R_i)$. However, if the sample has a yield stress $\tau_y$ and $\tau(R_o) < \tau_y < \tau_b$, flow ceases beyond the yield radius $r_y = \sqrt{M / (2\pi L \tau_y)} < R_o$, requiring direct quadrature over the sheared sub-layer $[R_i, r_y]$:

$$\Omega(M) = \int_{R_i}^{\min(R_o, r_y)} \frac{\dot\gamma\bigl(\tau(r)\bigr)}{r}\ dr \tag{2.3}$$

### 2.3 Capillary Corrections (Bagley & Weissenberg–Rabinowitsch) and Mooney Slip

1. **Bagley (1957) Entrance Pressure Correction:** Converging extensional flow from barrel to capillary die of radius $R$ and length $L$ dissipates an entrance/exit pressure drop $\Delta P_{\mathrm{ends}}$ in series with fully developed land shear $2\tau_w (L/R)$:

$$\Delta P\left(\dot\gamma_a, \frac{L}{R}\right) = 2\tau_w(\dot\gamma_a)\ \frac{L}{R} + \Delta P_{\mathrm{ends}}(\dot\gamma_a) = 2\tau_w(\dot\gamma_a)\left(\frac{L}{R} + e\right), \qquad \dot\gamma_a = \frac{4Q}{\pi R^3} \tag{2.4}$$

2. **Weissenberg–Rabinowitsch Wall Shear Rate:** Once $\tau_w(\dot\gamma_a)$ is free of entrance loss, differentiating $Q = \frac{\pi R^3}{\tau_w^3}\int_0^{\tau_w} \dot\gamma(\tau)\tau^2\ d\tau$ yields the true wall shear rate:

$$\dot\gamma_w = \dot\gamma_a\left(\frac{3n' + 1}{4n'}\right), \qquad n' = \frac{d\ln\tau_w}{d\ln\dot\gamma_a} \tag{2.5}$$

3. **Mooney (1931) Multi-Gap Wall-Slip Separation:** If a thin lubricated depletion layer at each smooth parallel plate slips at velocity $u_s(\tau_R)$ depending solely on wall stress $\tau_R$, the apparent rim rate across plate gap $h$ adds $2 u_s / h$ to the true bulk shear rate:

$$\dot\gamma_a(\tau_R, h) = \dot\gamma_{\mathrm{true}}(\tau_R) + \frac{2 u_s(\tau_R)}{h} \tag{2.6}$$

### 2.4 Rotational Measurable Operating Window

Following Ewoldt, Johnston & Caretta (2015), valid steady viscometric data in cone-plate (where $f_{\tau} = 3/(2\pi R^3)$, $h_{\mathrm{rim}} = R\beta$, and $\Omega = \dot\gamma\beta$ hold) or parallel-plate (where $f_{\tau} = 2/(\pi R^3)$, $h_{\mathrm{rim}} = h$, and $\Omega = \dot\gamma h / R$ hold) geometries must lie simultaneously above the low-torque floor, below the high-torque ceiling, and above the secondary-flow sample-inertia boundary $(Re_{\mathrm{gap}} = \rho\Omega h_{\mathrm{rim}}^2 / \eta \le Re_{\mathrm{crit}})$:

$$\eta_{\mathrm{min,torque}}(\dot\gamma) = \frac{f_{\tau} M_{\mathrm{min}}}{\dot\gamma}, \qquad \eta_{\mathrm{max,torque}}(\dot\gamma) = \frac{f_{\tau} M_{\mathrm{max}}}{\dot\gamma}, \qquad \eta_{\mathrm{min,inertia}}(\dot\gamma) = \frac{\rho\ \Omega(\dot\gamma)\ h_{\mathrm{rim}}^2}{Re_{\mathrm{crit}}} \tag{2.7}$$

### Notation & SI Units

| Symbol | Physical Meaning | SI Unit | Governing Equation |
| :--- | :--- | :--- | :--- |
| $M_{\mathrm{min}}, M_{\mathrm{max}}$ | Transducer minimum and maximum torque | $\mathrm{N\cdot m}$ | Eq. (2.7) |
| $\tau_R, \dot\gamma_R$ | Parallel-plate rim shear stress and shear rate | $\mathrm{Pa}$, $\mathrm{s^{-1}}$ | Eq. (2.1) |
| $R_i, R_o, r_y$ | Couette inner bob, outer cup, and yield radius | $\mathrm{m}$ | Eqs. (2.2)-(2.3) |
| $\Delta P, \Delta P_{\mathrm{ends}}, e$ | Total pressure drop, end loss, Bagley end factor | $\mathrm{Pa}$, $\mathrm{Pa}$, $-$ | Eq. (2.4) |
| $\dot\gamma_a, \dot\gamma_w, n'$ | Apparent shear rate, true wall shear rate, local log slope | $\mathrm{s^{-1}}$, $\mathrm{s^{-1}}$, $-$ | Eqs. (2.4)-(2.5) |
| $u_s(\tau_R)$ | Wall slip velocity at stress $\tau_R$ | $\mathrm{m\cdot s^{-1}}$ | Eq. (2.6) |
| $Re_{\mathrm{gap}}, Re_{\mathrm{crit}}$ | Gap Reynolds number and secondary-flow threshold | $-$ | Eq. (2.7) |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### 3.1 Transparent Non-Newtonian Inversion versus `engrheo.geometry`

Notice the structural unity linking Soskey–Winter (Eq. 2.1), Krieger–Elrod (Eq. 2.2), and Weissenberg–Rabinowitsch (Eq. 2.5): every exact viscometric inversion replaces a constant Newtonian geometry factor with an algebraic function of the local logarithmic derivative $n' = d\ln(\text{stress or torque}) / d\ln(\text{rate or speed})$. Below we implement Soskey–Winter and Weissenberg–Rabinowitsch directly from `np.gradient` and verify machine-precision agreement with `geometry.parallel_plate` and `geometry.capillary`, as well as demonstrating why second-order Krieger–Elrod (`order=2`) outperforms first-order power-law Couette inversion across the curved transition knee of a Carreau fluid in a wide-gap concentric cylinder.

> **Numerical & Experimental Watch-Outs:**
> - **Never apply Weissenberg–Rabinowitsch before Bagley:** Differentiating raw single-die $\Delta P$ contaminates $n'$ with the rate-dependent entrance pressure drop $\Delta P_{\mathrm{ends}}(\dot\gamma_a)$, corrupting both $\tau_w$ and $\dot\gamma_w$.
> - **Mooney slip conditioning at high stress:** In Eq. (2.6), $u_s$ is extracted from differences between gaps. Once bulk shear $\dot\gamma_{\mathrm{true}}$ exceeds $2u_s / h$ by $50\times$, $2\%$ rate noise produces unphysical or negative $u_s$ estimates; physically eliminate slip using serrated or sandblasted plates whenever possible.
> - **Couette partial-gap yielding:** Standard Couette conversion (`geometry.couette`) requires $n' > 0$ and assumes the entire gap $[R_i, R_o]$ flows; for viscoplastic fluids near $\tau_b \gtrsim \tau_y$, invert Eq. (2.3) (`geometry.couette_speed`) or use narrow gaps / vane tools.
"""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets, fitting, geometry, models"]),
    code(
        r"""# 1. Tier 1 Verification: Parallel-Plate Soskey-Winter from scratch vs geometry.parallel_plate
R_pp, h_pp = 0.025, 1.0e-3
omega_grid = np.logspace(-2, 2, 33)
rate_R = omega_grid * R_pp / h_pp
K_test, n_test = 2.4, 0.42
M_exact_pl = 2.0 * np.pi * K_test * (rate_R**n_test) * (R_pp**3) / (n_test + 3.0)

n_slope_manual = np.gradient(np.log(M_exact_pl), np.log(rate_R))
tau_sw_manual = M_exact_pl / (2.0 * np.pi * R_pp**3) * (3.0 + n_slope_manual)
tau_newt_pp, _, _ = geometry.parallel_plate(M_exact_pl, omega_grid, R_pp, h_pp, correct=False)
tau_sw_pkg, _, _ = geometry.parallel_plate(M_exact_pl, omega_grid, R_pp, h_pp, correct=True)

tau_true_rim = K_test * (rate_R**n_test)
newt_bias = float(np.mean(tau_newt_pp / tau_true_rim - 1.0))
sw_max_err = float(np.max(np.abs(tau_sw_pkg / tau_true_rim - 1.0)))

print(f"Parallel-plate Newtonian rim stress bias : +{100*newt_bias:.2f}% (exact 4/(3+n) - 1 = +{100*(4/(3+n_test)-1):.2f}%)")
print(f"Soskey-Winter max relative error         : {sw_max_err:.3e}")
assert np.allclose(tau_sw_manual, tau_sw_pkg, rtol=1e-13)
assert sw_max_err < 1.0e-12

# 2. Tier 1 Verification: Wide-gap Couette (Ri/Ro = 0.78) on a curved Carreau knee: order=1 vs order=2
Ri_w, Ro_w, L_w = 0.014, 0.018, 0.040
car_params = (40.0, 0.01, 2.0, 0.30)
tau_b_grid = np.logspace(-0.5, 2.2, 45)
M_couette = 2.0 * np.pi * Ri_w**2 * L_w * tau_b_grid
omega_couette = geometry.couette_speed("carreau", car_params, M_couette, Ri_w, Ro_w, L_w)

_, rate_c_newt, _ = geometry.couette(M_couette, omega_couette, Ri_w, Ro_w, L_w, correct=False)
_, rate_c_ord1, _ = geometry.couette(M_couette, omega_couette, Ri_w, Ro_w, L_w, correct=True, order=1)
_, rate_c_ord2, _ = geometry.couette(M_couette, omega_couette, Ri_w, Ro_w, L_w, correct=True, order=2)
rate_c_true = models.rate_from_stress("carreau", tau_b_grid, *car_params)

interior = slice(4, -4)
err_newt_c = float(np.max(np.abs(rate_c_newt[interior] / rate_c_true[interior] - 1.0)))
err_ord1_c = float(np.max(np.abs(rate_c_ord1[interior] / rate_c_true[interior] - 1.0)))
err_ord2_c = float(np.max(np.abs(rate_c_ord2[interior] / rate_c_true[interior] - 1.0)))
print(f"Wide-gap Couette bob rate max interior error: Newtonian {100*err_newt_c:.1f}% | order=1 {100*err_ord1_c:.2f}% | order=2 {100*err_ord2_c:.3f}%")
assert err_ord2_c < 0.25 * err_ord1_c < 0.05 * err_newt_c

# 3. Partially sheared Fann 35 Couette gap for a Bingham fluid (tau_y = 5.0 Pa, mu_p = 0.03 Pa s)
Rb_f, Rr_f, L_f = 0.017245, 0.018415, 0.038
M_yield = 2.0 * np.pi * Rb_f**2 * L_f * 5.0
partial_rows = []
for rpm in (3, 6, 100, 600):
    om = rpm * 2.0 * np.pi / 60.0
    M_sol = optimize.brentq(
        lambda m: geometry.couette_speed("bingham", (5.0, 0.03), m, Rb_f, Rr_f, L_f) - om,
        M_yield * 1.000001,
        1.0,
    )
    r_y = min(Rr_f, float(np.sqrt(M_sol / (2.0 * np.pi * L_f * 5.0))))
    frac = (r_y - Rb_f) / (Rr_f - Rb_f)
    partial_rows.append((rpm, M_sol * 1e3, 100.0 * frac))
print("\nFann 35 Bingham sheared-gap fraction:", [f"{r} rpm: {f:.1f}%" for r, _, f in partial_rows])
assert partial_rows[0][2] < 70.0 and np.isclose(partial_rows[-1][2], 100.0, rtol=1e-12)"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

We now generate three diagnostic two-panel figures covering our full experimental toolkit:
1. **Figure 2.1 — Rotational Measurable-Window Map & Couette Curvature Verification:** Mapping `geometry.measurable_window` for standard $R = 25\ \mathrm{mm}$, $\beta = 1^{\circ}$ cone-plate versus $R = 25\ \mathrm{mm}$, $h = 1.0\ \mathrm{mm}$ parallel-plate fixtures (using $M_{\mathrm{min}} = 0.1\ \mathrm{\mu N\cdot m}$, $M_{\mathrm{max}} = 0.2\ \mathrm{N\cdot m}$, and $Re_{\mathrm{crit}} = 10$ limits), alongside the wide-gap Couette Krieger–Elrod recovery.
2. **Figure 2.2 — Capillary Bagley & Weissenberg–Rabinowitsch Recovery (Tier 2):** Processing `polymer_melt_capillary.csv` across four dies (with $L/R \in \{5, 10, 20, 32\}$ at $R = 0.5\ \mathrm{mm}$ radius) and verifying recovery of the generating Carreau polymer melt (with $\eta_0 = 3000\ \mathrm{Pa\cdot s}$, $\lambda = 0.3\ \mathrm{s}$, and $n = 0.30$ truth).
3. **Figure 2.3 — Multi-Gap Parallel-Plate Mooney Wall-Slip Diagnostics (Tier 2):** Processing `toothpaste_plates_slip.csv` across $h \in \{0.5, 1.0, 2.0\}\ \mathrm{mm}$ to separate apparent sub-yield sliding from true Herschel–Bulkley flow (where $\tau_y = 120\ \mathrm{Pa}$, $K = 25\ \mathrm{Pa\cdot s^n}$, $n = 0.45$, and $u_s = 4 \times 10^{-6}\tau\ \mathrm{m\cdot s^{-1}}$ define the truth).
"""
    ),
    code(
        r"""# Figure 2.1: Rotational Rheometry Measurable-Window Map & Wide-Gap Couette Inversion
g_win = np.logspace(-3, 4, 300)
win_cp = geometry.measurable_window(g_win, R=0.025, theta=np.radians(1.0), M_min=1.0e-7, M_max=0.2, Re_crit=10.0)
win_pp = geometry.measurable_window(g_win, R=0.025, theta=None, h=1.0e-3, M_min=1.0e-7, M_max=0.2, Re_crit=10.0)

eta_lower_cp = np.maximum(win_cp["eta_min_torque"], win_cp["eta_min_inertia"])
valid_cp = eta_lower_cp < win_cp["eta_max_torque"]

fig1, (ax1a, ax1b) = figure(1, 2, width=7.2, height=3.1)
ax1a.fill_between(
    g_win[valid_cp], eta_lower_cp[valid_cp], win_cp["eta_max_torque"][valid_cp],
    color=COLORS["ice"], alpha=0.65, label="valid CP50-1 window"
)
ax1a.loglog(g_win, win_cp["eta_min_torque"], "--", color=COLORS["cobalt"], lw=1.4, label=r"low-$M$ floor ($0.1\ \mu\mathrm{N\cdot m}$)")
ax1a.loglog(g_win, win_cp["eta_max_torque"], "-", color=COLORS["indigo"], lw=1.4, label=r"high-$M$ ceiling ($0.2\ \mathrm{N\cdot m}$)")
ax1a.loglog(g_win, win_cp["eta_min_inertia"], "-", color=COLORS["crimson"], lw=1.6, label=r"CP50-1 inertia ($h_{\mathrm{rim}}=0.44\ \mathrm{mm}$)")
ax1a.loglog(g_win, win_pp["eta_min_inertia"], "-.", color=COLORS["vermilion"], lw=1.4, label=r"PP50 inertia ($h=1.0\ \mathrm{mm}$)")
ax1a.loglog(g_win, models.viscosity("carreau", g_win, 35.0, 0.002, 12.0, 0.25), "-", color=COLORS["ink"], lw=1.5, label="0.5 wt% xanthan")
ax1a.axhline(1.0e-3, color=COLORS["cerulean"], ls=":", lw=1.3, label="water (1 mPa s)")
ax1a.set_xlim(1.0e-3, 1.0e4)
ax1a.set_ylim(1.0e-4, 2.0e7)
ax1a.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1a.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1a.legend(loc="upper right", fontsize=6.8)
panel_label(ax1a, "(a)")

ax1b.semilogx(
    tau_b_grid[interior], 100.0 * (rate_c_newt[interior] / rate_c_true[interior] - 1.0),
    "--", color=COLORS["crimson"], lw=1.5, label="Newtonian conversion"
)
ax1b.semilogx(
    tau_b_grid[interior], 100.0 * (rate_c_ord1[interior] / rate_c_true[interior] - 1.0),
    "-.", color=COLORS["cerulean"], lw=1.6, label="power-law leading (order=1)"
)
ax1b.semilogx(
    tau_b_grid[interior], 100.0 * (rate_c_ord2[interior] / rate_c_true[interior] - 1.0),
    "-", color=COLORS["cobalt"], lw=1.7, label="Krieger-Elrod (order=2)"
)
ax1b.axhline(0.0, color=COLORS["muted"], ls=":", lw=1.0)
ax1b.set_ylim(-41.0, 6.5)
ax1b.set_xlabel(r"Bob shear stress $\tau_b$ ($\mathrm{Pa}$)")
ax1b.set_ylabel(r"Bob shear-rate error (%)")
ax1b.legend(loc="lower left", fontsize=8.0)
panel_label(ax1b, "(b)")

show_figure(fig1, "ch02_fig1_measurable_window")"""
    ),
    md(
        r"""
### How to Read Figure 2.1
- **Panel (a) — Rotational measurable-window map (Tier 1 analytical instrument boundaries, Eq. 2.7):** The shaded ice-blue polygon marks the measurable $(\dot\gamma, \eta)$ window of an $R = 25\ \mathrm{mm}$, $\beta = 1^{\circ}$ cone-and-plate fixture (`CP50-1`). Water (at $1\ \mathrm{mPa\cdot s}$, dotted cerulean line) enters the window only in a narrow band between $\dot\gamma \approx 3\ \mathrm{s^{-1}}$ (below which torque falls under $0.1\ \mathrm{\mu N\cdot m}$ floor) and $\dot\gamma \approx 300\ \mathrm{s^{-1}}$ (above which sample inertia triggers secondary radial circulation, solid crimson line). Increasing the gap to $h = 1.0\ \mathrm{mm}$ in parallel plates (`PP50`, dash-dotted vermilion line) shifts the inertia floor upward by $(1.0 / 0.436)^2 \approx 5.3\times$ in $\Omega h^2$, cutting off water measurements near $40\ \mathrm{s^{-1}}$.
- **Panel (b) — Couette curvature inversion (Tier 1 exact quadrature benchmark):** Across the Carreau transition knee in a wide Couette gap $(R_i / R_o = 0.78)$, Newtonian rate conversion underestimates bob shear rate by up to $38\%$, leading-order power-law conversion (`order=1`) leaves a $3.5\%$ curvature bias where $dn' / d\ln\tau_b \ne 0$, and second-order Krieger–Elrod (`order=2`) reduces the error below $0.8\%$.
"""
    ),
    code(
        r"""# Capillary Corrections on Tier 2 synthetic dataset polymer_melt_capillary.csv
melt = pd.read_csv(datasets.path("polymer_melt_capillary.csv"), comment="#")
melt["L_over_R"] = melt["die_length_mm"] / melt["die_radius_mm"]
R_die = float(melt["die_radius_mm"].iloc[0]) * 1.0e-3

tau_w_bag, e_bag, rate_app = [], [], []
bag_groups = list(melt.groupby("flow_rate_m3_s"))
for Q_val, grp in bag_groups:
    res_b = geometry.bagley(grp["L_over_R"], grp["pressure_drop_Pa"])
    tau_w_bag.append(res_b["tau_w"])
    e_bag.append(res_b["e"])
    rate_app.append(4.0 * Q_val / (np.pi * R_die**3))

tau_w_bag = np.array(tau_w_bag)
e_bag = np.array(e_bag)
rate_app = np.array(rate_app)

# Verify manual Rabinowitsch formula against geometry.capillary
n_prime_man = np.gradient(np.log(tau_w_bag), np.log(rate_app))
rate_w_man = rate_app * (3.0 * n_prime_man + 1.0) / (4.0 * n_prime_man)
_, rate_w_pkg, n_prime_pkg = geometry.capillary(
    2.0 * tau_w_bag, rate_app * np.pi * R_die**3 / 4.0, R=R_die, L=R_die, correct=True
)
assert np.allclose(rate_w_man, rate_w_pkg, rtol=1e-13)

# Compare uncorrected single-die (L/R = 10), Bagley-only, and full Bagley + Rabinowitsch against generating truth
single_10 = melt[melt["L_over_R"] == 10.0]
rate_raw_10 = (4.0 * single_10["flow_rate_m3_s"] / (np.pi * R_die**3)).to_numpy()
tau_raw_10 = (single_10["pressure_drop_Pa"] / (2.0 * 10.0)).to_numpy()
eta_raw_10 = tau_raw_10 / rate_raw_10
eta_bag_only = tau_w_bag / rate_app
eta_full_corr = tau_w_bag / rate_w_pkg

rel_err_raw = float(np.max(np.abs(eta_raw_10 / models.viscosity("carreau", rate_raw_10, 3000.0, 0.0, 0.3, 0.3) - 1.0)))
rel_err_bag = float(np.max(np.abs(eta_bag_only / models.viscosity("carreau", rate_app, 3000.0, 0.0, 0.3, 0.3) - 1.0)))
rel_err_full = float(np.max(np.abs(eta_full_corr / models.viscosity("carreau", rate_w_pkg, 3000.0, 0.0, 0.3, 0.3) - 1.0)))

print(f"Bagley end factor e spans {e_bag.min():.2f} to {e_bag.max():.2f} die radii")
print(f"Max viscosity error vs Carreau truth: raw L/R=10 {100*rel_err_raw:.1f}% | Bagley-only {100*rel_err_bag:.1f}% | Full {100*rel_err_full:.2f}%")
assert rel_err_full < 0.05 and rel_err_bag > 0.15 and rel_err_raw > 0.70

# Figure 2.2: Bagley Plot & Capillary Viscosity Recovery
fig2, (ax2a, ax2b) = figure(1, 2, width=7.2, height=3.0)
sel_indices = [0, 3, 6, 9, 11] if len(bag_groups) >= 12 else list(range(0, len(bag_groups), max(1, len(bag_groups) // 5)))
cols_bag = palette(len(sel_indices))
lr_line = np.linspace(0.0, 34.0, 60)

for idx_g, col in zip(sel_indices, cols_bag):
    Q_val, grp = bag_groups[idx_g]
    res_b = geometry.bagley(grp["L_over_R"], grp["pressure_drop_Pa"])
    g_a = 4.0 * Q_val / (np.pi * R_die**3)
    ax2a.plot(
        grp["L_over_R"], grp["pressure_drop_Pa"] * 1.0e-6,
        "o", color=col, mfc="white", mew=1.3, label=rf"$\dot\gamma_a = {g_a:.0f}\ \mathrm{{s^{{-1}}}}$"
    )
    ax2a.plot(lr_line, (2.0 * res_b["tau_w"] * lr_line + res_b["dp_ends"]) * 1.0e-6, "-", color=col, lw=1.3)

ax2a.set_ylim(-0.2, 8.0)
ax2a.set_xlabel(r"Die aspect ratio $L / R$ ($-$)")
ax2a.set_ylabel(r"Total pressure drop $\Delta P$ ($\mathrm{MPa}$)")
ax2a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.4)
panel_label(ax2a, "(a)")

r_melt_fine = np.logspace(0.5, 4.0, 250)
ax2b.loglog(
    rate_raw_10, eta_raw_10, "s", color=COLORS["crimson"], mfc="white", mew=1.3,
    label="synthetic raw ($L/R=10$)"
)
ax2b.loglog(
    rate_app, eta_bag_only, "^", color=COLORS["cerulean"], mfc="white", mew=1.3,
    label="Bagley only (apparent rate)"
)
ax2b.loglog(
    rate_w_pkg, eta_full_corr, "o", color=COLORS["cobalt"], mfc="white", mew=1.4,
    label="Bagley + Rabinowitsch"
)
ax2b.loglog(
    r_melt_fine, models.viscosity("carreau", r_melt_fine, 3000.0, 0.0, 0.3, 0.3),
    "-", color=COLORS["ink"], lw=1.4, label="generating Carreau truth"
)
ax2b.set_ylim(8.0, 5.0e3)
ax2b.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax2b.set_ylabel(r"Shear viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax2b.legend(loc="lower left", fontsize=7.6)
panel_label(ax2b, "(b)")

show_figure(fig2, "ch02_fig2_capillary_bagley")"""
    ),
    md(
        r"""
### How to Read Figure 2.2
- **Panel (a) — Multi-die Bagley regressions (Tier 2 synthetic recovery):** Open circles represent total barrel pressure drops from `polymer_melt_capillary.csv` (with $1\%$ scatter) across $L/R \in \{5, 10, 20, 32\}$. Extrapolating the straight-line fits to $L/R = 0$ isolates positive entrance pressure intercepts $\Delta P_{\mathrm{ends}}$ equivalent to $e = 3.5$ to $7.3$ die radii of extra land friction.
- **Panel (b) — Step-by-step viscosity recovery:** Uncorrected single-die observations at $L/R = 10$ (open crimson squares) overestimate melt viscosity by $70$-$105\%$. Applying the Bagley slope removes entrance pressure loss (open cerulean triangles) but still leaves points at the Newtonian apparent rate $\dot\gamma_a$, overestimating viscosity by $\sim 20\%$. Adding the Weissenberg–Rabinowitsch shift (open cobalt circles) lands every point directly on the generating Carreau curve within the $1$-$2\%$ experimental noise.
"""
    ),
    code(
        r"""# Parallel-Plate Wall Slip & Mooney Analysis on Tier 2 dataset toothpaste_plates_slip.csv
paste = pd.read_csv(datasets.path("toothpaste_plates_slip.csv"), comment="#")
mooney_rows = []
for tau_val, grp in paste.groupby("shear_stress_Pa"):
    res_m = geometry.mooney(grp["gap_mm"] * 1.0e-3, grp["apparent_shear_rate_1_s"], kind="plates")
    us_true_mm_s = 4.0e-6 * tau_val * 1.0e3
    rate_true_hb = float(models.rate_from_stress("herschel_bulkley", tau_val, 120.0, 25.0, 0.45))
    slip_share_05 = (2.0 * (us_true_mm_s * 1.0e-3) / 0.5e-3) / float(
        grp.loc[grp["gap_mm"] == 0.5, "apparent_shear_rate_1_s"].iloc[0]
    )
    mooney_rows.append((tau_val, res_m["true_rate"], rate_true_hb, res_m["slip_velocity"] * 1.0e3, us_true_mm_s, slip_share_05))

mooney_df = pd.DataFrame(
    mooney_rows,
    columns=["tau_Pa", "mooney_rate_1_s", "true_bulk_rate_1_s", "mooney_us_mm_s", "true_us_mm_s", "slip_share_0.5mm"],
)
print(mooney_df.round(3).to_string(index=False))

# Below yield (tau < 120 Pa), slip accounts for ~100% of apparent motion and Mooney recovers u_s within 4%
sub_yield = mooney_df["tau_Pa"] < 120.0
assert np.max(np.abs(mooney_df.loc[sub_yield, "mooney_rate_1_s"])) < 0.06
assert np.max(np.abs(mooney_df.loc[sub_yield, "mooney_us_mm_s"] / mooney_df.loc[sub_yield, "true_us_mm_s"] - 1.0)) < 0.04

# Figure 2.3: Gap-Dependent Slip Flow Curves & Mooney Slip-Velocity Diagnostics
fig3, (ax3a, ax3b) = figure(1, 2, width=7.2, height=3.0)
gap_cols = palette(3)
for (gap_mm, grp), col, mk in zip(paste.groupby("gap_mm"), gap_cols, ("o", "s", "^")):
    ax3a.loglog(
        grp["apparent_shear_rate_1_s"], grp["shear_stress_Pa"],
        mk, ls="-", lw=1.1, color=col, mfc="white", mew=1.3,
        label=f"synthetic smooth gap $h = {gap_mm:g}$ mm"
    )
rate_hb_grid = np.logspace(-2, 3, 250)
ax3a.loglog(
    rate_hb_grid, models.stress("herschel_bulkley", rate_hb_grid, 120.0, 25.0, 0.45),
    "-", color=COLORS["ink"], lw=1.6, label=r"true bulk HB ($\tau_y = 120$ Pa)"
)
ax3a.axhline(120.0, color=COLORS["muted"], ls=":", lw=1.0)
ax3a.set_xlim(8.0e-3, 1.8e3)
ax3a.set_ylim(50.0, 820.0)
ax3a.set_xlabel(r"Apparent rim shear rate $\dot{\gamma}_a$ ($\mathrm{s^{-1}}$)")
ax3a.set_ylabel(r"Rim shear stress $\tau_R$ ($\mathrm{Pa}$)")
ax3a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.1)
panel_label(ax3a, "(a)")

reliable = mooney_df["slip_share_0.5mm"] > 0.15
noisy = ~reliable
tau_line = np.linspace(50.0, 620.0, 100)
ax3b.plot(tau_line, 4.0e-6 * tau_line * 1.0e3, "-", color=COLORS["ink"], lw=1.4, label="generating Navier slip law")
ax3b.plot(
    mooney_df.loc[reliable, "tau_Pa"], mooney_df.loc[reliable, "mooney_us_mm_s"],
    "o", color=COLORS["cobalt"], mfc="white", mew=1.4, label="Mooney fit (slip share > 15%)"
)
ax3b.plot(
    mooney_df.loc[noisy, "tau_Pa"], mooney_df.loc[noisy, "mooney_us_mm_s"],
    "s", color=COLORS["crimson"], mfc="white", mew=1.4, label="Mooney fit (noise-dominated)"
)
ax3b.axhline(0.0, color=COLORS["muted"], ls=":", lw=1.0)
ax3b.set_xlabel(r"Rim shear stress $\tau_R$ ($\mathrm{Pa}$)")
ax3b.set_ylabel(r"Recovered slip velocity $u_s$ ($\mathrm{mm\cdot s^{-1}}$)")
ax3b.legend(loc="lower left", fontsize=7.6)
panel_label(ax3b, "(b)")

show_figure(fig3, "ch02_fig3_mooney_slip")"""
    ),
    md(
        r"""
### How to Read Figure 2.3
- **Panel (a) — Gap-dependent wall-slip hallmark (Tier 2 synthetic observations):** Smooth-plate flow curves at $h = 0.5, 1.0, 2.0\ \mathrm{mm}$ split apart below $\tau_y = 120\ \mathrm{Pa}$ (horizontal dotted line), creating a false low-stress Newtonian-like tail where the unyielded toothpaste plug slides rigidly over a lubricating boundary film $(\dot\gamma_a = 2u_s / h)$. Narrowing the gap shifts the apparent shear rate to the right rather than collapsing onto the bulk Herschel–Bulkley curve (solid dark curve).
- **Panel (b) — Identifiability limit of Mooney differencing:** Below and near $\tau_y$ (open cobalt circles, where wall slip contributes $>15\%$ of $\dot\gamma_a$ signal), linear regression of $\dot\gamma_a$ against $1/h$ recovers $u_s(\tau_R)$ accurately. Above $\tau_R \ge 278\ \mathrm{Pa}$ (open crimson squares), bulk shear overwhelms $2u_s / h$ (where slip share drops under $5\%$ of total motion), so $2\%$ experimental noise produces erratic and even negative $u_s$ estimates.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Industrial Limiting Cases
- **Small-gap Couette limit** $(s = R_i / R_o \to 1)$: Writing $s = 1 - \epsilon$ with $\epsilon = (R_o - R_i)/R_o \ll 1$, $1 - s^{2/n'} \approx (2/n')\epsilon + O(\epsilon^2)$, so Eq. (2.2) reduces to $\dot\gamma_b \approx \Omega R_o / (R_o - R_i)$ independent of $n'$. Narrow-gap concentric cylinders minimize non-Newtonian conversion error—provided particles still satisfy $R_o - R_i \ge 10 d_{\mathrm{max}}$.
- **Long-die capillary limit** $(L/R \gg e)$: When $L/R \ge 60$, entrance loss $e / (L/R)$ becomes small relative to land friction, though high pressures can introduce viscous shear heating $(Br = \eta V^2 / (k \Delta T))$ and pressure-dependent melt viscosity.

<details>
<summary><b>Self-Check Question 1:</b> During a high-rate steady-shear sweep of a $2\ \mathrm{mPa\cdot s}$ aqueous inkjet ink in a Couette cell, apparent viscosity stays flat from $10$ to $200\ \mathrm{s^{-1}}$ and then rises steadily above $250\ \mathrm{s^{-1}}$. Should you report shear thickening?</summary>

Almost certainly not before checking the Taylor-Couette inertia limit. Low-viscosity Newtonian or weakly thinning liquids trigger axisymmetric Taylor vortices once $Ta = \Omega^2 R_i (R_o - R_i)^3 / \nu^2 \gtrsim 1700$ (or centrifugal secondary flow in cone/plate once $Re_{\mathrm{gap}} \gtrsim 10$ holds). Vortex convection transports extra momentum across the gap, elevating shaft torque and creating an **apparent shear-thickening artifact**. Re-running in a narrower-gap double-gap geometry shifts the inertial onset to higher shear rates; genuine material thickening collapses onto the same curve across gaps, whereas inertial artifacts shift with gap size.
</details>

<details>
<summary><b>Self-Check Question 2:</b> Why do engineers validate absence of wall slip by running parallel plates at two gaps — say $h_1 = 0.7\ \mathrm{mm}$ and $h_2 = 1.4\ \mathrm{mm}$ — rather than running a single cone-and-plate test?</summary>

In a cone-and-plate fixture, the cone apex truncation fixes a single radially varying gap $h(r) = r\beta$: wall slip actually violates the uniform-shear-rate property near the apex (where $h(r)$ is smallest and $2u_s/h(r)$ is largest) without giving the operator a clean second gap setting to expose the discrepancy. Parallel plates allow two independent sweeps at $h_1$ and $h_2$ (both satisfying $h \ge 10 d_{\mathrm{max}}$ clearance); if the Soskey–Winter-corrected curves $(\dot\gamma_R, \tau_R)$ superpose within repeatability, wall slip is negligible.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify]** **Capillary Constitutive Parameter Distortion Audit:** Fit the four-parameter Carreau model (`fitting.fit_flow_curve(..., "carreau", p0=[3000, 0.0, 0.3, 0.3])`) to `polymer_melt_capillary.csv` three ways: (a) raw single-die data at $L/R = 10$, (b) Bagley-corrected wall stress paired with apparent rate $\dot\gamma_a$, and (c) full Bagley + Weissenberg–Rabinowitsch data $(\dot\gamma_w, \tau_w)$. Compare maximum relative viscosity prediction error over the measured rate domain $[15, 2500]\ \mathrm{s^{-1}}$ against the generating Carreau melt (where $\eta_0 = 3000\ \mathrm{Pa\cdot s}$, $\lambda = 0.30\ \mathrm{s}$, and $n = 0.30$ hold), and explain why capillary data starting at $\dot\gamma_w > 10\ \mathrm{s^{-1}}$ cannot uniquely identify $\eta_0$ without low-rate rotational data.
2. **[Diagnose]** **Taylor-Vortex Onset versus Low-Torque Window in Couette Cells:** In a concentric-cylinder cell (with $R_i = 12.5\ \mathrm{mm}$, $R_o = 13.6\ \mathrm{mm}$, immersed length $L = 37.5\ \mathrm{mm}$, and minimum torque $M_{\mathrm{min}} = 0.10\ \mathrm{\mu N\cdot m}$ spec), laminar azimuthal Couette flow destabilizes into Taylor vortices when $Ta = \Omega^2 R_i (R_o - R_i)^3 / \nu^2 \ge 1700$, where $\nu = \mu / \rho$. Compute the minimum valid shear rate (low-torque limit) and maximum valid shear rate (Taylor-vortex onset) for water (with $\mu = 1.0\ \mathrm{mPa\cdot s}$ and $\rho = 1000\ \mathrm{kg\cdot m^{-3}}$ properties) and for a $50\ \mathrm{wt\%}$ aqueous glycerol calibration oil (with $\mu = 6.0\ \mathrm{mPa\cdot s}$ and $\rho = 1126\ \mathrm{kg\cdot m^{-3}}$ properties).
3. **[Extend — Implement It Yourself]** **Weighted Mooney Regression & Sub-Yield Slip Recovery:** Write a standalone function `mooney_plates_manual(gaps_m, apparent_rates)` that fits Eq. (2.6) by ordinary linear least squares in $x = 1/h$ and returns `(true_rate, slip_velocity, r_squared)`. Verify exact agreement with `geometry.mooney(..., kind="plates")` across all stress levels in `toothpaste_plates_slip.csv`, and demonstrate how subtracting the recovered Navier slip coefficient $\beta_s = u_s / \tau_R$ evaluated from the sub-yield regime $(\tau_R < 120\ \mathrm{Pa})$ reconstructs the true bulk Herschel–Bulkley curve at $h = 0.5\ \mathrm{mm}$ above yield.
"""
    ),
]
