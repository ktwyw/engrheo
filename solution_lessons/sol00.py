"""Worked Solutions for Chapter 00: Python for Rheology Data and Unit Discipline."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(solution_header(0)),
    setup_cell(["from engrheo import datasets, geometry, models"]),
    md(
        r"""
## Exercise 1 — [Verify] Transducer Low-Torque Audit

### Engineering & Mathematical Strategy
Every rotational transducer has a minimum reliable torque threshold $M_{\mathrm{min}}$ dictated by air-bearing residual drag, mechanical bearing friction, or motor-current resolution. For a cone-and-plate fixture of outer radius $R$ and cone angle $\beta$, substituting $M = M_{\mathrm{min}}$ into Eq. (0.2) establishes a fixed minimum measurable shear stress $\tau_{\mathrm{min}}(R)$ and a shear-rate-dependent apparent viscosity floor $\eta_{\mathrm{min}}(\dot\gamma; R)$:

$$\tau_{\mathrm{min}}(R) = \frac{3 M_{\mathrm{min}}}{2\pi R^3}, \qquad \eta_{\mathrm{min}}(\dot\gamma; R) = \frac{\tau_{\mathrm{min}}(R)}{\dot\gamma} = \frac{3 M_{\mathrm{min}}}{2\pi R^3 \dot\gamma}$$

On log-log $(\dot\gamma, \eta)$ axes, $\eta_{\mathrm{min}}(\dot\gamma; R)$ plots as a straight line of slope $-1$. Notice the steep inverse-cubic radius scaling $\tau_{\mathrm{min}} \propto R^{-3}$: halving the cone radius from $R_1 = 25.0\ \mathrm{mm} = 0.0250\ \mathrm{m}$ to $R_2 = 12.5\ \mathrm{mm} = 0.0125\ \mathrm{m}$ cuts sample volume $(V_{\mathrm{sample}} = \frac{2}{3}\pi R^3 \tan\beta)$ by a factor of $8$, but simultaneously raises $\tau_{\mathrm{min}}$ and $\eta_{\mathrm{min}}(\dot\gamma)$ by $(R_1 / R_2)^3 = 2^3 = 8$.

To evaluate the experimental safety margin across `xanthan_flow_curve.csv` for $M_{\mathrm{min}} = 1.0\ \mathrm{\mu N\cdot m} = 1.0 \times 10^{-6}\ \mathrm{N\cdot m}$, we compute $\tau_{\mathrm{min}}(R)$ via `geometry.cone_plate`, evaluate the pointwise signal-to-floor ratio $\eta_i / \eta_{\mathrm{min}}(\dot\gamma_i; R) = \tau_i / \tau_{\mathrm{min}}(R) = M_i / M_{\mathrm{min}}$, and identify where the margin reaches its minimum.
"""
    ),
    code(
        r"""df = pd.read_csv(datasets.path("xanthan_flow_curve.csv"), comment="#")
rate = df["shear_rate_1_s"].to_numpy()
tau = df["shear_stress_Pa"].to_numpy()
eta = df["viscosity_Pa_s"].to_numpy()
torque = df["torque_Nm"].to_numpy()

M_min = 1.0e-6  # 1 uN m in strict SI (N m)
beta = np.radians(1.0)
tau_min_25, _ = geometry.cone_plate(M_min, 1.0, R=0.025, theta=beta)
tau_min_12, _ = geometry.cone_plate(M_min, 1.0, R=0.0125, theta=beta)

assert np.isclose(tau_min_12 / tau_min_25, 8.0, rtol=1e-12)

eta_floor_25 = tau_min_25 / rate
eta_floor_12 = tau_min_12 / rate
margin_25 = float(np.min(eta / eta_floor_25))
margin_12 = float(np.min(eta / eta_floor_12))

print(f"R = 25.0 mm: tau_min = {tau_min_25*1e3:.3f} mPa | min safety factor = {margin_25:.2f}x at {rate[np.argmin(eta/eta_floor_25)]:.3g} 1/s")
print(f"R = 12.5 mm: tau_min = {tau_min_12*1e3:.3f} mPa | min safety factor = {margin_12:.2f}x at {rate[np.argmin(eta/eta_floor_12)]:.3g} 1/s")

assert margin_25 > 10.0
assert np.isclose(margin_25 / margin_12, 8.0, rtol=1e-12)"""
    ),
    md(
        r"""
### Engineering Interpretation
Because shear stress $\tau(\dot\gamma)$ increases monotonically with shear rate across a steady flow curve, the minimum torque always occurs at the lowest measured shear rate — with $\dot\gamma = 0.01\ \mathrm{s^{-1}}$, where $\tau \approx 0.342\ \mathrm{Pa}$ and raw torque is $M \approx 11.2\ \mathrm{\mu N\cdot m}$. On the standard $R = 25.0\ \mathrm{mm}$ cone, $\tau_{\mathrm{min}} = 30.56\ \mathrm{mPa}$ $(0.03056\ \mathrm{Pa})$, providing a comfortable $11.2\times$ torque safety factor — clearing the $5\times$ to $10\times$ metrology threshold recommended for quantitative zero-shear plateau fitting. Switching to the $R = 12.5\ \mathrm{mm}$ cone raises $\tau_{\mathrm{min}}$ eightfold to $244.5\ \mathrm{mPa}$ $(0.2445\ \mathrm{Pa})$, shrinking the safety margin at $0.01\ \mathrm{s^{-1}}$ to just $1.40\times$ $(M \approx 1.40\ \mathrm{\mu N\cdot m})$.

In routine QC practice on a $1.0\ \mathrm{\mu N\cdot m}$ benchtop viscometer, points below $5\ M_{\mathrm{min}} = 5.0\ \mathrm{\mu N\cdot m}$ must be excluded from automated constitutive regression because residual bearing drag and thermal zero-drift contribute $20\%$ to $70\%$ systematic bias. On the $12.5\ \mathrm{mm}$ cone, $5\ M_{\mathrm{min}}$ corresponds to $\tau = 5 \times 0.2445 = 1.22\ \mathrm{Pa}$, restricting reliable data to $\dot\gamma \gtrsim 0.05$ to $0.10\ \mathrm{s^{-1}}$ — right where the Carreau knee $(1 / \lambda = 0.083\ \mathrm{s^{-1}})$ has already begun thinning. Saving $0.4\ \mathrm{mL}$ of sample volume by halving the cone radius therefore sacrifices nearly a full decade of low-rate plateau visibility. Whenever precious biological or catalyst samples mandate small volume *and* low-shear accuracy, an experimentalist must step up to an air-bearing research rheometer $(M_{\mathrm{min}} \le 0.05\ \mathrm{\mu N\cdot m})$ or increase radius rather than cone angle.

---

## Exercise 2 — [Diagnose] Unit-Prefix & Column-Order Corruption Audit

### Engineering & Mathematical Strategy
When legacy scripts read CSV files using `np.loadtxt(..., delimiter=",", skiprows=3)`, all header metadata and column names are discarded, leaving an anonymous $N \times 4$ floating-point matrix. Suppose a vendor firmware update changes the four exported columns to rotational speed $N_{\mathrm{rpm}}$ — in $\mathrm{rev\cdot min^{-1}}$ — shear stress $\tau_{\mathrm{Pa}}$ — in $\mathrm{Pa}$ — apparent viscosity $\eta_{\mathrm{raw}}$ — in $\mathrm{mPa\cdot s} = \mathrm{cP}$ — and shaft torque $M_{\mathrm{raw}}$ — in $\mathrm{\mu N\cdot m}$.

Even without header text, the three cone-and-plate mechanical identities link the four columns deterministically once fixture geometry — with $R = 0.025\ \mathrm{m}$, $\beta = \pi / 180\ \mathrm{rad}$ — is known:
1. **Kinematic shear-rate conversion:** Convert shaft speed from $\mathrm{rpm}$ to $\mathrm{rad\cdot s^{-1}}$ and divide by $\beta$ in radians:

$$\dot\gamma_{\mathrm{SI}} = \frac{\Omega}{\beta} = \frac{2\pi N_{\mathrm{rpm}} / 60}{\beta}$$

2. **Viscosity unit-prefix ratio:** Compare raw column 2 against the strict SI ratio $\tau_{\mathrm{Pa}} / \dot\gamma_{\mathrm{SI}}$ using the median across all rows (making the detector insensitive to isolated low-torque outliers):

$$c_{\eta} = \operatorname{median}\left(\frac{\eta_{\mathrm{raw}}}{\tau_{\mathrm{Pa}} / \dot\gamma_{\mathrm{SI}}}\right)$$

3. **Torque unit-prefix ratio:** Compare raw column 3 against the strict SI torque $M_{\mathrm{SI}} = \frac{2}{3}\pi R^3 \tau_{\mathrm{Pa}}$:

$$c_M = \operatorname{median}\left(\frac{M_{\mathrm{raw}}}{\frac{2}{3}\pi R^3 \tau_{\mathrm{Pa}}}\right)$$
"""
    ),
    code(
        r"""arr_np = np.loadtxt(datasets.path("xanthan_flow_curve.csv"), delimiter=",", skiprows=3)
assert arr_np.shape == df.shape
assert np.allclose(arr_np, df.to_numpy(), rtol=1e-13, atol=0.0)

# Emulate corrupted vendor export: [speed_rpm, stress_Pa, viscosity_mPas, torque_uNm]
corrupted = np.column_stack([
    (rate * beta) * 60.0 / (2.0 * np.pi),  # rpm
    tau,                                    # Pa
    eta * 1.0e3,                            # mPa s (cP)
    torque * 1.0e6,                         # uN m
])

# Automated mechanical audit
rate_recovered = (corrupted[:, 0] * 2.0 * np.pi / 60.0) / beta
eta_unit_factor = float(np.median(corrupted[:, 2] / (corrupted[:, 1] / rate_recovered)))
M_si_expected = (2.0 * np.pi * (0.025**3) / 3.0) * corrupted[:, 1]
torque_unit_factor = float(np.median(corrupted[:, 3] / M_si_expected))

print(f"Detected viscosity multiplier : {eta_unit_factor:.1f} (1000 => mPa s)")
print(f"Detected torque multiplier    : {torque_unit_factor:.1f} (1e6  => uN m)")
assert np.allclose(rate_recovered, rate, rtol=1e-12)
assert np.isclose(eta_unit_factor, 1.0e3, rtol=1e-4)
assert np.isclose(torque_unit_factor, 1.0e6, rtol=1e-4)"""
    ),
    md(
        r"""
### Engineering Interpretation
The automated audit recovers `eta_unit_factor = 1000.0` — identifying $\mathrm{mPa\cdot s}$ or $\mathrm{cP}$ relative to $\mathrm{Pa\cdot s}$ — and `torque_unit_factor = 1000000.6` [differing from exact $10^6$ by $6 \times 10^{-7}$ solely due to $5$-digit CSV rounding of the torque column] — identifying $\mathrm{\mu N\cdot m}$ relative to $\mathrm{N\cdot m}$ — to better than $10^{-6}$ without relying on fragile string labels. Notice also why the median ratio (`np.median`) is strictly preferable to an arithmetic mean (`np.mean`) in automated data-ingestion pipelines: if two or three lowest-rate rows in a $30$-point sweep contain corrupted zero-clipped or negative noisy torques near $M_{\mathrm{min}}$, `np.mean` shifts away from an exact power of ten, whereas `np.median` locks onto the clean $10^3$ and $10^6$ prefix factors across the remaining $27$ interior points. Embedding these mechanical-identity assertions at the entry point of a plant LIMS or automated batch-release pipeline catches silent firmware export changes immediately, preventing $10^3$-fold viscosity misreporting.

---

## Exercise 3 — [Extend] Piecewise Log-Log Interpolator & Grid-Refinement Convergence Study

### Engineering & Mathematical Strategy
Let $X = \ln\dot\gamma$ and $Y(X) = \ln\eta(e^X)$. On a uniform logarithmic grid spanning five decades $([10^{-2}, 10^3]\ \mathrm{s^{-1}})$ with $N_{\mathrm{dec}}$ intervals per decade, the logarithmic step size is $h = \Delta(\ln\dot\gamma) = \ln(10) / N_{\mathrm{dec}}$. Piecewise linear interpolation of a twice-differentiable function $Y(X)$ across step width $h$ obeys the classical Taylor remainder bound:

$$\max_{X}\left\lvert Y_{\mathrm{interp}}(X) - Y(X)\right\rvert \le \frac{h^2}{8}\max_{X}\left\lvert Y''(X)\right\rvert = \frac{(\ln 10)^2}{8 N_{\mathrm{dec}}^2}\max_{\dot\gamma}\left\lvert\frac{d^2\ln\eta}{d(\ln\dot\gamma)^2}\right\rvert$$

Because relative viscosity error satisfies $\lvert\eta_{\mathrm{log}} - \eta\rvert / \eta = \lvert e^{\Delta Y} - 1\rvert = \lvert\Delta Y\rvert + O(\Delta Y^2)$, the full-domain $L_{\infty}$ relative error of `loglog_interp` converges at second order, $O(N_{\mathrm{dec}}^{-2})$. Moreover, away from the Carreau transition knee $(\dot\gamma \approx 1/\lambda = 0.083\ \mathrm{s^{-1}})$, $Y''(X) \to 0$ on both the low-rate plateau and the high-rate power-law asymptote, so log-log error concentrates solely at the knee. Linear-axis interpolation in $(\dot\gamma, \eta)$, by contrast, suffers large curvature $\eta''(\dot\gamma) = K(n-1)(n-2)\dot\gamma^{n-3}$ across every single shear-thinning decade.

We implement `loglog_interp` with strict positivity, monotonicity, and no-extrapolation guardrails (`ValueError`), then test grid refinement across $N_{\mathrm{dec}} \in \{2, 4, 8, 16\}$ points per decade on a dense $1200$-point query grid spanning $[0.02, 500]\ \mathrm{s^{-1}}$ (**Tier 1 grid-refinement verification**).
"""
    ),
    code(
        r"""def loglog_interp(rate_query, rate_data, y_data):
    rq = np.asarray(rate_query, dtype=float)
    rd = np.asarray(rate_data, dtype=float)
    yd = np.asarray(y_data, dtype=float)
    if np.any(rq <= 0) or np.any(rd <= 0) or np.any(yd <= 0):
        raise ValueError("loglog_interp requires strictly positive coordinates and values.")
    if np.any(np.diff(rd) <= 0):
        raise ValueError("rate_data must be strictly increasing.")
    if np.min(rq) < rd[0] or np.max(rq) > rd[-1]:
        raise ValueError("Extrapolation outside [rate_data[0], rate_data[-1]] is forbidden.")
    out = np.exp(np.interp(np.log(rq), np.log(rd), np.log(yd)))
    return float(out) if np.ndim(rate_query) == 0 else out


# Verify domain guardrails
try:
    loglog_interp(2000.0, rate, eta)
    raise AssertionError("Expected ValueError on out-of-bounds query")
except ValueError:
    pass

# Convergence study on exact Carreau law (Tier 1 grid-refinement verification)
q_grid = np.logspace(np.log10(0.02), np.log10(500.0), 1200)
eta_q_exact = models.viscosity("carreau", q_grid, 35.0, 0.002, 12.0, 0.25)

pts_per_dec = np.array([2, 4, 8, 16])
err_lin_max, err_log_max = [], []
for nd in pts_per_dec:
    n_nodes = 5 * nd + 1
    r_nodes = np.logspace(-2, 3, n_nodes)
    e_nodes = models.viscosity("carreau", r_nodes, 35.0, 0.002, 12.0, 0.25)
    e_lin = np.interp(q_grid, r_nodes, e_nodes)
    e_log = loglog_interp(q_grid, r_nodes, e_nodes)
    err_lin_max.append(float(np.max(np.abs(e_lin - eta_q_exact) / eta_q_exact)))
    err_log_max.append(float(np.max(np.abs(e_log - eta_q_exact) / eta_q_exact)))

err_lin_max = np.array(err_lin_max)
err_log_max = np.array(err_log_max)
obs_order = float(np.log2(err_log_max[-2] / err_log_max[-1]))
print("Points/decade :", pts_per_dec.tolist())
print("Linear max err:", [round(x, 5) for x in err_lin_max])
print("Loglog max err:", [round(x, 5) for x in err_log_max])
print(f"Observed log-log refinement order (8 -> 16 pts/dec): p = {obs_order:.2f}")

assert 1.90 <= obs_order <= 2.10
assert np.all(err_log_max < 0.30 * err_lin_max)

# Diagnostic Figure: (a) Exercise 1 Low-Torque Floors, (b) Exercise 3 Interpolation Convergence
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
ax1.loglog(
    rate, eta, "o", color=COLORS["cobalt"], mfc="white", mew=1.3,
    label="Synthetic observations (Tier 2)"
)
ax1.loglog(rate, eta_floor_25, "--", color=COLORS["ink"], lw=1.4, label=r"$R = 25\ \mathrm{mm}$ floor ($1\ \mu\mathrm{N\cdot m}$)")
ax1.loglog(rate, eta_floor_12, "-.", color=COLORS["crimson"], lw=1.5, label=r"$R = 12.5\ \mathrm{mm}$ floor ($1\ \mu\mathrm{N\cdot m}$)")
ax1.fill_between(rate, 1e-4, eta_floor_12, color=COLORS["peach"], alpha=0.55)
ax1.set_ylim(1.0e-2, 2.0e2)
ax1.set_xlabel(r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)")
ax1.legend(loc="upper right", fontsize=7.6)
panel_label(ax1, "(a)", "Cone-radius torque floors")

ax2.loglog(pts_per_dec, err_lin_max, "s--", color=COLORS["crimson"], mfc="white", mew=1.3, label="Linear-axis interp.")
ax2.loglog(pts_per_dec, err_log_max, "o-", color=COLORS["cobalt"], mfc="white", mew=1.3, label="Log-log interp. (Eq. 0.4)")
slope_triangle(ax2, x0=4.5, y0=0.0040, slope=-2.0, width_decades=0.32, label=r"$N_{\mathrm{dec}}^{-2}$", above=False)
ax2.set_ylim(3.0e-4, 0.55)
ax2.set_xticks([2, 4, 8, 16])
ax2.xaxis.set_major_formatter(plt.ScalarFormatter())
ax2.xaxis.set_minor_formatter(plt.NullFormatter())
ax2.set_xlabel(r"Sampling density $N_{\mathrm{dec}}$ ($\mathrm{points/decade}$)")
ax2.set_ylabel(r"Max relative error $L_{\infty}$ ($-$)")
ax2.legend(loc="upper right", fontsize=7.8)
panel_label(ax2, "(b)", "Grid-refinement convergence")

show_figure(fig, "sol00_fig1")"""
    ),
    md(
        r"""
### Engineering Interpretation & How to Read the Solution Figure
- **Practical Grid-Density Rule:** From the printed convergence table, a standard laboratory protocol of $N_{\mathrm{dec}} = 5$ to $8$ points per decade keeps maximum log-log interpolation error below $0.4\%$ to $1.0\%$ across the entire Carreau transition knee — well below typical $1\%$ to $2\%$ rheometer repeatability — whereas linear-axis interpolation still commits $1.7\%$ to $6.7\%$ systematic bias at $4$ to $8$ points per decade and $25\%$ bias at $2$ points per decade.
- **Panel (a) — Cone-radius torque floors (Exercise 1):** Open cobalt circles show `xanthan_flow_curve.csv` against the $-1$-slope minimum-viscosity boundaries for $M_{\mathrm{min}} = 1.0\ \mathrm{\mu N\cdot m}$. The peach-shaded zone marks the sub-floor region of the $R = 12.5\ \mathrm{mm}$ cone (dash-dotted crimson line), visually demonstrating how the $2^3 = 8\times$ stress penalty brings the floor right up underneath the $\dot\gamma = 0.01\ \mathrm{s^{-1}}$ plateau point, whereas the $R = 25.0\ \mathrm{mm}$ floor (dashed dark line) leaves over a decade of clean dynamic headroom.
- **Panel (b) — Grid-refinement convergence (Exercise 3):** Both linear-axis interpolation (open crimson squares) and log-log interpolation (open cobalt circles) decay parallel to the offset $N_{\mathrm{dec}}^{-2}$ reference triangle — confirming observed order $p = 2.00$. At every sampling density, log-log interpolation lowers maximum relative error by roughly fourfold, making $6$ points per decade with log-log interpolation as accurate as $12$ to $16$ points per decade with linear interpolation.
"""
    ),
]
