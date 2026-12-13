"""Worked Solutions for Chapter 01: What Rheology Measures: Process Rates, De, and Wi."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(solution_header(1)),
    setup_cell(["from scipy import integrate", "from engrheo import models"]),
    md(
        r"""
## Exercise 1 — Rabinowitsch Pipe Wall Shear Rate Amplification

**Engineering & Mathematical Strategy:**
In steady laminar flow through a circular pipe of radius $R = D/2$, axial momentum balance gives $\tau(r) = \tau_w (r/R)$. For a power-law fluid $\tau = K(-du_z/dr)^n$, integrating $-du_z/dr = (\tau_w/K)^{1/n} (r/R)^{1/n}$ with no-slip $u_z(R) = 0$ and normalizing by mean velocity $V = \frac{2}{R^2}\int_0^R u_z(r)\ r\ dr$ gives:

$$u_z(r) = V\ \frac{3n + 1}{n + 1}\left[1 - \left(\frac{r}{R}\right)^{(n+1)/n}\right]$$

Differentiating at $r = R$ yields $\dot\gamma_w = -du_z/dr\rvert_{r=R} = \frac{3n+1}{n}\frac{V}{R} = \frac{3n+1}{4n}\frac{8V}{D}$, matching Eq. (1.3). We verify both the cross-sectional flux integral and the wall derivative numerically for $n \in \{1.0, 0.50, 0.25\}$.
"""
    ),
    code(
        r"""V_mean, D_pipe = 2.0, 0.05
R_pipe = 0.5 * D_pipe
rate_nom = 8.0 * V_mean / D_pipe


def uz_power_law(r, V, R, n):
    return V * ((3.0 * n + 1.0) / (n + 1.0)) * (1.0 - (np.asarray(r) / R) ** ((n + 1.0) / n))


rows = []
for n_val in (1.0, 0.50, 0.25):
    v_quad, _ = integrate.quad(lambda r: 2.0 * uz_power_law(r, V_mean, R_pipe, n_val) * r / R_pipe**2, 0.0, R_pipe)
    assert np.isclose(v_quad, V_mean, rtol=1e-12)

    dr = 1.0e-8 * R_pipe
    gdot_fd = (uz_power_law(R_pipe - dr, V_mean, R_pipe, n_val) - 0.0) / dr
    gdot_exact = ((3.0 * n_val + 1.0) / (4.0 * n_val)) * rate_nom
    assert np.isclose(gdot_fd, gdot_exact, rtol=1e-5)

    underest_pct = 100.0 * (1.0 - rate_nom / gdot_exact)
    rows.append((n_val, rate_nom, gdot_exact, gdot_exact / rate_nom, underest_pct))

summary_ex1 = pd.DataFrame(
    rows, columns=["n", "nominal_8V_D_1_s", "true_wall_rate_1_s", "amplification", "naive_underestimate_%"]
)
print(summary_ex1.to_string(index=False))
assert np.isclose(summary_ex1.loc[1, "amplification"], 1.25, rtol=1e-12)
assert np.isclose(summary_ex1.loc[2, "amplification"], 1.75, rtol=1e-12)"""
    ),
    md(
        r"""
At $n = 0.25$, the true wall shear rate is $560\ \mathrm{s^{-1}}$—$75\%$ larger than the Newtonian estimate $8V/D = 320\ \mathrm{s^{-1}}$ (meaning $8V/D$ underestimates $\dot\gamma_w$ by $42.9\%$ in magnitude).

## Exercise 2 — Die-Land Scaling Audit for $De$ and $Wi$ in Extrusion

**Engineering & Mathematical Strategy:**
Using Eq. (1.3) with $n = 0.35$, $V = 0.40\ \mathrm{m\cdot s^{-1}}$, and $D = 1.2\ \mathrm{mm}$, we evaluate $\dot\gamma_w$ and $Wi = \lambda\dot\gamma_w$. Residence time along the die land is $t_{\mathrm{res}} = L / V$, giving $De = \lambda V / L$. Setting $De_{\mathrm{target}} = \lambda V / L_{\mathrm{min}} = 0.20$ yields $L_{\mathrm{min}} = \lambda V / 0.20$, which depends solely on axial transit time and not on local radial shear rate.
"""
    ),
    code(
        r"""lam_m, n_m, V_die, D_die, L_die = 0.45, 0.35, 0.40, 1.2e-3, 18.0e-3

rate_w_die = ((3.0 * n_m + 1.0) / (4.0 * n_m)) * (8.0 * V_die / D_die)
Wi_die = lam_m * rate_w_die
t_res = L_die / V_die
De_die = lam_m / t_res

L_min = lam_m * V_die / 0.20
LD_current = L_die / D_die
LD_required = L_min / D_die

print(f"Wall shear rate : {rate_w_die:.1f} 1/s  ->  Wi = {Wi_die:.1f}")
print(f"Residence time  : {t_res*1e3:.1f} ms    ->  De = {De_die:.2f} (at L/D = {LD_current:.0f})")
print(f"For De <= 0.20  : require L >= {L_min*1e3:.0f} mm (L/D >= {LD_required:.0f}), while Wi stays {Wi_die:.1f}")

assert Wi_die > 1500.0 and np.isclose(De_die, 10.0, rtol=1e-12)
assert np.isclose(LD_required, 750.0, rtol=1e-12)"""
    ),
    md(
        r"""
Relaxing upstream entry memory to $De \le 0.20$ at $V = 0.40\ \mathrm{m\cdot s^{-1}}$ would require an impractical $L/D = 750$ (corresponding to a $0.90\ \mathrm{m}$ land length), and even then the melt exits from steady wall shearing at $Wi = 1757 \gg 1$, so shear-induced normal stresses inside the land still drive substantial die swell upon exit.

## Exercise 3 — Parallel-Plate Radial Stress Contribution & Rim-Trim Error Simulator

**Engineering & Mathematical Strategy:**
We integrate $M(r_{\mathrm{fill}}) = \int_0^{r_{\mathrm{fill}}} \tau(\Omega r / h)\ 2\pi r^2\ dr$ for $r_{\mathrm{fill}} = R$ (properly trimmed) and $r_{\mathrm{fill}} = 0.95R$ (5% radial underfill). For a Newtonian fluid, $M \propto r_{\mathrm{fill}}^4$, so a $5\%$ underfill loses $1 - 0.95^4 = 18.55\%$ of total torque. For a strongly shear-thinning fluid (with $n = 0.25$ at high rim rate), $\tau(r)$ grows much more slowly with $r$, reducing—but still leaving substantial $(1 - 0.95^{3.25} \approx 15.4\%)$—sensitivity to rim filling. We verify both cases and plot the velocity profiles from Exercise 1 alongside cumulative radial torque distributions in Figure `sol01_fig1`.
"""
    ),
    code(
        r"""def parallel_plate_torque(model_name: str, params: tuple, omega: float, R: float, h: float, r_max: float | None = None) -> float:
    upper = R if r_max is None else r_max
    val, _ = integrate.quad(
        lambda r: float(models.stress(model_name, omega * r / h, *params)) * 2.0 * np.pi * r**2,
        0.0,
        upper,
        epsrel=1e-12,
    )
    return float(val)


R_pp, h_pp, gdot_rim = 0.025, 1.0e-3, 100.0
omega_pp = gdot_rim * h_pp / R_pp

M_newt_full = parallel_plate_torque("newtonian", (10.0,), omega_pp, R_pp, h_pp)
M_newt_95 = parallel_plate_torque("newtonian", (10.0,), omega_pp, R_pp, h_pp, r_max=0.95 * R_pp)
loss_newt = 1.0 - M_newt_95 / M_newt_full

carreau_p = (35.0, 0.002, 12.0, 0.25)
M_car_full = parallel_plate_torque("carreau", carreau_p, omega_pp, R_pp, h_pp)
M_car_95 = parallel_plate_torque("carreau", carreau_p, omega_pp, R_pp, h_pp, r_max=0.95 * R_pp)
loss_car = 1.0 - M_car_95 / M_car_full

print(f"5% radial underfill torque loss (Newtonian): {100*loss_newt:.2f}% (exact 1 - 0.95^4 = {100*(1 - 0.95**4):.2f}%)")
print(f"5% radial underfill torque loss (Carreau)  : {100*loss_car:.2f}% (asymptotic 1 - 0.95^3.25 = {100*(1 - 0.95**3.25):.2f}%)")
assert np.isclose(loss_newt, 1.0 - 0.95**4, rtol=1e-11)
assert 0.15 < loss_car < loss_newt

# Diagnostic Figure: (a) Pipe Velocity Profiles (Ex 1), (b) Cumulative Parallel-Plate Torque Fraction (Ex 3)
r_norm = np.linspace(0.0, 1.0, 200)
cum_newt = r_norm**4
cum_car = np.array([
    parallel_plate_torque("carreau", carreau_p, omega_pp, R_pp, h_pp, r_max=xi * R_pp) / M_car_full
    for xi in r_norm
])

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)
for n_val, col, ls in zip((1.0, 0.50, 0.25), palette(3), ("-", "--", "-.")):
    ax1.plot(
        r_norm,
        uz_power_law(r_norm * R_pipe, V_mean, R_pipe, n_val) / V_mean,
        ls, color=col, lw=1.6, label=f"$n = {n_val:.2f}$"
    )
ax1.set_ylim(-0.08, 2.25)
ax1.set_xlabel(r"Normalized pipe radius $r / R$ ($-$)")
ax1.set_ylabel(r"Normalized axial speed $u_z(r) / V$ ($-$)")
ax1.legend(loc="upper right")
panel_label(ax1, "(a)")

ax2.plot(r_norm, cum_newt, "-", color=COLORS["cobalt"], lw=1.6, label="Newtonian ($r^4$)")
ax2.plot(r_norm, cum_car, "--", color=COLORS["crimson"], lw=1.6, label="Carreau xanthan")
ax2.axvline(0.95, color=COLORS["muted"], ls=":", lw=1.1, label="5% underfill ($0.95 R$)")
ax2.set_ylim(-0.05, 1.08)
ax2.set_xlabel(r"Wetted radius fraction $r_{\mathrm{fill}} / R$ ($-$)")
ax2.set_ylabel(r"Torque fraction $M(r_{\mathrm{fill}}) / M(R)$ ($-$)")
ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=8.0)
panel_label(ax2, "(b)")

show_figure(fig, "sol01_fig1")"""
    ),
    md(
        r"""
Panel (a) illustrates how decreasing $n$ flattens the pipe core and steepens the velocity gradient at $r/R = 1$. Panel (b) demonstrates why sample trimming is one of the largest sources of experimental scatter in parallel-plate rheometry: a barely noticeable $1.25\ \mathrm{mm}$ radial underfill on a $25\ \mathrm{mm}$ plate removes $15.4\%$ to $18.5\%$ of the measured shaft torque.
"""
    ),
]
