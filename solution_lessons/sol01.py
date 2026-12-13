"""Worked Solutions for Chapter 01: What Rheology Measures: Process Rates, De, and Wi."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(solution_header(1)),
    setup_cell(["from scipy import integrate", "from engrheo import models"]),
    md(
        r"""
## Exercise 1 — [Verify] Rabinowitsch Pipe Wall Shear Rate Amplification

### Engineering & Mathematical Strategy
Consider steady, fully developed, axisymmetric laminar flow of a power-law fluid $\tau = K(-du_z/dr)^n$ inside a circular tube of inner radius $R = D / 2 = 0.025\ \mathrm{m}$ at cross-sectional mean velocity $V = 2.0\ \mathrm{m\cdot s^{-1}}$. Balancing axial pressure force $\Delta P \cdot \pi r^2$ against tangential shear force $\tau(r) \cdot 2\pi r L$ on any coaxial fluid cylinder of radius $r$ mandates the constitutive-independent linear stress profile $\tau(r) = \tau_w (r / R)$, where $\tau_w = R \Delta P / (2L)$ is the wall shear stress.

Equating $\tau(r)$ to the power-law constitutive relation (noting $-du_z/dr \ge 0$ because speed decreases toward the wall) yields a separable first-order differential equation:

$$-\frac{du_z}{dr} = \left(\frac{\tau_w}{K}\right)^{1/n}\left(\frac{r}{R}\right)^{1/n}$$

Integrating from radial coordinate $r$ to the stationary pipe wall $r = R$ where no-slip enforces $u_z(R) = 0$ gives:

$$u_z(r) = \left(\frac{\tau_w}{K}\right)^{1/n} \frac{n R}{n + 1}\left[1 - \left(\frac{r}{R}\right)^{(n+1)/n}\right]$$

To eliminate the unknown prefactor $(\tau_w / K)^{1/n}$ in favor of the metered mean velocity $V$, evaluate the area-averaged axial flux across the circular cross section:

$$V = \frac{1}{\pi R^2}\int_0^R u_z(r)\ 2\pi r\ dr = 2\int_0^1 u_z(\xi R)\ \xi\ d\xi = \left(\frac{\tau_w}{K}\right)^{1/n}\frac{n R}{3n + 1}$$

Substituting $(\tau_w / K)^{1/n} R = V(3n + 1)/n$ back into $u_z(r)$ produces the exact normalized velocity profile and true wall shear rate $\dot\gamma_w = -du_z/dr\rvert_{r=R}$:

$$u_z(r) = V\ \frac{3n + 1}{n + 1}\left[1 - \left(\frac{r}{R}\right)^{(n+1)/n}\right], \qquad \dot\gamma_w = \frac{3n + 1}{n}\frac{V}{R} = \frac{3n + 1}{4n}\left(\frac{8V}{D}\right)$$

Notice how a naive Newtonian calculation $(\dot\gamma_{w,\mathrm{N}} = 8V / D)$ underestimates the true wall shear rate by the fractional amount $1 - \dot\gamma_{w,\mathrm{N}} / \dot\gamma_w = 1 - 4n / (3n + 1) = (1 - n)/(3n + 1)$. Below we verify both the flux conservation integral and the wall derivative numerically for $n \in \{1.0, 0.50, 0.25\}$.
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
### Engineering Interpretation
For this $D = 50\ \mathrm{mm}$ sanitary line at $V = 2.0\ \mathrm{m\cdot s^{-1}}$, the nominal Newtonian wall shear rate is $8V / D = 320\ \mathrm{s^{-1}}$. At moderate shear thinning $(n = 0.50)$, the true wall shear rate rises by $25\%$ to $400\ \mathrm{s^{-1}}$ (with $20\%$ naive underestimate). For a strongly shear-thinning hydrocolloid or polymer dope $(n = 0.25)$, $\dot\gamma_w$ climbs to $560\ \mathrm{s^{-1}}$ — an amplification of $1.75\times$, meaning $8V / D$ underestimates the true wall rate by $42.9\%$. Simultaneously, centerline speed $u_z(0) / V = (3n + 1)/(n + 1)$ drops from $2.00$ (parabolic Newtonian flow) down to $1.40$ at $n = 0.25$, which directly alters residence-time distributions in continuous thermal pasteurizers and tubular reactors.

---

## Exercise 2 — [Diagnose] Die-Land Scaling Audit for $De$ and $Wi$ in Extrusion

### Engineering & Mathematical Strategy
Convert all die dimensions to base SI units: $D = 1.2 \times 10^{-3}\ \mathrm{m}$, $L = 18.0 \times 10^{-3}\ \mathrm{m}$ — initial aspect ratio $L / D = 15$ — mean melt speed $V = 0.40\ \mathrm{m\cdot s^{-1}}$, dominant relaxation time $\lambda = 0.45\ \mathrm{s}$, and high-rate flow index $n = 0.35$.
1. **True wall shear rate and Weissenberg number:** Applying Eq. (1.4) gives $\dot\gamma_w = \frac{3n + 1}{4n}(8V / D)$ and $Wi = \lambda\dot\gamma_w$. Notice that $\dot\gamma_w$ and $Wi$ depend exclusively on throughput speed $V$, diameter $D$, and rheology $(\lambda, n)$ — neither contains die length $L$.
2. **Axial residence time and Deborah number:** A fluid parcel traveling at mean velocity $V$ spends transit time $t_{\mathrm{res}} = L / V$ inside the cylindrical land, giving $De = \lambda / t_{\mathrm{res}} = \lambda V / L$.
3. **Design land length for entry-memory relaxation:** Requiring $De \le De_{\mathrm{max}} = 0.20$ [so upstream converging-entry stretch decays by $\exp(-1/De) = \exp(-5) < 1\%$] sets $L_{\mathrm{min}} = \lambda V / De_{\mathrm{max}} = 0.900\ \mathrm{m}$ and $L_{\mathrm{min}} / D = 900\ \mathrm{mm} / 1.2\ \mathrm{mm} = 750$.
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
### Engineering Interpretation
Inside the standard $L / D = 15$ extrusion die $(L = 18\ \mathrm{mm})$, mean transit time is only $t_{\mathrm{res}} = 45\ \mathrm{ms}$ — one-tenth of the polymer relaxation time $\lambda = 450\ \mathrm{ms}$ — yielding $De = 10.0$ alongside an intense wall Weissenberg number $Wi = 1757$ $(\dot\gamma_w = 3905\ \mathrm{s^{-1}})$. Reducing $De$ to $0.20$ at the same throughput would require lengthening the land fiftyfold to $L_{\mathrm{min}} = 900\ \mathrm{mm}$ $(L / D = 750)$, which is mechanically infeasible because barrel pressure drop would climb fiftyfold into hundreds of megapascals. More importantly, even in an infinitely long die where $De \to 0$ (eliminating *entrance* extensional memory), $Wi = \lambda\dot\gamma_w = 1757$ stays unchanged: steady simple shear inside the land continues to stretch polymer chains and store first normal-stress difference $N_1$, ensuring that substantial extrudate die swell persists at the die exit (quantified via Tanner's die-swell theory in Chapter 16).

---

## Exercise 3 — [Extend] Parallel-Plate Radial Stress Contribution & Rim-Trim Error Simulator

### Engineering & Mathematical Strategy
In a parallel-plate fixture of plate radius $R = 0.025\ \mathrm{m}$ and gap $h = 1.0 \times 10^{-3}\ \mathrm{m}$ driven at angular velocity $\Omega = \dot\gamma_R h / R$ — so $\dot\gamma_R = 100\ \mathrm{s^{-1}} \Rightarrow \Omega = 4.0\ \mathrm{rad\cdot s^{-1}}$ — if sample underfilling leaves the outer annulus $r \in (r_{\mathrm{fill}}, R]$ unwetted by liquid, the shaft senses torque only from $r \in [0, r_{\mathrm{fill}}]$:

$$M(r_{\mathrm{fill}}) = \int_0^{r_{\mathrm{fill}}} \tau\left(\frac{\Omega r}{h}\right)\ 2\pi r^2\ dr$$

Examine the analytical scaling of $M(r_{\mathrm{fill}}) / M(R)$ with normalized fill fraction $\xi = r_{\mathrm{fill}} / R \le 1$:
- **Newtonian fluid** $(\tau = \mu \Omega r / h)$: Integrand scales as $r^3$, so $M(r_{\mathrm{fill}}) / M(R) = \xi^4$. A $5\%$ radial underfill (with $\xi = 0.95$, missing just $1.25\ \mathrm{mm}$ at the perimeter of a $25\ \mathrm{mm}$ disk) loses $1 - 0.95^4 = 18.55\%$ of total torque.
- **Asymptotic power-law fluid** $(\tau = K(\Omega r / h)^n)$: Integrand scales as $r^{n+2}$, so $M(r_{\mathrm{fill}}) / M(R) = \xi^{n+3}$. For $n = 0.25$, asymptotic torque loss is $1 - 0.95^{3.25} = 15.36\%$. Because our Carreau xanthan fluid has a higher-viscosity plateau near the center $r \approx 0$ [where $\lambda\dot\gamma(r) \lesssim 1$ for $r / R \lesssim 0.001$], exact Gauss–Kronrod quadrature captures the full radial transition cleanly.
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

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
for n_val, col, ls in zip((1.0, 0.50, 0.25), palette(3), ("-", "--", "-.")):
    ax1.plot(
        r_norm,
        uz_power_law(r_norm * R_pipe, V_mean, R_pipe, n_val) / V_mean,
        ls, color=col, lw=1.6, label=f"$n = {n_val:.2f}$"
    )
ax1.set_ylim(-0.08, 2.25)
ax1.set_xlabel(r"Normalized pipe radius $r / R$ ($-$)")
ax1.set_ylabel(r"Normalized axial speed $u_z(r) / V$ ($-$)")
ax1.legend(loc="upper right", fontsize=8.0)
panel_label(ax1, "(a)", "Power-law pipe velocity profiles")

ax2.plot(r_norm, cum_newt, "-", color=COLORS["cobalt"], lw=1.6, label=r"Newtonian ($r^4$)")
ax2.plot(r_norm, cum_car, "--", color=COLORS["crimson"], lw=1.6, label="Carreau xanthan")
ax2.axvline(0.95, color=COLORS["muted"], ls=":", lw=1.1, label=r"5% underfill ($0.95 R$)")
ax2.set_ylim(-0.05, 1.08)
ax2.set_xlabel(r"Wetted radius fraction $r_{\mathrm{fill}} / R$ ($-$)")
ax2.set_ylabel(r"Torque fraction $M(r_{\mathrm{fill}}) / M(R)$ ($-$)")
ax2.legend(loc="upper left", fontsize=7.8)
panel_label(ax2, "(b)", "Parallel-plate radial torque share")

show_figure(fig, "sol01_fig1")"""
    ),
    md(
        r"""
### Engineering Interpretation & How to Read the Solution Figure
- **Rim-Trimming SOP Implication:** Even for a strongly shear-thinning Carreau fluid $(n = 0.25)$, a $5\%$ radial underfill (with $1.25\ \mathrm{mm}$ around a $25\ \mathrm{mm}$ plate) strips away $15.36\%$ of measured torque — virtually identical to the power-law asymptote $1 - 0.95^{3.25}$ because at $\dot\gamma_R = 100\ \mathrm{s^{-1}}$ over $99\%$ of the torque comes from $r / R > 0.1$, where $\lambda\dot\gamma > 120$. In rotational rheometry SOPs, operators must lower the upper plate to a slightly larger trim gap $(h + 0.05\ \mathrm{mm})$, trim flush with a flat plastic blade without scooping sample inward, and then step down to the final measurement gap $h$ to achieve the slightly convex precision meniscus specified by Macosko (1994) and Ewoldt et al. (2015).
- **Panel (a) — Power-law pipe velocity profiles (Exercise 1):** Decreasing $n$ from $1.00$ (solid indigo parabola) through $0.50$ (dashed cerulean) to $0.25$ (dash-dotted crimson) blunts the core velocity toward a flat plug while tilting the curve much more steeply into the wall at $r / R = 1$, visualizing the physical origin of the $1.75\times$ Rabinowitsch wall shear-rate amplification.
- **Panel (b) — Parallel-plate radial torque share (Exercise 3):** Plotting cumulative torque fraction $M(r_{\mathrm{fill}}) / M(R)$ shows how little the inner half of the disk contributes: the entire inner region $0 \le r / R \le 0.50$ generates only $0.5^4 = 6.25\%$ of Newtonian torque and $0.5^{3.25} = 10.5\%$ of xanthan torque, whereas the narrow outer band to the right of the vertical dotted line $(0.95 \le r / R \le 1.00)$ accounts for $15.4\%$ to $18.6\%$ of the entire rheometer reading.
"""
    ),
]
