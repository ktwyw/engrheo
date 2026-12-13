"""Chapter 15 — Pipe Flow of Non-Newtonian Fluids: Plug Profiles, Turbulence, and Restart."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(15)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Sizing pumps and transfer pipelines for mineral slurries, fresh structural concrete, oilfield drilling fluids, and formulated food pastes cannot rely on the Newtonian Hagen-Poiseuille law or Moody chart. Shear thinning flattens the cross-sectional velocity profile, lubricating the high-shear wall layer while slowing the centerline relative to mean velocity. When a material possesses a yield stress $\tau_y$, the low-stress core near the pipe axis cannot deform at all and translates downstream as a rigid **unsheared plug**—or freezes the entire pipeline after a shutdown until the pump supplies a minimum static restart pressure $\Delta P_{\mathrm{start}} = 4\tau_y L / D$.

At higher pumping rates—such as circulating drilling fluid down a drill string several kilometers deep—non-Newtonian pipe flow transitions from laminar to turbulent. Predicting that transition and the resulting steep rise in frictional pressure loss requires replacing the Newtonian Reynolds number with the **Metzner-Reed generalized Reynolds number** $Re_{\mathrm{MR}}$, evaluating the **Ryan-Johnson stability threshold** $Re_c(n)$, and solving implicit friction correlations (**Buckingham-Reiner** for laminar Bingham plastics and **Dodge-Metzner** for turbulent power-law fluids) with strict root bracketing.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Derive the universal linear pipe stress profile $\tau(r) = \tau_w \lvert r\rvert / R$, formulate full-diameter symmetrical velocity profiles on $r / R \in [-1, 1]$ and plug radii $r_p / R = \tau_y / \tau_w$ for power-law and Herschel-Bulkley fluids, state the Buckingham-Reiner and Dodge-Metzner friction equations, and explain the no-slip upper bound versus lubricating wall-slip layers in concrete pumping.
- **Algorithmic & Practical:** Verify closed-form Herschel-Bulkley flow rates against radial quadrature with a plug breakpoint, bracket the Buckingham-Reiner equation strictly above the physical yield floor $f_{\mathrm{yield}} = 2 He / Re_B^2$ to avoid spurious sub-yield algebraic roots at high Bingham number where $Bn > 12.70$, and size laminar/turbulent drilling-mud and restart pressures.
- **Verification:** Confirm exact axisymmetric parity $u(-r) = u(r)$, machine-precision equivalence between Buckingham-Reiner friction factors and `flows.pipe_hb`, and quantitative agreement between $f = 16 / Re_{\mathrm{MR}}$ and closed-form laminar pressure gradients.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Universal Axial Momentum Balance and Symmetrical Pipe Profiles

Consider steady, fully developed, incompressible axial flow along a straight circular pipe of inner diameter $D = 2R$ and length $L$ under pressure drop $\Delta P > 0$. Balancing pressure force $\Delta P\ \pi r^2$ on a coaxial cylinder of radius $\lvert r\rvert \le R$ against wall-ward shear force $\tau(r)\ 2\pi \lvert r\rvert L$ yields a linear radial stress distribution independent of the constitutive model:

$$\tau(r) = \frac{\Delta P}{2L}\lvert r\rvert = \tau_w \frac{\lvert r\rvert}{R}, \qquad \tau_w = \frac{\Delta P\ R}{2L} = \frac{\Delta P\ D}{4L} \tag{15.1}$$

For a **power-law fluid** [where $\tau = K\dot\gamma^n$, $\dot\gamma = -du/d\lvert r\rvert \ge 0$, and no-slip boundary condition $u(\pm R) = 0$], integrating across the full symmetrical cross section $r \in [-R, R]$ gives

$$u(r) = \frac{n}{n + 1}\left(\frac{\tau_w}{K}\right)^{1/n} R\left[1 - \left(\frac{\lvert r\rvert}{R}\right)^{1 + 1/n}\right], \qquad Q = \frac{\pi R^3 n}{3n + 1}\left(\frac{\tau_w}{K}\right)^{1/n}, \qquad \frac{u_{\max}}{V} = \frac{3n + 1}{n + 1} \tag{15.2}$$

where $V = Q / (\pi R^2)$ is the cross-sectional mean velocity. As $n$ decreases from $1$ [parabolic Newtonian profile with $u_{\max}/V = 2$] toward $0$, $u(r)$ flattens toward a blunted profile.

For a **Herschel-Bulkley fluid** [where $\tau = \tau_y + K\dot\gamma^n$ for $\tau > \tau_y$, reducing to a **Bingham plastic** when $n = 1$ and $K = \mu_p$], flow occurs only when $\tau_w > \tau_y$. Inside the core $\lvert r\rvert \le r_p$, the local shear stress $\tau(r)$ falls below $\tau_y$, so $\dot\gamma = 0$ and the core moves at uniform plug velocity $u_p$:

$$\frac{r_p}{R} = \frac{\tau_y}{\tau_w}, \qquad \Delta P_{\mathrm{start}} = \frac{4\tau_y L}{D} \qquad (\text{minimum pressure to initiate flow, }\tau_w = \tau_y) \tag{15.3}$$

Outside the plug where $r_p < \lvert r\rvert \le R$, integrating $-du/d\lvert r\rvert = [(\tau_w \lvert r\rvert / R - \tau_y)/K]^{1/n}$ yields the exact closed-form flow rate [Bingham-Buckingham when $n = 1$]:

$$Q = \pi R^3 \left(\frac{\tau_w}{K}\right)^{1/n} (1 - \xi)^{1 + 1/n}\left[\frac{(1 - \xi)^2}{3 + 1/n} + \frac{2\xi(1 - \xi)}{2 + 1/n} + \frac{\xi^2}{1 + 1/n}\right], \qquad \xi = \frac{\tau_y}{\tau_w} \in (0, 1) \tag{15.4}$$

### 2.2 High-$Bn$ Buckingham-Reiner Friction Law for Bingham Plastics

Defining the **Fanning friction factor** $f = \tau_w / (\frac{1}{2}\rho V^2)$ [note that the Darcy-Weisbach factor is $f_D = 4f$, so $\Delta P = 4f(L/D)(\frac{1}{2}\rho V^2)$], the plastic Reynolds number $Re_B = \rho V D / \mu_p$, the Hedstrom number $He = \rho\tau_y D^2 / \mu_p^2$, and the Bingham number $Bn = He / Re_B = \tau_y D / (\mu_p V)$, setting $n = 1$ in Eq. (15.4) yields the implicit **Buckingham-Reiner equation**:

$$f = \frac{16}{Re_B}\left(1 + \frac{He}{6 Re_B} - \frac{He^4}{3 f^3 Re_B^7}\right), \qquad f > f_{\mathrm{yield}} = \frac{2 He}{Re_B^2} \tag{15.5}$$

Here $f > f_{\mathrm{yield}}$ enforces $\tau_w > \tau_y$, i.e. $\xi = 2 He / (f Re_B^2) < 1$. Because Eq. (15.5) is a quartic polynomial in $f$, a second positive algebraic root exists inside the non-physical sub-yield region $0 < f < f_{\mathrm{yield}}$; whenever $Bn > 2048^{1/3} \approx 12.70$, $f_{\mathrm{yield}}$ exceeds the Newtonian value $16 / Re_B$, so numerical solvers must bracket strictly above $\max(f_{\mathrm{yield}},\ 16 / Re_B)$.

### 2.3 Metzner-Reed Reynolds Number, Ryan-Johnson Transition, and Dodge-Metzner Turbulence

Metzner & Reed (1955) defined a generalized Reynolds number for power-law fluids so that the laminar Fanning friction relation preserves its Newtonian form $f = 16 / Re_{\mathrm{MR}}$ identically:

$$Re_{\mathrm{MR}} = \frac{\rho V^{2-n} D^n}{8^{n-1} K \left(\frac{3n + 1}{4n}\right)^n} \tag{15.6}$$

Laminar flow persists up to the **Ryan & Johnson (1959)** stability threshold $Re_c(n)$, above which smooth-pipe turbulent friction follows the implicit **Dodge & Metzner (1959)** correlation:

$$Re_c(n) = \frac{6464\ n\ (2 + n)^{(2 + n)/(1 + n)}}{(1 + 3n)^2}, \qquad \frac{1}{\sqrt{f}} = \frac{4.0}{n^{0.75}}\log_{10}\left(Re_{\mathrm{MR}}\ f^{1 - n/2}\right) - \frac{0.4}{n^{1.2}} \tag{15.7}$$

Notice that $Re_c(1) = 2100$ [specifically $2099.3$], whereas shear thinning delays transition slightly up to a maximum $Re_c \approx 2397$ near $n \approx 0.41$.

### Notation & SI Units

| Symbol | Meaning | SI Unit |
| :--- | :--- | :--- |
| $R,\ D,\ L$ | Pipe inner radius, inner diameter $2R$, and axial length | $\mathrm{m}$ |
| $\Delta P,\ \tau_w,\ \Delta P_{\mathrm{start}}$ | Axial pressure drop, wall shear stress $\Delta P D / (4L)$, and static restart threshold | $\mathrm{Pa}$ |
| $Q,\ V,\ u(r),\ r_p$ | Volumetric flow rate, mean velocity, axial profile on $[-R, R]$, and plug radius | $\mathrm{m^3\cdot s^{-1}}$, $\mathrm{m\cdot s^{-1}}$, $\mathrm{m\cdot s^{-1}}$, $\mathrm{m}$ |
| $\tau_y,\ \mu_p,\ K,\ n$ | Yield stress, Bingham plastic viscosity, consistency index, and flow index | $\mathrm{Pa}$, $\mathrm{Pa\cdot s}$, $\mathrm{Pa\cdot s^n}$, dimensionless |
| $f$ | Fanning friction factor $\tau_w / (\frac{1}{2}\rho V^2)$ [one quarter of Darcy $f_D$] | dimensionless |
| $Re_B,\ He,\ Bn$ | Bingham Reynolds $\rho V D/\mu_p$, Hedstrom $\rho\tau_y D^2/\mu_p^2$, and Bingham $He / Re_B$ | dimensionless |
| $Re_{\mathrm{MR}},\ Re_c(n)$ | Metzner-Reed Reynolds number and Ryan-Johnson critical transition value | dimensionless |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

We verify two core numerical mechanisms inside `engrheo.flows` from scratch:
1. **Cross-sectional velocity quadrature with a plug slope-discontinuity breakpoint:** Integrating $Q = \int_0^R 2\pi r\ u(r)\ dr$ for a Herschel-Bulkley fluid with `scipy.integrate.quad(..., points=[r_p])` and checking exact axisymmetric parity $u(-r) = u(r)$ on $r / R \in [-1, 1]$.
2. **High-Bingham-number root bracketing in the Buckingham-Reiner quartic:** Evaluating the residual $g(f) = f - \frac{16}{Re_B}(1 + \frac{He}{6 Re_B} - \frac{He^4}{3 f^3 Re_B^7})$ at $Bn = 40 > 12.70$. At the yield boundary $f_{\mathrm{yield}} = 2 He / Re_B^2$, substituting $He / (f_{\mathrm{yield}} Re_B^2) = 1/2$ gives $g(f_{\mathrm{yield}}) = f_{\mathrm{yield}} - \frac{16}{Re_B}(1 + \frac{Bn}{6} - \frac{Bn}{24}) - f_{\mathrm{yield}} = -\frac{16}{Re_B} < 0$ identically for all $Re_B, He > 0$, guaranteeing a unique physical root strictly above $f_{\mathrm{yield}}$.

> **Numerical & Experimental Watch-Outs:**
> - **Fanning versus Darcy-Weisbach factor of 4:** Chemical engineering rheology literature (Metzner & Reed 1955; Chhabra & Richardson 2008) and `engrheo.flows` use the **Fanning** factor [with $f = 16 / Re$ in laminar flow], whereas mechanical/civil Moody charts use Darcy-Weisbach [with $f_D = 64 / Re = 4f$]. Mixing the two introduces a $4\times$ pressure-drop error.
> - **Spurious sub-yield Buckingham-Reiner root** above $Bn = 12.70$: In slow paste or concrete lines where $Bn = \tau_y D / (\mu_p V) > 2048^{1/3} \approx 12.70$, a naive solver initialized near $f_0 = 16 / Re_B$ sits *below* $f_{\mathrm{yield}}$ and can converge to the unphysical sub-yield root where $\tau_w < \tau_y$. Always bracket with lower bound $\max(2 He / Re_B^2,\ 16 / Re_B)$.
> - **Concrete lubricating wall-slip layer:** Fresh concrete pumped through steel slicklines forms a millimeter-thin, aggregate-depleted cement-paste lubricating layer at the wall. No-slip Bingham pipe calculations provide a **conservative upper bound** on pumping pressure; field line sizing combines rheometry with interface tribometry.
> - **Thixotropic shut-in gelation:** Static restart pressure $\Delta P_{\mathrm{start}} = 4\tau_{y,\mathrm{stat}} L / D$ uses the *static* yield stress after the worst-case shut-in duration, which in drilling muds and waxy crudes can exceed the dynamic flow-curve $\tau_y$ by $2\times$ to $10\times$ (Chapter 06).
"""
    ),
    setup_cell(
        [
            "from scipy import integrate, optimize",
            "from engrheo import datasets, fitting, flows, geometry",
        ]
    ),
    code(
        r"""# 1. Symmetrical profile parity and radial quadrature check against closed-form Herschel-Bulkley solver
R_demo, Q_demo = 0.025, 1.5e-3  # 50 mm ID pipe, 1.5 L/s
tau_y_demo, K_demo, n_demo = 8.0, 0.30, 0.50
hb_sol = flows.pipe_hb(tau_y_demo, K_demo, n_demo, R_demo, Q=Q_demo)

r_sym = np.linspace(-R_demo, R_demo, 401)
u_sym = flows.velocity_hb(r_sym, tau_y_demo, K_demo, n_demo, R_demo, hb_sol["dp_per_L"])
assert np.allclose(u_sym, u_sym[::-1], rtol=1e-14, atol=1e-15)

Q_quad, _ = integrate.quad(
    lambda s: 2.0 * np.pi * s * flows.velocity_hb(s, tau_y_demo, K_demo, n_demo, R_demo, hb_sol["dp_per_L"]),
    0.0,
    R_demo,
    points=[hb_sol["plug_radius"]],
    epsabs=0.0,
    epsrel=1e-12,
)
print(f"HB radial quadrature Q = {Q_quad:.12e} m^3/s vs closed-form {hb_sol['Q']:.12e} m^3/s")
assert np.isclose(Q_quad, hb_sol["Q"], rtol=1e-11)

# 2. High-Bingham-number (Bn = 40 > 12.70) Buckingham-Reiner root audit vs pipe_hb
rho_b, D_b, tau_y_b, mu_p_b = 2350.0, 0.125, 600.0, 45.0
Bn_target = 40.0
V_slow = tau_y_b * D_b / (mu_p_b * Bn_target)
Q_slow = V_slow * np.pi * (D_b / 2.0) ** 2
Re_B = rho_b * V_slow * D_b / mu_p_b
He_B = flows.hedstrom(rho_b, D_b, tau_y_b, mu_p_b)


def br_residual(f_val: float) -> float:
    return f_val - (16.0 / Re_B) * (1.0 + He_B / (6.0 * Re_B) - (He_B**4) / (3.0 * (f_val**3) * (Re_B**7)))


f_yield = 2.0 * He_B / (Re_B**2)
# Demonstrate the spurious sub-yield algebraic root sitting below f_yield when Bn > 12.70
f_spurious = optimize.brentq(br_residual, 0.1 * (16.0 / Re_B), 0.9999 * f_yield)
f_physical_scratch = optimize.brentq(br_residual, f_yield, 2.0 * f_yield)
f_pkg = flows.fanning_bingham_laminar(Re_B, He_B)
f_from_pipe_hb = flows.pipe_hb(tau_y_b, mu_p_b, 1.0, D_b / 2.0, Q=Q_slow)["tau_w"] / (0.5 * rho_b * V_slow**2)

print(f"High-Bn test (Bn = {He_B / Re_B:.1f}): 16/Re_B = {16.0 / Re_B:.2f} < f_yield = {f_yield:.2f}")
print(f"  Spurious sub-yield root = {f_spurious:.4f} (tau_w/tau_y = {f_spurious / f_yield:.3f} < 1, unphysical)")
print(f"  Physical root: scratch = {f_physical_scratch:.6f}, fanning_bingham_laminar = {f_pkg:.6f}, pipe_hb = {f_from_pipe_hb:.6f}")
assert f_spurious < f_yield < f_pkg
assert np.isclose(f_physical_scratch, f_pkg, rtol=1e-12)
assert np.isclose(f_pkg, f_from_pipe_hb, rtol=1e-11)"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Full Symmetrical Pipe Profiles and High-Rise Concrete Pumping

In Figure 15.1(a), we compare full-diameter symmetrical velocity profiles $u(r) / V$ over $r / R \in [-1, 1]$ at identical volumetric flow rate [$D = 50\ \mathrm{mm}$, $Q = 1.5\ \mathrm{L\cdot s^{-1}}$] for a Newtonian liquid with $\mu = 0.1\ \mathrm{Pa\cdot s}$, a shear-thinning power-law liquid with $K = 0.5\ \mathrm{Pa\cdot s^{0.4}}$ and $n = 0.4$, and a viscoplastic Herschel-Bulkley slurry with $\tau_y = 8.0\ \mathrm{Pa}$, $K = 0.3\ \mathrm{Pa\cdot s^{0.5}}$, and $n = 0.5$.

In Figure 15.1(b), we fit `concrete_flow_curve.csv` [**Tier 2 — Synthetic Teaching Dataset** modeled after fresh self-compacting concrete with Bingham generating parameters $\tau_y = 600\ \mathrm{Pa}$ and $\mu_p = 45\ \mathrm{Pa\cdot s}$ plus $4\%$ scatter] and compute the no-slip upper-bound pumping curve along a $L = 100\ \mathrm{m}$, $D = 125\ \mathrm{mm}$ steel slickline across $Q \in [2,\ 60]\ \mathrm{m^3\cdot h^{-1}}$, cross-verifying `flows.pipe_hb` against `flows.fanning_bingham_laminar` across the entire Bingham-number range.
"""
    ),
    code(
        r"""# Symmetrical pipe profiles on r/R in [-1, 1]
R_pipe, Q_pipe = 0.025, 1.5e-3
r_full = np.linspace(-R_pipe, R_pipe, 501)

sol_newt = flows.pipe_power_law(0.1, 1.0, R_pipe, Q=Q_pipe)
sol_pl = flows.pipe_power_law(0.5, 0.4, R_pipe, Q=Q_pipe)
sol_hb = flows.pipe_hb(8.0, 0.3, 0.5, R_pipe, Q=Q_pipe)
V_mean = sol_newt["V"]

u_newt = flows.velocity_power_law(r_full, 0.1, 1.0, R_pipe, sol_newt["dp_per_L"]) / V_mean
u_pl = flows.velocity_power_law(r_full, 0.5, 0.4, R_pipe, sol_pl["dp_per_L"]) / V_mean
u_hb = flows.velocity_hb(r_full, 8.0, 0.3, 0.5, R_pipe, sol_hb["dp_per_L"]) / V_mean
rp_norm = sol_hb["plug_radius"] / R_pipe

# Concrete pumping curve from Tier-2 synthetic Bingham dataset
conc_df = pd.read_csv(datasets.path("concrete_flow_curve.csv"), comment="#")
bing_fit = fitting.fit_flow_curve(conc_df["shear_rate_1_s"], conc_df["shear_stress_Pa"], "bingham")
ty_c, mup_c = bing_fit.params["tau_y"], bing_fit.params["mu_p"]

D_conc, L_conc, rho_conc = 0.125, 100.0, 2350.0
Q_m3h = np.linspace(2.0, 60.0, 40)
Q_m3s = Q_m3h / 3600.0

dp_hb_bar = np.array([flows.pipe_hb(ty_c, mup_c, 1.0, D_conc / 2.0, Q=float(q))["dp_per_L"] * L_conc / 1e5 for q in Q_m3s])
He_conc = flows.hedstrom(rho_conc, D_conc, ty_c, mup_c)
Q_chk_m3h = np.array([3.0, 10.0, 20.0, 30.0, 45.0, 60.0])
dp_br_bar = []
for qh in Q_chk_m3h:
    v_c = (qh / 3600.0) / (np.pi * (D_conc / 2.0) ** 2)
    re_c = rho_conc * v_c * D_conc / mup_c
    f_c = flows.fanning_bingham_laminar(re_c, He_conc)
    dp_br_bar.append(4.0 * f_c * (L_conc / D_conc) * (0.5 * rho_conc * v_c**2) / 1e5)
dp_br_bar = np.asarray(dp_br_bar)
dp_start_conc_bar = 4.0 * ty_c * L_conc / D_conc / 1e5

cols = palette(3)
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

# Panel (a): Symmetrical velocity profiles u(r)/V vs r/R in [-1, 1]
ax1.axhspan(-rp_norm, rp_norm, color=COLORS["peach"], alpha=0.65, label=rf"HB plug ($|r|/R \leq {rp_norm:.2f}$)")
ax1.plot(u_newt, r_full / R_pipe, "-", color=cols[0], label="Newtonian (n = 1.0)")
ax1.plot(u_pl, r_full / R_pipe, "--", color=cols[1], label="Power law (n = 0.4)")
ax1.plot(u_hb, r_full / R_pipe, "-", color=cols[2], lw=1.9, label="Herschel-Bulkley")
ax1.set(
    xlabel=r"Normalized axial velocity $u(r) / V$ (-)",
    ylabel=r"Radial coordinate $r / R$ (-)",
    xlim=(0.0, 2.2),
    ylim=(-1.0, 1.0),
)
ax1.legend(loc="center left", fontsize=7.2)
panel_label(ax1, "(a)")

# Panel (b): Concrete slickline pumping curve (no-slip Bingham upper bound)
ax2.fill_between(Q_m3h, 0.0, dp_start_conc_bar, color=COLORS["ice"], alpha=0.7, label=rf"Yield floor $4\tau_y L/D = {dp_start_conc_bar:.1f}$ bar")
ax2.plot(Q_m3h, dp_hb_bar, "-", color=COLORS["cobalt"], lw=1.8, label="No-slip Bingham (pipe_hb)")
ax2.plot(Q_chk_m3h, dp_br_bar, "o", color=COLORS["crimson"], mfc="none", ms=4.8, label="Buckingham-Reiner check")
ax2.axvline(30.0, color=COLORS["muted"], ls=":", lw=1.0, label=r"Design rate $30\ \mathrm{m^3/h}$")
ax2.set(
    xlabel=r"Concrete flow rate $Q$ ($\mathrm{m^3\cdot h^{-1}}$)",
    ylabel=r"Pressure drop $\Delta P$ (bar)",
    xlim=(0.0, 62.0),
    ylim=(0.0, 105.0),
)
ax2.legend(loc="upper left", fontsize=7.1)
panel_label(ax2, "(b)", x=0.96, y=0.34, ha="right")

show_figure(fig, "ch15_profiles_and_concrete")

# Verification assertions
sol_30 = flows.pipe_hb(ty_c, mup_c, 1.0, D_conc / 2.0, Q=30.0 / 3600.0)
Re_30 = rho_conc * sol_30["V"] * D_conc / mup_c
dp_hb_at_chk = np.array([flows.pipe_hb(ty_c, mup_c, 1.0, D_conc / 2.0, Q=float(qh / 3600.0))["dp_per_L"] * L_conc / 1e5 for qh in Q_chk_m3h])

print(f"Concrete Bingham fit (synthetic observations): tau_y = {ty_c:.1f} Pa, mu_p = {mup_c:.2f} Pa s")
print(f"At 30 m^3/h: V = {sol_30['V']:.2f} m/s, Re_B = {Re_30:.1f} (deeply laminar), dP = {sol_30['dp_per_L']*L_conc/1e5:.1f} bar")
print(f"Max relative difference pipe_hb vs fanning_bingham_laminar: {np.max(np.abs(dp_br_bar - dp_hb_at_chk) / dp_hb_at_chk):.3e}")
assert np.isclose(u_newt.max(), 2.0, rtol=1e-5)
assert np.isclose(u_pl.max(), (3.0 * 0.4 + 1.0) / (0.4 + 1.0), rtol=1e-5)
assert np.allclose(dp_br_bar, dp_hb_at_chk, rtol=1e-10)
assert Re_30 < 200.0"""
    ),
    md(
        r"""
### How to Read Figure 15.1

- **Panel (a):** Curves are evaluated directly across $r / R \in [-1, 1]$ via `flows.velocity_power_law` and `flows.velocity_hb`. Shear thinning lowers the centerline peak from $u_{\max}/V = 2.00$ (Newtonian) to $1.57$ [at $n = 0.4$], while the Herschel-Bulkley fluid exhibits an exact flat velocity plateau across the shaded central plug $\lvert r\rvert / R \le \tau_y / \tau_w = 0.25$.
- **Panel (b):** The solid blue curve plots the no-slip Bingham pumping pressure over $100\ \mathrm{m}$ of $125\ \mathrm{mm}$ pipe fitted to the Tier-2 synthetic concrete dataset; open crimson circles confirm identical pressures from `flows.fanning_bingham_laminar` even at $Q = 3\ \mathrm{m^3\cdot h^{-1}}$ where $Bn = 24.5 > 12.70$. The shaded base band shows the flow-rate-independent static yield floor $4\tau_y L / D \approx 19.3\ \mathrm{bar}$; in field concrete pumping, wall lubrication by a cement-rich slip film typically lowers measured line pressure below this no-slip upper bound.

---

### 4.2 Drilling-Mud Hydraulics: Laminar-to-Turbulent Transition and Gelled-Line Restart

Next we examine `drilling_mud_fann.csv` [**Tier 2 — Synthetic Teaching Dataset** simulating six-speed Fann 35 readings of a water-based drilling fluid generated from Herschel-Bulkley $\tau_y = 4.8\ \mathrm{Pa}$, $K = 0.35\ \mathrm{Pa\cdot s^n}$, $n = 0.62$, quantized to $0.5^{\circ}$ dial resolution]. Inside a $D = 0.1086\ \mathrm{m}$ [4.276 in] drill pipe with $\rho = 1200\ \mathrm{kg\cdot m^{-3}}$, high circulation shear rates [$100 - 600\ \mathrm{rpm}$, $\dot\gamma \ge 170\ \mathrm{s^{-1}}$] follow an effective power law for Metzner-Reed / Dodge-Metzner friction design, whereas restarting a stagnant $1000\ \mathrm{m}$ string requires overcoming the low-shear yield stress along the entire wall.
"""
    ),
    code(
        r"""mud_df = pd.read_csv(datasets.path("drilling_mud_fann.csv"), comment="#")
tau_mud, rate_mud = geometry.fann35(mud_df["rpm"].to_numpy(), mud_df["dial_reading_deg"].to_numpy())
ord_all = np.argsort(rate_mud)
rate_mud, tau_mud = rate_mud[ord_all], tau_mud[ord_all]

high_mask = rate_mud >= 170.0  # 100-600 rpm drill-pipe shear window
pl_mud = fitting.fit_flow_curve(rate_mud[high_mask], tau_mud[high_mask], "power_law").params
hb_mud = fitting.fit_flow_curve(rate_mud, tau_mud, "herschel_bulkley").params

D_drill, L_drill, rho_mud = 0.1086, 1000.0, 1200.0
gpm_to_m3s = 6.30901964e-5

# Sweep friction-factor chart across Re_MR and mud pump curve across 40..600 US gal/min
re_grid = np.logspace(2.2, 5.0, 220)
gpm_grid = np.linspace(40.0, 600.0, 140)
mud_hyd = [flows.pressure_drop_power_law(float(g * gpm_to_m3s), D_drill, L_drill, rho_mud, pl_mud["K"], pl_mud["n"]) for g in gpm_grid]
dp_mud_bar = np.array([r["dp"] / 1e5 for r in mud_hyd])
dp_lam_extrap_bar = np.array(
    [flows.pipe_power_law(pl_mud["K"], pl_mud["n"], D_drill / 2.0, Q=float(g * gpm_to_m3s))["dp_per_L"] * L_drill / 1e5 for g in gpm_grid]
)
dp_restart_bar = 4.0 * hb_mud["tau_y"] * L_drill / D_drill / 1e5

op_gpms = (150.0, 300.0, 500.0)
op_pts = [flows.pressure_drop_power_law(g * gpm_to_m3s, D_drill, L_drill, rho_mud, pl_mud["K"], pl_mud["n"]) for g in op_gpms]

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

# Panel (a): Dodge-Metzner Fanning chart f(Re_MR, n) + mud operating points
for n_val, col, ls_style in ((1.0, COLORS["indigo"], "-"), (pl_mud["n"], COLORS["crimson"], "-"), (0.35, COLORS["cerulean"], "--")):
    f_curve = np.array([flows.fanning_power_law(float(re), n_val) for re in re_grid])
    lbl = f"n = {n_val:.2f} (mud)" if np.isclose(n_val, pl_mud["n"]) else f"n = {n_val:.2f}"
    ax1.loglog(re_grid, f_curve, ls=ls_style, color=col, label=lbl)

ax1.loglog(
    [p["Re_MR"] for p in op_pts],
    [p["f_fanning"] for p in op_pts],
    "o",
    color=COLORS["carmine"],
    mfc="none",
    ms=5.5,
    mew=1.3,
    label="150, 300, 500 gpm",
)
ax1.set(
    xlabel=r"Metzner-Reed Reynolds number $Re_{\mathrm{MR}}$ (-)",
    ylabel=r"Fanning friction factor $f$ (-)",
    xlim=(150.0, 1.0e5),
    ylim=(1.5e-3, 0.15),
)
ax1.legend(loc="upper right", fontsize=7.2)
panel_label(ax1, "(a)", x=0.05, y=0.14)

# Panel (b): Drill-string pressure loss per 1000 m vs pump rate + static restart floor
Re_crit_mud = flows.critical_reynolds_power_law(pl_mud["n"])
idx_trans = int(np.argmax([r["Re_MR"] > Re_crit_mud for r in mud_hyd]))
gpm_crit = float(gpm_grid[idx_trans])

ax2.axvspan(gpm_crit, 610.0, color=COLORS["peach"], alpha=0.55, label=f"Turbulent (> {gpm_crit:.0f} gpm)")
ax2.plot(gpm_grid, dp_mud_bar, "-", color=COLORS["crimson"], lw=1.8, label="Laminar / Dodge-Metzner")
ax2.plot(gpm_grid, dp_lam_extrap_bar, ":", color=COLORS["indigo"], lw=1.4, label="Laminar-only extrapolation")
ax2.axhline(dp_restart_bar, color=COLORS["cerulean"], ls="--", lw=1.3, label=rf"Static restart ({dp_restart_bar:.2f} bar)")
ax2.plot(op_gpms, [p["dp"] / 1e5 for p in op_pts], "o", color=COLORS["carmine"], mfc="none", ms=5.2, mew=1.2)
ax2.set(
    xlabel=r"Mud circulation rate $Q$ (US gal$\cdot\mathrm{min^{-1}}$)",
    ylabel=r"Pressure loss $\Delta P$ per 1000 m (bar)",
    xlim=(40.0, 600.0),
    ylim=(0.0, 26.0),
)
ax2.legend(loc="upper left", fontsize=7.0)
panel_label(ax2, "(b)", x=0.96, y=0.95, ha="right")

show_figure(fig, "ch15_drilling_hydraulics")

for g_val, p_val in zip(op_gpms, op_pts):
    print(
        f"{g_val:5.0f} gpm: V = {p_val['V']:.2f} m/s, Re_MR = {p_val['Re_MR']:6.0f} "
        f"(Re_c = {p_val['Re_critical']:.0f}) -> {p_val['regime']:<9}, dP = {p_val['dp']/1e5:5.2f} bar/km"
    )
print(f"HB yield stress = {hb_mud['tau_y']:.2f} Pa -> minimum restart pressure = {dp_restart_bar:.2f} bar per 1000 m")

assert op_pts[0]["regime"] == "laminar"
assert op_pts[1]["regime"] == "turbulent" and op_pts[2]["regime"] == "turbulent"
assert op_pts[2]["dp"] > 2.0 * flows.pipe_power_law(pl_mud["K"], pl_mud["n"], D_drill / 2.0, Q=500.0 * gpm_to_m3s)["dp_per_L"] * L_drill"""
    ),
    md(
        r"""
### How to Read Figure 15.2

- **Panel (a):** Below $Re_c(n) \approx 2280 - 2400$, all power-law curves collapse onto the single laminar line $f = 16 / Re_{\mathrm{MR}}$. Above $Re_c(n)$, the Dodge-Metzner turbulent branches jump upward and stratify by $n$, with stronger shear thinning [lower $n$] yielding noticeably lower turbulent smooth-pipe friction factors than a Newtonian liquid at the same $Re_{\mathrm{MR}}$. Open carmine circles mark the drilling mud at $150\ \mathrm{gpm}$ (laminar) and $300,\ 500\ \mathrm{gpm}$ (turbulent).
- **Panel (b):** Up to the transition knee near $265\ \mathrm{gpm}$, drill-string pressure loss grows sub-linearly as $\Delta P \propto Q^n$ [with $n \approx 0.46$]; entering the shaded turbulent zone bends the curve sharply upward [scaling as $\Delta P \propto Q^{1.75 - 1.9}$], reaching more than twice the naive laminar extrapolation (dotted indigo curve) at $500\ \mathrm{gpm}$. The horizontal dashed line marks the unaged static restart threshold $4\tau_y L / D \approx 1.85\ \mathrm{bar\cdot km^{-1}}$.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Structural Consequences of Plug Flow and Generalized Friction Laws

In laminar flow of a strongly shear-thinning or yield-stress suspension, almost all velocity gradient is confined to a narrow annular boundary layer near $r = R$ while the central core experiences near-zero shear rate. Industrially, this plug profile protects fragile particulates (fruit pieces in food processing, cellular aggregates in bioprocessing) from shear damage, yet simultaneously retards radial convective heat transfer in tubular heat exchangers because the unmixed core moves cleanly without radial shear dispersion.

<details>
<summary><b>Self-Check Question 1:</b> If a pipeline operator doubles the length $L$ of a horizontal gelled slurry pipeline while keeping diameter $D$ fixed, how do the minimum restart pressure $\Delta P_{\mathrm{start}}$ and the critical wall shear stress at restart change?</summary>

The critical wall shear stress required to yield the peripheral fluid layer remains unchanged at $\tau_w = \tau_y$, which is a material property. Because $\tau_w = \Delta P\ D / (4L)$, maintaining $\tau_w = \tau_y$ over twice the axial length requires **doubling** the pump restart pressure: $\Delta P_{\mathrm{start}} = 4\tau_y L / D \propto L$.
</details>

<details>
<summary><b>Self-Check Question 2:</b> Why is fitting a power law to only the high-speed Fann readings [100 to 600 rpm] appropriate for turbulent drill-pipe friction loss, whereas the low-speed readings [3 and 6 rpm] are indispensable for gelled-line restart and barite sag?</summary>

Inside the drill pipe at $300 - 500\ \mathrm{gpm}$, the nominal wall shear rate $8V / D$ is several hundred $\mathrm{s^{-1}}$, lying squarely inside the $100 - 600\ \mathrm{rpm}$ [$170 - 1021\ \mathrm{s^{-1}}$] viscometer window where yield stress contributes only a minor fraction of total wall stress. Conversely, pipeline restart as $\dot\gamma \to 0^+$ and particle suspension in slow annular zones with $\dot\gamma \sim 1 - 10\ \mathrm{s^{-1}}$ are controlled by $\tau_y$; extrapolating a high-rate power law where $\tau(0) = 0$ to zero shear rate predicts $\Delta P_{\mathrm{start}} = 0$, completely missing static line blockage.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Concrete Slickline Diameter Scaling and Yield vs. Viscous Decomposition:** For the Bingham concrete fitted from `concrete_flow_curve.csv` pumped at $Q = 30\ \mathrm{m^3\cdot h^{-1}}$ over $L = 100\ \mathrm{m}$, compute total pressure drop $\Delta P$, the static yield component $\Delta P_{\mathrm{yield}} = 4\tau_y L / D$, and the viscous surplus $\Delta P_{\mathrm{visc}} = \Delta P - \Delta P_{\mathrm{yield}}$ across three standard slickline inner diameters $D \in \{100,\ 125,\ 150\}\ \mathrm{mm}$. Verify exact agreement between `flows.pipe_hb` and `flows.fanning_bingham_laminar`, and explain why enlarging $D$ cuts the viscous term far more steeply [asymptotically $\propto D^{-4}$] than the yield term [which scales $\propto D^{-1}$].
2. **[Diagnose] Regime-Transition Error When Doubling Drilling-Mud Pump Rate:** Using the high-shear power-law fit of `drilling_mud_fann.csv` in the $D = 0.1086\ \mathrm{m}$, $L = 1000\ \mathrm{m}$, $\rho = 1200\ \mathrm{kg\cdot m^{-3}}$ drill string, compute `flows.pressure_drop_power_law` at $250\ \mathrm{gal\cdot min^{-1}}$ and $500\ \mathrm{gal\cdot min^{-1}}$. Compare the actual pressure-drop amplification factor $\Delta P(500) / \Delta P(250)$ against the laminar power-law scaling $2^n$ and quantify the pump-head deficit caused by overlooking the Ryan-Johnson transition.
3. **[Extend — Implement It Yourself] First-Principles Metzner-Reed Identity and Hydraulic Design Chart:** Implement `reynolds_metzner_reed_scratch(rho, V, D, K, n)` directly from Eq. (15.6) and verify via `assert` that $4(16 / Re_{\mathrm{MR}})(\frac{1}{2}\rho V^2) / D$ reproduces `flows.pipe_power_law(K, n, D/2, Q=Q)["dp_per_L"]` across multiple $(K, n, Q)$ combinations to machine precision. Then produce a two-panel engineering chart showing (a) concrete yield versus viscous pressure components over $D \in [80,\ 180]\ \mathrm{mm}$ and (b) drilling-mud pressure loss ratio $\Delta P_{\mathrm{actual}} / \Delta P_{\mathrm{laminar}}$ across $Re_{\mathrm{MR}}$.
"""
    ),
]
