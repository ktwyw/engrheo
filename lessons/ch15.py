"""Chapter 15 — Pipe Flow of Non-Newtonian Fluids: Plug Profiles, Turbulence, and Restart."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(15)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Sizing pumps, pressure-relief valves, and transfer pipelines for industrial suspensions and structured fluids—mineral tailings slurries, fresh structural concrete, oilfield drilling muds, tomato paste, cosmetic creams, and polymer dopes—cannot rely on the Newtonian Hagen-Poiseuille law or the standard Moody chart. Non-Newtonian rheology alters three fundamental aspects of pipeline hydraulics:

- **Cross-sectional velocity blunting and unsheared plug transport:** In Newtonian laminar pipe flow, velocity varies parabolically from zero at the wall to twice the bulk mean velocity at the centerline [with $u_{\max} / V = 2$]. In a shear-thinning liquid, high wall shear stress lowers peripheral viscosity, concentrating shear gradients into a thin lubricating wall layer while flattening the core. When the fluid also possesses a finite **yield stress** $\tau_y$, radial shear stress near the centerline drops below $\tau_y$: that central core cannot deform at all and translates downstream as a rigid, unsheared **solid plug** riding on a yielded wall annulus. Plug flow protects fragile particulates from shear damage yet suppresses radial convective mixing in tubular heat exchangers.
- **Pipeline freeze-up and static restart pressure:** After a power outage or weekend shutdown, a Newtonian fluid restarts under any positive pressure gradient $\Delta P / L > 0$. A yield-stress suspension remains completely immobile across the entire cross section until pump discharge pressure exceeds $\tau_y$ integrated over the full internal wall area $\pi D L$, setting an irreducible **static restart threshold** $\Delta P_{\mathrm{start}} = 4\tau_y L / D$. Thixotropic gelation during shut-in raises static gel strength several-fold above running yield stress, risking burst pipes or stalled pumps unless startup bypasses are sized explicitly.
- **Laminar stability and non-Newtonian turbulent friction:** Circulating drilling mud down $3 - 5\ \mathrm{km}$ of drill pipe at $300 - 600\ \mathrm{US\ gal\cdot min^{-1}}$ drives flow from laminar [where $\Delta P \propto Q^n$] into turbulent [where $\Delta P \propto Q^{1.75 - 1.90}$]. Locating that transition knee and sizing mud pumps accurately requires replacing the Newtonian Reynolds number with the **Metzner-Reed generalized Reynolds number** $Re_{\mathrm{MR}}$, evaluating the **Ryan-Johnson critical threshold** $Re_c(n)$, and solving implicit friction laws (**Buckingham-Reiner** for laminar Bingham plastics and **Dodge-Metzner** for turbulent power-law fluids) with physically guaranteed root brackets.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Derive the universal linear pipe stress profile $\tau(r) = \tau_w \lvert r\rvert / R$ from an axial force balance, formulate full-diameter symmetrical velocity profiles on $r / R \in [-1, 1]$ and dimensionless plug radii $\xi = r_p / R = \tau_y / \tau_w$ for power-law and Herschel-Bulkley fluids, state the Buckingham-Reiner and Dodge-Metzner friction equations, and distinguish conservative no-slip Bingham predictions from lubricating wall-slip behavior in concrete slicklines.
- **Algorithmic & Practical:** Cross-verify closed-form Herschel-Bulkley flow rates against radial quadrature with an explicit plug breakpoint, bracket the Buckingham-Reiner quartic strictly above the yield floor $f_{\mathrm{yield}} = 2 He / Re_B^2$ to eliminate spurious sub-yield roots at high Bingham number [where $Bn > 12.70$], and calculate laminar/turbulent drilling-mud and static restart pressures.
- **Verification:** Confirm exact axisymmetric parity $u(-r) = u(r)$, machine-precision equivalence between Buckingham-Reiner friction factors and `flows.pipe_hb`, and exact algebraic consistency between $f = 16 / Re_{\mathrm{MR}}$ and closed-form laminar pressure gradients.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Universal Axial Momentum Balance and Symmetrical Pipe Profiles

Consider steady, axisymmetric, incompressible, fully developed flow along a straight circular pipe of inner radius $R$ [inner diameter $D = 2R$] and length $L$ under axial pressure drop $\Delta P > 0$. Balancing pressure force $\Delta P (\pi r^2)$ on a coaxial cylinder of radius $\lvert r\rvert \le R$ against wall-ward shear force $\tau(r)(2\pi \lvert r\rvert L)$ yields a linear radial stress distribution independent of the constitutive model:

$$\tau(r) = \frac{\Delta P}{2L}\lvert r\rvert = \tau_w \frac{\lvert r\rvert}{R}, \qquad \tau_w = \frac{\Delta P\ R}{2L} = \frac{\Delta P\ D}{4L} \tag{15.1}$$

For a **power-law fluid** [where $\tau = K\dot\gamma^n$, $\dot\gamma = -du / d\lvert r\rvert \ge 0$, and no-slip walls enforce $u(\pm R) = 0$], integrating inward across $r \in [-R, R]$ gives the symmetrical velocity profile, volumetric flow rate $Q$, and centerline-to-mean velocity ratio [with mean speed $V = Q / (\pi R^2)$]:

$$u(r) = \frac{n}{n + 1}\left(\frac{\tau_w}{K}\right)^{1/n} R\left[1 - \left(\frac{\lvert r\rvert}{R}\right)^{1 + 1/n}\right], \qquad Q = \frac{\pi R^3 n}{3n + 1}\left(\frac{\tau_w}{K}\right)^{1/n}, \qquad \frac{u_{\max}}{V} = \frac{3n + 1}{n + 1} \tag{15.2}$$

Setting $n = 1$ and $K = \mu$ recovers the Hagen-Poiseuille parabola with $u_{\max} / V = 2$, whereas decreasing $n$ toward $0$ blunts the core toward $u_{\max} / V \to 1$ and elevates true wall shear rate $\dot\gamma_w = [(3n + 1)/(4n)](8V / D)$ above $8V / D$.

For a **Herschel-Bulkley fluid** [where $\tau = \tau_y + K\dot\gamma^n$ for $\tau > \tau_y$, reducing to a **Bingham plastic** when $n = 1$ and $K = \mu_p$], flow occurs only when $\tau_w > \tau_y$. Inside $\lvert r\rvert \le r_p$, local stress satisfies $\tau(r) \le \tau_y$, forcing $\dot\gamma = 0$ so the core translates at uniform plug speed $u_p$:

$$\xi = \frac{r_p}{R} = \frac{\tau_y}{\tau_w}, \qquad \Delta P_{\mathrm{start}} = \frac{4\tau_y L}{D} \qquad (\text{static restart balance }\tau_w = \tau_y) \tag{15.3}$$

Integrating $-du / d\lvert r\rvert = [(\tau_w \lvert r\rvert / R - \tau_y)/K]^{1/n}$ across the yielded annulus $r_p < \lvert r\rvert \le R$ yields the closed-form Herschel-Bulkley flow rate [reducing at $n = 1$ to Buckingham's Bingham law]:

$$Q = \pi R^3 \left(\frac{\tau_w}{K}\right)^{1/n} (1 - \xi)^{1 + 1/n}\left[\frac{(1 - \xi)^2}{3 + 1/n} + \frac{2\xi(1 - \xi)}{2 + 1/n} + \frac{\xi^2}{1 + 1/n}\right], \qquad \xi = \frac{\tau_y}{\tau_w} \in (0, 1) \tag{15.4}$$

### 2.2 High-Bingham-Number Buckingham-Reiner Friction Law

Defining the **Fanning friction factor** $f = \tau_w / (\frac{1}{2}\rho V^2)$ [one quarter of the mechanical Darcy-Weisbach factor $f_D = 4f$, so $\Delta P = 4f (L/D)(\frac{1}{2}\rho V^2)$], the Bingham Reynolds number $Re_B = \rho V D / \mu_p$, the velocity-independent Hedstrom number $He = \rho\tau_y D^2 / \mu_p^2$, and the Bingham number $Bn = He / Re_B = \tau_y D / (\mu_p V)$, setting $n = 1$ in Eq. (15.4) yields the implicit **Buckingham-Reiner equation**:

$$f = \frac{16}{Re_B}\left(1 + \frac{He}{6 Re_B} - \frac{He^4}{3 f^3 Re_B^7}\right), \qquad f > f_{\mathrm{yield}} = \frac{2 He}{Re_B^2} \tag{15.5}$$

Here $f > f_{\mathrm{yield}}$ enforces $\tau_w > \tau_y$ [or $\xi = 2 He / (f Re_B^2) < 1$]. Because multiplying Eq. (15.5) by $f^3$ produces a quartic polynomial with two positive real roots, a second **spurious sub-yield algebraic root** always sits inside $0 < f < f_{\mathrm{yield}}$. Whenever $Bn > 2048^{1/3} \approx 12.70$, $f_{\mathrm{yield}}$ rises well above the Newtonian value $16 / Re_B$, so numerical root-finders must bracket strictly above $\max(f_{\mathrm{yield}},\ 16 / Re_B)$.

### 2.3 Metzner-Reed Reynolds Number, Ryan-Johnson Transition, and Dodge-Metzner Turbulence

Metzner & Reed (1955) defined a generalized Reynolds number for power-law fluids so that every laminar flow obeys the Newtonian Fanning relation $f = 16 / Re_{\mathrm{MR}}$ identically:

$$Re_{\mathrm{MR}} = \frac{\rho V^{2-n} D^n}{8^{n-1} K \left(\frac{3n + 1}{4n}\right)^n} \quad \Longleftrightarrow \quad f_{\mathrm{lam}} = \frac{16}{Re_{\mathrm{MR}}} \tag{15.6}$$

Laminar flow remains stable up to the **Ryan & Johnson (1959)** critical value $Re_c(n)$, above which smooth-pipe turbulent friction follows the implicit **Dodge & Metzner (1959)** correlation:

$$Re_c(n) = \frac{6464\ n\ (2 + n)^{(2 + n)/(1 + n)}}{(1 + 3n)^2}, \qquad \frac{1}{\sqrt{f}} = \frac{4.0}{n^{0.75}}\log_{10}\left(Re_{\mathrm{MR}}\ f^{1 - n/2}\right) - \frac{0.4}{n^{1.2}} \tag{15.7}$$

At $n = 1$, $Re_c(1) = 2099.2 \approx 2100$, whereas shear thinning mildly delays transition up to $Re_c \approx 2397$ near $n = 0.41$ and lowers smooth-pipe turbulent friction factors below the Newtonian curve at matched $Re_{\mathrm{MR}}$.

### 2.4 Worked Engineering Hand Calculation

Let us check both viscoplastic and power-law pipeline formulas by pocket calculator in strict SI units before running code:

1. **Concrete slickline check** [with $L = 100\ \mathrm{m}$, $D = 0.125\ \mathrm{m}$, $\rho = 2350\ \mathrm{kg\cdot m^{-3}}$, $\tau_y = 600\ \mathrm{Pa}$, $\mu_p = 45.0\ \mathrm{Pa\cdot s}$, and $Q = 30.0\ \mathrm{m^3\cdot h^{-1}} = 8.333 \times 10^{-3}\ \mathrm{m^3\cdot s^{-1}}$]:
   - Static restart floor Eq. (15.3): $\Delta P_{\mathrm{start}} = 4 \times 600 \times 100 / 0.125 = 1.920 \times 10^6\ \mathrm{Pa} = 19.2\ \mathrm{bar}$.
   - Mean speed $V = Q / (\frac{\pi}{4} D^2) = 8.333 \times 10^{-3} / 0.012272 = 0.6791\ \mathrm{m\cdot s^{-1}}$, giving $Re_B = 2350 \times 0.6791 \times 0.125 / 45.0 = 4.43$ (deeply laminar) and $Bn = 600 \times 0.125 / (45.0 \times 0.6791) = 2.45$.
   - Dropping the $< 0.08\%$ quartic $\xi^4 / 3$ term gives $\tau_w \approx \mu_p(8V / D) + \frac{4}{3}\tau_y = 45.0(43.46) + 800 = 2755.7\ \mathrm{Pa}$ [exact quartic root $\tau_w = 2753.7\ \mathrm{Pa}$, $\xi = 0.218$], yielding $\Delta P = 4(2753.7)(100)/0.125 = 8.812 \times 10^6\ \mathrm{Pa} = 88.1\ \mathrm{bar}$.

2. **Drilling-mud laminar Metzner-Reed check** [with $D = 0.1086\ \mathrm{m}$, $L = 1000\ \mathrm{m}$, $\rho = 1200\ \mathrm{kg\cdot m^{-3}}$, $K = 1.50\ \mathrm{Pa\cdot s^{0.46}}$, $n = 0.46$, and $Q = 150\ \mathrm{US\ gal\cdot min^{-1}} = 9.464 \times 10^{-3}\ \mathrm{m^3\cdot s^{-1}}$]:
   - Pipe area $A = 9.263 \times 10^{-3}\ \mathrm{m^2}$ gives $V = 1.022\ \mathrm{m\cdot s^{-1}}$. With $8^{n - 1} = 8^{-0.54} = 0.3253$ and $[(3n + 1)/(4n)]^n = (2.38 / 1.84)^{0.46} = 1.126$, Eq. (15.6) gives $Re_{\mathrm{MR}} = [1200 \times 1.022^{1.54} \times 0.1086^{0.46}] / (0.3253 \times 1.50 \times 1.126) = 448.1 / 0.5494 = 816 < Re_c(0.46) = 2392$ (laminar).
   - Fanning factor $f = 16 / 816 = 0.01961$, giving $\Delta P = 4(0.01961)(1000 / 0.1086)(0.5 \times 1200 \times 1.022^2) = 4.53 \times 10^5\ \mathrm{Pa} = 4.53\ \mathrm{bar}$.

### Notation & SI Units

| Symbol | Meaning | SI Unit |
| :--- | :--- | :--- |
| $R,\ D,\ L$ | Pipe inner radius, inner diameter $2R$, and axial length | $\mathrm{m}$ |
| $\Delta P,\ \tau_w,\ \Delta P_{\mathrm{start}}$ | Axial pressure drop, wall shear stress $\Delta P D / (4L)$, and static restart threshold | $\mathrm{Pa}$ |
| $Q,\ V,\ u(r),\ r_p$ | Volumetric flow rate, mean velocity, axial velocity on $[-R, R]$, and plug radius | $\mathrm{m^3\cdot s^{-1}}$, $\mathrm{m\cdot s^{-1}}$, $\mathrm{m\cdot s^{-1}}$, $\mathrm{m}$ |
| $\tau_y,\ \mu_p,\ K,\ n$ | Yield stress, Bingham plastic viscosity, consistency index, and flow index | $\mathrm{Pa}$, $\mathrm{Pa\cdot s}$, $\mathrm{Pa\cdot s^n}$, dimensionless |
| $f,\ f_D$ | Fanning friction factor $\tau_w / (\frac{1}{2}\rho V^2)$ and Darcy-Weisbach factor $4f$ | dimensionless |
| $Re_B,\ He,\ Bn$ | Bingham Reynolds $\rho V D/\mu_p$, Hedstrom $\rho\tau_y D^2/\mu_p^2$, and Bingham $He / Re_B$ | dimensionless |
| $Re_{\mathrm{MR}},\ Re_c(n)$ | Metzner-Reed Reynolds number and Ryan-Johnson critical transition value | dimensionless |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### Computational Roadmap

The executable cells below verify our non-Newtonian pipeline toolkit in three stages:
1. **Stage 1 — Radial Quadrature & High-Bn Root Bracketing (Cells 1-2):** We assert exact axisymmetric parity $u(-r) = u(r)$ on $r \in [-R, R]$, verify closed-form Herschel-Bulkley flow rate Eq. (15.4) against adaptive Gauss-Kronrod quadrature split at the plug radius `points=[r_p]`, and isolate **both** positive roots of the Buckingham-Reiner quartic at $Bn = 40 > 12.70$ to confirm that `flows.fanning_bingham_laminar` selects the unique physical root matching `flows.pipe_hb`.
2. **Stage 2 — Symmetrical Velocity Profiles & Concrete Slickline Design (Section 4.1):** We plot full-diameter Newtonian, power-law, and Herschel-Bulkley profiles at matched throughput and regress `concrete_flow_curve.csv` to build a $100\ \mathrm{m}$ slickline pumping chart cross-checked by Buckingham-Reiner markers (`Figure 15.1`).
3. **Stage 3 — Drilling-Mud Laminar/Turbulent Hydraulics & Restart (Section 4.2):** We convert six-speed Fann 35 data (`drilling_mud_fann.csv`) to SI units, fit high-shear power-law and full-range Herschel-Bulkley models, and map the Dodge-Metzner chart and $1000\ \mathrm{m}$ drill-string pump curve (`Figure 15.2`).

### Step-by-Step Numerical Mechanics

1. **Plug breakpoint quadrature:** Because higher radial derivatives of $u(r)$ jump across the plug boundary $r = r_p$, passing `points=[r_p]` to `scipy.integrate.quad` aligns subinterval boundaries with $r_p$ and achieves $12$-digit precision.
2. **Guaranteed physical bracket in Buckingham-Reiner:** Evaluating residual $g(f) = f - \frac{16}{Re_B}(1 + \frac{He}{6 Re_B} - \frac{He^4}{3 f^3 Re_B^7})$ at $f_{\mathrm{yield}} = 2 He / Re_B^2$ cancels all $He$ terms identically to give $g(f_{\mathrm{yield}}) = -16 / Re_B < 0$, while $g'(f) > 0$ for all $f > f_{\mathrm{yield}}$. Bracketing strictly above $\max(f_{\mathrm{yield}},\ 16 / Re_B)$ with `scipy.optimize.brentq` guarantees superlinear convergence to the unique physical root.

> **Numerical & Experimental Watch-Outs:**
> - **Fanning versus Darcy-Weisbach factor of 4:** Rheology references and `engrheo.flows` use the **Fanning** factor [laminar $f = 16 / Re$, $\Delta P = 4f(L/D)(\frac{1}{2}\rho V^2)$], whereas mechanical Moody charts use Darcy-Weisbach [with $f_D = 64 / Re = 4f$]. Mixing them introduces an immediate $4\times$ pressure error.
> - **Spurious sub-yield Buckingham-Reiner root** above $Bn = 12.70$: Slow paste flows with $Bn > 12.70$ satisfy $16 / Re_B < f_{\mathrm{yield}}$; initializing a solver near $16 / Re_B$ without enforcing $f > 2 He / Re_B^2$ snaps to the unphysical root where $\tau_w < \tau_y$.
> - **Concrete lubricating wall-slip layer:** Fresh concrete in steel slicklines forms a thin aggregate-depleted cement-paste slip film at the wall, so bulk no-slip Bingham curves serve as a **conservative upper bound** on pumping pressure.
> - **Thixotropic shut-in gelation:** Size static restart $\Delta P_{\mathrm{start}} = 4\tau_{y,\mathrm{stat}} L / D$ from aged static gel strength after worst-case shutdown duration, which often exceeds dynamic flow-curve $\tau_y$ by $2\times$ to $10\times$.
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

Figure 15.1(a) compares full-diameter symmetrical velocity profiles $u(r) / V$ on $r / R \in [-1, 1]$ at matched throughput [$D = 50\ \mathrm{mm}$, $Q = 1.5\ \mathrm{L\cdot s^{-1}}$] for a Newtonian liquid [with $\mu = 0.1\ \mathrm{Pa\cdot s}$], a shear-thinning power-law liquid [with $K = 0.5\ \mathrm{Pa\cdot s^{0.4}}$ and $n = 0.4$], and a viscoplastic Herschel-Bulkley slurry [with $\tau_y = 8.0\ \mathrm{Pa}$, $K = 0.3\ \mathrm{Pa\cdot s^{0.5}}$, and $n = 0.5$].

Figure 15.1(b) fits `concrete_flow_curve.csv` [**Tier 2 — Synthetic Design Dataset** modeled after fresh self-compacting concrete generated from Bingham $\tau_y = 600\ \mathrm{Pa}$ and $\mu_p = 45\ \mathrm{Pa\cdot s}$ with $4\%$ scatter] and evaluates the conservative no-slip pumping curve along a $L = 100\ \mathrm{m}$, $D = 125\ \mathrm{mm}$ steel slickline over $Q \in [2,\ 60]\ \mathrm{m^3\cdot h^{-1}}$, cross-checking `flows.pipe_hb` against `flows.fanning_bingham_laminar`.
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
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.4)

# Panel (a): Symmetrical velocity profiles u(r)/V vs r/R in [-1, 1]
ax1.axhspan(-rp_norm, rp_norm, color=COLORS["peach"], alpha=0.65, label=rf"HB plug ($|r|/R \leq {rp_norm:.2f}$)")
ax1.axhline(1.0, color=COLORS["muted"], ls=":", lw=0.85, label="_nolegend_")
ax1.plot(u_newt, r_full / R_pipe, "-", color=cols[0], label=r"Newtonian ($n = 1.0$)")
ax1.plot(u_pl, r_full / R_pipe, "--", color=cols[1], label=r"Power law ($n = 0.4$)")
ax1.plot(u_hb, r_full / R_pipe, "-", color=cols[2], lw=1.9, label="Herschel-Bulkley")
ax1.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
ax1.set(
    xlabel=r"Normalized axial velocity $u(r) / V$ ($-$)",
    ylabel=r"Radial coordinate $r / R$ ($-$)",
    xlim=(0.0, 2.2),
    ylim=(-1.05, 1.44),
)
ax1.legend(loc="upper center", ncol=2, fontsize=6.9, columnspacing=1.0, handletextpad=0.5)
panel_label(ax1, "(a)", "Symmetrical pipe velocity profiles")

# Panel (b): Concrete slickline pumping curve (no-slip Bingham upper bound)
ax2.fill_between(
    Q_m3h,
    0.0,
    dp_start_conc_bar,
    color=COLORS["ice"],
    alpha=0.7,
    label=rf"Yield floor ({dp_start_conc_bar:.1f} bar)",
)
ax2.plot(Q_m3h, dp_hb_bar, "-", color=COLORS["cobalt"], lw=1.8, label="No-slip Bingham flow")
ax2.plot(Q_chk_m3h, dp_br_bar, "o", color=COLORS["crimson"], mfc="none", ms=4.8, label="Buckingham-Reiner")
ax2.axvline(30.0, color=COLORS["muted"], ls=":", lw=1.0, label=r"Design $30\ \mathrm{m^3/h}$")
ax2.set(
    xlabel=r"Concrete flow rate $Q$ ($\mathrm{m^3\cdot h^{-1}}$)",
    ylabel=r"Pressure drop $\Delta P$ (bar)",
    xlim=(0.0, 62.0),
    ylim=(0.0, 155.0),
)
ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.16), fontsize=6.8)
panel_label(ax2, "(b)", "Concrete slickline pumping curve")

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

- **Panel (a) — Radial Profile Distortion and Rigid Core Plug:** Normalized by identical bulk mean speed $V$, the centerline velocity peak drops from $u_{\max} / V = 2.00$ (solid indigo Newtonian parabola) to $1.571$ [dashed cerulean power law at $n = 0.4$] and $1.22$ (solid crimson Herschel-Bulkley slurry), compensated by steepened velocity gradients adjacent to the pipe walls $r / R = \pm 1.0$. Across the shaded pale-peach central region $\lvert r\rvert / R \le \tau_y / \tau_w = 0.61$, the Herschel-Bulkley curve is strictly vertical [covering $0.61^2 = 37\%$ of the pipe cross-sectional area with zero shear rate].
- **Panel (b) — Conservative Concrete Slickline Sizing:** Regressing `concrete_flow_curve.csv` gives $\tau_y = 623.9\ \mathrm{Pa}$ and $\mu_p = 43.10\ \mathrm{Pa\cdot s}$, setting a static restart floor $4\tau_y L / D = 20.0\ \mathrm{bar}$ (shaded pale-ice base band). Open crimson Buckingham-Reiner checkpoints coincide with the solid cobalt no-slip Bingham curve across all flow rates to $2.16 \times 10^{-14}$ relative precision—including $Q = 3\ \mathrm{m^3\cdot h^{-1}}$ where $Bn \approx 26 > 12.70$. At the $30\ \mathrm{m^3\cdot h^{-1}}$ design rate [vertical dotted line, $V = 0.68\ \mathrm{m\cdot s^{-1}}$, $Re_B = 4.6$], no-slip Bingham theory predicts $\Delta P = 86.5\ \mathrm{bar}$ per $100\ \mathrm{m}$ [rising to $146\ \mathrm{bar}$ at $60\ \mathrm{m^3\cdot h^{-1}}$]; in field slicklines, cement-paste wall lubrication typically lowers actual gauge pressures $35 - 55\%$ below this safe upper bound.

---

### 4.2 Drilling-Mud Hydraulics: Laminar-to-Turbulent Transition and Gelled-Line Restart

We next analyze `drilling_mud_fann.csv` [**Tier 2 — Synthetic Field Viscometry Dataset** emulating six-speed Fann 35 readings generated from Herschel-Bulkley $\tau_y = 4.8\ \mathrm{Pa}$, $K = 0.35\ \mathrm{Pa\cdot s^n}$, $n = 0.62$ and quantized to $0.5^{\circ}$ dial increments]. Inside a $D = 0.1086\ \mathrm{m}$ [$4.276\ \mathrm{in}$] drill pipe with $\rho = 1200\ \mathrm{kg\cdot m^{-3}}$, we fit an effective power law over the high-rate circulation window [$100 - 600\ \mathrm{rpm}$, $\dot\gamma \ge 170\ \mathrm{s^{-1}}$] for Metzner-Reed / Dodge-Metzner friction design, while fitting all six speeds [$3 - 600\ \mathrm{rpm}$] to Herschel-Bulkley to evaluate the $1000\ \mathrm{m}$ static restart threshold.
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

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

# Panel (a): Dodge-Metzner Fanning chart f(Re_MR, n) + mud operating points
for n_val, col, ls_style in ((1.0, COLORS["indigo"], "-"), (pl_mud["n"], COLORS["crimson"], "-"), (0.35, COLORS["cerulean"], "--")):
    f_curve = np.array([flows.fanning_power_law(float(re), n_val) for re in re_grid])
    lbl = rf"$n = {n_val:.2f}$ (mud)" if np.isclose(n_val, pl_mud["n"]) else rf"$n = {n_val:.2f}$"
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
    xlabel=r"Metzner-Reed Reynolds number $Re_{\mathrm{MR}}$ ($-$)",
    ylabel=r"Fanning friction factor $f$ ($-$)",
    xlim=(150.0, 1.0e5),
    ylim=(1.5e-3, 0.15),
)
ax1.legend(loc="upper right", fontsize=7.0)
panel_label(ax1, "(a)", "Dodge–Metzner friction chart")

# Panel (b): Drill-string pressure loss per 1000 m vs pump rate + static restart floor
Re_crit_mud = flows.critical_reynolds_power_law(pl_mud["n"])
idx_trans = int(np.argmax([r["Re_MR"] > Re_crit_mud for r in mud_hyd]))
gpm_crit = float(gpm_grid[idx_trans])

ax2.axvspan(gpm_crit, 615.0, color=COLORS["peach"], alpha=0.55, label=f"Turb. (>{gpm_crit:.0f} gpm)")
ax2.plot(gpm_grid, dp_mud_bar, "-", color=COLORS["crimson"], lw=1.8, label="Actual (lam./turb.)")
ax2.plot(gpm_grid, dp_lam_extrap_bar, ":", color=COLORS["indigo"], lw=1.4, label="Laminar extrap.")
ax2.axhline(dp_restart_bar, color=COLORS["cerulean"], ls="--", lw=1.3, label=rf"Restart ({dp_restart_bar:.2f} bar)")
ax2.plot(op_gpms, [p["dp"] / 1e5 for p in op_pts], "o", color=COLORS["carmine"], mfc="none", ms=5.2, mew=1.2, label="150, 300, 500 gpm")
ax2.set(
    xlabel=r"Mud circulation rate $Q$ (US gal$\cdot\mathrm{min^{-1}}$)",
    ylabel=r"Pressure loss $\Delta P$ per 1000 m (bar)",
    xlim=(10.0, 605.0),
    ylim=(0.0, 27.5),
)
ax2.legend(loc="upper left", fontsize=6.5)
panel_label(ax2, "(b)", "Drill-string pressure loss")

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

- **Panel (a) — Universal Laminar Line vs. Stratified Turbulent Branches:** Below $Re_c(n) \approx 2100 - 2392$, all three indices [$n = 1.00$ indigo, $n = 0.46$ crimson mud fit, and $n = 0.35$ dashed cerulean] collapse onto the $-1$-slope laminar line $f = 16 / Re_{\mathrm{MR}}$. Above $Re_c(n)$, Dodge-Metzner turbulent branches stratify by $n$, with lower $n$ yielding lower turbulent smooth-pipe friction factors at fixed $Re_{\mathrm{MR}}$. Open carmine circles mark the mud at $150\ \mathrm{gpm}$ [$Re_{\mathrm{MR}} = 953$, laminar] and $300,\ 500\ \mathrm{gpm}$ [$Re_{\mathrm{MR}} = 2770$ and $6085$, turbulent].
- **Panel (b) — Standpipe Turbulence Jump and Restart Floor:** Up to $Q_c \approx 274\ \mathrm{gpm}$, drill-pipe friction grows sub-linearly as $\Delta P \propto Q^{0.46}$ [$3.87\ \mathrm{bar\cdot km^{-1}}$ at $150\ \mathrm{gpm}$]. Entering the shaded turbulent zone bends the solid crimson curve sharply upward to $6.61\ \mathrm{bar\cdot km^{-1}}$ at $300\ \mathrm{gpm}$ and $13.88\ \mathrm{bar\cdot km^{-1}}$ at $500\ \mathrm{gpm}$—more than twice the $6.74\ \mathrm{bar\cdot km^{-1}}$ laminar extrapolation (dotted indigo curve). The dashed cerulean line marks the unaged static restart floor $4\tau_y L / D = 1.90\ \mathrm{bar\cdot km^{-1}}$ [from $\tau_y = 5.15\ \mathrm{Pa}$]; multi-hour thixotropic gelation can multiply that break-circulation head several-fold.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Structural Trade-Offs of Plug Flow in Slurries and Heat Exchangers

Confining shear gradients to a narrow peripheral wall annulus while carrying an unsheared central core creates opposite engineering effects across unit operations. In mineral slurry pipelines and drilling annuli, a central plug with $\tau_y \gtrsim (\rho_p - \rho_f) g d_p / 6$ suspends dense cuttings statically while shear thinning keeps pumping friction low. In aseptic food hold-tubes, blunting $u_{\max} / V$ from $2.0$ toward $1.2 - 1.5$ narrows residence-time spread beneficially, yet suppresses radial heat conduction across the unmixed plug, requiring inline static mixers to equalize radial temperatures.

### Key Takeaways for Industrial Practice

- **Size static restart separately from running friction:** Always check $\Delta P_{\mathrm{start}} = 4\tau_{y,\mathrm{stat}} L / D$ using aged static gel strength in addition to steady running $\Delta P(Q)$.
- **Match constitutive fitting windows to pipe kinematics:** Regress power-law hydraulics across viscometer speeds bracketing $8V / D$ for turbulent loss, and include low-rate viscometer data [$3$ and $6\ \mathrm{rpm}$] whenever yield-stress restart or settling matters.
- **Enforce physical root brackets and friction-factor conventions:** Bracket Buckingham-Reiner strictly above $f_{\mathrm{yield}} = 2 He / Re_B^2$ so high-$Bn$ paste flows never hit the spurious sub-yield root, and confirm whether piping specs use **Fanning** $f$ or **Darcy-Weisbach** $f_D = 4f$.
- **Treat no-slip Bingham concrete pressure as a conservative upper bound:** Wall lubrication by cement paste lowers field slickline pressures below bulk no-slip predictions unless dry mix batches degrade the slip film.

<details>
<summary><b>Self-Check Question 1:</b> If a pipeline operator doubles the axial length $L$ of a horizontal gelled slurry pipeline at fixed diameter $D$, how do the critical wall shear stress at restart and the minimum pump restart pressure $\Delta P_{\mathrm{start}}$ change?</summary>

The critical wall shear stress required to yield the peripheral fluid layer remains unchanged at $\tau_w = \tau_{y,\mathrm{stat}}$, an intrinsic material property. Because Eq. (15.1) gives $\tau_w = \Delta P\ D / (4L)$, achieving $\tau_w = \tau_{y,\mathrm{stat}}$ over twice the pipe wall area $2\pi D L$ requires **doubling** the pump restart pressure: $\Delta P_{\mathrm{start}} = 4\tau_{y,\mathrm{stat}} L / D \propto L$.

</details>

<details>
<summary><b>Self-Check Question 2:</b> Why is fitting a power law solely to the high-speed Fann 35 readings [$100 - 600\ \mathrm{rpm}$] appropriate for turbulent drill-pipe friction loss, whereas the low-speed readings [$3$ and $6\ \mathrm{rpm}$] are indispensable for gelled-line restart and barite sag?</summary>

At $300 - 500\ \mathrm{gpm}$ in a $D = 0.1086\ \mathrm{m}$ drill pipe, nominal wall shear rates $8V / D \sim 150 - 250\ \mathrm{s^{-1}}$ [Rabinowitsch wall rates $200 - 330\ \mathrm{s^{-1}}$] lie squarely inside the $100 - 600\ \mathrm{rpm}$ [$170 - 1022\ \mathrm{s^{-1}}$] viscometer window governing $Re_{\mathrm{MR}}$ and Dodge-Metzner turbulence. Conversely, restart as $\dot\gamma \to 0^+$ and particle suspension in slow annular zones [at $\dot\gamma \sim 1 - 10\ \mathrm{s^{-1}}$] are governed by $\tau_y$; extrapolating a high-rate power law where $\tau(0) = 0$ predicts $\Delta P_{\mathrm{start}} = 0$ and misses static line blockage completely.

</details>

<details>
<summary><b>Self-Check Question 3:</b> During laminar Bingham flow of a paste with $\tau_y = 120\ \mathrm{Pa}$ through a $D = 0.10\ \mathrm{m}$, $L = 50\ \mathrm{m}$ pipe, pressure drop is $\Delta P = 4.00\ \mathrm{bar}$. What is $\tau_w$, and what fraction of the pipe's cross-sectional **area** moves as a rigid plug?</summary>

With $\Delta P = 4.00 \times 10^5\ \mathrm{Pa}$, Eq. (15.1) gives $\tau_w = \Delta P\ D / (4L) = (4.00 \times 10^5)(0.10) / 200 = 200\ \mathrm{Pa}$. From Eq. (15.3), the dimensionless plug radius is $\xi = r_p / R = \tau_y / \tau_w = 120 / 200 = 0.60$, so the fraction of circular cross-sectional **area** moving as an unsheared rigid plug is $(\pi r_p^2)/(\pi R^2) = \xi^2 = 0.36$ [$36\%$ of the pipe cross section].

</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Concrete Slickline Diameter Scaling and Yield vs. Viscous Decomposition:** For the Bingham concrete fitted from `concrete_flow_curve.csv` pumped at $Q = 30\ \mathrm{m^3\cdot h^{-1}}$ over $L = 100\ \mathrm{m}$ [with $\rho = 2350\ \mathrm{kg\cdot m^{-3}}$], compute total pressure drop $\Delta P$, static yield floor $\Delta P_{\mathrm{yield}} = 4\tau_y L / D$, viscous surplus $\Delta P_{\mathrm{visc}} = \Delta P - \Delta P_{\mathrm{yield}}$, and plug radius ratio $r_p / R$ across $D \in \{100,\ 125,\ 150\}\ \mathrm{mm}$. Verify machine-precision agreement between `flows.pipe_hb` and `flows.fanning_bingham_laminar`, and explain why widening $D$ cuts the viscous term far more steeply [nearly $\propto D^{-4}$] than the yield floor [which scales $\propto D^{-1}$].
2. **[Diagnose] Regime-Transition Error When Doubling Drilling-Mud Pump Rate:** Using the high-shear power-law fit of `drilling_mud_fann.csv` in the $D = 0.1086\ \mathrm{m}$, $L = 1000\ \mathrm{m}$, $\rho = 1200\ \mathrm{kg\cdot m^{-3}}$ drill string, evaluate `flows.pressure_drop_power_law` at $250$ and $500\ \mathrm{US\ gal\cdot min^{-1}}$. Compare actual pressure amplification $\Delta P(500) / \Delta P(250)$ against laminar scaling $2^n$ and quantify the pump-head deficit in $\mathrm{bar\cdot km^{-1}}$ if turbulence is overlooked.
3. **[Extend — Implement It Yourself] First-Principles Metzner-Reed Identity and Hydraulic Design Chart:** Implement `reynolds_metzner_reed_scratch(rho, V, D, K, n)` from Eq. (15.6) and verify via `assert` across four $(K, n, Q)$ test fluids that $4(16 / Re_{\mathrm{MR}})(\frac{1}{2}\rho V^2) / D$ equals `flows.pipe_power_law(K, n, D/2, Q=Q)["dp_per_L"]` to machine precision. Build a two-panel hydraulic chart showing (a) concrete yield vs. viscous pressure components over $D \in [80,\ 180]\ \mathrm{mm}$ and (b) drilling-mud amplification $\Delta P_{\mathrm{actual}} / \Delta P_{\mathrm{laminar}}$ across $Re_{\mathrm{MR}}$.
"""
    ),
]
