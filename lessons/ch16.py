"""Chapter 16 — Mixing and Polymer Processing: Metzner-Otto Power, Yield Caverns, Slit Dies, and Swell."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(16)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Constitutive parameters measured on a laboratory rheometer—Carreau shear-thinning viscosity functions $\eta(\dot\gamma)$, viscoplastic yield stresses $\tau_y$, and viscoelastic first normal-stress differences $N_1(\dot\gamma)$—earn their engineering value when translated into **unit-operation equipment sizing and operating windows**. Four recurring non-Newtonian equipment design questions arise across chemical formulation plants, fermentation tanks, and thermoplastic extrusion lines:

1. **Laminar agitator drive power and gearbox torque:** In a viscous Newtonian liquid, doubling impeller rotational speed $N$ in laminar flow quadruples shaft power [scaling as $P \propto N^2$] and doubles shaft torque [scaling as $M \propto N$]. In a strongly shear-thinning xanthan dispersion [with $n \approx 0.25$], raising $N$ simultaneously lowers apparent viscosity around the blades, bending power scaling down to $P \propto N^{1.25}$. Sizing the motor from a single low-speed Brookfield reading overdesigns the drive by $5\times$ to $10\times$, whereas overlooking how rapidly thinning viscosity pushes $Re_{\mathrm{MO}}$ out of the laminar regime underpredicts transitional baffled power draw.
2. **Stagnant yield-stress dead zones ("caverns") in paste mixers:** When agitating a yield-stress carbomer gel, mineral slurry, or cosmetic paste in a tank of inner diameter $T$, stress decays rapidly with distance from the impeller. Wherever local shear stress drops below $\tau_y$, fluid remains completely motionless: the impeller churns an isolated yielded sphere of diameter $D_c < T$ surrounded by an unmixed peripheral shell along the vessel wall and cooling jacket. Running the batch twice as long never mixes a static cavern; only raising shaft torque or increasing impeller-to-tank ratio $D / T$ eliminates the dead zone.
3. **Coat-hanger sheet extrusion dies and sharkskin surface fracture:** Extruding molten polyolefin through a wide planar slit die of gap $H$ subjects the melt to shear rates ranging from zero on the midplane to $\sim 10^2 - 10^4\ \mathrm{s^{-1}}$ at the die lips. Commercial output is bounded not only by head pressure ratings [typically $200 - 350\ \mathrm{bar}$] but by **sharkskin surface melt fracture**, which roughens the exiting film once die-lip wall shear stress crosses $\tau_{w,\mathrm{crit}} \approx 0.12\ \mathrm{MPa}$.
4. **Post-extrusion viscoelastic die swell:** Whereas a creeping Newtonian jet expands by only $\sim 13\%$ upon leaving a circular orifice, viscoelastic normal stresses $N_1 = \tau_{zz} - \tau_{rr}$ recoil elastically at the die exit, expanding extrudate diameter $D_{\mathrm{ext}} / D_{\mathrm{die}}$ to $1.4 - 2.0$ and requiring profile and tubing dies to be machined undersized.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate the Metzner-Otto effective tank shear-rate law $\dot\gamma_{\mathrm{avg}} = k_s N$, derive the Solomon-Elson-Nienow torque-balance cavern diameter $D_c$, couple local power-law tangents $(K_{\mathrm{loc}}, n_{\mathrm{loc}})$ to planar slit-die hydraulics, and state Tanner's elastic extrudate-swell equation including its $0.13$ creeping-jet offset.
- **Algorithmic & Practical:** Implement fixed-point Carreau wall-rate iteration for a planar sheet die and verify it against exact cross-gap constitutive stress quadrature, compute impeller shaft power and physically wall-clamped cavern growth $\min(D_c / T,\ 1.0)$ across yield-stress pastes, and predict multi-mode Giesekus and PTT extrudate swell.
- **Verification:** Confirm machine-precision agreement between closed-form slit-die formulas and cross-gap velocity quadrature, verify local-power-law pressure convergence within $1\%$ of exact Carreau quadrature across two decades of throughput, and validate Tanner's $N_{1,w} \to 0$ creeping Newtonian limit $D_{\mathrm{ext}} / D_{\mathrm{die}} = 1.13$.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Metzner-Otto Laminar Mixing Power and Torque Scaling

For an impeller of diameter $D$ rotating at speed $N$ [in $\mathrm{rev\cdot s^{-1}}$] inside a Newtonian fluid of viscosity $\mu$ and density $\rho$, laminar mixing [where $Re = \rho N D^2 / \mu \lesssim 10 - 30$] obeys $Po \cdot Re = K_p$, where $Po = P / (\rho N^3 D^5)$ is the Power number and $K_p$ is an impeller-geometry constant [$60 - 75$ for turbines; $150 - 300$ for helical ribbons]. **Metzner & Otto (1957)** established that laminar non-Newtonian power draw collapses onto the same $K_p$ when apparent viscosity is evaluated at an effective tank-average shear rate proportional to $N$:

$$\dot\gamma_{\mathrm{avg}} = k_s N, \qquad Re_{\mathrm{MO}} = \frac{\rho N D^2}{\eta(k_s N)}, \qquad P = K_p\ \eta(k_s N)\ N^2 D^3, \qquad M = \frac{P}{2\pi N} \tag{16.1}$$

where $k_s \approx 10 - 13$ for turbines. Inside a power-law thinning region where $\eta(k_s N) = K(k_s N)^{n - 1}$, shaft power scales as $P \propto N^{n + 1}$, torque scales as $M \propto N^n$, and $Re_{\mathrm{MO}} \propto N^{2 - n}$ grows nearly twice as fast with $N$ as in a constant-viscosity liquid.

### 2.2 Solomon–Elson–Nienow–Pace Yield-Stress Mixing Caverns

When agitating a yield-stress paste with $\tau_y > 0$ in a cylindrical vessel of inner diameter $T$, **Solomon, Elson, Nienow & Pace (1981)** modeled the yielded zone surrounding the impeller as a sphere of diameter $D_c = 2 R_c$ [bounded below by $D$] on whose boundary azimuthal shear stress equals $\tau_y$. Integrating $\tau_y$ with moment arm $R_c\sin\theta$ over the spherical surface gives resisting torque $M = \int_0^{2\pi}\mathrm{d}\phi\int_0^{\pi} (R_c\sin\theta)\tau_y R_c^2\sin\theta\ \mathrm{d}\theta = \frac{\pi^2}{8}\tau_y D_c^3$; equating to shaft torque $M = P / (2\pi N)$ and clamping radial growth physically at the solid vessel wall $T$ gives

$$M = \frac{P}{2\pi N} = \frac{\pi^2}{8}\tau_y D_c^3 \quad \Longrightarrow \quad D_c = \max\left(D,\ \left[\frac{4 P}{\pi^3 N \tau_y}\right]^{1/3}\right), \qquad \frac{D_{c,\mathrm{radial}}}{T} = \min\left(1,\ \frac{D_c}{T}\right) \tag{16.2}$$

Because $P / N = 2\pi M$, cavern size depends directly on torque-to-yield ratio $D_c \propto (M / \tau_y)^{1/3}$. Whenever $D_c / T < 1$, material outside radius $D_c / 2$ experiences $\tau < \tau_y$ and remains completely stagnant; once $D_c$ reaches $T$, radial expansion halts against the tank wall while vertical cavern height continues rising up the vessel sidewall.

### 2.3 Iterative Slit-Die Extrusion, Exact Quadrature, and Sharkskin Fracture

For steady laminar flow of a power-law melt [where $\tau = K\dot\gamma^n$] through a wide planar sheet die of width $W \gg H$, full gap $H = 2h$, and land length $L_{\mathrm{die}}$, balancing pressure drop $\Delta P$ against cross-gap shear stress $\tau(y) = \tau_w \lvert y\rvert / h$ across $y \in [-h, h]$ yields

$$u(y) = \frac{n}{n + 1}\left(\frac{\Delta P}{K L_{\mathrm{die}}}\right)^{1/n}\left(h^{1 + 1/n} - \lvert y\rvert^{1 + 1/n}\right), \qquad Q = \frac{2 W n}{2n + 1}\left(\frac{\Delta P}{K L_{\mathrm{die}}}\right)^{1/n} h^{2 + 1/n}, \qquad \tau_w = \frac{\Delta P\ H}{2 L_{\mathrm{die}}} \tag{16.3}$$

For a general **Carreau melt** whose slope varies continuously from the zero-shear midplane to the high-shear die wall, prescribed throughput $Q = \dot{m} / \rho_m$ is solved rapidly by self-consistent fixed-point iteration on the local log-log tangent $(K_{\mathrm{loc}}, n_{\mathrm{loc}})$ at the wall shear rate $\dot\gamma_w$:

$$n_{\mathrm{loc}}(\dot\gamma_w) = 1 + \left.\frac{d\ln\eta}{d\ln\dot\gamma}\right\rvert_{\dot\gamma_w}, \qquad K_{\mathrm{loc}}(\dot\gamma_w) = \tau(\dot\gamma_w)\ \dot\gamma_w^{-n_{\mathrm{loc}}(\dot\gamma_w)} \tag{16.4}$$

We benchmark this local tangent solver directly against the exact constitutive slit integral obtained by integrating $u(y)$ by parts with no-slip walls $u(\pm h) = 0$:

$$Q_{\mathrm{exact}}(\tau_w) = 2 W \int_0^h u(y)\ dy = 2 W \int_0^h y\ \dot\gamma\left(\tau_w \frac{y}{h}\right) dy \tag{16.5}$$

In polyolefin film and sheet extrusion, commercial line speed is bounded by **sharkskin surface melt fracture**, which initiates near the die exit lip once wall shear stress exceeds $\tau_{w,\mathrm{crit}} \approx 0.12\ \mathrm{MPa}$ (Tadmor & Gogos 2006; Dealy & Wang 2013).

### 2.4 Tanner's Elastic Extrudate-Swell Equation

Upon exiting a long circular capillary die of diameter $D_{\mathrm{die}}$ into air, confined wall first normal-stress differences $N_{1,w} = \tau_{zz,w} - \tau_{rr,w}$ relax elastically. **Tanner (1970, 2000)** combined Lodge rubberlike-liquid recoil with the **Nickell, Tanner & Caswell (1974)** creeping-jet streamline-rearrangement offset of $0.13$:

$$\frac{D_{\mathrm{ext}}}{D_{\mathrm{die}}} = 0.13 + \left[1 + \frac{1}{2}\left(\frac{N_{1,w}}{2\tau_w}\right)^2\right]^{1/6} = 0.13 + \left(1 + \frac{1}{2} S_R^2\right)^{1/6}, \qquad S_R = \frac{N_{1,w}}{2\tau_w} \tag{16.6}$$

where $S_R$ is the dimensionless wall recoverable shear [giving $D_{\mathrm{ext}} / D_{\mathrm{die}} = 1.13$ as $N_{1,w} \to 0$].

### 2.5 Worked Engineering Hand Calculation

Let us verify these equipment formulas by pocket calculator in strict SI units before running code:

1. **Mixer power & cavern check:** A turbine with $D = 0.20\ \mathrm{m}$, $k_s = 11.0$, laminar $K_p = 75.0$, and baffled turbulent floor $Po_t = 2.0$ stirs a paste [with $\rho = 1350\ \mathrm{kg\cdot m^{-3}}$, $\tau_y = 45.0\ \mathrm{Pa}$, $K = 4.0\ \mathrm{Pa\cdot s^{0.45}}$, and $n = 0.45$] in a $T = 0.60\ \mathrm{m}$ tank at $N = 2.00\ \mathrm{rev\cdot s^{-1}}$ [$120\ \mathrm{rpm}$].
   - Tank shear rate $\dot\gamma_{\mathrm{avg}} = 11.0 \times 2.00 = 22.0\ \mathrm{s^{-1}}$ gives $\eta_{\mathrm{app}} = (45.0 + 4.0 \times 22.0^{0.45}) / 22.0 = 2.776\ \mathrm{Pa\cdot s}$ and $Re_{\mathrm{MO}} = 1350 \times 2.00 \times 0.04 / 2.776 = 38.9$.
   - Effective power number $Po_{\mathrm{eff}} = 75.0 / 38.9 + 2.0 = 3.928$ gives shaft power $P = 3.928 \times 1350 \times 8.00 \times 3.20 \times 10^{-4} = 13.58\ \mathrm{W}$ [torque $M = 1.080\ \mathrm{N\cdot m}$].
   - Equation (16.2) gives $D_c = [4 \times 13.58 / (\pi^3 \times 2.00 \times 45.0)]^{1/3} = 0.269\ \mathrm{m}$, so $D_c / T = 0.269 / 0.60 = 0.448 < 1$ (leaving a stagnant outer wall ring).

2. **Sheet-die & Tanner swell check:** Extruding $\dot{m} = 100\ \mathrm{kg\cdot h^{-1}}$ [volumetric rate $Q = 3.704 \times 10^{-5}\ \mathrm{m^3\cdot s^{-1}}$ at $\rho_m = 750\ \mathrm{kg\cdot m^{-3}}$] of a Carreau melt [with $\eta_0 = 3000\ \mathrm{Pa\cdot s}$, $\lambda = 0.30\ \mathrm{s}$, and $n = 0.30$] through $W = 1.0\ \mathrm{m}$, $H = 1.0\ \mathrm{mm}$, and $L_{\mathrm{die}} = 50\ \mathrm{mm}$ gives nominal Newtonian wall rate $6Q / (W H^2) = 222.2\ \mathrm{s^{-1}}$ and Rabinowitsch wall rate $\dot\gamma_w \approx [(0.60 + 1)/0.90] \times 222.2 = 395.0\ \mathrm{s^{-1}}$. Evaluating Carreau viscosity $\eta(395.0) = 106.0\ \mathrm{Pa\cdot s}$ yields $\tau_w = 0.0419\ \mathrm{MPa} < 0.12\ \mathrm{MPa}$ (sharkskin-free) and $\Delta P = 2\tau_w L_{\mathrm{die}} / H = 41.9\ \mathrm{bar}$. Meanwhile, at wall normal-stress ratio $N_{1,w} / \tau_w = 4.0$ [so $S_R = 2.0$], Eq. (16.6) predicts $D_{\mathrm{ext}} / D_{\mathrm{die}} = 0.13 + (1 + 2.0)^{1/6} = 1.331$.

### Notation & SI Units

| Symbol | Meaning | SI Unit |
| :--- | :--- | :--- |
| $N,\ D,\ T$ | Impeller speed, impeller diameter, and tank inner diameter | $\mathrm{s^{-1}}$ [$\mathrm{rev\cdot s^{-1}}$], $\mathrm{m}$, $\mathrm{m}$ |
| $k_s,\ K_p,\ Re_{\mathrm{MO}}$ | Metzner-Otto shear constant, laminar power constant $Po\cdot Re$, and Reynolds number | dimensionless |
| $P,\ M,\ D_c$ | Impeller shaft power, shaft torque $P / (2\pi N)$, and yield-stress cavern diameter | $\mathrm{W}$, $\mathrm{N\cdot m}$, $\mathrm{m}$ |
| $W,\ H,\ h,\ L_{\mathrm{die}}$ | Slit-die width, full gap, half-gap $H/2$, and axial land length | $\mathrm{m}$ |
| $\dot{m},\ Q,\ \dot\gamma_w,\ \tau_w$ | Mass throughput $\rho_m Q$, volumetric rate, wall shear rate, and wall shear stress | $\mathrm{kg\cdot s^{-1}}$, $\mathrm{m^3\cdot s^{-1}}$, $\mathrm{s^{-1}}$, $\mathrm{Pa}$ |
| $N_{1,w},\ S_R,\ D_{\mathrm{ext}}/D_{\mathrm{die}}$ | Wall first normal-stress difference, recoverable shear, and extrudate swell ratio | $\mathrm{Pa}$, dimensionless, dimensionless |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### Computational Roadmap

The code cells below verify and apply our unit-operation solvers in three stages:
1. **Stage 1 — Iterative Carreau Slit Solver vs. Exact Quadrature (Cells 1-2):** We implement `solve_slit_carreau_local_pl` using the analytical logarithmic derivative Eq. (16.4), confirm machine-precision velocity quadrature $Q = 2W \int_0^h u(y)\ dy$, benchmark converged $\Delta P$ against root-finding on exact Carreau cross-gap quadrature Eq. (16.5) (`solve_slit_carreau_exact`), and verify `flows.mixing_power_laminar`, `flows.cavern_diameter`, and `flows.tanner_swell`.
2. **Stage 2 — Laminar Mixer Power & Wall-Clamped Yield Caverns (Section 4.1):** We contrast Carreau xanthan shaft power against a low-speed-matched Newtonian reference and track physically wall-clamped cavern mobilization $\min(D_c / T,\ 1.0)$ across three yield-stress pastes (`Figure 16.1`).
3. **Stage 3 — Sheet-Die Sharkskin Window & Multi-Mode Tanner Swell (Section 4.2):** We map slit-die wall shear stress across $\dot{m} \in [25, 5000]\ \mathrm{kg\cdot h^{-1}}$ against exact Carreau quadrature and the $0.12\ \mathrm{MPa}$ sharkskin ceiling, paired with 3-mode Giesekus and linear-PTT extrudate swell predictions (`Figure 16.2`).

### Step-by-Step Numerical Mechanics

1. **Fast fixed-point contraction on Carreau wall rate:** Differentiating $\ln\eta$ analytically gives $n_{\mathrm{loc}}(\dot\gamma_w) \in [n, 1]$, keeping the Rabinowitsch factor $(2 n_{\mathrm{loc}} + 1)/(3 n_{\mathrm{loc}})$ gently bounded between $1.00$ and $1.78$ so Picard updates converge to $10^{-11}$ in $4$ iterations.
2. **Exact Carreau stress quadrature Eq. (16.5):** Because $y\ \dot\gamma(\tau_w y / h)$ vanishes at $y = 0$ and weights the high-stress wall zone $y \to h$ most heavily, `brentq` on `scipy.integrate.quad` provides an exact constitutive reference confirming $< 0.35\%$ error in the local-power-law approximation.

> **Numerical & Experimental Watch-Outs:**
> - **Laminar ceiling of Metzner-Otto:** Always check $Re_{\mathrm{MO}} = \rho N D^2 / \eta(k_s N)$; because $Re_{\mathrm{MO}} \propto N^{2 - n}$, shear-thinning mixers cross into transitional baffled flow [above $Re_{\mathrm{MO}} \approx 20$] rapidly as speed increases.
> - **Physical tank-wall clamp on spherical caverns:** Unclamped evaluation of Eq. (16.2) exceeds $T$ at high torque; physically, radial cavern expansion stops at $D_c / T = 1.0$ while vertical cavern height continues growing axially.
> - **Zero-shear viscosity trap in die design:** Using $\eta_0$ in $\Delta P = 12\eta_0 Q L_{\mathrm{die}} / (W H^3)$ at commercial extrusion shear rates overpredicts die pressure and wall stress by more than an order of magnitude.
> - **Die land memory and drawdown in extrudate swell:** Equation (16.6) assumes relaxed upstream entrance stresses [long land $L_{\mathrm{die}} / D_{\mathrm{die}} \gtrsim 15 - 20$] and zero haul-off tension; short orifice dies swell more, whereas take-up tension draws down $D_{\mathrm{ext}}$.
"""
    ),
    setup_cell(
        [
            "from scipy import integrate, optimize",
            "from engrheo import constitutive as cm, flows, models",
        ]
    ),
    code(
        r"""# 1. Iterative local-power-law Carreau slit-die solver vs exact cross-gap Carreau quadrature Eq. (16.5)
melt_carreau = (3000.0, 0.0, 0.30, 0.30)  # (eta0 [Pa s], eta_inf [Pa s], lambda [s], n [-])
W_die, H_die, L_die, rho_melt = 1.0, 1.0e-3, 0.050, 750.0


def solve_slit_carreau_local_pl(Q_target: float, melt_params=melt_carreau, W=W_die, H=H_die, L=L_die) -> dict:
    eta0, eta_inf, lam_c, n_c = melt_params
    rate_w = 6.0 * Q_target / (W * H**2)
    for it in range(15):
        # Exact analytical logarithmic derivative d ln(eta) / d ln(rate) for Carreau
        u2 = (lam_c * rate_w) ** 2
        eta_w = float(models.viscosity("carreau", rate_w, *melt_params))
        dln_eta = ((eta0 - eta_inf) * ((1.0 + u2) ** ((n_c - 3.0) / 2.0)) * (n_c - 1.0) * u2) / eta_w
        n_loc = 1.0 + dln_eta
        tau_curr = eta_w * rate_w
        K_loc = tau_curr / (rate_w**n_loc)
        res = flows.slit_power_law(K_loc, n_loc, W, H, Q=Q_target)
        if abs(res["rate_w"] / rate_w - 1.0) < 1e-11:
            return {**res, "K_loc": K_loc, "n_loc": n_loc, "dp": res["dp_per_L"] * L, "iters": it + 1}
        rate_w = res["rate_w"]
    raise RuntimeError("Local power-law slit iteration did not converge.")


def solve_slit_carreau_exact(Q_target: float, melt_params=melt_carreau, W=W_die, H=H_die, L=L_die) -> dict:
    h = 0.5 * H

    def q_of_tau_w(tw: float) -> float:
        val, _ = integrate.quad(
            lambda y: 2.0 * W * y * float(models.rate_from_stress("carreau", tw * y / h, *melt_params)),
            0.0,
            h,
            epsabs=0.0,
            epsrel=1e-10,
        )
        return float(val)

    tw_hi = 1.0e4
    while q_of_tau_w(tw_hi) < Q_target:
        tw_hi *= 2.0
    tw_exact = float(optimize.brentq(lambda tw: q_of_tau_w(tw) - Q_target, 0.0, tw_hi, rtol=1e-11))
    return {"tau_w": tw_exact, "dp": 2.0 * tw_exact * L / H, "rate_w": float(models.rate_from_stress("carreau", tw_exact, *melt_params))}


Q_100 = (100.0 / 3600.0) / rho_melt  # 100 kg/h
it_100 = solve_slit_carreau_local_pl(Q_100)
ex_100 = solve_slit_carreau_exact(Q_100)

# Verify closed-form slit_power_law flow rate against velocity-profile quadrature across [0, H/2]
G_100, K_100, n_100 = it_100["dp_per_L"], it_100["K_loc"], it_100["n_loc"]
Q_slit_quad, _ = integrate.quad(
    lambda y: 2.0 * W_die * (n_100 / (n_100 + 1.0)) * ((G_100 / K_100) ** (1.0 / n_100)) * ((0.5 * H_die) ** (1.0 + 1.0 / n_100) - y ** (1.0 + 1.0 / n_100)),
    0.0,
    0.5 * H_die,
    epsabs=0.0,
    epsrel=1e-12,
)

rel_dp_approx = abs(it_100["dp"] - ex_100["dp"]) / ex_100["dp"]
print(f"100 kg/h Carreau slit die converged in {it_100['iters']} iterations: rate_w = {it_100['rate_w']:.2f} 1/s, n_loc = {it_100['n_loc']:.4f}")
print(f"  Local power-law dP = {it_100['dp']/1e5:.3f} bar vs exact Carreau quadrature dP = {ex_100['dp']/1e5:.3f} bar (rel. diff = {100*rel_dp_approx:.3f}%)")
assert np.isclose(Q_slit_quad, it_100["Q"], rtol=1e-12)
assert rel_dp_approx < 0.01

# 2. Direct scratch checks for mixing_power_laminar, cavern_diameter, and tanner_swell
mp = flows.mixing_power_laminar(N=2.0, D=0.10, K=15.0, n=0.30, ks=11.0, Kp=70.0)
assert np.isclose(mp["power"], 70.0 * (15.0 * (22.0 ** (0.30 - 1.0))) * (2.0**2) * (0.10**3), rtol=1e-13)
dc_chk = flows.cavern_diameter(power=120.0, N=3.0, D=0.20, tau_y=40.0)
assert np.isclose(dc_chk, max(0.20, (4.0 * 120.0 / ((np.pi**3) * 3.0 * 40.0)) ** (1.0 / 3.0)), rtol=1e-13)
assert np.isclose(flows.tanner_swell(0.0, 1.0e4), 1.13, rtol=1e-13)"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Laminar Mixer Shaft Power and Solomon–Elson–Nienow–Pace Yield-Stress Caverns

Figure 16.1(a) evaluates Metzner-Otto laminar shaft power $P(N)$ for the Carreau xanthan dispersion of Chapter 03 [with $\eta_0 = 35.0\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$, $\lambda = 12.0\ \mathrm{s}$, and $n = 0.25$] stirred by a $D = 0.10\ \mathrm{m}$ turbine [$k_s = 11.0$, $K_p = 70.0$, $\rho = 1000\ \mathrm{kg\cdot m^{-3}}$] across $N \in [0.15,\ 4.0]\ \mathrm{rev\cdot s^{-1}}$, compared against a Newtonian fluid matched to xanthan's low-speed apparent viscosity at $N = 0.15\ \mathrm{rev\cdot s^{-1}}$.

Figure 16.1(b) models yield-stress cavern growth inside an industrial paste tank [$T = 0.60\ \mathrm{m}$, pitched-blade turbine $D = 0.20\ \mathrm{m}$, $k_s = 11.0$, laminar $K_p = 75.0$, baffled turbulent floor $Po_t = 2.0$, $\rho = 1350\ \mathrm{kg\cdot m^{-3}}$] for Herschel-Bulkley slurries sharing $K = 4.0\ \mathrm{Pa\cdot s^{0.45}}$ and $n = 0.45$ across $\tau_y \in \{15,\ 45,\ 140\}\ \mathrm{Pa}$, clamping radial expansion physically at $D_c / T = 1.0$.
"""
    ),
    code(
        r"""# Panel (a) data: Metzner-Otto shaft power P(N) for Carreau xanthan vs matched low-speed Newtonian fluid
car_xan = (35.0, 0.002, 12.0, 0.25)
D_imp, rho_xan, ks_imp, Kp_imp = 0.10, 1000.0, 11.0, 70.0
N_mix = np.logspace(np.log10(0.15), np.log10(4.0), 80)

eta_xan = models.viscosity("carreau", ks_imp * N_mix, *car_xan)
P_xan = Kp_imp * eta_xan * (N_mix**2) * (D_imp**3)
Re_xan = rho_xan * N_mix * (D_imp**2) / eta_xan

eta_ref_low = float(eta_xan[0])
P_newt_matched = Kp_imp * eta_ref_low * (N_mix**2) * (D_imp**3)

# Panel (b) data: Solomon-Elson-Nienow-Pace cavern ratio D_c / T in a T = 0.60 m paste vessel (clamped at tank wall 1.0)
T_tank, D_paste, rho_paste = 0.60, 0.20, 1350.0
K_paste, n_paste, ks_p, Kp_p, Po_turb = 4.0, 0.45, 11.0, 75.0, 2.0
N_cav = np.linspace(0.4, 9.5, 160)
yield_levels = (15.0, 45.0, 140.0)
cav_curves = {}

for ty_p in yield_levels:
    rate_p = ks_p * N_cav
    eta_hb = (ty_p + K_paste * (rate_p**n_paste)) / rate_p
    Re_p = rho_paste * N_cav * (D_paste**2) / eta_hb
    # Smooth laminar + turbulent power-number envelope Po = Kp/Re + Po_turb
    Po_eff = Kp_p / Re_p + Po_turb
    P_shaft = Po_eff * rho_paste * (N_cav**3) * (D_paste**5)
    dc_vals = np.array([flows.cavern_diameter(float(pw), float(nv), D_paste, ty_p) for pw, nv in zip(P_shaft, N_cav)])
    cav_curves[ty_p] = np.minimum(dc_vals / T_tank, 1.0)

import matplotlib.ticker as mticker

cols3 = palette(3)
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

# Panel (a): Metzner-Otto laminar shaft power
idx_lam_end = int(np.argmax(Re_xan >= 20.0))
N_lam_limit = float(N_mix[idx_lam_end])
ax1.axvspan(N_lam_limit, 4.2, color=COLORS["peach"], alpha=0.55, label=r"Transitional ($Re_{\mathrm{MO}} > 20$)")
ax1.loglog(N_mix, P_newt_matched, "--", color=COLORS["indigo"], lw=1.6, label=r"Newtonian ($\propto N^2$)")
ax1.loglog(N_mix, P_xan, "-", color=COLORS["crimson"], lw=1.9, label=r"Carreau xanthan ($\propto N^{1.25}$)")
slope_triangle(ax1, 0.44, 0.11, 2.0, width_decades=0.28, label="2.0", above=True, color=COLORS["indigo"])
slope_triangle(ax1, 0.44, 0.015, 1.25, width_decades=0.32, label="1.25", above=False, color=COLORS["crimson"])
ax1.set(
    xlabel=r"Impeller speed $N$ ($\mathrm{rev\cdot s^{-1}}$)",
    ylabel="Shaft power $P$ (W)",
    xlim=(0.14, 4.2),
    ylim=(2.0e-3, 14.0),
)
ax1.set_xticks([0.2, 0.5, 1.0, 2.0, 4.0])
ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
ax1.legend(loc="upper left", fontsize=6.8)
panel_label(ax1, "(a)", "Metzner–Otto laminar mixer power")

# Panel (b): Yield-stress cavern growth D_c / T vs impeller speed N (clamped physically at wall D_c / T = 1.0)
ax2.axhspan(D_paste / T_tank, 1.0, color=COLORS["ice"], alpha=0.60, label=r"Dead zone ($D_c < T$)")
ax2.axhline(1.0, color=COLORS["ink"], ls="--", lw=1.1, label=r"Tank wall ($D_c / T = 1$)")
for (ty_p, dc_ratio), col in zip(cav_curves.items(), cols3):
    ax2.plot(N_cav, dc_ratio, "-", color=col, lw=1.8, label=rf"$\tau_y = {ty_p:.0f}$ Pa")

ax2.set(
    xlabel=r"Impeller speed $N$ ($\mathrm{rev\cdot s^{-1}}$)",
    ylabel=r"Cavern-to-tank ratio $D_c / T$ ($-$)",
    xlim=(0.4, 9.5),
    ylim=(0.30, 1.12),
)
ax2.legend(loc="lower right", fontsize=6.9)
panel_label(ax2, "(b)", "Yield-stress cavern growth")

show_figure(fig, "ch16_mixing_and_caverns")

# Quantitative assertions on power reduction and cavern mobilization
power_saving_at_2 = float(P_newt_matched[np.argmin(np.abs(N_mix - 2.0))] / P_xan[np.argmin(np.abs(N_mix - 2.0))])
N_wall_15 = float(N_cav[np.argmax(cav_curves[15.0] >= 1.0)])
N_wall_45 = float(N_cav[np.argmax(cav_curves[45.0] >= 1.0)])
print(f"At N = 2.0 rev/s: shear-thinning reduces laminar power by {power_saving_at_2:.2f}x relative to low-speed Newtonian reference")
print(f"Laminar boundary Re_MO = 20 crossed near N = {N_lam_limit:.2f} rev/s")
print(f"Speed for full radial cavern mobilization (D_c = T): tau_y = 15 Pa -> {N_wall_15:.2f} rev/s; tau_y = 45 Pa -> {N_wall_45:.2f} rev/s")
assert power_saving_at_2 > 5.0
assert N_wall_15 < N_wall_45
assert np.isclose(np.max(cav_curves[15.0]), 1.0)
assert cav_curves[140.0][-1] < 0.90"""
    ),
    md(
        r"""
### How to Read Figure 16.1

- **Panel (a) — Shear-Thinning Power Relief vs. Early Transitional Crossover:** Anchored together at $N = 0.15\ \mathrm{rev\cdot s^{-1}}$ [where $\eta = 3.70\ \mathrm{Pa\cdot s}$], Newtonian power climbs along log-log slope $2.0$ (dashed indigo curve) whereas Carreau xanthan climbs along $n + 1 = 1.25$ (solid crimson curve), reducing laminar power draw by $6.88\times$ at $N = 2.0\ \mathrm{rev\cdot s^{-1}}$. Above $N = 1.42\ \mathrm{rev\cdot s^{-1}}$ (shaded pale-peach zone), $Re_{\mathrm{MO}}$ exceeds $20$ and baffled inertial losses begin augmenting laminar Metzner-Otto scaling.
- **Panel (b) — Mobilizing Stagnant Paste Caverns:** Inside the shaded pale-ice band $D_c / T < 1.0$, an unmixed peripheral ring clings to the tank wall. The $\tau_y = 15\ \mathrm{Pa}$ and $45\ \mathrm{Pa}$ pastes reach full radial mobilization at the tank wall [$D_c / T = 1.0$, dashed black line] at $N = 5.21$ and $9.10\ \mathrm{rev\cdot s^{-1}}$, respectively, after which radial expansion clamps physically against the steel wall. By contrast, the stiff $\tau_y = 140\ \mathrm{Pa}$ paste reaches only $D_c / T = 0.72$ even at $9.5\ \mathrm{rev\cdot s^{-1}}$ [$570\ \mathrm{rpm}$], signaling the need for a larger-$D/T$ close-clearance helical ribbon or anchor impeller.

---

### 4.2 Sheet-Die Sharkskin Operating Window and Tanner Extrudate Die Swell

Figure 16.2(a) maps the $W = 1.0\ \mathrm{m}$, $H = 1.0\ \mathrm{mm}$, $L_{\mathrm{die}} = 50\ \mathrm{mm}$ coat-hanger sheet die across $\dot{m} \in [25,\ 5000]\ \mathrm{kg\cdot h^{-1}}$ for the Carreau polyolefin melt [with $\eta_0 = 3000\ \mathrm{Pa\cdot s}$, $\lambda = 0.30\ \mathrm{s}$, $n = 0.30$, and $\rho_m = 750\ \mathrm{kg\cdot m^{-3}}$]. Because $\Delta P = 100\ \tau_w$ in this geometry, $\tau_{w,\mathrm{crit}} = 0.12\ \mathrm{MPa}$ corresponds directly to $\Delta P = 120\ \mathrm{bar}$.

Figure 16.2(b) evaluates Tanner's extrudate swell ratio $D_{\mathrm{ext}} / D_{\mathrm{die}}$ Eq. (16.6) across $\dot\gamma_w \in [0.05,\ 300]\ \mathrm{s^{-1}}$ for 3-mode Giesekus [with $\alpha = 0.25$] and 3-mode linear PTT [with $\varepsilon = 0.15$] melts sharing linear spectrum $g_k = [60, 25, 8]\ \mathrm{Pa}$, $\lambda_k = [0.02, 0.20, 2.0]\ \mathrm{s}$.
"""
    ),
    code(
        r"""# Panel (a) data: Sheet-die wall shear stress (and proportional dP) vs throughput + sharkskin threshold
mdot_grid_kgh = np.logspace(np.log10(25.0), np.log10(5000.0), 60)
Q_grid = (mdot_grid_kgh / 3600.0) / rho_melt

it_solutions = [solve_slit_carreau_local_pl(float(q)) for q in Q_grid]
tau_w_it_MPa = np.array([s["tau_w"] / 1e6 for s in it_solutions])
# Naive zero-shear Newtonian wall shear stress: tau_w,0 = 6 * eta0 * Q / (W * H^2)
tau_w_eta0_MPa = 6.0 * melt_carreau[0] * Q_grid / (W_die * (H_die**2)) / 1e6

mdot_chk_kgh = np.array([30.0, 100.0, 300.0, 1000.0, 3500.0])
tau_w_exact_MPa = np.array([solve_slit_carreau_exact(float((m / 3600.0) / rho_melt))["tau_w"] / 1e6 for m in mdot_chk_kgh])

# Panel (b) data: Tanner (2000) extrudate swell ratio vs wall shear rate for 3-mode Giesekus & linear PTT
g_spec, tau_spec = [60.0, 25.0, 8.0], [0.02, 0.20, 2.0]
modes_gies = cm.modes_from_spectrum(g_spec, tau_spec, "giesekus", alpha=0.25)
modes_lptt = cm.modes_from_spectrum(g_spec, tau_spec, "ptt", eps=0.15, ptt_form="linear")

rates_swell = np.logspace(np.log10(0.05), np.log10(300.0), 40)
st_gies = cm.steady_shear(modes_gies, rates_swell)
st_lptt = cm.steady_shear(modes_lptt, rates_swell)

swell_gies = np.array([flows.tanner_swell(float(n1), float(et * rw)) for n1, et, rw in zip(st_gies["N1"], st_gies["eta"], rates_swell)])
swell_lptt = np.array([flows.tanner_swell(float(n1), float(et * rw)) for n1, et, rw in zip(st_lptt["N1"], st_lptt["eta"], rates_swell)])

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

# Panel (a): Sheet-die wall shear stress vs throughput (dP [bar] = 1000 * tau_w [MPa] for H=1 mm, L=50 mm)
ax1.axhspan(0.12, 4.0, color=COLORS["peach"], alpha=0.60, label=r"Sharkskin ($\tau_w > 0.12$ MPa)")
ax1.loglog(mdot_grid_kgh, tau_w_it_MPa, "-", color=COLORS["cobalt"], lw=1.8, label="Carreau local-PL iteration")
ax1.loglog(mdot_chk_kgh, tau_w_exact_MPa, "o", color=COLORS["crimson"], mfc="none", ms=4.8, label="Exact Carreau quadrature")
ax1.loglog(mdot_grid_kgh, tau_w_eta0_MPa, ":", color=COLORS["muted"], lw=1.4, label=r"Naive $\eta_0$ Newtonian")
ax1.set(
    xlabel=r"Mass throughput $\dot{m}$ ($\mathrm{kg\cdot h^{-1}}$)",
    ylabel=r"Wall shear stress $\tau_w$ (MPa)",
    xlim=(22.0, 5500.0),
    ylim=(1.0e-2, 2.5),
)
ax1.legend(loc="lower right", fontsize=6.8)
panel_label(ax1, "(a)", "Sheet-die sharkskin window")

# Panel (b): Tanner extrudate die-swell ratio vs wall shear rate
ax2.semilogx(rates_swell, swell_lptt, "-", color=COLORS["crimson"], lw=1.8, label=r"3-mode lin. PTT ($\varepsilon = 0.15$)")
ax2.semilogx(rates_swell, swell_gies, "--", color=COLORS["indigo"], lw=1.8, label=r"3-mode Giesekus ($\alpha = 0.25$)")
ax2.axhline(1.13, color=COLORS["muted"], ls=":", lw=1.1, label="Newtonian offset (1.13)")
ax2.set(
    xlabel=r"Die wall shear rate $\dot{\gamma}_w$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Extrudate swell ratio $D_{\mathrm{ext}} / D_{\mathrm{die}}$ ($-$)",
    xlim=(0.05, 300.0),
    ylim=(1.08, 1.95),
)
ax2.legend(loc="upper left", fontsize=7.0)
panel_label(ax2, "(b)", "Tanner extrudate swell")

show_figure(fig, "ch16_die_and_swell")

# Verification assertions
mdot_sharkskin = float(mdot_grid_kgh[np.argmax(tau_w_it_MPa >= 0.12)])
eta0_overestimate_100 = float((6.0 * melt_carreau[0] * Q_100 / (W_die * H_die**2)) / it_100["tau_w"])
tau_w_it_at_chk = np.array([solve_slit_carreau_local_pl(float((m / 3600.0) / rho_melt))["tau_w"] / 1e6 for m in mdot_chk_kgh])
max_rel_err_die = float(np.max(np.abs(tau_w_it_at_chk - tau_w_exact_MPa) / tau_w_exact_MPa))

print(f"At 100 kg/h: tau_w = {it_100['tau_w']/1e6:.4f} MPa (dP = {it_100['dp']/1e5:.2f} bar); naive eta0 overestimates by {eta0_overestimate_100:.1f}x")
print(f"Sharkskin limit tau_w,crit = 0.12 MPa (dP = 120 bar) reached near throughput = {mdot_sharkskin:.0f} kg/h")
print(f"Max relative error of local-PL iteration vs exact Carreau quadrature across 30..3500 kg/h: {100*max_rel_err_die:.3f}%")
print(f"Low-rate Tanner swell limit at 0.05 1/s: Giesekus = {swell_gies[0]:.4f}, PTT = {swell_lptt[0]:.4f} (creeping 1.1300)")

assert max_rel_err_die < 0.01
assert eta0_overestimate_100 > 14.0
assert 2800.0 < mdot_sharkskin < 4000.0
assert abs(swell_gies[0] - 1.13) < 5e-3 and swell_gies[-1] > 1.75"""
    ),
    md(
        r"""
### How to Read Figure 16.2

- **Panel (a) — Commercial Sharkskin Operating Window:** The converged Carreau local-power-law curve [solid cobalt, slope $n = 0.30$] matches exact cross-gap Carreau quadrature (open crimson circles) within $0.35\%$ across two decades of output, extending the sharkskin-free operating ceiling [below $\tau_{w,\mathrm{crit}} = 0.12\ \mathrm{MPa}$ or $120\ \mathrm{bar}$] up to $\sim 3490\ \mathrm{kg\cdot h^{-1}}$. By contrast, the dotted $\eta_0$ Newtonian line crosses $0.12\ \mathrm{MPa}$ below $20\ \mathrm{kg\cdot h^{-1}}$ and overpredicts head pressure at $100\ \mathrm{kg\cdot h^{-1}}$ [$41.89\ \mathrm{bar}$] by $15.9\times$.
- **Panel (b) — Multi-Mode Elastic Die Swell:** At $\dot\gamma_w = 0.05\ \mathrm{s^{-1}}$, $N_{1,w} / \tau_w \to 0$ and both melts match the dotted Newtonian creeping baseline $1.130$. Once $\dot\gamma_w$ exceeds $0.5\ \mathrm{s^{-1}}$ [activating the $\lambda_3 = 2.0\ \mathrm{s}$ mode], normal stresses climb rapidly, pushing swell to $1.78$ [linear PTT] and $1.82$ [Giesekus] at $300\ \mathrm{s^{-1}}$.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### How Non-Newtonian Physics Shifts Equipment Scaling Exponents

Non-Newtonian rheology alters fundamental equipment scaling laws rather than merely shifting constants:
- **Shear thinning** changes laminar mixer power from $P \propto N^2$ to $P \propto N^{n + 1}$, torque from $M \propto N$ to $M \propto N^n$, and slit-die gap sensitivity from $\Delta P \propto H^{-3}$ to $\Delta P \propto H^{-(2n + 1)}$.
- **Yield stress** creates a finite spatial boundary $D_c = [4P / (\pi^3 N \tau_y)]^{1/3}$ outside which convective mixing time is infinite.
- **Elastic normal stress** decouples extrudate dimensions from die-orifice dimensions even in steady isothermal flow.

### Key Takeaways for Industrial Practice

- **Scale mixers at the Metzner-Otto effective shear rate and track Reynolds transition:** Never size motors from a single zero-shear viscosity; evaluate $\eta(k_s N)$ across the full rpm range and monitor where $Re_{\mathrm{MO}} \propto N^{2 - n}$ exits laminar flow.
- **Eliminate paste caverns with shaft torque and impeller-to-tank ratio, not batch duration:** Running an undersized turbine longer never mixes paste outside $D_c$; retrofit close-clearance impellers with larger $D / T$ when $\tau_y \gtrsim 100\ \mathrm{Pa}$.
- **Clear sharkskin without cutting throughput:** Dose trace fluoropolymer polymer-processing aids (PPAs) to induce wall slip, heat die lips selectively, or widen die lip gap $H$ [since $\tau_w \propto H^{-2n}$] and draw down externally.
- **Undersize profile dies for high-molar-mass tails:** Long relaxation modes strongly elevate $N_{1,w} / \tau_w$ and extrudate swell even at moderate wall shear rates.

<details>
<summary><b>Self-Check Question 1:</b> A plant engineer attempts to eliminate stagnant wall caverns in a yield-stress paste vessel [currently at $D_c / T = 0.70$] by doubling batch mixing time from $30\ \mathrm{min}$ to $60\ \mathrm{min}$ at fixed impeller speed $N$. Will this homogenize the batch?</summary>

No. A yield-stress cavern boundary is a **static mechanical yield surface** where $\tau = \tau_y$. Outside $D_c$, convective velocity is identically zero, so mixing time is infinite regardless of batch duration. Eliminating the dead zone requires raising shaft torque $M = P / (2\pi N)$ above $(\pi^2 / 8)\tau_y T^3$ [via higher $N$ or a larger-$D/T$ close-clearance impeller] or lowering $\tau_y$.

</details>

<details>
<summary><b>Self-Check Question 2:</b> When a polyolefin sheet line encounters sharkskin roughness at $\tau_w = 0.14\ \mathrm{MPa}$, why do processors add trace fluoropolymer PPAs or raise die-lip temperature rather than increasing screw back-pressure?</summary>

Sharkskin originates from tensile stress concentration as the no-slip surface melt layer accelerates off the die exit lip. Fluoropolymer PPAs coat the die wall and induce controlled **wall slip**, dropping $\tau_w$ below $\tau_{w,\mathrm{crit}} \approx 0.12\ \mathrm{MPa}$ at unchanged mass throughput $\dot{m}$; heating die lips likewise lowers wall viscosity and $\tau_w$, whereas adding restriction fails to reduce exit-lip $\tau_w$.

</details>

<details>
<summary><b>Self-Check Question 3:</b> At fixed throughput $Q$ in a wide planar sheet die, an operator widens the lip gap by $25\%$ [from $H_1 = 1.00\ \mathrm{mm}$ to $H_2 = 1.25\ \mathrm{mm}$] for a power-law melt with $n = 0.30$. By what factors do $\Delta P$ and $\tau_w$ decrease compared with a Newtonian liquid?</summary>

From Eq. (16.3), $\Delta P \propto H^{-(2n + 1)}$ and $\tau_w \propto H^{-2n}$. For $n = 0.30$ and $H_2 / H_1 = 1.25$, $\Delta P$ decreases by $1.25^{1.60} = 1.429\times$ [$30.0\%$ reduction] and $\tau_w$ decreases by $1.25^{0.60} = 1.143\times$ [$12.5\%$ reduction], compared with Newtonian reductions of $1.25^3 = 1.953\times$ on $\Delta P$ and $1.25^2 = 1.563\times$ on $\tau_w$.

</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Metzner-Otto Shaft-Power and Torque Scaling Exponents:** For the Carreau xanthan dispersion [with $\eta_0 = 35.0\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$, $\lambda = 12.0\ \mathrm{s}$, and $n = 0.25$] in the $D = 0.10\ \mathrm{m}$, $k_s = 11.0$, $K_p = 70.0$ turbine mixer, compute shaft power $P$ and torque $M$ at $N_1 = 0.5$ and $N_2 = 2.0\ \mathrm{rev\cdot s^{-1}}$. Verify via `assert` that $\ln(P_2 / P_1) / \ln(N_2 / N_1) = n_{\mathrm{eff}} + 1$ [where $n_{\mathrm{eff}}$ is the log-chord index across $[k_s N_1, k_s N_2]$] and cross-check against `flows.mixing_power_laminar`.
2. **[Diagnose] Sheet-Die Lip Opening and Commercial Sharkskin Clearance:** Using the iterative Carreau slit-die solver [`melt = (3000.0, 0.0, 0.30, 0.30)`, $W = 1.0\ \mathrm{m}$, $L_{\mathrm{die}} = 50\ \mathrm{mm}$, $\rho_m = 750\ \mathrm{kg\cdot m^{-3}}$], compare doubling the die gap from $1.0$ to $2.0\ \mathrm{mm}$ at $\dot{m} = 100\ \mathrm{kg\cdot h^{-1}}$ against power-law $2^{2n + 1}$ and Newtonian $2^3 = 8$. Then diagnose thin-gauge extrusion at $\dot{m} = 1000\ \mathrm{kg\cdot h^{-1}}$, checking whether $H = 0.50\ \mathrm{mm}$ triggers sharkskin [where $\tau_w > 0.12\ \mathrm{MPa}$] and whether opening to $H = 1.0\ \mathrm{mm}$ clears the threshold.
3. **[Extend — Implement It Yourself] Exact Tanner Swell Inversion and Die/Swell Design Chart:** Implement Tanner's Eq. (16.6) from scratch, solve in closed form for the exact normal-stress ratio $N_{1,w} / \tau_w$ giving $50\%$ swell [that is, $D_{\mathrm{ext}} / D_{\mathrm{die}} = 1.50$], verify against `flows.tanner_swell`, and build a two-panel design chart showing (a) Carreau vs. Newtonian die pressure drop over $H \in [0.8,\ 3.0]\ \mathrm{mm}$ and (b) Tanner swell across $N_{1,w} / \tau_w \in [0,\ 10]$.
"""
    ),
]
