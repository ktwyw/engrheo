"""Chapter 16 — Mixing and Polymer Processing: Metzner-Otto Power, Yield Caverns, Slit Dies, and Swell."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(16)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Constitutive parameters measured on a laboratory rheometer—Carreau shear-thinning curves, yield stress $\tau_y$, and viscoelastic normal-stress differences $N_1$—earn their engineering value when translated into **unit-operation equipment sizing**. Four recurring industrial design questions dominate formulated liquid mixing and polymer extrusion:

1. **Laminar agitator drive power:** How much motor torque and shaft power $P(N)$ does an impeller draw as rotational speed $N$ changes in a strongly shear-thinning broth or gum dispersion?
2. **Stagnant yield-stress dead zones ("caverns"):** When mixing a viscoplastic paste or mineral slurry in a vessel of diameter $T$, does fluid motion reach the tank wall, or does the impeller merely churn an isolated spherical cavern of diameter $D_c < T$ surrounded by completely motionless product?
3. **Sheet and coat-hanger extrusion dies:** What manifold pressure drop $\Delta P$ is needed to extrude a Carreau polymer melt at target mass throughput without crossing the critical wall shear stress $\tau_{w,\mathrm{crit}} \approx 0.12\ \mathrm{MPa}$ where **sharkskin surface melt fracture** ruins film optical clarity?
4. **Post-extrusion viscoelastic die swell:** By what ratio $D_{\mathrm{ext}} / D_{\mathrm{die}}$ will elastic normal-stress recovery expand an extrudate upon leaving a capillary or profile die?

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate the Metzner-Otto effective shear-rate method $\dot\gamma_{\mathrm{avg}} = k_s N$, derive the Solomon-Elson-Nienow torque-balance cavern diameter $D_c$, couple local power-law tangents $(K_{\mathrm{loc}}, n_{\mathrm{loc}})$ to planar slit-die hydraulics, and state Tanner's elastic extrudate-swell equation with its $0.13$ creeping-jet offset.
- **Algorithmic & Practical:** Implement fixed-point Carreau wall-rate iteration for a planar sheet die and verify it against exact cross-gap stress quadrature, compute impeller shaft power and cavern growth $D_c / T$ across yield stresses, and predict die swell from multi-mode Giesekus and PTT normal stresses.
- **Verification:** Confirm machine-precision agreement between closed-form slit-die formulas and velocity quadrature, verify local-power-law pressure convergence within $1\%$ of exact Carreau cross-gap integration, and validate Tanner's $N_{1,w} \to 0$ creeping-flow limit $D_{\mathrm{ext}} / D_{\mathrm{die}} = 1.13$.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Metzner-Otto Laminar Mixing Power

In an agitated vessel stirred by an impeller of diameter $D$ rotating at speed $N$ in $\mathrm{rev\cdot s^{-1}}$, local shear rates vary by orders of magnitude between blade tips and bulk circulation loops. **Metzner & Otto (1957)** established experimentally that in the laminar regime where $Re_{\mathrm{MO}} \lesssim 10 - 30$, the power curve collapses onto the Newtonian laminar relation $Po = K_p / Re_{\mathrm{MO}}$ [where $Po = P / (\rho N^3 D^5)$ is the dimensionless power number and $K_p$ is an impeller-geometry constant, typically $60 - 75$ for turbines and $150 - 300$ for helical ribbons] provided apparent viscosity is evaluated at a characteristic tank shear rate proportional to $N$:

$$\dot\gamma_{\mathrm{avg}} = k_s N, \qquad Re_{\mathrm{MO}} = \frac{\rho N D^2}{\eta(k_s N)}, \qquad P = K_p\ \eta(k_s N)\ N^2 D^3, \qquad M = \frac{P}{2\pi N} \tag{16.1}$$

where $k_s \approx 10 - 13$ for Rushton and pitched-blade turbines. In a power-law region where $\eta(k_s N) = K (k_s N)^{n - 1}$, laminar shaft power scales as $P \propto N^{n + 1}$ and shaft torque as $M \propto N^n$, contrasting sharply with Newtonian laminar scaling where $P \propto N^2$ and $M \propto N$.

### 2.2 Solomon-Elson-Nienow Yield-Stress Mixing Caverns

When agitating a yield-stress slurry or paste with $\tau_y > 0$ in a cylindrical tank of inner diameter $T$, stress decays rapidly with distance from the impeller. **Solomon, Elson & Nienow (1981)** modeled the yielded zone around an impeller as a sphere of diameter $D_c$ [with $D \le D_c \le T$] on whose boundary the fluid shear stress drops to $\tau_y$. Equating impeller shaft torque $M = P / (2\pi N)$ to the resisting yield torque $(\pi / 8)\tau_y D_c^3$ across the spherical cavern boundary gives

$$M = \frac{P}{2\pi N} = \frac{\pi}{8}\tau_y D_c^3 \quad \Longrightarrow \quad D_c = \max\left(D,\ \left[\frac{4 P}{\pi^2 N \tau_y}\right]^{1/3}\right) \tag{16.2}$$

Whenever $D_c / T < 1$, material outside radius $D_c / 2$ experiences $\tau < \tau_y$ and forms a **stagnant dead zone** with zero convective turnover. Full radial mobilization to the vessel wall requires raising $N$ [or enlarging $D / T$ with close-clearance impellers] until $D_c / T \ge 1$.

### 2.3 Iterative Slit-Die Extrusion and Sharkskin Surface Fracture

For steady laminar flow of a power-law melt where $\tau = K\dot\gamma^n$ through a wide planar sheet die of width $W \gg H$, gap $H = 2h$, and land length $L_{\mathrm{die}}$, integrating the linear cross-gap shear stress $\tau(y) = (\Delta P / L_{\mathrm{die}})\lvert y\rvert = \tau_w \lvert y\rvert / h$ across $y \in [-h, h]$ yields

$$u(y) = \frac{n}{n + 1}\left(\frac{\Delta P}{K L_{\mathrm{die}}}\right)^{1/n}\left(h^{1 + 1/n} - \lvert y\rvert^{1 + 1/n}\right), \qquad Q = \frac{2 W n}{2n + 1}\left(\frac{\Delta P}{K L_{\mathrm{die}}}\right)^{1/n} h^{2 + 1/n}, \qquad \tau_w = \frac{\Delta P\ H}{2 L_{\mathrm{die}}} \tag{16.3}$$

For a general shear-thinning melt such as a **Carreau fluid** whose slope varies smoothly from the Newtonian plateau to high-rate thinning, Eq. (16.3) is solved by self-consistent fixed-point iteration on the local log-log tangent $(K_{\mathrm{loc}}, n_{\mathrm{loc}})$ at the wall shear rate $\dot\gamma_w$:

$$n_{\mathrm{loc}}(\dot\gamma_w) = 1 + \left.\frac{d\ln\eta}{d\ln\dot\gamma}\right\rvert_{\dot\gamma_w}, \qquad K_{\mathrm{loc}}(\dot\gamma_w) = \tau(\dot\gamma_w)\ \dot\gamma_w^{-n_{\mathrm{loc}}(\dot\gamma_w)} \tag{16.4}$$

This approximation can be benchmarked directly against the exact constitutive slit integral obtained by integrating $u(y)$ by parts with no-slip walls $u(\pm h) = 0$:

$$Q_{\mathrm{exact}}(\tau_w) = 2 W \int_0^h u(y)\ dy = 2 W \int_0^h y\ \dot\gamma\left(\tau_w \frac{y}{h}\right) dy \tag{16.5}$$

In commercial polyolefin film and sheet extrusion, throughput is bounded not only by extruder head pressure ratings [around $200 - 350\ \mathrm{bar}$] but by **sharkskin surface melt fracture**, which initiates near the die exit lip once wall shear stress exceeds $\tau_{w,\mathrm{crit}} \approx 0.10 - 0.14\ \mathrm{MPa}$ [nominally $0.12\ \mathrm{MPa}$].

### 2.4 Tanner's Elastic Extrudate-Swell Equation

Upon exiting a circular die of diameter $D_{\mathrm{die}}$ into air, constrained first normal-stress differences $N_{1,w} = \tau_{zz,w} - \tau_{rr,w}$ relax elastically, shortening axial fluid elements and expanding the jet diameter to $D_{\mathrm{ext}}$. **Tanner (1970, 2000)** derived an elastic recovery estimate from a Lodge rubberlike-liquid energy balance, augmented by the **Nickell, Tanner & Caswell (1974)** creeping Newtonian streamline-rearrangement offset of $0.13$:

$$\frac{D_{\mathrm{ext}}}{D_{\mathrm{die}}} = 0.13 + \left[1 + \frac{1}{2}\left(\frac{N_{1,w}}{2\tau_w}\right)^2\right]^{1/6} \tag{16.6}$$

At $N_{1,w} = 0$ (creeping Newtonian jet), $D_{\mathrm{ext}} / D_{\mathrm{die}} = 1.13$; as the wall recoverable shear $S_R = N_{1,w} / (2\tau_w)$ grows at high Weissenberg number, swell climbs past $1.5 - 2.0$.

### Notation & SI Units

| Symbol | Meaning | SI Unit |
| :--- | :--- | :--- |
| $N,\ D,\ T$ | Impeller rotational speed, impeller diameter, and tank inner diameter | $\mathrm{s^{-1}}$ [rev/s], $\mathrm{m}$, $\mathrm{m}$ |
| $k_s,\ K_p,\ Re_{\mathrm{MO}}$ | Metzner-Otto shear constant, laminar power constant $Po\cdot Re$, and Reynolds number | dimensionless |
| $P,\ M,\ D_c$ | Impeller shaft power, shaft torque $P / (2\pi N)$, and yield-stress cavern diameter | $\mathrm{W}$, $\mathrm{N\cdot m}$, $\mathrm{m}$ |
| $W,\ H,\ h,\ L_{\mathrm{die}}$ | Slit-die width, full gap, half-gap $H/2$, and axial land length | $\mathrm{m}$ |
| $\dot{m},\ Q,\ \dot\gamma_w,\ \tau_w$ | Mass throughput $\rho_m Q$, volumetric rate, wall shear rate, and wall shear stress | $\mathrm{kg\cdot s^{-1}}$, $\mathrm{m^3\cdot s^{-1}}$, $\mathrm{s^{-1}}$, $\mathrm{Pa}$ |
| $N_{1,w},\ D_{\mathrm{ext}} / D_{\mathrm{die}}$ | Wall first normal-stress difference and extrudate die-swell ratio | $\mathrm{Pa}$, dimensionless |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

We expose and cross-verify the algorithms behind `engrheo.flows` in two steps:
1. **Fixed-point local-power-law Carreau slit-die solver vs. exact constitutive stress quadrature Eq. (16.5):** Starting from the Newtonian wall-rate estimate $\dot\gamma_w^{(0)} = 6Q / (W H^2)$, we update $(n_{\mathrm{loc}}, K_{\mathrm{loc}})$ analytically via Eq. (16.4), call `flows.slit_power_law`, confirm velocity-profile quadrature $Q = 2W \int_0^h u(y)\ dy$, and compare the converged $\Delta P$ against root-finding on exact Carreau cross-gap quadrature $Q_{\mathrm{exact}}(\tau_w)$ using `models.rate_from_stress`.
2. **Direct verification of Metzner-Otto power, Solomon-Elson-Nienow cavern diameter, and Tanner `0.13` swell** against `flows.mixing_power_laminar`, `flows.cavern_diameter`, and `flows.tanner_swell`.

> **Numerical & Experimental Watch-Outs:**
> - **Laminar validity ceiling of Metzner-Otto:** Always compute $Re_{\mathrm{MO}} = \rho N D^2 / \eta(k_s N)$ alongside $P(N)$. Because $\eta(k_s N)$ drops steeply with $N$ in shear-thinning fluids, $Re_{\mathrm{MO}} \propto N^{2 - n}$ grows much faster than linearly, pushing the mixer into the transitional/baffled regime where $P \propto \rho N^3 D^5$ replaces Eq. (16.1).
> - **Tank-wall boundary on spherical caverns:** Equation (16.2) describes an *unbounded* spherical cavern with $D_c \le T$. Once $D_c$ reaches $T$, radial expansion stops at the tank wall while vertical cavern height continues growing as $N$ increases.
> - **Zero-shear viscosity trap in die design:** Plugging $\eta_0$ into the Newtonian slit formula $\Delta P = 12\eta_0 Q L_{\mathrm{die}} / (W H^3)$ at extrusion shear rates where $\dot\gamma_w \sim 10^2 - 10^3\ \mathrm{s^{-1}}$ overestimates polymer die pressure by an order of magnitude or more.
> - **Die land memory and drawdown in extrudate swell:** Tanner's Eq. (16.6) assumes fully relaxed upstream entrance stresses [long die land $L_{\mathrm{die}} / D_{\mathrm{die}} \gtrsim 15 - 20$] and isothermal zero-tension exit conditions; short orifice dies swell substantially more due to unrelaxed entrance elongation, whereas haul-off take-up tension draws down $D_{\mathrm{ext}}$.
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
        # Exact analytical logarithmic derivative d ln(eta) / d ln(rate) for Carreau with eta_inf = 0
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
assert np.isclose(dc_chk, max(0.20, (4.0 * 120.0 / ((np.pi**2) * 3.0 * 40.0)) ** (1.0 / 3.0)), rtol=1e-13)
assert np.isclose(flows.tanner_swell(0.0, 1.0e4), 1.13, rtol=1e-13)"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Laminar Mixer Shaft Power and Solomon-Elson-Nienow Yield-Stress Caverns

In Figure 16.1(a), we evaluate Metzner-Otto laminar shaft power $P(N)$ for the Carreau xanthan formulation of Chapter 03 [$\eta_0 = 35.0\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$, $\lambda = 12.0\ \mathrm{s}$, $n = 0.25$] stirred by a $D = 0.10\ \mathrm{m}$ turbine [$k_s = 11.0$, $K_p = 70.0$, $\rho = 1000\ \mathrm{kg\cdot m^{-3}}$] across $N \in [0.15,\ 4.0]\ \mathrm{rev\cdot s^{-1}}$, comparing it against a Newtonian liquid matched to the xanthan apparent viscosity at $N = 0.15\ \mathrm{rev\cdot s^{-1}}$.

In Figure 16.1(b), we size an industrial paste vessel [$T = 0.60\ \mathrm{m}$, pitched-blade turbine $D = 0.20\ \mathrm{m}$, $k_s = 11.0$, laminar $K_p = 75.0$, baffled transitional/turbulent floor $Po_t = 2.0$, $\rho = 1350\ \mathrm{kg\cdot m^{-3}}$] processing Herschel-Bulkley slurries [$\tau = \tau_y + K\dot\gamma^n$ with $K = 4.0\ \mathrm{Pa\cdot s^{0.45}}$ and $n = 0.45$] across three yield stresses $\tau_y \in \{15,\ 45,\ 140\}\ \mathrm{Pa}$. Using `flows.cavern_diameter`, we track $D_c / T$ vs. impeller speed $N$ to reveal the stagnant dead zone where $D_c / T < 1$ and determine the minimum impeller speed required for wall-to-wall mobilization.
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

# Panel (b) data: Solomon-Elson-Nienow cavern ratio D_c / T in a T = 0.60 m paste vessel
T_tank, D_paste, rho_paste = 0.60, 0.20, 1350.0
K_paste, n_paste, ks_p, Kp_p, Po_turb = 4.0, 0.45, 11.0, 75.0, 2.0
N_cav = np.linspace(0.3, 6.0, 120)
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
    cav_curves[ty_p] = np.minimum(dc_vals / T_tank, 1.08)

import matplotlib.ticker as mticker

cols3 = palette(3)
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

# Panel (a): Metzner-Otto laminar shaft power
idx_lam_end = int(np.argmax(Re_xan >= 20.0))
N_lam_limit = float(N_mix[idx_lam_end])
ax1.axvspan(N_lam_limit, 4.2, color=COLORS["peach"], alpha=0.55, label=r"Transitional ($Re_{\mathrm{MO}} > 20$)")
ax1.loglog(N_mix, P_newt_matched, "--", color=COLORS["indigo"], lw=1.6, label=r"Newtonian ($\propto N^2$)")
ax1.loglog(N_mix, P_xan, "-", color=COLORS["crimson"], lw=1.9, label=r"Carreau xanthan ($\propto N^{1.25}$)")
slope_triangle(ax1, 0.30, 0.060, 2.0, width_decades=0.35, label="2.0", above=True, color=COLORS["indigo"])
slope_triangle(ax1, 0.40, 0.012, 1.25, width_decades=0.38, label="1.25", above=False, color=COLORS["crimson"])
ax1.set(
    xlabel=r"Impeller speed $N$ ($\mathrm{rev\cdot s^{-1}}$)",
    ylabel="Shaft power $P$ (W)",
    xlim=(0.14, 4.2),
    ylim=(2.0e-3, 6.0),
)
ax1.set_xticks([0.2, 0.5, 1.0, 2.0, 4.0])
ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
ax1.legend(loc="upper left", fontsize=7.0)
panel_label(ax1, "(a)", x=0.96, y=0.14, ha="right")

# Panel (b): Yield-stress cavern growth D_c / T vs impeller speed N
ax2.axhspan(D_paste / T_tank, 1.0, color=COLORS["ice"], alpha=0.60, label=r"Stagnant wall zone ($D_c < T$)")
ax2.axhline(1.0, color=COLORS["ink"], ls="--", lw=1.1, label="Wall reached ($D_c / T = 1$)")
for (ty_p, dc_ratio), col in zip(cav_curves.items(), cols3):
    ax2.plot(N_cav, dc_ratio, "-", color=col, lw=1.8, label=rf"$\tau_y = {ty_p:.0f}$ Pa")

ax2.set(
    xlabel=r"Impeller speed $N$ ($\mathrm{rev\cdot s^{-1}}$)",
    ylabel=r"Cavern-to-tank ratio $D_c / T$ (-)",
    xlim=(0.3, 6.0),
    ylim=(0.28, 1.12),
)
ax2.legend(loc="lower right", fontsize=7.0)
panel_label(ax2, "(b)")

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
assert cav_curves[140.0][-1] < 0.90"""
    ),
    md(
        r"""
### How to Read Figure 16.1

- **Panel (a):** Both fluids share the exact same apparent viscosity $\eta \approx 4.65\ \mathrm{Pa\cdot s}$ at $N = 0.15\ \mathrm{rev\cdot s^{-1}}$, where the two curves meet. Increasing $N$ by a factor of $13$ to $2.0\ \mathrm{rev\cdot s^{-1}}$ raises Newtonian power by $13^2 \approx 169\times$, whereas the shear-thinning xanthan power rises along slope $n + 1 = 1.25$, requiring nearly $7\times$ less shaft power at $2.0\ \mathrm{rev\cdot s^{-1}}$. Above $N \approx 1.4\ \mathrm{rev\cdot s^{-1}}$ (shaded band), $Re_{\mathrm{MO}}$ exceeds $20$ and laminar Metzner-Otto scaling ceases to apply.
- **Panel (b):** At low speeds, $D_c / T$ sits near the impeller diameter floor $D / T = 0.33$. While the $\tau_y = 15\ \mathrm{Pa}$ and $45\ \mathrm{Pa}$ slurries reach the vessel wall [horizontal dashed line at $D_c / T = 1$] near $2.7$ and $4.9\ \mathrm{rev\cdot s^{-1}}$ respectively, the stiff $\tau_y = 140\ \mathrm{Pa}$ paste remains trapped below $D_c / T \approx 0.81$ even at $6.0\ \mathrm{rev\cdot s^{-1}}$, leaving an unmixed peripheral ring that requires a larger $D / T$ anchor or helical-ribbon impeller.

---

### 4.2 Sheet-Die Sharkskin Operating Window and Tanner Extrudate Die Swell

In Figure 16.2(a), we compute the operating curve of the $W = 1.0\ \mathrm{m}$, $H = 1.0\ \mathrm{mm}$, $L_{\mathrm{die}} = 50\ \mathrm{mm}$ coat-hanger sheet die from pilot to full commercial sheet-line mass throughputs $\dot{m} \in [25,\ 5000]\ \mathrm{kg\cdot h^{-1}}$ for the Carreau polyolefin melt [$\eta_0 = 3000\ \mathrm{Pa\cdot s}$, $\lambda = 0.30\ \mathrm{s}$, $n = 0.30$, $\rho_m = 750\ \mathrm{kg\cdot m^{-3}}$]. Notice that for $H / (2 L_{\mathrm{die}}) = 10^{-2}$, a die pressure drop of $\Delta P = 120\ \mathrm{bar}$ [or $12\ \mathrm{MPa}$] corresponds directly to the sharkskin critical wall stress $\tau_{w,\mathrm{crit}} = 0.12\ \mathrm{MPa}$. We plot wall shear stress $\tau_w$ in MPa on log-log axes alongside exact cross-gap Carreau quadrature benchmarks and the naive $\eta_0$ Newtonian prediction.

In Figure 16.2(b), we evaluate **Tanner's (`0.13 + ...`) extrudate swell ratio** $D_{\mathrm{ext}} / D_{\mathrm{die}}$ via `flows.tanner_swell` across wall shear rates $\dot\gamma_w \in [0.05,\ 300]\ \mathrm{s^{-1}}$ for two 3-mode polymer melts sharing the exact same linear relaxation spectrum [$g = [60, 25, 8]\ \mathrm{Pa}$, $\tau = [0.02, 0.20, 2.0]\ \mathrm{s}$]: a Giesekus melt with $\alpha = 0.25$ and a linear PTT melt with $\epsilon = 0.15$.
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

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

# Panel (a): Sheet-die wall shear stress vs throughput (with dP = 1000 * tau_w[MPa] bar for H=1 mm, L=50 mm)
ax1.axhspan(0.12, 4.0, color=COLORS["peach"], alpha=0.60, label=r"Sharkskin ($\tau_w > 0.12$ MPa)")
ax1.loglog(mdot_grid_kgh, tau_w_it_MPa, "-", color=COLORS["cobalt"], lw=1.8, label="Carreau local-PL iteration")
ax1.loglog(mdot_chk_kgh, tau_w_exact_MPa, "o", color=COLORS["crimson"], mfc="none", ms=4.8, label="Exact Carreau quadrature")
ax1.loglog(mdot_grid_kgh, tau_w_eta0_MPa, ":", color=COLORS["muted"], lw=1.4, label=r"Naive $\eta_0$ Newtonian")
ax1.set(
    xlabel=r"Mass throughput $\dot{m}$ ($\mathrm{kg\cdot h^{-1}}$)",
    ylabel=r"Wall shear stress $\tau_w$ (MPa)",
    xlim=(22.0, 5500.0),
    ylim=(0.02, 2.5),
)
ax1.legend(loc="upper left", fontsize=6.9)
panel_label(ax1, "(a)", x=0.96, y=0.14, ha="right")

# Panel (b): Tanner extrudate die-swell ratio vs wall shear rate
ax2.semilogx(rates_swell, swell_lptt, "-", color=COLORS["crimson"], lw=1.8, label=r"3-mode linear PTT ($\epsilon = 0.15$)")
ax2.semilogx(rates_swell, swell_gies, "--", color=COLORS["indigo"], lw=1.8, label=r"3-mode Giesekus ($\alpha = 0.25$)")
ax2.axhline(1.13, color=COLORS["muted"], ls=":", lw=1.1, label="Newtonian creeping offset (1.13)")
ax2.set(
    xlabel=r"Die wall shear rate $\dot{\gamma}_w$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Extrudate swell ratio $D_{\mathrm{ext}} / D_{\mathrm{die}}$ (-)",
    xlim=(0.05, 300.0),
    ylim=(1.08, 1.95),
)
ax2.legend(loc="upper left", fontsize=7.1)
panel_label(ax2, "(b)", x=0.05, y=0.62)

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

- **Panel (a):** Because $\tau_w = \Delta P\ H / (2 L_{\mathrm{die}}) = 10^{-2}\ \Delta P$ in this $1\ \mathrm{mm} \times 50\ \mathrm{mm}$ land geometry, $\tau_w = 0.10\ \mathrm{MPa}$ equals $100\ \mathrm{bar}$ of die head pressure. The converged local-power-law curve [solid cobalt, slope $n = 0.30$] matches exact cross-gap Carreau quadrature (open crimson circles) within $0.5\%$ across two decades of throughput, expanding the sharkskin-free operating ceiling [$\tau_{w,\mathrm{crit}} = 0.12\ \mathrm{MPa}$, or $120\ \mathrm{bar}$] up to $\sim 3350\ \mathrm{kg\cdot h^{-1}}$. By contrast, the dotted zero-shear Newtonian line crosses $0.12\ \mathrm{MPa}$ below $20\ \mathrm{kg\cdot h^{-1}}$ and overestimates pressure at $100\ \mathrm{kg\cdot h^{-1}}$ [$41.9\ \mathrm{bar}$] by $15.9\times$.
- **Panel (b):** As $\dot\gamma_w \to 0$, $N_{1,w} / \tau_w \propto \dot\gamma_w \to 0$ and both viscoelastic models converge onto the Nickell-Tanner-Caswell creeping Newtonian swell ratio $1.13$. Above $\dot\gamma_w \sim 0.5\ \mathrm{s^{-1}}$ [where the longest mode $\tau_3 = 2.0\ \mathrm{s}$ enters $Wi > 1$], recoverable normal stresses rise rapidly, driving swell to $1.78$ [linear PTT, $\epsilon = 0.15$] and $1.82$ [Giesekus, $\alpha = 0.25$] at $300\ \mathrm{s^{-1}}$.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Coupling Constitutive Nonlinearities to Equipment Geometry

Notice how each non-Newtonian property changes equipment scaling laws rather than merely shifting prefactors:
- Shear thinning changes laminar mixer power from $P \propto N^2$ to $P \propto N^{n+1}$ and die gap sensitivity from $\Delta P \propto H^{-3}$ to $\Delta P \propto H^{-(2n+1)}$.
- Yield stress introduces a stagnant spatial boundary $D_c = [4P / (\pi^2 N \tau_y)]^{1/3}$ outside which mixing time is infinite regardless of how long the batch runs.
- Elastic normal stress $N_1$ decouples final extrudate dimensions from die lip dimensions even in steady isothermal flow.

<details>
<summary><b>Self-Check Question 1:</b> A plant engineer attempts to eliminate stagnant wall caverns in a yield-stress paste vessel [currently at $D_c / T = 0.70$] simply by doubling the batch mixing duration from 30 minutes to 60 minutes at the same impeller speed $N$. Will this homogenize the batch?</summary>

No. A yield-stress cavern boundary is a **static mechanical yield surface** where $\tau = \tau_y$, not a slow diffusive mixing front. Outside $D_c$, convective velocity is identically zero with $u = 0$, so running longer merely recirculates the same inner cavern volume while leaving the outer $1 - (D_c / T)^3$ fraction of the vessel unmixed. Eliminating the dead zone requires raising shaft torque $M = P / (2\pi N)$ above $(\pi / 8)\tau_y T^3$ [via higher $N$ or a larger close-clearance impeller] or lowering $\tau_y$ thermally/chemically.
</details>

<details>
<summary><b>Self-Check Question 2:</b> When a polyolefin sheet line encounters sharkskin surface roughness at $\tau_w = 0.14\ \mathrm{MPa}$, why do processors add trace fluoropolymer polymer-processing aids (PPAs) to the resin or raise die-lip temperature rather than increasing screw back-pressure?</summary>

Sharkskin originates from tensile stress concentration as the no-slip melt boundary layer accelerates abruptly upon detaching from the die exit lip. Fluoropolymer PPAs coat the metal die wall and promote controlled **wall slip**, lowering $\tau_w$ below $\tau_{w,\mathrm{crit}} \approx 0.12\ \mathrm{MPa}$ at unchanged mass throughput $\dot{m}$; raising die-lip temperature likewise lowers local melt viscosity and $\tau_w$. Increasing throughput or pressure restriction would only raise $\tau_w$ further into gross melt fracture.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Metzner-Otto Shaft-Power Scaling Exponent:** For the Carreau xanthan dispersion [$\eta_0 = 35.0\ \mathrm{Pa\cdot s}$, $\eta_{\infty} = 0.002\ \mathrm{Pa\cdot s}$, $\lambda = 12.0\ \mathrm{s}$, $n = 0.25$] in the $D = 0.10\ \mathrm{m}$, $k_s = 11.0$, $K_p = 70.0$ turbine mixer, compute shaft power $P$ and torque $M$ between $N_1 = 0.5\ \mathrm{rev\cdot s^{-1}}$ and $N_2 = 2.0\ \mathrm{rev\cdot s^{-1}}$. Verify that the empirical log-chord exponent $\ln(P_2 / P_1) / \ln(N_2 / N_1)$ matches $n_{\mathrm{eff}} + 1$ [where $n_{\mathrm{eff}}$ is the effective power-law index over $[k_s N_1, k_s N_2]$] and cross-check against `flows.mixing_power_laminar`.
2. **[Diagnose] Sheet-Die Lip Opening and Sharkskin Clearance:** Using the iterative Carreau slit-die solver [`melt = (3000.0, 0.0, 0.30, 0.30)`, $W = 1.0\ \mathrm{m}$, $L_{\mathrm{die}} = 50\ \mathrm{mm}$, $\rho_m = 750\ \mathrm{kg\cdot m^{-3}}$], compare doubling the die gap from $H_1 = 1.0\ \mathrm{mm}$ to $H_2 = 2.0\ \mathrm{mm}$ at fixed throughput $\dot{m} = 100\ \mathrm{kg\cdot h^{-1}}$ against high-rate power-law scaling $2^{2n + 1}$ and Newtonian scaling $2^3 = 8$. Then diagnose thin-gauge extrusion at commercial rate $\dot{m} = 1000\ \mathrm{kg\cdot h^{-1}}$, checking whether a $H = 0.50\ \mathrm{mm}$ die lip triggers sharkskin where $\tau_w > \tau_{w,\mathrm{crit}} = 0.12\ \mathrm{MPa}$ and whether opening the lip to $H = 1.0\ \mathrm{mm}$ clears the instability threshold.
3. **[Extend — Implement It Yourself] Exact Tanner Swell Inversion and Die/Swell Design Chart:** Implement Tanner's Eq. (16.6) (`inelastic_offset = 0.13`) from scratch, solve analytically and numerically for the exact normal-stress ratio $N_{1,w} / \tau_w$ at which an extrudate swells by $50\%$ [that is, $D_{\mathrm{ext}} / D_{\mathrm{die}} = 1.50$], verify against `flows.tanner_swell`, and build a two-panel engineering figure showing (a) Carreau vs. Newtonian die pressure drop across gap $H \in [0.8,\ 3.0]\ \mathrm{mm}$ and (b) Tanner swell ratio across $N_{1,w} / \tau_w \in [0,\ 10]$.
"""
    ),
]
