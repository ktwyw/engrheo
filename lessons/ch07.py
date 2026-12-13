"""Chapter 07: Linear Viscoelasticity — Creep-Recovery Design and Interconversion."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(7)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Sheeted wheat dough springs back partially upon exiting forming rolls yet continues spreading slowly on a proofing belt; a bolted fluoropolymer flange gasket relaxes its sealing stress over months at constant compression; an extruded polymer profile swells upon leaving a die lip in proportion to its recoverable compliance. All three phenomena reflect **viscoelasticity**—the simultaneous storage of elastic energy and dissipation of viscous energy over material-specific relaxation times.

At sufficiently small strains or stresses, response amplitudes scale linearly with excitation and obey **Boltzmann time-translation superposition**. In this **linear viscoelastic (LVE)** regime, a single hereditary material function—either the stress-relaxation modulus $G(t)$ measured under step strain or the creep compliance $J(t)$ measured under step stress—uniquely determines the mechanical response to any transient loading history. Mastering two practical pillars is essential in industrial rheometry: designing **creep-recovery protocols** that cleanly separate delayed elasticity from permanent viscous flow, and numerically **interconverting** $G(t)$ into $J(t)$ across many decades of time without falling prey to the naive reciprocal fallacy $J(t) \ne 1/G(t)$.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Formulate Boltzmann hereditary integrals, distinguish viscoelastic liquids with $G_e = 0$ from cross-linked viscoelastic solids with $G_e > 0$, explain why creep without recovery cannot separate delayed Kelvin-Voigt elasticity from terminal viscosity $\eta_1$, and state the exact Volterra convolution relation linking $G(t)$ and $J(t)$.
- **Algorithmic & Practical:** Implement Hopkins-Hamming Volterra product integration in NumPy to compute $J(t)$ from $G(t)$ across multi-decade logarithmic grids, and fit step-stress creep-recovery histories via Boltzmann superposition.
- **Verification:** Verify numerical $G(t) \to J(t)$ interconversion to $<10^{-5}$ relative error against exact closed-form Maxwell liquid and Zener Standard Linear Solid solutions, verify the universal thermodynamic bound $J(t) G(t) \le 1$, and demonstrate parameter-uncertainty collapse when recovery data are included on `dough_creep_recovery.csv`.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Boltzmann Hereditary Superposition and Prony Spectra

For an isotropic causal material in the linear viscoelastic regime, increments of shear strain $d\gamma(t') = \dot\gamma(t') dt'$ or shear stress $d\tau(t') = \dot\tau(t') dt'$ superpose independently according to the **Boltzmann hereditary integrals** (Ferry 1980, Ch. 1; Tschoegl 1989, Ch. 3):

$$\tau(t) = \int_{-\infty}^{t} G(t - t') \dot\gamma(t') dt', \qquad \gamma(t) = \int_{-\infty}^{t} J(t - t') \dot\tau(t') dt' \tag{7.1}$$

Thermodynamic passivity requires a non-negative discrete **generalized Maxwell (Prony) relaxation spectrum** with mode strengths $g_i \ge 0$, relaxation times $\tau_i > 0$, and equilibrium modulus $G_e \ge 0$:

$$G(t) = G_e + \sum_{i=1}^{M} g_i \exp\left(-\frac{t}{\tau_i}\right), \qquad \eta_0 = \sum_{i=1}^{M} g_i \tau_i, \qquad J_e^0 = \frac{\sum_{i=1}^{M} g_i \tau_i^2}{\left(\sum_{i=1}^{M} g_i \tau_i\right)^2} \tag{7.2}$$

Here $\eta_0$ is the zero-shear viscosity and $J_e^0$ is the steady-state recoverable shear compliance for viscoelastic liquids where $G_e = 0$, governing long-time creep $J(t) \sim J_e^0 + t / \eta_0$ as $t \gg \tau_{\max}$. Conversely, a cross-linked network with $G_e > 0$ is a viscoelastic solid whose compliance saturates at $J(\infty) = 1 / G_e$.

For the three-parameter **Zener Standard Linear Solid (SLS)**—an equilibrium spring $G_e$ in parallel with one Maxwell arm of modulus $G_1$ and relaxation time $\tau_1$—both relaxation and creep admit exact analytical forms:

$$G_{\mathrm{SLS}}(t) = G_e + G_1 \exp\left(-\frac{t}{\tau_1}\right), \qquad J_{\mathrm{SLS}}(t) = \frac{1}{G_e} - \frac{G_1}{G_e(G_e + G_1)}\exp\left(-\frac{t}{\tau_c}\right), \qquad \tau_c = \tau_1 \frac{G_e + G_1}{G_e} \tag{7.3}$$

Notice that the creep **retardation time** $\tau_c$ strictly exceeds the stress **relaxation time** $\tau_1$ because recoil under zero stress must push the dashpot using the weaker equilibrium spring $G_e$ alone.

### 2.2 Industrial Creep-Recovery Protocol Design & the Burgers Liquid

The simplest model capturing instantaneous elasticity, delayed viscoelastic recoil, and irreversible viscous flow simultaneously is the four-parameter **Burgers liquid**, consisting of a Maxwell arm with parameters $G_1, \eta_1$ connected in series with a Kelvin-Voigt arm with parameters $G_2, \eta_2$ and retardation time $\tau_2 = \eta_2 / G_2$. Under a step stress $\tau_0$ applied at $t = 0$ and removed at $t = t_1$—equivalent by Boltzmann superposition to adding $-\tau_0$ at $t = t_1$—the creep compliance and strain trajectory are:

$$J(t) = \frac{1}{G_1} + \frac{t}{\eta_1} + \frac{1}{G_2}\left[1 - \exp\left(-\frac{t}{\tau_2}\right)\right], \qquad \gamma(t) = \tau_0 J(t) - \tau_0 H(t - t_1) J(t - t_1) \tag{7.4}$$

where $H(\cdot)$ is the Heaviside unit step. Why does fitting the **creep phase alone** over $0 \le t \le t_1$ suffer severe parameter ill-conditioning when $t_1$ is only a few multiples of $\tau_2$? Expanding the delayed Kelvin-Voigt term for $t / \tau_2 \lesssim 1$ gives $[1 - \exp(-t/\tau_2)] / G_2 \approx t/\eta_2 - t^2/(2 \eta_2 \tau_2) + \cdots$, whose linear slope $1/\eta_2$ adds directly to the steady viscous slope $1/\eta_1$. During the **recovery phase** at $t > t_1$, however, the viscous term freezes permanently at $\gamma_{\infty} = \tau_0 t_1 / \eta_1$ while the delayed elastic strain decays exponentially as $(\tau_0 / G_2)[1 - \exp(-t_1/\tau_2)]\exp[-(t - t_1)/\tau_2]$, cleanly decoupling $\eta_1$ from $G_2$ and $\eta_2$.

### 2.3 Volterra Convolution Identity Linking $G(t)$ and $J(t)$

Applying Laplace transforms $\tilde f(s) = \int_0^{\infty} e^{-s t} f(t) dt$ to Eq. (7.1) gives $\tilde\tau(s) = s \tilde G(s) \tilde\gamma(s)$ and $\tilde\gamma(s) = s \tilde J(s) \tilde\tau(s)$, whence $s^2 \tilde G(s) \tilde J(s) = 1$. Inverting back to the time domain yields the exact **Volterra integral equation** and universal passivity inequality (Ferry 1980, Ch. 3):

$$\int_0^t G(t - u) J(u) du = t \iff J(0) G(t) + \int_0^t G(t - u) J'(u) du = 1, \qquad J(t) G(t) \le 1 \tag{7.5}$$

Equality $J(t) G(t) = 1$ holds instantaneously at $t = 0^+$, and asymptotically as $t \to \infty$ for purely elastic solids, whereas any active relaxation dispersion depresses $J(t) G(t)$ strictly below unity.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $G(t), G_e, g_i$ | Shear relaxation modulus, equilibrium modulus, and Prony mode strengths | $\mathrm{Pa}$ |
| $J(t), J_e^0$ | Shear creep compliance and steady-state recoverable compliance | $\mathrm{Pa^{-1}}$ |
| $\tau_i, \tau_c, \tau_2$ | Prony relaxation times and SLS or Kelvin-Voigt retardation times | $\mathrm{s}$ |
| $\eta_0, \eta_1, \eta_2$ | Zero-shear, terminal Maxwell, and Kelvin-Voigt dashpot viscosities | $\mathrm{Pa\cdot s}$ |
| $G_1, G_2$ | Instantaneous glassy/Maxwell and delayed Kelvin-Voigt shear moduli | $\mathrm{Pa}$ |
| $\tau_0, t_1$ | Applied creep shear stress and unloading time | $\mathrm{Pa},\ \mathrm{s}$ |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

To solve Eq. (7.5) for $J(t_k)$ on a strictly increasing time grid $0 = t_0 < t_1 < \dots < t_N$ spanning nine or more logarithmic decades, naive trapezoidal evaluation of $G(t_k - t_j)$ fails catastrophically whenever fast Prony modes satisfy $\tau_i \ll t_k - t_{k-1}$. Following **Hopkins & Hamming (1957)**, we hold the slowly varying compliance slope $J'(u) \approx (J_j - J_{j-1})/(t_j - t_{j-1})$ piecewise constant on each cell $[t_{j-1}, t_j]$ while integrating the rapidly decaying kernel $G(t_k - u)$ **analytically** via its cumulative integral $I(x) = \int_0^x G(u) du$:

$$G_{\mathrm{avg},k,j} = \frac{I(t_k - t_{j-1}) - I(t_k - t_j)}{t_j - t_{j-1}}, \qquad J_k = J_{k-1} + \frac{1 - J_0 G(t_k) - \sum_{j=1}^{k-1} G_{\mathrm{avg},k,j}(J_j - J_{j-1})}{G_{\mathrm{avg},k,k}} \tag{7.6}$$

with initial value $J_0 = 1 / G(0)$. Because $G_{\mathrm{avg},k,k} = I(t_k - t_{k-1}) / (t_k - t_{k-1}) > 0$ is strictly positive for any passive modulus $G(u) \ge 0$ with $G(0) > 0$, the lower-triangular forward march in Eq. (7.6) is unconditionally positive and second-order accurate without requiring tiny uniform time steps.

> **Numerical & Experimental Watch-Outs:**
> - **The naive reciprocal fallacy:** Replacing $J(t)$ by $1/G(t)$ can overpredict compliance by factors of two or more in transition zones and diverges entirely in the terminal liquid zone where $G(t)$ decays exponentially while $J(t)$ grows linearly as $t/\eta_0$.
> - **Kernel quadrature on logarithmic time grids:** Always compute kernel cell averages $G_{\mathrm{avg},k,j}$ from an analytical or finely resolved cumulative integral $I(x) = \int_0^x G(u) du$ (`ve.creep_from_spectrum` uses the exact Prony integral; `ve.creep_from_relaxation` pre-tabulates $I(x)$ across two extra decades below $\Delta t_{\min}$ step size).
> - **Short-time creep ringing:** In stress-controlled CMT rheometers, coupling between spindle moment of inertia $I$ and sample elasticity produces damped free oscillations during the first $0.05$ to $0.5\ \mathrm{s}$ after a step stress; exclude inertial ringing windows or model the coupled rotor equation rather than fitting passive Prony modes to oscillations.
"""
    ),
    setup_cell(["from scipy import optimize", "from engrheo import datasets", "from engrheo import viscoelastic as ve"]),
    code(
        r"""# Inside the Algorithm (Tier 1 Verification): Hopkins-Hamming Volterra interconversion vs. exact Maxwell & Zener SLS
def creep_volterra_scratch(G_fn, I_fn, t: np.ndarray) -> np.ndarray:
    # Product-integration Volterra solver Eq. (7.6) given G(t) and I(x) = integral_0^x G(u) du
    J = np.empty_like(t, dtype=float)
    J[0] = 1.0 / float(G_fn(0.0))
    for k in range(1, t.size):
        a, b = t[:k], t[1 : k + 1]
        G_avg = (I_fn(t[k] - a) - I_fn(t[k] - b)) / (b - a)
        history_sum = J[0] * float(G_fn(t[k])) + float(np.sum(G_avg[:-1] * np.diff(J[:k])))
        J[k] = J[k - 1] + (1.0 - history_sum) / G_avg[-1]
    return J


t_ver = np.linspace(0.0, 10.0, 1001)

# Benchmark 1: Maxwell liquid (G = 1000 Pa, eta = 1500 Pa s -> tau = 1.5 s)
mx_mod = ve.maxwell(G=1000.0, eta=1500.0)
I_mx = lambda x: 1000.0 * 1.5 * (1.0 - np.exp(-np.asarray(x, float) / 1.5))
J_mx_exact = mx_mod["creep"](t_ver)
J_mx_scratch = creep_volterra_scratch(mx_mod["relaxation"], I_mx, t_ver)
J_mx_lib = ve.creep_from_spectrum([1000.0], [1.5], t_ver, Ge=0.0)

# Benchmark 2: Zener Standard Linear Solid (Ge = 300 Pa, G1 = 700 Pa, tau1 = 1.0 s -> tau_c = 10/3 s)
sls_mod = ve.standard_linear_solid(Ge=300.0, G1=700.0, tau1=1.0)
I_sls = lambda x: 300.0 * np.asarray(x, float) + 700.0 * 1.0 * (1.0 - np.exp(-np.asarray(x, float) / 1.0))
J_sls_exact = sls_mod["creep"](t_ver)
J_sls_scratch = creep_volterra_scratch(sls_mod["relaxation"], I_sls, t_ver)
J_sls_lib = ve.creep_from_spectrum([700.0], [1.0], t_ver, Ge=300.0)

rel_l2_mx = float(np.linalg.norm(J_mx_scratch - J_mx_exact) / np.linalg.norm(J_mx_exact))
rel_l2_sls = float(np.linalg.norm(J_sls_scratch - J_sls_exact) / np.linalg.norm(J_sls_exact))
rel_inf_sls = float(np.max(np.abs(J_sls_scratch - J_sls_exact)) / np.max(J_sls_exact))

print(f"Maxwell liquid full-domain relative L2 error:    {rel_l2_mx:.3e}")
print(f"Zener SLS full-domain relative L2 / Linf errors: {rel_l2_sls:.3e} / {rel_inf_sls:.3e}")

assert np.allclose(J_mx_scratch, J_mx_lib, rtol=1e-13, atol=1e-15)
assert np.allclose(J_sls_scratch, J_sls_lib, rtol=1e-13, atol=1e-15)
assert rel_l2_mx < 1.0e-12
assert rel_l2_sls < 5.0e-6 and rel_inf_sls < 1.0e-5
"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Tier 1 Verification: Canonical Mechanical Models & Multi-Decade Polystyrene Interconversion

Figure 7.1 verifies Volterra interconversion across two distinct physical settings: Panel (a) compares numerical `ve.creep_from_relaxation` outputs against exact closed-form Maxwell liquid and Zener SLS creep laws alongside a Kelvin-Voigt solid baseline, while Panel (b) converts the 7-mode polystyrene melt relaxation spectrum of Chapter 05 into creep compliance across nine decades of time from $10^{-6}$ to $10^3\ \mathrm{s}$, verifying convergence to $J_e^0 + t/\eta_0$ and strict adherence to $J(t) G(t) \le 1$.
"""
    ),
    code(
        r"""t_lin = np.linspace(0.0, 8.0, 241)
t_markers = np.linspace(0.0, 8.0, 13)
kv_mod = ve.kelvin_voigt(G=300.0, eta=1000.0)

J_mx_num = ve.creep_from_relaxation(mx_mod["relaxation"], t_lin)
J_sls_num = ve.creep_from_relaxation(sls_mod["relaxation"], t_lin)

# 7-mode polystyrene melt Prony spectrum at 170 C
g_ps = np.array([2.70e6, 1.08e6, 6.30e5, 5.40e5, 4.95e5, 3.60e5, 1.35e5])
tau_ps = np.array([1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 5.0, 20.0])
G_ps_fn = lambda s: ve.relaxation_modulus(g_ps, tau_ps, s)

t_ps = np.r_[0.0, np.logspace(-6, 3, 1600)]
J_ps = ve.creep_from_spectrum(g_ps, tau_ps, t_ps)
eta0_ps = ve.zero_shear_viscosity(g_ps, tau_ps)
Je0_ps = ve.steady_state_compliance(g_ps, tau_ps)
product_JG = J_ps * G_ps_fn(t_ps)

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

ax1.plot(t_lin, mx_mod["creep"](t_lin) * 1e3, "-", color=COLORS["crimson"], label="Maxwell exact (liquid)")
ax1.plot(t_markers, J_mx_num[::20] * 1e3, "o", mfc="none", mec=COLORS["crimson"], ms=4.5, label="Maxwell Volterra")
ax1.plot(t_lin, sls_mod["creep"](t_lin) * 1e3, "-", color=COLORS["cobalt"], label="Zener SLS exact (solid)")
ax1.plot(t_markers, J_sls_num[::20] * 1e3, "s", mfc="none", mec=COLORS["cobalt"], ms=4.5, label="Zener SLS Volterra")
ax1.plot(t_lin, kv_mod["creep"](t_lin) * 1e3, "--", color=COLORS["cerulean"], label="Kelvin-Voigt exact")
ax1.set(xlabel="Time $t$ (s)", ylabel=r"Creep compliance $J(t)$ ($\mathrm{kPa^{-1}}$)")
ax1.legend(loc="upper left", fontsize=7.3)
panel_label(ax1, "(a)", x=0.88, y=0.22)

ax2.loglog(t_ps[1:], J_ps[1:], "-", color=COLORS["cobalt"], lw=1.8, label=r"Volterra $J(t)$ from $G(t)$")
ax2.loglog(t_ps[1:], Je0_ps + t_ps[1:] / eta0_ps, "--", color=COLORS["crimson"], lw=1.4, label=r"terminal $J_e^0 + t/\eta_0$")
ax2.loglog(t_ps[1:], 1.0 / G_ps_fn(t_ps[1:]), ":", color=COLORS["muted"], lw=1.3, label=r"naive reciprocal $1/G(t)$")
ax2.set(xlabel="Time $t$ (s)", ylabel=r"Creep compliance $J(t)$ ($\mathrm{Pa^{-1}}$)", ylim=(1e-7, 2e-1))
ax2.legend(loc="upper left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.88, y=0.22)

show_figure(fig, "ch07_models_interconversion")

long_rel_err = abs(J_ps[-1] - (Je0_ps + t_ps[-1] / eta0_ps)) / J_ps[-1]
print(f"Polystyrene melt moments: eta0 = {eta0_ps:.4e} Pa s, Je0 = {Je0_ps:.4e} 1/Pa")
print(f"Min / max of J(t)*G(t) across 0..10^3 s: {product_JG.min():.4e} / {product_JG.max():.6f}")
print(f"Long-time asymptote relative discrepancy at t = 1000 s: {long_rel_err:.3e}")

assert np.all(product_JG <= 1.0 + 1.0e-10)
assert np.min(product_JG) < 0.65
assert long_rel_err < 1.0e-4
"""
    ),
    md(
        r"""
### 4.2 Case Study: Wheat Bread Dough Creep-Recovery Design (Tier 2 — Synthetic Teaching Dataset)

We next examine `dough_creep_recovery.csv`, a **Tier 2 synthetic teaching dataset** modeling wheat bread dough at $25\ ^{\circ}\mathrm{C}$ subjected to $\tau_0 = 50.0\ \mathrm{Pa}$ for $t_1 = 120\ \mathrm{s}$ followed by zero-stress recovery to $300\ \mathrm{s}$, with additive strain noise $\sigma_{\varepsilon} = 10^{-4}$ and ground-truth Burgers parameters $G_1 = 5000\ \mathrm{Pa}$, $\eta_1 = 1.0\times 10^6\ \mathrm{Pa\cdot s}$, $G_2 = 2000\ \mathrm{Pa}$, $\eta_2 = 5.0\times 10^4\ \mathrm{Pa\cdot s}$, and retardation time $\tau_2 = \eta_2 / G_2 = 25.0\ \mathrm{s}$. We contrast parameter identifiability when fitting only the $120\ \mathrm{s}$ creep curve against fitting the complete $300\ \mathrm{s}$ creep-recovery history via Eq. (7.4).
"""
    ),
    code(
        r"""dough_df = pd.read_csv(datasets.path("dough_creep_recovery.csv"), comment="#")
t_dough = dough_df["time_s"].to_numpy()
strain_dough = dough_df["strain"].to_numpy()
tau0_dough, t_unload = 50.0, 120.0
short_creep_mask = t_dough <= 40.0  # rapid 40 s QC creep window (1.6 * tau_2)
creep_only_mask = t_dough <= t_unload
burgers_names = ("G1", "eta1", "G2", "eta2")
burgers_true = np.array([5000.0, 1.0e6, 2000.0, 5.0e4])


def burgers_history(t_arr: np.ndarray, G1: float, eta1: float, G2: float, eta2: float) -> np.ndarray:
    J_eval = lambda s: np.where(s >= 0.0, ve.burgers_creep(np.maximum(s, 0.0), G1, eta1, G2, eta2), 0.0)
    return tau0_dough * (J_eval(t_arr) - np.where(t_arr > t_unload, J_eval(t_arr - t_unload), 0.0))


p_short, cov_short = optimize.curve_fit(
    lambda s, G1, eta1, G2, eta2: tau0_dough * ve.burgers_creep(s, G1, eta1, G2, eta2),
    t_dough[short_creep_mask],
    strain_dough[short_creep_mask],
    p0=[4.0e3, 5.0e5, 1.5e3, 2.0e4],
    bounds=(1.0, np.inf),
)
rel_sd_short = np.sqrt(np.diag(cov_short)) / p_short

p_creep_only, cov_creep = optimize.curve_fit(
    lambda s, G1, eta1, G2, eta2: tau0_dough * ve.burgers_creep(s, G1, eta1, G2, eta2),
    t_dough[creep_only_mask],
    strain_dough[creep_only_mask],
    p0=[4.0e3, 5.0e5, 1.5e3, 2.0e4],
    bounds=(1.0, np.inf),
)
rel_sd_creep = np.sqrt(np.diag(cov_creep)) / p_creep_only

p_joint, cov_joint = optimize.curve_fit(
    burgers_history,
    t_dough,
    strain_dough,
    p0=[4.0e3, 5.0e5, 1.5e3, 2.0e4],
    bounds=(1.0, np.inf),
)
rel_sd_joint = np.sqrt(np.diag(cov_joint)) / p_joint

for label, pv, rsd in (
    ("Short 40 s creep-only (1.6 * tau_2)", p_short, rel_sd_short),
    ("Full 120 s creep-only (4.8 * tau_2)", p_creep_only, rel_sd_creep),
    ("Joint creep + recovery (0..300 s)", p_joint, rel_sd_joint),
):
    items = ", ".join(f"{nm}={val:.4g} (+/-{100*sd:.2f}%)" for nm, val, sd in zip(burgers_names, pv, rsd))
    print(f"{label}:\n  {items}")

perm_pred_short = tau0_dough * t_unload / p_short[1]
perm_pred_joint = tau0_dough * t_unload / p_joint[1]
perm_true = tau0_dough * t_unload / burgers_true[1]
print(f"Permanent viscous strain: true = {perm_true:.5f}, 40 s creep fit = {perm_pred_short:.5f}, joint fit = {perm_pred_joint:.5f}")

# Mechanism decomposition using calibrated joint Burgers parameters
G1_f, eta1_f, G2_f, eta2_f = (float(x) for x in p_joint)
tau2_f = eta2_f / G2_f
gamma_inst = np.where(t_dough <= t_unload, tau0_dough / G1_f, 0.0)
gamma_visc = tau0_dough * np.minimum(t_dough, t_unload) / eta1_f
kv_fn = lambda s: (tau0_dough / G2_f) * (1.0 - np.exp(-np.maximum(s, 0.0) / tau2_f))
gamma_delayed = kv_fn(t_dough) - np.where(t_dough > t_unload, kv_fn(t_dough - t_unload), 0.0)

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

sub_d = np.arange(0, t_dough.size, 5)
ax1.axvline(t_unload, color=COLORS["muted"], ls=":", lw=1.0)
ax1.plot(t_dough[sub_d], strain_dough[sub_d], "o", ms=3.8, mfc="none", mec=COLORS["ink"], label="synthetic observations")
ax1.plot(t_dough, burgers_history(t_dough, *p_short), "--", color=COLORS["crimson"], lw=1.5, label="40 s creep-only fit")
ax1.plot(t_dough, burgers_history(t_dough, *p_joint), "-", color=COLORS["cobalt"], lw=1.7, label="joint creep-recovery")
ax1.set(xlabel="Time $t$ (s)", ylabel=r"Shear strain $\gamma(t)$ (-)", ylim=(0.004, 0.046))
ax1.legend(loc="upper right", fontsize=7.3)
panel_label(ax1, "(a)")

ax2.axvline(t_unload, color=COLORS["muted"], ls=":", lw=1.0)
ax2.plot(t_dough, gamma_inst + gamma_delayed + gamma_visc, "-", color=COLORS["ink"], lw=1.5, label="total Burgers strain")
ax2.plot(t_dough, gamma_delayed, "-", color=COLORS["cobalt"], lw=1.5, label="delayed Kelvin-Voigt")
ax2.plot(t_dough, gamma_inst, "--", color=COLORS["cerulean"], lw=1.3, label="instantaneous elastic")
ax2.plot(t_dough, gamma_visc, "-.", color=COLORS["crimson"], lw=1.5, label="irreversible viscous")
ax2.set(xlabel="Time $t$ (s)", ylabel="Strain contribution (-)", ylim=(-0.002, 0.045))
ax2.legend(loc="upper right", fontsize=7.3)
panel_label(ax2, "(b)")

show_figure(fig, "ch07_dough_creep_recovery")

assert np.max(rel_sd_short) > 0.50, "Short creep-only window must exhibit severe collinearity"
assert rel_sd_creep[1] > 12.0 * rel_sd_joint[1], "Recovery phase sharpens eta1 precision by >12x even over 120 s creep"
assert np.max(rel_sd_joint) < 0.01
assert np.allclose(p_joint, burgers_true, rtol=0.02)
assert abs(perm_pred_joint - perm_true) / perm_true < 0.01
assert np.allclose(gamma_inst + gamma_delayed + gamma_visc, burgers_history(t_dough, *p_joint), atol=1e-12)
"""
    ),
    md(
        r"""
### How to Read Figures 7.1 and 7.2
- **Figure 7.1(a)** verifies **Tier 1 numerical interconversion**: open markers computed by `ve.creep_from_relaxation` lie directly atop the exact analytical creep curves of the Maxwell liquid (unbounded linear drift) and Zener Standard Linear Solid (bounded saturation at $1/G_e$ equilibrium).
- **Figure 7.1(b)** converts the 7-mode polystyrene relaxation modulus $G(t)$ into $J(t)$ across nine decades: in the rubbery-to-terminal transition from $10^{-1}$ to $10^2\ \mathrm{s}$, true compliance $J(t)$ lies well below the dotted naive reciprocal $1/G(t)$ before merging smoothly onto the dashed terminal asymptote $J_e^0 + t/\eta_0$.
- **Figure 7.2(a)** proves why recovery must be recorded in industrial creep testing: the dashed crimson curve fitted exclusively to a rapid $40\ \mathrm{s}$ creep window spanning $1.6 \tau_2$ matches early creep visually yet misallocates delayed elasticity into viscous flow, overpredicting permanent strain at $300\ \mathrm{s}$ by nearly $50\%$, whereas the solid cobalt joint creep-recovery fit sharpens $\eta_1$ uncertainty below $0.2\%$, more than $15\times$ tighter even than a full $120\ \mathrm{s}$ creep-only fit.
- **Figure 7.2(b)** decomposes the calibrated Burgers trajectory into instantaneous recoil at $t = 120^+\ \mathrm{s}$, exponential delayed Kelvin-Voigt recovery over $\tau_2 \approx 25\ \mathrm{s}$, and permanent viscous pan-spread $\tau_0 t_1 / \eta_1 = 0.0060$.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

Consider the short-time and long-time limits of $J(t) G(t)$ in Eq. (7.5):
1. **Short-time glassy limit:** As $t \to 0^+$, every dashpot acts transiently rigid, so $J(0^+) G(0^+) = (1/G_0) G_0 = 1$.
2. **Long-time terminal limit:** As $t \to \infty$, for a cross-linked solid with $G_e > 0$ we have $G(\infty) = G_e$ and $J(\infty) = 1/G_e$, restoring $J(\infty) G(\infty) = 1$. For an uncrosslinked viscoelastic liquid with $G_e = 0$, $G(t)$ decays exponentially beyond $\tau_{\max}$ while $J(t) \sim t/\eta_0$ grows only algebraically, driving $J(t) G(t) \to 0$.

<details>
<summary><b>Self-Check Question 1:</b> Suppose a QC technician shortens the bread-dough creep phase from $120\ \mathrm{s}$ to $10\ \mathrm{s}$ where $\tau_2 = 25\ \mathrm{s}$, followed by $20\ \mathrm{s}$ of recovery, and attempts to estimate steady-state recoverable compliance $J_e^0$ directly from the recovered strain divided by $\tau_0$. Why will their $J_e^0$ reading be systematically low?</summary>

**Answer:** After only $t_1 = 10\ \mathrm{s} = 0.4 \tau_2$ of loading, the delayed Kelvin-Voigt unit has reached only $1 - e^{-0.4} \approx 33\%$ of its equilibrium delayed deformation $\tau_0 / G_2$, and after $20\ \mathrm{s} = 0.8 \tau_2$ of unloading only $1 - e^{-0.8} \approx 55\%$ of that partial deformation has recoiled. Direct readout of $J_e^0 = 1/G_1 + 1/G_2$ without fitting the full transient Boltzmann model requires both $t_1 \gg \tau_{\max}$ and $t - t_1 \gg \tau_{\max}$ (typically at least $4$ to $5$ retardation times per stage).
</details>

<details>
<summary><b>Self-Check Question 2:</b> In a Zener Standard Linear Solid with $G_e = 200\ \mathrm{Pa}$, $G_1 = 1800\ \mathrm{Pa}$, and relaxation time $\tau_1 = 1.0\ \mathrm{s}$, how long is the creep retardation time $\tau_c$, and why is creep much slower than stress relaxation?</summary>

**Answer:** From Eq. (7.3), $\tau_c = \tau_1 (G_e + G_1) / G_e = 1.0 \times (200 + 1800) / 200 = 10.0\ \mathrm{s}$—ten times longer than stress relaxation. Under fixed step strain, only the stiff Maxwell spring $G_1 = 1800\ \mathrm{Pa}$ drives the dashpot $\eta_1 = G_1 \tau_1$. Under fixed step stress, once the stiff spring $G_1$ has transferred load onto the soft parallel network spring $G_e = 200\ \mathrm{Pa}$, that much softer spring must slowly pull the same dashpot toward equilibrium strain $\tau_0 / G_e$.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Grid-Convergence Order of Hopkins-Hamming Volterra Interconversion:** On $t \in [0, 5.0]\ \mathrm{s}$ for the Zener Standard Linear Solid with $G_e = 300\ \mathrm{Pa}$, $G_1 = 700\ \mathrm{Pa}$, and $\tau_1 = 1.0\ \mathrm{s}$, run `ve.creep_from_spectrum([700.0], [1.0], t, Ge=300.0)` across uniform grids $N \in \{32, 64, 128, 256, 512\}$ intervals. Measure the full-domain relative $L_2$ and $L_{\infty}$ errors against exact $J_{\mathrm{SLS}}(t)$ in Eq. (7.3) and verify second-order $O(\Delta t^2)$ empirical convergence.
2. **[Diagnose] Creep-Duration Sensitivity & Permanent Pan-Spread Prediction:** Using the ground-truth Burgers bread-dough parameters $G_1 = 5000\ \mathrm{Pa}$, $\eta_1 = 10^6\ \mathrm{Pa\cdot s}$, $G_2 = 2000\ \mathrm{Pa}$, $\eta_2 = 5\times 10^4\ \mathrm{Pa\cdot s}$, $\tau_0 = 50\ \mathrm{Pa}$, and strain noise $\sigma_{\varepsilon} = 10^{-4}$, simulate synthetic tests across creep durations $t_1 \in \{15, 30, 60, 120, 240\}\ \mathrm{s}$ with and without a $180\ \mathrm{s}$ recovery phase. Quantify the relative parameter estimation error in $\eta_1$ as a function of $t_1 / \tau_2$.
3. **[Extend — Implement It Yourself] Multi-Step Boltzmann Stress Superposition & Stress Reversal:** Write a function `boltzmann_steps_exact(G_fn, step_times, step_deltas, t_eval)` evaluating $\tau(t) = \sum_m \Delta\gamma_m H(t - t_m) G(t - t_m)$ for a two-mode generalized Maxwell fluid with $g = [1200, 400]\ \mathrm{Pa}$ and $\tau = [0.4, 4.0]\ \mathrm{s}$ subjected to $\Delta\gamma = +0.08$ at $t = 0\ \mathrm{s}$, $+0.08$ at $t = 1.5\ \mathrm{s}$, and $-0.16$ (return to zero net strain) at $t = 3.0\ \mathrm{s}$. Verify agreement with finely sampled `ve.boltzmann_stress` and explain physically why shear stress becomes **negative** immediately after returning the sample to $\gamma = 0$ at $t = 3.0^+\ \mathrm{s}$.
"""
    ),
]
