"""Chapter 08: Oscillatory Rheology (SAOS) — LVE Limits, Gelation, and Cox-Merz."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(8)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Small-amplitude oscillatory shear (SAOS) is the primary nondestructive mechanical probe in industrial rheology. Whereas steady rotational shear fractures fragile emulsion networks and triggers edge fracture in entangled polymer melts at moderate shear rates, applying a tiny sinusoidal shear strain $\gamma(t) = \gamma_0 \sin(\omega t)$ inside the linear viscoelastic (LVE) domain interrogates microstructure without breaking it. Decomposing the resulting sinusoidal stress into an elastic storage modulus $G'(\omega)$ in phase with strain and a viscous loss modulus $G''(\omega)$ in phase with strain rate enables four routine engineering workflows:
1. **Amplitude sweeps** at fixed $\omega$ to establish the safe LVE ceiling $\gamma_{\mathrm{LVE}}$ and the oscillatory yield/flow crossover $G' = G''$ in formulated creams, inks, and gels;
2. **Frequency sweeps** inside the LVE window to read off polymer relaxation crossovers $(\omega_c, G_c)$ and terminal scaling;
3. **Multi-frequency time sweeps** to pinpoint the exact **Winter-Chambon percolation gel time** $t_{\mathrm{gel}}$, critical exponent $n$, and gel strength $S$ during resin curing or protein gelation; and
4. **Cox-Merz transformations** mapping $\lvert \eta^{\ast}(\omega)\rvert$ onto high-rate extruder steady viscosity $\eta(\dot\gamma)$.

### Learning Objectives
By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Derive harmonic SAOS waveform projections for $G'$, $G''$, $\lvert G^{\ast}\rvert$, $\lvert \eta^{\ast}\rvert$, and phase angle $\delta$, recognize combined-motor-transducer (CMT) rotor-inertia limits when raw phase angles exceed $\delta_{\mathrm{raw}} > 175^{\circ}$ at high $\omega$, formulate the Winter-Chambon power-law gel equations, and state when the empirical Cox-Merz rule holds or fails.
- **Algorithmic & Practical:** Implement trigger-phase-invariant and DC-drift-invariant linear least-squares waveform demodulation, plateau-averaged LVE limit detection, log-log crossover interpolation, and multi-frequency Winter-Chambon inversion.
- **Verification:** Recover exact $G'$, $G''$, and $\delta$ from noisy phase-shifted waveforms, verify $t_{\mathrm{gel}}, n, S$ recovery on `food_gel_time_sweep.csv` against `engrheo.oscillatory.winter_chambon`, and benchmark Cox-Merz ratios on `polymer_solution_cox_merz.csv`.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Harmonic Stress Decomposition, Complex Moduli, and Terminal Scaling

Imposing a sinusoidal shear strain $\gamma(t) = \gamma_0 \sin(\omega t)$ with strain rate $\dot\gamma(t) = \gamma_0 \omega \cos(\omega t)$ inside the LVE limit produces a steady-periodic stress at the same fundamental angular frequency $\omega$ shifted forward by phase angle $\delta \in [0, \pi/2]$ (Ferry 1980, Ch. 2; Mezger 2020, Ch. 8):

$$\tau(t) = \tau_0 \sin(\omega t + \delta) = \gamma_0 \left[G'(\omega)\sin(\omega t) + G''(\omega)\cos(\omega t)\right], \qquad \tan\delta(\omega) = \frac{G''(\omega)}{G'(\omega)} \tag{8.1}$$

A Hookean elastic solid responds purely in phase with strain where $\delta = 0^{\circ}$ and $G'' = 0$, whereas a Newtonian liquid responds purely in phase with strain rate where $\delta = 90^{\circ}$ and $G' = 0$. From $G'(\omega)$ and $G''(\omega)$, the **complex modulus magnitude** $\lvert G^{\ast}(\omega)\rvert$ and **complex viscosity magnitude** $\lvert \eta^{\ast}(\omega)\rvert$ follow as:

$$\lvert G^{\ast}(\omega)\rvert = \sqrt{G'(\omega)^2 + G''(\omega)^2} = \frac{\tau_0}{\gamma_0}, \qquad \lvert \eta^{\ast}(\omega)\rvert = \frac{\lvert G^{\ast}(\omega)\rvert}{\omega} = \sqrt{\eta'(\omega)^2 + \eta''(\omega)^2} \tag{8.2}$$

where $\eta' = G''/\omega$ and $\eta'' = G'/\omega$. For a viscoelastic liquid with discrete Prony modes $(g_i, \tau_i)$ and $G_e = 0$, evaluating the Fourier integral of Eq. (7.1) gives $G'(\omega) = \sum_i g_i (\omega\tau_i)^2 / [1 + (\omega\tau_i)^2]$ and $G''(\omega) = \sum_i g_i (\omega\tau_i) / [1 + (\omega\tau_i)^2]$. In the low-frequency **terminal zone** where $\omega \tau_{\max} \ll 1$, storage and loss moduli exhibit universal asymptotic slopes on log-log axes: $G'(\omega) \sim (\sum_i g_i \tau_i^2)\omega^2 = \eta_0^2 J_e^0 \omega^2 \propto \omega^2$ and $G''(\omega) \sim \eta_0 \omega \propto \omega^1$.

### 2.2 High-Frequency Instrument-Inertia Ceiling

In a single-head combined motor-transducer (CMT, stress-controlled) rheometer, the motor torque $M(t)$ accelerates the combined motor-plus-geometry moment of inertia $I$ in addition to shearing the fluid. With geometry conversion factor $k_g = F_{\gamma} / F_{\tau}$ in $\mathrm{m^{-3}}$ such as $2\pi R^3 / (3\alpha)$ for a cone and plate, Newton's second law for angular oscillation subtracts an inertial $\omega^2$ contribution directly from the apparent elastic modulus (Ewoldt, Johnston & Caretta 2015):

$$G_{\mathrm{uncorr}}'(\omega) = G_{\mathrm{sample}}'(\omega) - I k_g \omega^2, \qquad \tan\delta_{\mathrm{raw}}(\omega) = \frac{G_{\mathrm{sample}}''(\omega)}{G_{\mathrm{sample}}'(\omega) - I k_g \omega^2} \tag{8.3}$$

When testing low-viscosity liquids or soft gels at high $\omega$, $I k_g \omega^2$ overwhelms $G_{\mathrm{sample}}'$, driving the uncorrected raw phase angle $\delta_{\mathrm{raw}} \in (90^{\circ}, 180^{\circ})$ toward $180^{\circ}$. Even though instrument firmware subtracts a calibrated $I_{\mathrm{cal}} k_g \omega^2$, a $0.5\%$ residual calibration drift dominates once $\delta_{\mathrm{raw}} > 175^{\circ}$ (many SOPs flag $\delta_{\mathrm{raw}} > 170^{\circ}$ conservatively), producing spurious $\omega^2$ upturns or negative $G'$ dropouts that must be discarded prior to rheological modeling.

### 2.3 Winter-Chambon Critical Gelation Scaling

During chemical cross-linking or physical protein aggregation, a liquid sol transforms into an infinite sample-spanning network at a sharp percolation threshold $t = t_{\mathrm{gel}}$. **Winter & Chambon (1986)** established that precisely at $t = t_{\mathrm{gel}}$, cluster self-similarity produces a scale-free power-law relaxation modulus over long times:

$$G(t) = S t^{-n}, \qquad 0 < n < 1 \tag{8.4}$$

where $S$ in $\mathrm{Pa\cdot s^n}$ is the **critical gel strength** and $n$ is the **critical relaxation exponent**. Transforming Eq. (8.4) into the frequency domain yields exact power-law dynamic moduli and a **frequency-independent loss tangent**:

$$G'(\omega, t_{\mathrm{gel}}) = \Gamma(1 - n)\cos\left(\frac{n\pi}{2}\right) S \omega^n, \qquad G''(\omega, t_{\mathrm{gel}}) = \Gamma(1 - n)\sin\left(\frac{n\pi}{2}\right) S \omega^n, \qquad \tan\delta(\omega, t_{\mathrm{gel}}) = \tan\left(\frac{n\pi}{2}\right) \tag{8.5}$$

Equation (8.5) exposes a widespread industrial misconception: defining gel time by the single-frequency crossover $G'(t) = G''(t)$—where $\tan\delta = 1$—is exact **only** when $n = 0.5$. For soft fractal networks with $n > 0.5$ where $\tan\delta(t_{\mathrm{gel}}) > 1$, $G'$ remains below $G''$ at the true gel point and crosses $G''$ *later* at a frequency-dependent apparent time; for stiff networks with $n < 0.5$, $G'$ crosses $G''$ *before* percolation. Plotting $\tan\delta(t, \omega)$ across multiple frequencies identifies $t_{\mathrm{gel}}$, $n = (2/\pi)\delta(t_{\mathrm{gel}})$, and $S$ unambiguously.

### 2.4 The Empirical Cox-Merz Rule

For homogeneous entangled polymer melts and concentrated polymer solutions, **Cox & Merz (1958)** observed an empirical correspondence between linear oscillatory complex viscosity magnitude and nonlinear steady-shear viscosity evaluated at numerically equal frequency and shear rate:

$$\eta(\dot\gamma) \approx \left.\lvert \eta^{\ast}(\omega)\rvert\right|_{\omega = \dot\gamma} \tag{8.6}$$

Equation (8.6) allows engineers to estimate extruder shear viscosity across $10 \le \dot\gamma \le 500\ \mathrm{s^{-1}}$ from edge-fracture-free SAOS sweeps. Conversely, Cox-Merz fails systematically with $\lvert \eta^{\ast}(\omega)\rvert \gg \eta(\dot\gamma)$ in emulsions, colloidal gels, and yield-stress suspensions because finite steady shear ruptures the network that small-strain SAOS preserves intact.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $\gamma_0, \tau_0$ | Oscillatory shear-strain amplitude and shear-stress amplitude | $-,\ \mathrm{Pa}$ |
| $\omega$ | Angular excitation frequency $2\pi f$ | $\mathrm{rad/s}$ |
| $G', G'', \lvert G^{\ast}\rvert$ | Storage, loss, and complex shear modulus magnitude | $\mathrm{Pa}$ |
| $\lvert \eta^{\ast}\rvert$ | Complex dynamic viscosity magnitude $\lvert G^{\ast}\rvert / \omega$ | $\mathrm{Pa\cdot s}$ |
| $\delta, \delta_{\mathrm{raw}}$ | Sample viscoelastic phase angle and inertia-loaded raw CMT phase angle | $\mathrm{deg}$ or $\mathrm{rad}$ |
| $\gamma_{\mathrm{LVE}}$ | Upper strain-amplitude boundary of the linear viscoelastic plateau | $-$ |
| $t_{\mathrm{gel}}, n, S$ | Winter-Chambon gel point, critical exponent, and gel strength | $\mathrm{s}$ or $\mathrm{min},\ -,\ \mathrm{Pa\cdot s^n}$ |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

Raw rheometer time-series waveforms rarely begin at zero trigger phase $\phi_{\gamma} = 0$, often contain a nonzero transducer baseline offset $c_0$, and may not span an exact integer number of periods. Naive discrete correlation $\frac{2}{N}\sum_k \tau_k \sin(\omega t_k)$ fails whenever $\phi_{\gamma} \ne 0$ or fractional cycles are present. `engrheo.oscillatory.moduli_from_waveforms` instead projects **both** $\gamma(t)$ and $\tau(t)$ onto the three-column harmonic design matrix $\mathbf{X} = [\sin(\omega \mathbf{t}),\ \cos(\omega \mathbf{t}),\ \mathbf{1}]$ via linear least squares:

$$\gamma(t) \approx a_{\gamma}\sin(\omega t) + b_{\gamma}\cos(\omega t) + c_{\gamma}, \qquad \tau(t) \approx a_{\tau}\sin(\omega t) + b_{\tau}\cos(\omega t) + c_{\tau} \tag{8.7}$$

From the fitted amplitudes $\gamma_0 = \sqrt{a_{\gamma}^2 + b_{\gamma}^2}$ and $\tau_0 = \sqrt{a_{\tau}^2 + b_{\tau}^2}$ and wrapped phase lead $\delta = \operatorname{atan2}(b_{\tau}, a_{\tau}) - \operatorname{atan2}(b_{\gamma}, a_{\gamma})$—noting that $a\sin(\omega t) + b\cos(\omega t) = A\sin(\omega t + \phi)$ gives $\phi = \operatorname{atan2}(b, a)$, so $\tau(t)$ leads $\gamma(t)$ by $\delta = \phi_{\tau} - \phi_{\gamma}$—we obtain $G' = (\tau_0 / \gamma_0)\cos\delta$ and $G'' = (\tau_0 / \gamma_0)\sin\delta$ invariant to trigger phase, DC drift, and fractional cycles.

Similarly, `oscillatory.lve_limit` averages the lowest `n_plateau = 3` strain-amplitude points to establish a noise-resistant plateau modulus $G_0'$, then interpolates the $5\%$ drop threshold $0.95 G_0'$ linearly in $(\ln \gamma_0, \ln G')$ coordinates; and `oscillatory.winter_chambon` locates $t_{\mathrm{gel}}$ by minimizing the across-frequency standard deviation of $\ln \tan\delta(t, \omega_j)$ once a genuine pairwise crossing is verified, before extracting $n$ and $S$ via Eq. (8.5).

> **Numerical & Experimental Watch-Outs:**
> - **Trigger-phase & DC-offset corruption:** Never assume raw strain data equal $\gamma_0 \sin(\omega t)$ with zero phase offset; always demodulate both $\gamma(t)$ and $\tau(t)$ against $[\sin(\omega t), \cos(\omega t), 1]$ so trigger lag cancels in $\delta = \phi_{\tau} - \phi_{\gamma}$.
> - **Low-torque noise at tiny strain amplitudes:** At $\gamma_0 \le 10^{-4}$, torque often approaches the $0.05$ to $0.5\ \mathrm{\mu N\cdot m}$ transducer resolution floor. Anchoring an LVE drop criterion to index `0` alone lets a single noisy point shift $\gamma_{\mathrm{LVE}}$ wildly; average at least $3$ plateau points and run subsequent frequency sweeps at roughly $0.2$ to $0.5 \gamma_{\mathrm{LVE}}$.
> - **Raw phase-angle inertia gate:** Always export and inspect `PhaseAngleRaw` alongside sample $\delta$ on CMT instruments; discard high-frequency points where $\delta_{\mathrm{raw}} > 175^{\circ}$.
"""
    ),
    setup_cell(["from scipy import special", "from engrheo import datasets, oscillatory, tts"]),
    code(
        r"""# Inside the Algorithm: trigger-phase-invariant and DC-drift-invariant SAOS waveform demodulation
def moduli_from_waveforms_scratch(t: np.ndarray, strain: np.ndarray, stress: np.ndarray, omega: float) -> dict:
    # 3-column harmonic least-squares projection Eq. (8.7) invariant to trigger phase and DC offset
    X = np.column_stack([np.sin(omega * t), np.cos(omega * t), np.ones_like(t)])
    ce, _, _, _ = np.linalg.lstsq(X, strain, rcond=None)
    cs, _, _, _ = np.linalg.lstsq(X, stress, rcond=None)
    amp_e, phi_e = float(np.hypot(ce[0], ce[1])), float(np.arctan2(ce[1], ce[0]))
    amp_s, phi_s = float(np.hypot(cs[0], cs[1])), float(np.arctan2(cs[1], cs[0]))
    delta = float(np.angle(np.exp(1j * (phi_s - phi_e))))
    G_star = amp_s / amp_e
    return {
        "Gp": float(G_star * np.cos(delta)),
        "Gpp": float(G_star * np.sin(delta)),
        "delta_deg": float(np.degrees(delta)),
        "strain_amp": amp_e,
        "stress_amp": amp_s,
        "phi_e": phi_e,
        "dc_stress": float(cs[2]),
    }


# Test on a non-integer 2.35-cycle window with nonzero trigger phase phi0 = 0.65 rad and 1.2 Pa DC offset
rng = np.random.default_rng(8)
omega_w = 2.0 * np.pi * 1.0  # 1 Hz = 6.2832 rad/s
t_w = np.linspace(0.0, 2.35, 340)
phi0 = 0.65
gamma0_true, Gp_true, Gpp_true = 0.01, 800.0, 350.0

strain_w = gamma0_true * np.sin(omega_w * t_w + phi0) - 0.0004
stress_w = (
    gamma0_true * (Gp_true * np.sin(omega_w * t_w + phi0) + Gpp_true * np.cos(omega_w * t_w + phi0))
    + 1.20
    + rng.normal(0.0, 0.12, t_w.size)
)

demod_scratch = moduli_from_waveforms_scratch(t_w, strain_w, stress_w, omega_w)
demod_lib = oscillatory.moduli_from_waveforms(t_w, strain_w, stress_w, omega_w)

print(
    f"Recovered G' = {demod_scratch['Gp']:.2f} Pa (true 800.0), "
    f"G'' = {demod_scratch['Gpp']:.2f} Pa (true 350.0), delta = {demod_scratch['delta_deg']:.2f} deg"
)
assert np.isclose(demod_scratch["Gp"], demod_lib["Gp"], rtol=1e-12)
assert np.isclose(demod_scratch["Gpp"], demod_lib["Gpp"], rtol=1e-12)
assert np.isclose(demod_scratch["delta_deg"], demod_lib["delta_deg"], rtol=1e-12)
assert abs(demod_scratch["Gp"] - Gp_true) / Gp_true < 0.01
assert abs(demod_scratch["Gpp"] - Gpp_true) / Gpp_true < 0.01
"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 Waveform Decomposition & Amplitude-Sweep LVE Limits (Tier 2 — Synthetic Teaching Dataset)

Figure 8.1 pairs our physical-unit stress waveform decomposition in Panel (a) with an industrial $1\ \mathrm{Hz}$ amplitude sweep on an oil-in-water cosmetic cream (`cream_amplitude_sweep.csv`, **Tier 2 synthetic teaching dataset**, sandblasted parallel plates, $1\%$ noise) in Panel (b), identifying both the $5\%$-drop LVE boundary $\gamma_{\mathrm{LVE}}$ and the oscillatory yield/flow crossover $G' = G''$.
"""
    ),
    code(
        r"""cream_df = pd.read_csv(datasets.path("cream_amplitude_sweep.csv"), comment="#")
gamma_amp = cream_df["strain_amplitude"].to_numpy()
Gp_cream = cream_df["G_storage_Pa"].to_numpy()
Gpp_cream = cream_df["G_loss_Pa"].to_numpy()

gamma_lve = oscillatory.lve_limit(gamma_amp, Gp_cream, tolerance=0.05, n_plateau=3)
flow_pt = oscillatory.crossover(gamma_amp, Gp_cream, Gpp_cream)
assert gamma_lve is not None and flow_pt is not None

# Reconstruct physical-unit stress components (in Pa) for Figure 8.1(a)
t_fine = np.linspace(0.0, 2.0, 400)
ph_e = demod_scratch["phi_e"]
amp_e = demod_scratch["strain_amp"]
dc_s = demod_scratch["dc_stress"]
tau_elastic = amp_e * demod_scratch["Gp"] * np.sin(omega_w * t_fine + ph_e)
tau_viscous = amp_e * demod_scratch["Gpp"] * np.cos(omega_w * t_fine + ph_e)
tau_total_clean = tau_elastic + tau_viscous

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

sub_w = np.arange(0, t_w.size, 6)
m_win = t_w[sub_w] <= 2.0
ax1.plot(
    t_w[sub_w][m_win],
    stress_w[sub_w][m_win] - dc_s,
    "o",
    ms=3.6,
    mfc="none",
    mec=COLORS["ink"],
    label="synthetic observations",
)
ax1.plot(t_fine, tau_total_clean, "-", color=COLORS["cobalt"], lw=1.7, label=r"fundamental $\tau(t) - c_{\tau}$")
ax1.plot(t_fine, tau_elastic, "--", color=COLORS["cerulean"], lw=1.3, label=r"in-phase elastic $\gamma_0 G'$")
ax1.plot(t_fine, tau_viscous, ":", color=COLORS["crimson"], lw=1.4, label=r"quadrature viscous $\gamma_0 G''$")
ax1.set(xlabel="Time $t$ (s)", ylabel=r"Centered shear stress $\tau - c_{\tau}$ (Pa)", xlim=(0.0, 2.0), ylim=(-12.5, 16.8))
ax1.legend(loc="upper right", ncol=2, fontsize=6.9)
panel_label(ax1, "(a)", x=0.04, y=0.16)

ax2.loglog(gamma_amp * 100.0, Gp_cream, "o-", mfc="none", color=COLORS["cobalt"], ms=4.0, label=r"synthetic $G'$")
ax2.loglog(gamma_amp * 100.0, Gpp_cream, "s-", mfc="none", color=COLORS["crimson"], ms=4.0, label=r"synthetic $G''$")
ax2.axvline(gamma_lve * 100.0, color=COLORS["ink"], ls=":", lw=1.2, label=f"LVE limit ({gamma_lve*100:.2f} %)")
ax2.axvline(flow_pt[0] * 100.0, color=COLORS["carmine"], ls="--", lw=1.2, label=f"flow point ({flow_pt[0]*100:.1f} %)")
ax2.set(xlabel=r"Strain amplitude $\gamma_0$ (%)", ylabel=r"Dynamic moduli $G',\ G''$ (Pa)")
ax2.legend(loc="lower left", fontsize=7.3)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "ch08_waveforms_amplitude")

# True analytical 5% LVE drop of the cosmetic cream generator: 0.05 * (1/0.95 - 1)**(1/1.6) = 0.007918 (0.792%)
gamma_lve_true = 0.05 * (1.0 / 0.95 - 1.0) ** (1.0 / 1.6)
print(f"Cosmetic cream LVE limit (5% G' drop): {gamma_lve*100:.2f} % strain (noise-free analytical {gamma_lve_true*100:.2f} %)")
print(f"Oscillatory yield/flow crossover (G' = G''): gamma_f = {flow_pt[0]*100:.2f} %, G_f = {flow_pt[1]:.1f} Pa")
print(f"Peak G'' overshoot prior to full flow: {Gpp_cream.max():.1f} Pa vs. plateau {Gpp_cream[:4].mean():.1f} Pa")

assert 0.004 < gamma_lve < 0.012
assert 0.04 < flow_pt[0] < 0.07
assert Gpp_cream.max() > 2.4 * Gpp_cream[:4].mean()
"""
    ),
    md(
        r"""
### 4.2 Winter-Chambon Critical Gelation Characterization (Tier 2 — Synthetic Teaching Dataset)

We next analyze `food_gel_time_sweep.csv`, a **Tier 2 synthetic teaching dataset** tracking a gelling protein formulation at $25\ ^{\circ}\mathrm{C}$ simultaneously across four angular frequencies $\omega \in \{1.0, 3.162, 10.0, 31.62\}\ \mathrm{rad/s}$ with ground truth $t_{\mathrm{gel}} = 23.4\ \mathrm{min}$ and critical exponent $n = 0.60$. Using `oscillatory.winter_chambon`, we recover the complete critical triad $t_{\mathrm{gel}}, n, S$ and demonstrate why single-frequency $G' = G''$ crossover overestimates gelation time when $n > 0.5$.
"""
    ),
    code(
        r"""gel_df = pd.read_csv(datasets.path("food_gel_time_sweep.csv"), comment="#")
piv_gp = gel_df.pivot(index="time_min", columns="omega_rad_s", values="G_storage_Pa")
piv_gpp = gel_df.pivot(index="time_min", columns="omega_rad_s", values="G_loss_Pa")

times_min = piv_gp.index.to_numpy(dtype=float)
omegas_gel = piv_gp.columns.to_numpy(dtype=float)
Gp_mat = piv_gp.to_numpy(dtype=float)
Gpp_mat = piv_gpp.to_numpy(dtype=float)
tan_d_mat = Gpp_mat / Gp_mat

wc = oscillatory.winter_chambon(times_min, omegas_gel, Gp_mat, Gpp_mat)
assert wc is not None

# Compare against naive single-frequency G' = G'' crossover at omega = 10 rad/s (for t > 0)
j_10 = int(np.argmin(np.abs(omegas_gel - 10.0)))
pos_t = times_min > 0.0
cx_10 = oscillatory.crossover(times_min[pos_t], Gp_mat[pos_t, j_10], Gpp_mat[pos_t, j_10])
assert cx_10 is not None

# Interpolate G'(t_gel, omega) and G''(t_gel, omega) to verify power-law scaling Eq. (8.5)
Gp_at_tgel = np.array([np.exp(np.interp(wc["t_gel"], times_min, np.log(Gp_mat[:, j]))) for j in range(omegas_gel.size)])
Gpp_at_tgel = np.array([np.exp(np.interp(wc["t_gel"], times_min, np.log(Gpp_mat[:, j]))) for j in range(omegas_gel.size)])

w_dense = np.logspace(np.log10(omegas_gel.min()) - 0.15, np.log10(omegas_gel.max()) + 0.15, 100)
pref_gp = float(special.gamma(1.0 - wc["n"]) * np.cos(0.5 * np.pi * wc["n"]))
pref_gpp = float(special.gamma(1.0 - wc["n"]) * np.sin(0.5 * np.pi * wc["n"]))
Gp_wc_curve = pref_gp * wc["S"] * (w_dense ** wc["n"])
Gpp_wc_curve = pref_gpp * wc["S"] * (w_dense ** wc["n"])

cols4 = palette(omegas_gel.size)
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

for j, w_val in enumerate(omegas_gel):
    ax1.semilogy(times_min, tan_d_mat[:, j], "-", color=cols4[j], lw=1.5, label=f"{w_val:g} rad/s")
ax1.axvline(wc["t_gel"], color=COLORS["ink"], ls="--", lw=1.2, label=f"$t_{{\\mathrm{{gel}}}}={wc['t_gel']:.2f}$ min")
ax1.axvline(cx_10[0], color=COLORS["crimson"], ls=":", lw=1.2, label=f"$G'=G''$ (10 rad/s): {cx_10[0]:.1f} min")
ax1.axhline(1.0, color=COLORS["muted"], ls=":", lw=0.8)
ax1.set(xlabel="Curing time $t$ (min)", ylabel=r"Loss tangent $\tan\delta = G''/G'$ (-)")
ax1.legend(loc="upper right", fontsize=7.1)
panel_label(ax1, "(a)", x=0.04, y=0.20)

ax2.loglog(omegas_gel, Gp_at_tgel, "o", mfc="none", mec=COLORS["cobalt"], mew=1.3, ms=5.5, label=r"interpolated $G'(t_{\mathrm{gel}})$")
ax2.loglog(omegas_gel, Gpp_at_tgel, "s", mfc="none", mec=COLORS["crimson"], mew=1.3, ms=5.5, label=r"interpolated $G''(t_{\mathrm{gel}})$")
ax2.loglog(w_dense, Gp_wc_curve, "-", color=COLORS["cobalt"], lw=1.5, label=r"Winter-Chambon $G' \propto \omega^n$")
ax2.loglog(w_dense, Gpp_wc_curve, "--", color=COLORS["crimson"], lw=1.5, label=r"Winter-Chambon $G'' \propto \omega^n$")
slope_triangle(ax2, 3.0, 1.15, slope=wc["n"], width_decades=0.5, label=f"n = {wc['n']:.2f}", above=False, color=COLORS["ink"])
ax2.set(xlabel=r"Angular frequency $\omega$ (rad/s)", ylabel=r"Critical gel moduli $G',\ G''$ (Pa)", ylim=(0.65, 22.0))
ax2.legend(loc="upper left", fontsize=7.2)
panel_label(ax2, "(b)", x=0.88, y=0.22)

show_figure(fig, "ch08_gelation_winter_chambon")

print(
    f"Winter-Chambon critical gel: t_gel = {wc['t_gel']:.2f} min (true 23.40 min), "
    f"n = {wc['n']:.3f} (true 0.600), S = {wc['S']:.3f} Pa s^n"
)
print(f"Biased single-frequency G' = G'' crossover at 10 rad/s: {cx_10[0]:.2f} min (bias = {cx_10[0] - wc['t_gel']:+.2f} min)")

assert abs(wc["t_gel"] - 23.4) < 0.35
assert abs(wc["n"] - 0.60) < 0.025
assert wc["S"] > 0.0 and np.isfinite(wc["S"])
assert cx_10[0] > wc["t_gel"] + 2.0
assert np.allclose(Gp_at_tgel, pref_gp * wc["S"] * (omegas_gel ** wc["n"]), rtol=0.04)
"""
    ),
    md(
        r"""
### 4.3 Frequency-Sweep Crossover & Cox-Merz Verification (Tier 2 — Synthetic Teaching Datasets)

Finally, Figure 8.3(a) extracts the terminal relaxation crossover $(\omega_c, G_c)$ and terminal power-law slopes from the $170\ ^{\circ}\mathrm{C}$ polystyrene master curve of Chapter 05, while Figure 8.3(b) tests the empirical Cox-Merz correspondence Eq. (8.6) on `polymer_solution_cox_merz.csv` (**Tier 2 synthetic teaching dataset**, aqueous $2\ \mathrm{wt\%}$ poly(ethylene oxide) solution at $25\ ^{\circ}\mathrm{C}$ with $2\%$ noise).
"""
    ),
    code(
        r"""melt_df = pd.read_csv(datasets.path("polystyrene_frequency_sweeps.csv"), comment="#")
curves_ps = {
    float(T_C) + 273.15: (g["omega_rad_s"].to_numpy(), g[["G_storage_Pa", "G_loss_Pa"]].to_numpy())
    for T_C, g in melt_df.groupby("temperature_C")
}
mc_ps = tts.master_curve(curves_ps, 443.15)
wr_ps = np.concatenate([mc_ps["omega_reduced"][T_K] for T_K in sorted(curves_ps)])
Y_ps = np.vstack([mc_ps["y"][T_K] for T_K in sorted(curves_ps)])
ord_ps = np.argsort(wr_ps)
wr_ps, Gp_ps, Gpp_ps = wr_ps[ord_ps], Y_ps[ord_ps, 0], Y_ps[ord_ps, 1]

cx_ps = oscillatory.crossover(wr_ps, Gp_ps, Gpp_ps)
assert cx_ps is not None
term_mask = wr_ps < wr_ps.min() * 10.0
slope_gp_term = float(np.polyfit(np.log(wr_ps[term_mask]), np.log(Gp_ps[term_mask]), 1)[0])
slope_gpp_term = float(np.polyfit(np.log(wr_ps[term_mask]), np.log(Gpp_ps[term_mask]), 1)[0])

# Cox-Merz dataset: aqueous PEO polymer solution
cm_df = pd.read_csv(datasets.path("polymer_solution_cox_merz.csv"), comment="#")
osc_cm = cm_df[cm_df["test"] == "oscillatory"]
std_cm = cm_df[cm_df["test"] == "steady"]

cm_ratio = oscillatory.cox_merz_ratio(
    std_cm["rate_or_frequency"].to_numpy(),
    std_cm["viscosity_Pa_s"].to_numpy(),
    osc_cm["rate_or_frequency"].to_numpy(),
    osc_cm["viscosity_Pa_s"].to_numpy(),
)
valid_cm = cm_ratio[np.isfinite(cm_ratio)]

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

ax1.loglog(wr_ps, Gp_ps, "o", mfc="none", mec=COLORS["cobalt"], ms=3.5, label=r"master $G'$")
ax1.loglog(wr_ps, Gpp_ps, "s", mfc="none", mec=COLORS["crimson"], ms=3.5, label=r"master $G''$")
ax1.loglog([cx_ps[0]], [cx_ps[1]], "*", color=COLORS["ink"], ms=10.0, label=f"crossover ({cx_ps[0]:.2f} rad/s)")
slope_triangle(ax1, 3.5e-4, 2.2e3, slope=1.0, width_decades=0.55, label="1", above=True, color=COLORS["crimson"])
slope_triangle(ax1, 1.2e-3, 1.2e1, slope=2.0, width_decades=0.55, label="2", above=False, color=COLORS["cobalt"])
ax1.set(
    xlabel=r"Reduced frequency $a_T \omega$ (rad/s) at $170\ ^{\circ}\mathrm{C}$",
    ylabel=r"Dynamic moduli $G',\ G''$ (Pa)",
)
ax1.legend(loc="lower right", fontsize=7.4)
panel_label(ax1, "(a)")

ax2.loglog(
    osc_cm["rate_or_frequency"],
    osc_cm["viscosity_Pa_s"],
    "o",
    mfc="none",
    mec=COLORS["cobalt"],
    mew=1.2,
    ms=5.0,
    label=r"synthetic $|\eta^{\ast}(\omega)|$ (SAOS)",
)
ax2.loglog(
    std_cm["rate_or_frequency"],
    std_cm["viscosity_Pa_s"],
    "s",
    mfc="none",
    mec=COLORS["crimson"],
    mew=1.2,
    ms=5.0,
    label=r"synthetic $\eta(\dot{\gamma})$ (steady shear)",
)
ax2.set(
    xlabel=r"Frequency $\omega$ (rad/s) or shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Viscosity $\eta,\ |\eta^{\ast}|$ (Pa$\cdot$s)",
)
ax2.legend(loc="lower left", fontsize=7.5)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "ch08_master_cox_merz")

print(f"Polystyrene crossover: omega_c = {cx_ps[0]:.3f} rad/s (tau_c = {1.0/cx_ps[0]:.2f} s), G_c = {cx_ps[1]:.3e} Pa")
print(f"Terminal slopes (lowest decade): d ln G' / d ln w = {slope_gp_term:.2f}, d ln G'' / d ln w = {slope_gpp_term:.2f}")
print(f"Cox-Merz ratio eta / |eta*| across overlap: min = {valid_cm.min():.3f}, max = {valid_cm.max():.3f}, mean = {valid_cm.mean():.3f}")

assert abs(slope_gp_term - 2.0) < 0.12
assert abs(slope_gpp_term - 1.0) < 0.08
assert np.all((valid_cm > 0.90) & (valid_cm < 1.10))
"""
    ),
    md(
        r"""
### How to Read Figures 8.1, 8.2, and 8.3
- **Figure 8.1(a)** decomposes centered shear stress $\tau(t) - c_{\tau}$ in $\mathrm{Pa}$ over two cycles into an in-phase elastic sinusoid $\gamma_0 G' \sin(\omega t + \phi_{\gamma})$ and a $90^{\circ}$-leading viscous sinusoid $\gamma_0 G'' \cos(\omega t + \phi_{\gamma})$, recovering $G' = 800\ \mathrm{Pa}$ and $G'' = 350\ \mathrm{Pa}$ despite nonzero trigger phase and baseline offset.
- **Figure 8.1(b)** traces the $1\ \mathrm{Hz}$ cosmetic-cream amplitude sweep: below $\gamma_{\mathrm{LVE}} \approx 0.69\%$ strain, $G' \approx 2000\ \mathrm{Pa}$ and $G'' \approx 405\ \mathrm{Pa}$ form flat linear plateaus; between $1\%$ and $10\%$ strain, $G''$ exhibits a Type III weak-strain dissipation peak as flocculated emulsion droplets rearrange prior to full yielding beyond the $G' = G''$ flow point around $\gamma_f \approx 5.2\%$.
- **Figure 8.2(a)** shows all four $\tan\delta(t, \omega)$ trajectories intersecting cleanly at the true Winter-Chambon gel point $t_{\mathrm{gel}} \approx 23.4\ \mathrm{min}$ where $\tan\delta_{\mathrm{gel}} \approx 1.38 > 1$, whereas the single-frequency $G' = G''$ crossover where $\tan\delta = 1$ at $10\ \mathrm{rad/s}$ fires roughly $3\ \mathrm{min}$ too late. **Figure 8.2(b)** confirms identical parallel power-law slopes $G' \propto G'' \propto \omega^{0.60}$ at $t = t_{\mathrm{gel}}$.
- **Figure 8.3(a)** locates the terminal-to-rubbery crossover $(\omega_c, G_c)$ on the polystyrene master curve alongside terminal slopes $2$ and $1$, while **Figure 8.3(b)** verifies close Cox-Merz superposition between oscillatory $\lvert \eta^{\ast}(\omega)\rvert$ (open cobalt circles) and steady-shear $\eta(\dot\gamma)$ (open crimson squares) across three decades of rate.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

Consider how structural percolation and instrument dynamics bound SAOS interpretation:
1. **Direction of single-frequency crossover gel-time error:** Because $\tan\delta(t_{\mathrm{gel}}) = \tan(n\pi/2)$ in Eq. (8.5) and $\tan\delta(t)$ decreases monotonically with cure extent, any soft critical gel with $0.5 < n < 1$ reaches percolation while $\tan\delta > 1$ so $G'' > G'$. Waiting for $G' = G''$ therefore systematically **overestimates** $t_{\mathrm{gel}}$ (and at low probe frequencies may fail to cross within the test window altogether). Conversely, stiff gels with $0 < n < 0.5$ reach $G' = G''$ *before* sample-spanning percolation.
2. **Polymer molar-mass & polydispersity reading from crossover:** Shifting to higher weight-average molar mass $M_w$ lengthens reptation time $\tau_d \propto M_w^{3.4}$, pushing $\omega_c$ horizontally to lower frequencies while leaving $G_c$ fixed; broadening molar-mass distribution depresses $G_c$ vertically.

<details>
<summary><b>Self-Check Question 1:</b> Why would applying the Cox-Merz rule Eq. (8.6) to the cosmetic cream of Figure 8.1(b) at $\omega = 2\pi\ \mathrm{rad/s}$ and $\gamma_0 = 0.1\%$ grossly mispredict its pipe-pumping viscosity at $\dot\gamma = 6.28\ \mathrm{s^{-1}}$?</summary>

**Answer:** At $\gamma_0 = 0.1\% < \gamma_{\mathrm{LVE}}$, SAOS measures the *intact* solid-like emulsion network where $\lvert G^{\ast}\rvert \approx 2040\ \mathrm{Pa}$, giving $\lvert \eta^{\ast}\rvert = \lvert G^{\ast}\rvert / \omega \approx 325\ \mathrm{Pa\cdot s}$. Under continuous steady pipe shear at $\dot\gamma = 6.28\ \mathrm{s^{-1}}$, accumulated strain $\gamma = \dot\gamma t \gg \gamma_f$ immediately yields and breaks down the droplet network, yielding an apparent steady viscosity typically an order of magnitude lower than $\lvert \eta^{\ast}\rvert$.
</details>

<details>
<summary><b>Self-Check Question 2:</b> During a frequency sweep on a dilute $30\ \mathrm{mPa\cdot s}$ hydrogel precursor in a stress-controlled CMT rheometer, $G'(\omega)$ follows slope $2$ up to $25\ \mathrm{rad/s}$ and then abruptly drops to zero and vanishes from the log-log plot at $40\ \mathrm{rad/s}$, where exported $\delta_{\mathrm{raw}} = 177.8^{\circ}$. Did the polymer degrade?</summary>

**Answer:** **No.** Above $25\ \mathrm{rad/s}$, the spindle's inertial torque $I k_g \omega^2$ in Eq. (8.3) exceeded the tiny elastic torque of the precursor by more than twenty-fold so $\delta_{\mathrm{raw}} > 175^{\circ}$, and residual inertia-calibration error drove apparent $G'$ slightly negative (which disappears on logarithmic axes). Switching to a smaller, lighter geometry, lowering maximum $\omega$, or using a separate-motor-transducer (SMT) strain-controlled rheometer avoids this CMT inertia ceiling.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Two-Frequency Winter-Chambon Robustness vs. Single-Frequency Crossover Bias:** On `food_gel_time_sweep.csv`, compare $t_{\mathrm{gel}}, n, S$ obtained by `oscillatory.winter_chambon` using all four frequencies $\{1.0, 3.162, 10.0, 31.62\}\ \mathrm{rad/s}$ against using only the widest pair $\{1.0, 31.62\}\ \mathrm{rad/s}$. Then compute the single-frequency $G' = G''$ crossover time at each of the four individual frequencies and verify that single-frequency crossover drifts systematically by several minutes across $\omega$.
2. **[Diagnose] Combined-Motor-Transducer Rotor-Inertia Artifact:** Model a soft Maxwell liquid with $G = 5.0\ \mathrm{Pa}$, $\tau = 0.080\ \mathrm{s}$, and $\eta_0 = 0.40\ \mathrm{Pa\cdot s}$ measured across $\omega \in [0.5, 120]\ \mathrm{rad/s}$ on a CMT spindle with total inertia parameter $I k_g = 0.020\ \mathrm{Pa\cdot s^2}$ and a $+4.0\%$ residual inertia under-subtraction $\Delta(I k_g) = 8.0\times 10^{-4}\ \mathrm{Pa\cdot s^2}$. Compute $\delta_{\mathrm{raw}}(\omega) = \operatorname{atan2}(G_{\mathrm{true}}'', G_{\mathrm{true}}' - I k_g \omega^2)$ in $[0^{\circ}, 180^{\circ}]$, identify the frequency $\omega_{175}$ where $\delta_{\mathrm{raw}}$ crosses $175^{\circ}$, and quantify the relative error in firmware-corrected $G_{\mathrm{corr}}'(\omega) = G_{\mathrm{true}}'(\omega) - \Delta(I k_g)\omega^2$ below and above $\omega_{175}$.
3. **[Extend — Implement It Yourself] Order-Invariant Log-Log Crossover & Unshifted Terminal Slope Audit:** Implement `crossover_loglog_scratch(omega, Gp, Gpp)` from scratch by sorting inputs by ascending $\omega$, locating the first sign change of $\ln G' - \ln G''$, and interpolating linearly in $(\ln\omega, \ln G)$, verifying exact invariance when array order is reversed and exact agreement with `oscillatory.crossover` across the $150, 170, 200, 220\ ^{\circ}\mathrm{C}$ sweeps of `polystyrene_frequency_sweeps.csv`. Also compute the lowest-decade slopes of $G'$ and $G''$ at $220\ ^{\circ}\mathrm{C}$ versus $150\ ^{\circ}\mathrm{C}$ and explain physically why only $220\ ^{\circ}\mathrm{C}$ approaches terminal slopes $2$ and $1$.
"""
    ),
]
