"""Worked Solutions for Chapter 08: Oscillatory Rheology (SAOS)."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(8)
        + r"""

## Exercise 1 — Two-Frequency Winter-Chambon Robustness vs. Single-Frequency Crossover Bias (`Verify`)

**Engineering & Mathematical Strategy:**  
During fast thermoset curing, cycling sequentially through five or six frequencies can take longer than the chemical reaction timescale unless multiwave superposition or rapid two-frequency probing is used. Let us examine mathematically why **two widely separated frequencies** [$\omega_{\mathrm{low}} = 1.0\ \mathrm{rad/s}$ and $\omega_{\mathrm{high}} = 31.62\ \mathrm{rad/s}$, spanning $1.5$ decades] suffice to lock down $(t_{\mathrm{gel}}, n, S)$ accurately, whereas a single-frequency $G' = G''$ rule fails systematically:

1. **Conditioning of two-frequency** $\tan\delta$ **intersection:** Near $t_{\mathrm{gel}}$, expanding $\ln \tan\delta(t, \omega)$ around percolation shows that the slope $\partial (\ln \tan\delta)/\partial t$ scales more steeply at lower frequencies because low-frequency loss tangent drops from $\infty$ in the sol to $0$ in the gel across a narrower curing conversion band. Widening the logarithmic frequency leverage $\log_{10}(\omega_{\mathrm{high}} / \omega_{\mathrm{low}}) = 1.50$ maximizes the crossing angle between the two $\ln\tan\delta(t)$ trajectories, suppressing $1\%$ to $2\%$ modulus noise to within $\sim 0.1\ \mathrm{min}$ in $t_{\mathrm{gel}}$.
2. **Frequency drift of single-frequency** $G' = G''$ **(**$\tan\delta = 1$**):** Because our protein gel has $n = 0.60 > 0.50$, percolation occurs while $\tan\delta(t_{\mathrm{gel}}) = \tan(0.30\pi) = 1.376 > 1$ across all frequencies. Beyond $t > t_{\mathrm{gel}}$, a finite equilibrium gel modulus $G_e(t)$ grows from zero while power-law cluster modes persist at higher frequencies: at high frequency [$31.62\ \mathrm{rad/s}$] $\tan\delta$ drops slightly past $1.0$ within a couple of minutes, whereas at low frequency [$1.0\ \mathrm{rad/s}$] or moderate frequency [$3.16\ \mathrm{rad/s}$] the interplay of nascent $G_e(t)$ and finite-cluster relaxation causes the apparent $G' = G''$ crossover time $t_{\mathrm{cross}}(\omega)$ to drift across many minutes—or miss crossing within the test window altogether.
"""
    ),
    setup_cell(["from engrheo import datasets, oscillatory", "from engrheo import viscoelastic as ve"]),
    code(
        r"""gel_df = pd.read_csv(datasets.path("food_gel_time_sweep.csv"), comment="#")
piv_gp = gel_df.pivot(index="time_min", columns="omega_rad_s", values="G_storage_Pa")
piv_gpp = gel_df.pivot(index="time_min", columns="omega_rad_s", values="G_loss_Pa")

t_min = piv_gp.index.to_numpy(dtype=float)
w_all = piv_gp.columns.to_numpy(dtype=float)
gp_all = piv_gp.to_numpy(dtype=float)
gpp_all = piv_gpp.to_numpy(dtype=float)

wc_4 = oscillatory.winter_chambon(t_min, w_all, gp_all, gpp_all)
idx_pair = [0, 3]  # 1.0 and 31.62 rad/s
wc_2 = oscillatory.winter_chambon(t_min, w_all[idx_pair], gp_all[:, idx_pair], gpp_all[:, idx_pair])
assert wc_4 is not None and wc_2 is not None

pos_t = t_min > 0.0
cx_w_found = []
cx_times = []
no_cross_freqs = []
for j, w_v in enumerate(w_all):
    cx_j = oscillatory.crossover(t_min[pos_t], gp_all[pos_t, j], gpp_all[pos_t, j])
    if cx_j is None:
        no_cross_freqs.append(float(w_v))
    else:
        cx_w_found.append(float(w_v))
        cx_times.append(cx_j[0])

cx_w_arr = np.array(cx_w_found)
cx_times_arr = np.array(cx_times)
print(f"4-frequency Winter-Chambon: t_gel = {wc_4['t_gel']:.2f} min, n = {wc_4['n']:.3f}, S = {wc_4['S']:.3f} Pa s^n")
print(f"2-frequency Winter-Chambon: t_gel = {wc_2['t_gel']:.2f} min, n = {wc_2['n']:.3f}, S = {wc_2['S']:.3f} Pa s^n")
for w_nc in no_cross_freqs:
    print(f"  Single-frequency G' = G'' at {w_nc:5.2f} rad/s: no crossover within sweep window")
for w_v, tc_v in zip(cx_w_arr, cx_times_arr):
    print(f"  Single-frequency G' = G'' at {w_v:5.2f} rad/s: t_cross = {tc_v:.2f} min (bias = {tc_v - wc_4['t_gel']:+.2f} min)")

assert abs(wc_4["t_gel"] - wc_2["t_gel"]) < 0.15
assert abs(wc_4["n"] - wc_2["n"]) < 0.015
assert len(no_cross_freqs) == 1 and np.isclose(no_cross_freqs[0], 1.0)
assert np.all(cx_times_arr > wc_4["t_gel"] + 2.0)
assert (cx_times_arr.max() - cx_times_arr.min()) > 5.0
"""
    ),
    md(
        r"""
### Engineering Interpretation — Exercise 1

- **Two-frequency speed without accuracy loss:** Using just the $\{1.0,\ 31.62\}\ \mathrm{rad/s}$ pair recovers $t_{\mathrm{gel}} = 23.38\ \mathrm{min}$, $n = 0.604$, and $S = 0.882\ \mathrm{Pa\cdot s^n}$ within $0.01\ \mathrm{min}$ and $2.5\%$ of the full four-frequency inversion [$23.38\ \mathrm{min}$, $n = 0.599$, $S = 0.904\ \mathrm{Pa\cdot s^n}$]—cutting sweep acquisition time per curing cycle in half.
- **Severe inconsistency of** $G' = G''$: Depending on which single probe frequency an operator happens to pick, $G' = G''$ reports "gelation" at $25.94\ \mathrm{min}$ [$31.62\ \mathrm{rad/s}$], $26.92\ \mathrm{min}$ [$10.0\ \mathrm{rad/s}$], $32.12\ \mathrm{min}$ [$3.16\ \mathrm{rad/s}$], or **never crosses at all** [$1.00\ \mathrm{rad/s}$]—an $>8\ \mathrm{min}$ systematic bias and $>6\ \mathrm{min}$ inter-frequency spread for the exact same curing batch.

---

## Exercise 2 — Combined-Motor-Transducer Rotor-Inertia Artifact (`Diagnose`)

**Engineering & Mathematical Strategy:**  
To diagnose high-frequency artifacts on a single-head stress-controlled CMT rheometer quantitatively, consider a soft Maxwell liquid with modulus $G = 5.0\ \mathrm{Pa}$ and relaxation time $\tau = 0.080\ \mathrm{s}$ [$\eta_0 = G\tau = 0.40\ \mathrm{Pa\cdot s}$]:

$$G_{\mathrm{true}}'(\omega) = G \frac{(\omega\tau)^2}{1 + (\omega\tau)^2}, \qquad G_{\mathrm{true}}''(\omega) = G \frac{\omega\tau}{1 + (\omega\tau)^2}$$

Notice that as $\omega \gg 1/\tau = 12.5\ \mathrm{rad/s}$, the true sample storage modulus saturates at its finite high-frequency plateau $G_{\mathrm{true}}'(\omega) \to 5.0\ \mathrm{Pa}$, whereas true viscous loss decays as $G_{\mathrm{true}}''(\omega) \sim 5.0 / (0.08\omega) \to 0$. Meanwhile, spindle inertial stiffness $I k_g \omega^2$ [with $I k_g = 0.020\ \mathrm{Pa\cdot s^2}$] grows **quadratically without bound**:

1. **Raw transducer phase angle:** Before firmware subtraction, net in-phase stiffness is $G_{\mathrm{uncorr}}'(\omega) = G_{\mathrm{true}}'(\omega) - I k_g \omega^2$, giving two-argument arctangent phase angle $\delta_{\mathrm{raw}}(\omega) = \operatorname{atan2}(G_{\mathrm{true}}''(\omega),\ G_{\mathrm{uncorr}}'(\omega)) \in [0^{\circ}, 180^{\circ}]$. Because $G_{\mathrm{true}}'' > 0$ while $G_{\mathrm{uncorr}}'$ turns strongly negative above $\omega \approx 16\ \mathrm{rad/s}$, $\delta_{\mathrm{raw}}(\omega)$ climbs monotonically toward $180^{\circ}$, allowing simple linear interpolation of $\omega_{175}$ where $\delta_{\mathrm{raw}}(\omega_{175}) = 175.0^{\circ}$.
2. **Firmware-corrected residual error:** Even when firmware subtracts $96\%$ of true tool inertia, leaving a $+4.0\%$ residual $\Delta(I k_g) = 8.0\times 10^{-4}\ \mathrm{Pa\cdot s^2}$, the reported storage modulus $G_{\mathrm{corr}}'(\omega) = G_{\mathrm{true}}'(\omega) - \Delta(I k_g)\omega^2$ eventually collapses to zero near $\omega \approx \sqrt{5.0 / 8.0\times 10^{-4}} \approx 79\ \mathrm{rad/s}$ and turns unphysically negative above $80\ \mathrm{rad/s}$.
"""
    ),
    code(
        r"""w_cmt = np.logspace(np.log10(0.5), np.log10(120.0), 300)
Gp_true, Gpp_true = ve.moduli([5.0], [0.080], w_cmt)

I_kg = 0.020
d_I_kg = 8.0e-4  # +4.0% residual inertia under-subtraction
Gp_uncorr = Gp_true - I_kg * (w_cmt**2)
Gp_corr = Gp_true - d_I_kg * (w_cmt**2)
delta_raw_deg = np.degrees(np.arctan2(Gpp_true, Gp_uncorr))

w_175 = float(np.interp(175.0, delta_raw_deg, w_cmt))
safe_mask = delta_raw_deg <= 175.0
max_err_safe = float(np.max(np.abs(Gp_corr[safe_mask] / Gp_true[safe_mask] - 1.0)))
max_err_unsafe = float(np.max(np.abs(Gp_corr[~safe_mask] / Gp_true[~safe_mask] - 1.0)))

print(f"Raw phase angle crosses 175 deg at omega_175 = {w_175:.2f} rad/s")
print(f"Max relative error in G_corr': {100*max_err_safe:.2f} % for delta_raw <= 175 deg vs. {100*max_err_unsafe:.1f} % above 175 deg")

assert 25.0 < w_175 < 45.0
assert max_err_safe < 0.25
assert max_err_unsafe > 1.50
assert np.any(Gp_corr[~safe_mask] < 0.0)
"""
    ),
    md(
        r"""
### Engineering Interpretation — Exercise 2

- **Effectiveness of the** $\delta_{\mathrm{raw}} \le 175^{\circ}$ **acceptance gate:** Below $\omega_{175} = 33.88\ \mathrm{rad/s}$, even an exaggerated $4\%$ inertia miscalibration keeps $G_{\mathrm{corr}}'$ within $20.9\%$ of true $G_{\mathrm{true}}'$ [and for a well-calibrated $0.5\%$ air bearing, within $2.6\%$]. Above $\omega_{175}$, error explodes past $100\%$ to $232.9\%$ as $G_{\mathrm{corr}}'$ plunges through zero at $79\ \mathrm{rad/s}$ into negative unphysical values. Note that if the residual error had the *opposite* sign [$\Delta(I k_g) < 0$, over-subtracted inertia], $G_{\mathrm{corr}}'$ would instead shoot upward with an artificial $\omega^2$ power-law tail—often misinterpreted by novices as a high-frequency Rouse or glassy mode unless $\delta_{\mathrm{raw}}$ is checked.

---

## Exercise 3 — Order-Invariant Log-Log Crossover & Unshifted Terminal Slope Audit (`Extend`)

**Engineering & Mathematical Strategy:**  
Industrial rheometers are frequently programmed to sweep from **high frequency down to low frequency** [$100 \to 0.1\ \mathrm{rad/s}$] because fast points execute first and detect sample overload immediately. Any crossover algorithm must therefore return identical $(\omega_c, G_c)$ coordinates regardless of whether the input arrays are ordered ascending or descending:

1. **Sorting & log-difference zero-crossing:** Sorting $(\omega, G', G'')$ by `order = np.argsort(omega)` enforces ascending $\omega_0 < \omega_1 < \dots < \omega_{N-1}$. Defining the logarithmic gap $d_i = \ln G_i' - \ln G_i''$, a crossover occurs on cell $[i, i+1]$ whenever $d_i$ and $d_{i+1}$ have opposite signs [$\operatorname{sgn}(d_i)\operatorname{sgn}(d_{i+1}) < 0$]. Linearly interpolating $d(\ln\omega) = 0$ gives fractional distance $f = d_i / (d_i - d_{i+1}) \in (0, 1)$, so:
   $$\ln\omega_c = \ln\omega_i + f(\ln\omega_{i+1} - \ln\omega_i), \qquad \ln G_c = \ln G_i' + f(\ln G_{i+1}' - \ln G_i')$$
   If no sign change occurs inside the experimental window (for instance, at $150\ ^{\circ}\mathrm{C}$ where the entire $0.1$ to $100\ \mathrm{rad/s}$ sweep sits inside the rubbery plateau with $G' > G''$ everywhere), the routine cleanly returns `None`.
2. **Physical criterion for observing terminal slopes** $2$ **and** $1$: By Eq. (8.2b), asymptotic scalings $G' \propto \omega^2$ and $G'' \propto \omega^1$ require the **Deborah number of the slowest mode** to satisfy $De_{\max} = \omega \tau_{\max}(T) \ll 1$. At $170\ ^{\circ}\mathrm{C}$, polystyrene's longest mode is $\tau_{\max} = 20\ \mathrm{s}$. Using our Chapter 05 WLF shifts:
   - At $150\ ^{\circ}\mathrm{C}$ [$a_T \approx 148$], $\tau_{\max}(150\ ^{\circ}\mathrm{C}) \approx 2970\ \mathrm{s}$, so even at $\omega_{\min} = 0.1\ \mathrm{rad/s}$ we have $\omega \tau_{\max} \approx 297 \gg 1$ [deep inside the entangled plateau, flat slopes $< 0.3$].
   - At $220\ ^{\circ}\mathrm{C}$ [$a_T \approx 1.20\times 10^{-3}$], $\tau_{\max}(220\ ^{\circ}\mathrm{C}) \approx 0.024\ \mathrm{s}$, so across the lowest decade $0.1 \le \omega < 1.0\ \mathrm{rad/s}$ we have $\omega \tau_{\max} \le 0.024 \ll 1$, placing the unshifted sweep squarely inside the true terminal liquid zone.
"""
    ),
    code(
        r"""def crossover_loglog_scratch(omega: np.ndarray, Gp: np.ndarray, Gpp: np.ndarray) -> tuple[float, float] | None:
    order = np.argsort(omega)
    w, gp, gpp = omega[order], Gp[order], Gpp[order]
    d = np.log(gp) - np.log(gpp)
    idx = np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
    if idx.size == 0:
        return None
    i = int(idx[0])
    f = d[i] / (d[i] - d[i + 1])
    wc = float(np.exp(np.log(w[i]) + f * (np.log(w[i + 1]) - np.log(w[i]))))
    gc = float(np.exp(np.log(gp[i]) + f * (np.log(gp[i + 1]) - np.log(gp[i]))))
    return wc, gc


melt_df = pd.read_csv(datasets.path("polystyrene_frequency_sweeps.csv"), comment="#")
for T_C in (150, 170, 200, 220):
    g = melt_df[melt_df["temperature_C"] == T_C]
    w_i, gp_i, gpp_i = g["omega_rad_s"].to_numpy(), g["G_storage_Pa"].to_numpy(), g["G_loss_Pa"].to_numpy()
    c_asc = crossover_loglog_scratch(w_i, gp_i, gpp_i)
    c_desc = crossover_loglog_scratch(w_i[::-1], gp_i[::-1], gpp_i[::-1])
    c_lib = oscillatory.crossover(w_i, gp_i, gpp_i)
    print(f"T = {T_C:3d} C crossover: scratch = {c_asc}, library = {c_lib}")
    if c_lib is None:
        assert c_asc is None and c_desc is None
    else:
        assert c_asc is not None and c_desc is not None
        assert np.allclose(c_asc, c_lib, rtol=1e-13) and np.allclose(c_asc, c_desc, rtol=1e-13)

slopes_T = {}
for T_C in (150, 220):
    g = melt_df[melt_df["temperature_C"] == T_C]
    low = g["omega_rad_s"] < g["omega_rad_s"].min() * 10.0
    s_gp = float(np.polyfit(np.log(g["omega_rad_s"][low]), np.log(g["G_storage_Pa"][low]), 1)[0])
    s_gpp = float(np.polyfit(np.log(g["omega_rad_s"][low]), np.log(g["G_loss_Pa"][low]), 1)[0])
    slopes_T[T_C] = (s_gp, s_gpp)
    print(f"T = {T_C:3d} C lowest-decade slopes: d ln G'/d ln w = {s_gp:.2f}, d ln G''/d ln w = {s_gpp:.2f}")

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

ax1.semilogx(cx_w_arr, cx_times_arr, "s--", mfc="none", color=COLORS["crimson"], ms=5.5, label=r"naive $G' = G''$ crossover")
ax1.axhline(wc_4["t_gel"], color=COLORS["cobalt"], lw=1.7, label=f"Winter-Chambon $t_{{\\mathrm{{gel}}}} = {wc_4['t_gel']:.2f}$ min")
ax1.axhline(wc_2["t_gel"], color=COLORS["cerulean"], ls=":", lw=1.5, label=f"2-freq estimate ({wc_2['t_gel']:.2f} min)")
ax1.set(
    xlabel=r"Probe frequency $\omega$ (rad/s)",
    ylabel="Apparent gel time (min)",
    xlim=(0.8, 45.0),
    ylim=(22.0, 36.5),
)
ax1.legend(loc="upper right", fontsize=7.2)
panel_label(ax1, "(a)", "Gel-time crossover frequency drift")

pos_corr = np.nonzero(Gp_corr > 0.0)[0][::6]
ax2.axvspan(w_175, w_cmt.max(), color=COLORS["peach"], alpha=0.75, label=r"$\delta_{\mathrm{raw}} > 175^{\circ}$ inertia zone")
ax2.loglog(w_cmt, Gp_true, "-", color=COLORS["ink"], lw=1.6, label=r"true sample $G'(\omega)$")
ax2.loglog(w_cmt, Gpp_true, "--", color=COLORS["cerulean"], lw=1.3, label=r"true sample $G''(\omega)$")
ax2.loglog(w_cmt[pos_corr], Gp_corr[pos_corr], "o", mfc="none", mec=COLORS["crimson"], ms=4.0, label=r"CMT residual $G'_{\mathrm{corr}}$")
ax2.axvline(w_175, color=COLORS["carmine"], ls=":", lw=1.2)
ax2.set(
    xlabel=r"Angular frequency $\omega$ (rad/s)",
    ylabel=r"Moduli $G',\ G''$ (Pa)",
    xlim=(0.5, 120.0),
    ylim=(4.0e-3, 2.5e2),
)
ax2.legend(loc="upper left", fontsize=7.0)
panel_label(ax2, "(b)", "CMT high-frequency inertia artifact")

show_figure(fig, "sol08_fig1")

assert abs(slopes_T[220][0] - 2.0) < 0.15 and abs(slopes_T[220][1] - 1.0) < 0.10
assert slopes_T[150][0] < 0.50, "At 150 C the sweep probes the rubbery plateau, not terminal flow"
"""
    ),
    md(
        r"""
### Engineering Interpretation — Exercise 3

- **Temperature window selection for single-sweep resin QC:** Notice how `crossover_loglog_scratch` returns `None` at $150\ ^{\circ}\mathrm{C}$ (where $\omega_c$ lies more than two decades *below* the $0.1\ \mathrm{rad/s}$ test floor), detects $\omega_c = 0.182\ \mathrm{rad/s}$ near the bottom edge of the $170\ ^{\circ}\mathrm{C}$ sweep, shifts $\omega_c$ cleanly into mid-window at $200\ ^{\circ}\mathrm{C}$ [$20.2\ \mathrm{rad/s}$], and pushes $\omega_c$ past the top of the $220\ ^{\circ}\mathrm{C}$ sweep (`None`). Correspondingly, at $220\ ^{\circ}\mathrm{C}$ the lowest decade exhibits clean terminal liquid slopes [$d\ln G'/d\ln\omega = 1.99$, $d\ln G''/d\ln\omega = 1.00$], whereas at $150\ ^{\circ}\mathrm{C}$ the lowest decade probes entangled rubbery modes [$d\ln G'/d\ln\omega = 0.14$]. Always choose an isothermal QC temperature where $\omega_c$ lands comfortably between $1$ and $30\ \mathrm{rad/s}$ [here $190$ to $205\ ^{\circ}\mathrm{C}$].

### How to Read the Solution Figure (`sol08_fig1`)

- **Panel (a) — Gel-time crossover frequency drift:** The horizontal solid cobalt line [$23.38\ \mathrm{min}$, 4-frequency Winter-Chambon] and overlapping dotted cerulean line [$23.38\ \mathrm{min}$, 2-frequency Winter-Chambon] define the true frequency-independent percolation threshold. Above them, the dashed crimson squares trace the biased single-frequency $G' = G''$ crossover time across $\omega$ [missing $1.0\ \mathrm{rad/s}$ entirely because $G'$ never reaches $G''$ at $1\ \mathrm{rad/s}$ within the sweep, and falling from $32.1\ \mathrm{min}$ at $3.16\ \mathrm{rad/s}$ to $25.9\ \mathrm{min}$ at $31.62\ \mathrm{rad/s}$].
- **Panel (b) — CMT high-frequency inertia artifact:** To the left of the vertical dotted carmine cutoff $\omega_{175} = 33.9\ \mathrm{rad/s}$, open crimson circles [$G_{\mathrm{corr}}'$] track the solid black true Maxwell storage modulus $G'(\omega)$ up onto its $5.0\ \mathrm{Pa}$ elastic plateau. Inside the shaded peach exclusion zone [$\delta_{\mathrm{raw}} > 175^{\circ}$], residual uncompensated spindle inertia $\Delta(I k_g)\omega^2$ pulls $G_{\mathrm{corr}}'$ sharply downward away from the true plateau until the markers vanish altogether past $79\ \mathrm{rad/s}$ where $G_{\mathrm{corr}}' < 0$.
"""
    ),
]
