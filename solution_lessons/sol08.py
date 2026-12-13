"""Worked Solutions for Chapter 08: Oscillatory Rheology (SAOS)."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(8)
        + r"""

## Exercise 1 — Two-Frequency Winter-Chambon Robustness vs. Single-Frequency Crossover Bias (`Verify`)

**Engineering & Mathematical Strategy:**  
At $t = t_{\mathrm{gel}}$, Eq. (8.5) requires $\tan\delta(t_{\mathrm{gel}}, \omega) = \tan(n\pi/2)$ across *every* frequency simultaneously. Two widely separated frequencies $\omega \in \{1.0, 31.62\}\ \mathrm{rad/s}$ spanning $1.5$ decades intersect at a steep angle in $(\ln \tan\delta, t)$ space, making $t_{\mathrm{gel}}$ insensitive to $1$ to $2\%$ modulus noise. By contrast, single-frequency $G' = G''$ where $\tan\delta = 1$ occurs after $t_{\mathrm{gel}}$ whenever $n > 0.5$, drifting systematically with $\omega$.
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
## Exercise 2 — Combined-Motor-Transducer Rotor-Inertia Artifact (`Diagnose`)

**Engineering & Mathematical Strategy:**  
From Eq. (8.3), a CMT spindle with total inertia factor $I k_g = 0.020\ \mathrm{Pa\cdot s^2}$ yields raw in-phase stiffness $G_{\mathrm{uncorr}}'(\omega) = G_{\mathrm{true}}'(\omega) - I k_g \omega^2$ and raw phase angle $\delta_{\mathrm{raw}}(\omega) = \operatorname{atan2}(G_{\mathrm{true}}'', G_{\mathrm{uncorr}}') \in [0^{\circ}, 180^{\circ}]$. Even after firmware subtracts $96\%$ of $I k_g \omega^2$, leaving residual $\Delta(I k_g) = 8.0\times 10^{-4}\ \mathrm{Pa\cdot s^2}$, once $\delta_{\mathrm{raw}} > 175^{\circ}$ the inertial torque exceeds $11.4\times$ the viscous torque and overwhelms $G_{\mathrm{true}}'$, causing $G_{\mathrm{corr}}'$ to collapse and turn negative.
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
print(f"Max relative error in G'_corr: {100*max_err_safe:.2f} % for delta_raw <= 175 deg vs. {100*max_err_unsafe:.1f} % above 175 deg")

assert 25.0 < w_175 < 45.0
assert max_err_safe < 0.25
assert max_err_unsafe > 1.50
assert np.any(Gp_corr[~safe_mask] < 0.0)
"""
    ),
    md(
        r"""
## Exercise 3 — Order-Invariant Log-Log Crossover & Unshifted Terminal Slope Audit (`Extend`)

**Engineering & Mathematical Strategy:**  
Sorting $\omega, G', G''$ by ascending $\omega$ makes crossover detection invariant to whether the rheometer swept frequencies upward or downward. Where $d_i = \ln G_i' - \ln G_i''$ changes sign on $[i, i+1]$, linear interpolation fraction $f = d_i / (d_i - d_{i+1})$ gives $\ln\omega_c = \ln\omega_i + f(\ln\omega_{i+1} - \ln\omega_i)$. Comparing lowest-decade slopes at $220\ ^{\circ}\mathrm{C}$ where $\omega \tau_{\max} \ll 1$ versus $150\ ^{\circ}\mathrm{C}$ where $\omega \tau_{\max} \gg 1$ confirms that terminal slopes $2$ and $1$ appear only when the experimental window probes times much longer than $\tau_{\max}(T)$. Figure `sol08_fig1` summarizes both the single-frequency gel-time drift and the CMT $\delta_{\mathrm{raw}} > 175^{\circ}$ inertia cutoff.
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

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

ax1.semilogx(cx_w_arr, cx_times_arr, "s--", mfc="none", color=COLORS["crimson"], ms=5.5, label=r"naive $G' = G''$ crossover")
ax1.axhline(wc_4["t_gel"], color=COLORS["cobalt"], lw=1.7, label=f"Winter-Chambon $t_{{\\mathrm{{gel}}}} = {wc_4['t_gel']:.2f}$ min")
ax1.axhline(wc_2["t_gel"], color=COLORS["cerulean"], ls=":", lw=1.5, label=f"2-freq estimate ({wc_2['t_gel']:.2f} min)")
ax1.set(xlabel=r"Probe frequency $\omega$ (rad/s)", ylabel="Apparent gel time (min)", xlim=(0.8, 45.0), ylim=(22.0, 36.8))
ax1.legend(loc="upper right", fontsize=7.2)
panel_label(ax1, "(a)", x=0.04, y=0.95)

pos_corr = np.nonzero(Gp_corr > 0.0)[0][::6]
ax2.axvspan(w_175, w_cmt.max(), color=COLORS["peach"], alpha=0.75, label=r"$\delta_{\mathrm{raw}} > 175^{\circ}$ inertia zone")
ax2.loglog(w_cmt, Gp_true, "-", color=COLORS["ink"], lw=1.6, label=r"true sample $G'(\omega)$")
ax2.loglog(w_cmt, Gpp_true, "--", color=COLORS["cerulean"], lw=1.3, label=r"true sample $G''(\omega)$")
ax2.loglog(w_cmt[pos_corr], Gp_corr[pos_corr], "o", mfc="none", mec=COLORS["crimson"], ms=4.0, label=r"CMT residual $G'_{\mathrm{corr}}$")
ax2.axvline(w_175, color=COLORS["carmine"], ls=":", lw=1.2)
ax2.set(xlabel=r"Angular frequency $\omega$ (rad/s)", ylabel=r"Moduli $G',\ G''$ (Pa)", xlim=(0.5, 120.0), ylim=(4e-3, 2.0e2))
ax2.legend(loc="upper left", fontsize=7.0)
panel_label(ax2, "(b)", x=0.88, y=0.18)

show_figure(fig, "sol08_fig1")

assert abs(slopes_T[220][0] - 2.0) < 0.15 and abs(slopes_T[220][1] - 1.0) < 0.10
assert slopes_T[150][0] < 0.50, "At 150 C the sweep probes the rubbery plateau, not terminal flow"
"""
    ),
]
