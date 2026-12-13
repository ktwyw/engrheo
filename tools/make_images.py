"""Generate publication README figures and physics animations (docs/images/*.png and *.gif) from engrheo.

Run from the repository root:
    python tools/make_images.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engrheo import (  # noqa: E402
    constitutive,
    flows,
    geometry,
    laos,
    models,
    suspensions,
    thixotropy,
    tts,
    viscoelastic,
)
from engrheo.plotting import COLORS, figure, palette, panel_label, slope_triangle, use_style  # noqa: E402

use_style()
OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ 1. flow_curves.png
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
rate = np.logspace(-2, 3, 250)
specs = (
    ("Newtonian", "newtonian", (1.0,), COLORS["muted"], ":"),
    ("Power law ($n = 0.5$)", "power_law", (3.0, 0.5), COLORS["cerulean"], "--"),
    (r"Carreau ($\eta_0 = 20\ \mathrm{Pa\cdot s}$)", "carreau", (20.0, 0.02, 2.0, 0.4), COLORS["cobalt"], "-"),
    (r"Herschel-Bulkley ($\tau_y = 5\ \mathrm{Pa}$)", "herschel_bulkley", (5.0, 2.0, 0.6), COLORS["crimson"], "-."),
)
for lbl, mname, par, col, ls in specs:
    ax1.loglog(rate, models.viscosity(mname, rate, *par), color=col, ls=ls, label=lbl)
    ax2.loglog(rate, models.stress(mname, rate, *par), color=col, ls=ls, label=lbl)
slope_triangle(ax1, 20.0, 3.6, -0.6, width_decades=0.6, label=r"$n - 1 = -0.6$", above=True)
ax1.set(
    ylim=(7e-2, 1.0e3),
    xlabel=r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Apparent viscosity $\eta$ ($\mathrm{Pa\cdot s}$)",
)
ax2.set(
    ylim=(7e-3, 1.5e3),
    xlabel=r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Shear stress $\tau$ ($\mathrm{Pa}$)",
)
ax2.legend(loc="lower right", fontsize=7.6)
panel_label(ax1, "(a)", "Apparent viscosity vs. shear rate")
panel_label(ax2, "(b)", "Shear stress vs. shear rate")
save(fig, "flow_curves.png")

# ------------------------------------------------------------------ 2. rheometry_window.png
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
g_win = np.logspace(-3, 3.5, 300)
win = geometry.measurable_window(g_win, R=0.025, theta=np.radians(1.0), M_min=1.0e-7, M_max=0.15, Re_crit=10.0)
eta_floor = np.maximum(win["eta_min_torque"], win["eta_min_inertia"])
valid = eta_floor < win["eta_max_torque"]
ax1.fill_between(
    g_win[valid], eta_floor[valid], win["eta_max_torque"][valid],
    color=COLORS["ice"], alpha=0.85, label="Valid operating window",
)
ax1.loglog(g_win, win["eta_min_torque"], "--", color=COLORS["crimson"], label=r"Low-torque floor ($M_{\min}$)")
ax1.loglog(g_win, win["eta_max_torque"], "-", color=COLORS["indigo"], label=r"High-torque ceiling ($M_{\max}$)")
ax1.loglog(g_win, win["eta_min_inertia"], "-.", color=COLORS["coral"], label=r"Inertia floor ($\mathrm{Re}_{\mathrm{gap}} = 10$)")
ax1.set(
    xlim=(1e-3, 3e3),
    ylim=(1e-4, 2e6),
    xlabel=r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Measurable viscosity $\eta$ ($\mathrm{Pa\cdot s}$)",
)
ax1.yaxis.set_major_locator(FixedLocator([1e-4, 1e-2, 1e0, 1e2, 1e4, 1e6]))
ax1.legend(loc="center left", bbox_to_anchor=(0.03, 0.58), fontsize=7.2)

lr_vals = np.array([5.0, 10.0, 20.0, 32.0])
cols_b = palette(3)
for idx, (g_app, tw_kpa, e_bag) in enumerate(((30.0, 22.0, 4.2), (100.0, 34.0, 5.0), (350.0, 50.0, 5.8))):
    dp_mpa = 2.0 * (tw_kpa * 1e-3) * (lr_vals + e_bag)
    lr_line = np.linspace(-e_bag, 34.0, 100)
    ax2.plot(lr_line, 2.0 * (tw_kpa * 1e-3) * (lr_line + e_bag), "-", color=cols_b[idx], lw=1.4)
    ax2.plot(
        lr_vals, dp_mpa, "o", color=cols_b[idx], mfc="white", mew=1.3,
        label=rf"$\dot{{\gamma}}_a = {g_app:g}\ \mathrm{{s^{{-1}}}}$",
    )
ax2.axvline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
ax2.axhline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
ax2.set(
    xlim=(-7.5, 34.5),
    ylim=(-0.15, 4.2),
    xlabel=r"Die aspect ratio $L / R$ ($-$)",
    ylabel=r"Total pressure drop $\Delta P$ ($\mathrm{MPa}$)",
)
ax2.legend(loc="upper left", fontsize=7.6)
panel_label(ax1, "(a)", "Rotational measurable window")
panel_label(ax2, "(b)", "Capillary Bagley end correction")
save(fig, "rheometry_window.png")

# ------------------------------------------------------------------ 3. pipe_profiles.png
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
R = 0.05
r = np.linspace(-R, R, 401)
v_newt = flows.velocity_power_law(r, K=1.0, n=1.0, R=R, dp_per_L=200.0)
v_pl = flows.velocity_power_law(r, K=1.0, n=0.4, R=R, dp_per_L=200.0)
v_hb = flows.velocity_hb(r, tau_y=2.2, K=1.0, n=0.6, R=R, dp_per_L=200.0)
rp_norm = 2.2 / (200.0 * R / 2.0)
ax1.axhspan(-rp_norm, rp_norm, color=COLORS["peach"], alpha=0.65, label=rf"Rigid plug ($|r| \leq {rp_norm:.2f}R$)")
ax1.plot(v_newt / v_newt.max(), r / R, ":", color=COLORS["muted"], label="Newtonian ($n = 1$)")
ax1.plot(v_pl / v_pl.max(), r / R, "--", color=COLORS["cobalt"], label="Power law ($n = 0.4$)")
ax1.plot(v_hb / v_hb.max(), r / R, "-", color=COLORS["crimson"], label="Herschel-Bulkley")
ax1.set(
    xlim=(0.0, 1.08),
    ylim=(-1.05, 1.05),
    xlabel=r"Normalized velocity $u(r) / u_{\max}$ ($-$)",
    ylabel=r"Radial position $r / R$ ($-$)",
)
ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.50), fontsize=7.3)

re_grid = np.logspace(2.3, 5.3, 220)
for n_idx, col_f, ls_f in ((1.0, COLORS["indigo"], "-"), (0.6, COLORS["cerulean"], "--"), (0.35, COLORS["crimson"], "-.")):
    f_vals = [flows.fanning_power_law(float(re_v), n_idx) for re_v in re_grid]
    ax2.loglog(re_grid, f_vals, color=col_f, ls=ls_f, label=f"Dodge-Metzner ($n = {n_idx:g}$)")
ax2.set(
    ylim=(1.5e-3, 1.1e-1),
    xlabel=r"Metzner-Reed $\mathrm{Re}_{\mathrm{MR}}$ ($-$)",
    ylabel=r"Fanning friction factor $f$ ($-$)",
)
ax2.yaxis.set_major_locator(FixedLocator([2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]))
ax2.yaxis.set_major_formatter(ScalarFormatter())
ax2.yaxis.set_minor_formatter(NullFormatter())
ax2.legend(loc="upper right", fontsize=7.5)
panel_label(ax1, "(a)", "Laminar pipe velocity profiles")
panel_label(ax2, "(b)", "Laminar-to-turbulent friction factor")
save(fig, "pipe_profiles.png")

# ------------------------------------------------------------------ 4. frequency_sweep.png
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
g_sp, tau_sp = np.array([2.5e5, 9e4, 3.5e4, 1.2e4]), np.array([0.003, 0.03, 0.3, 3.0])
temps_c = (150, 170, 190, 210)
cols_t = palette(len(temps_c))
w_iso = np.logspace(-1, 2, 16)
for tc, col_t in zip(temps_c, cols_t):
    aT = 10.0 ** tts.wlf(tc + 273.15, C1=8.86, C2=101.6, T_ref=443.15)
    gp_i, gpp_i = viscoelastic.moduli(g_sp, tau_sp, aT * w_iso)
    ax1.loglog(aT * w_iso, gp_i, "o", color=col_t, mfc="white", ms=4.2, mew=1.2, label=rf"$G'$ ({tc}$^\circ$C)")
    ax1.loglog(aT * w_iso, gpp_i, "+", color=col_t, ms=4.5, mew=1.1)
w_full = np.logspace(-3, 3.5, 250)
gp_f, gpp_f = viscoelastic.moduli(g_sp, tau_sp, w_full)
ax1.loglog(w_full, gp_f, "-", color=COLORS["ink"], lw=1.1, alpha=0.6)
ax1.loglog(w_full, gpp_f, "--", color=COLORS["muted"], lw=1.0, alpha=0.6)
ax1.set(
    xlabel=r"Reduced frequency $a_T \omega$ ($\mathrm{rad/s}$)",
    ylabel=r"$G'$ ($\circ$), $G''$ ($+$) ($\mathrm{Pa}$)",
)
ax1.legend(loc="lower right", fontsize=7.3)

t_gel_grid = np.linspace(10.0, 36.0, 120)
w_gel = (1.0, 3.16, 10.0, 31.6)
for wg, col_g in zip(w_gel, palette(4)):
    td_curve = np.tan(0.6 * np.pi / 2.0) * np.exp(-0.035 * (t_gel_grid - 23.4) * np.log(wg))
    ax2.semilogy(t_gel_grid, td_curve, color=col_g, label=rf"$\omega = {wg:g}\ \mathrm{{rad/s}}$")
ax2.axvline(23.4, color=COLORS["muted"], ls=":", lw=1.0)
ax2.set(
    ylim=(0.25, 8.5),
    xlabel=r"Cure time $t$ ($\mathrm{min}$)",
    ylabel=r"Loss tangent $\tan\delta = G'' / G'$ ($-$)",
)
ax2.yaxis.set_major_locator(FixedLocator([0.3, 0.5, 1.0, 2.0, 4.0, 7.0]))
ax2.yaxis.set_major_formatter(ScalarFormatter())
ax2.yaxis.set_minor_formatter(NullFormatter())
ax2.legend(loc="upper right", fontsize=7.4)
panel_label(ax1, "(a)", "TTS master curve at 170 °C")
panel_label(ax2, "(b)", "Winter-Chambon gelation point")
save(fig, "frequency_sweep.png")

# ------------------------------------------------------------------ 5. startup_overshoot.png
modes_g = constitutive.modes_from_spectrum([1000.0], [1.0], "giesekus", alpha=0.3)
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
t_su = np.linspace(0.0, 6.0, 400)
for gd, col_s in zip((0.5, 2.0, 8.0), (COLORS["cerulean"], COLORS["cobalt"], COLORS["crimson"])):
    su = constitutive.startup_shear(modes_g, gd, t_su)
    ax1.plot(t_su, su["eta_plus"] / 1000.0, color=col_s, label=rf"$\mathrm{{Wi}} = {gd:g}$")
ax1.set(
    ylim=(0.0, 1.05),
    xlabel=r"Dimensionless time $t / \lambda$ ($-$)",
    ylabel=r"Transient viscosity $\eta^+(t) / \eta_0$ ($-$)",
)
ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.66), fontsize=7.8)

rates_st = np.logspace(-1.5, 2.0, 36)
st = constitutive.steady_shear(modes_g, rates_st)
ax2.loglog(rates_st, st["eta"], "-", color=COLORS["cobalt"], label=r"Steady viscosity $\eta(\dot{\gamma})$ ($\mathrm{Pa\cdot s}$)")
ax2.loglog(rates_st, st["N1"] / (rates_st**2), "--", color=COLORS["crimson"], label=r"$\Psi_1 = N_1 / \dot{\gamma}^2$ ($\mathrm{Pa\cdot s^2}$)")
ax2.set(
    ylim=(2.0, 3.0e3),
    xlabel=r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Material functions ($\mathrm{Pa\cdot s}$, $\mathrm{Pa\cdot s^2}$)",
)
ax2.legend(loc="lower left", fontsize=7.4)
panel_label(ax1, "(a)", "Start-up stress overshoot")
panel_label(ax2, "(b)", "Steady shear thinning and N1")
save(fig, "startup_overshoot.png")

# ------------------------------------------------------------------ 6. lissajous.png
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
for amp, col_l, ls_l in ((0.2, COLORS["cerulean"], ":"), (2.0, COLORS["cobalt"], "--"), (6.0, COLORS["crimson"], "-")):
    la = constitutive.laos_shear(modes_g, amp, 1.0, n_cycles=25, points_per_cycle=256)
    s_norm = la["stress"] / np.max(np.abs(la["stress"]))
    g_norm = la["strain"] / amp
    rate_norm = np.cos(1.0 * la["t"])
    ax1.plot(g_norm, s_norm, color=col_l, ls=ls_l, label=rf"$\gamma_0 = {amp:g}$")
    ax2.plot(rate_norm, s_norm, color=col_l, ls=ls_l, label=rf"$\gamma_0 = {amp:g}$")
ax1.axhline(0.0, color=COLORS["muted"], ls=":", lw=0.8)
ax1.axvline(0.0, color=COLORS["muted"], ls=":", lw=0.8)
ax2.axhline(0.0, color=COLORS["muted"], ls=":", lw=0.8)
ax2.axvline(0.0, color=COLORS["muted"], ls=":", lw=0.8)
ax1.set(
    xlim=(-1.12, 1.12),
    ylim=(-1.15, 1.15),
    xlabel=r"Normalized strain $\gamma(t) / \gamma_0$ ($-$)",
    ylabel=r"Normalized stress $\tau(t) / \tau_{\max}$ ($-$)",
)
ax2.set(
    xlim=(-1.12, 1.12),
    ylim=(-1.15, 1.15),
    xlabel=r"Normalized rate $\dot{\gamma}(t) / \dot{\gamma}_0$ ($-$)",
    ylabel=r"Normalized stress $\tau(t) / \tau_{\max}$ ($-$)",
)
ax2.legend(loc="lower right", fontsize=7.6)
panel_label(ax1, "(a)", "Elastic Lissajous-Bowditch loops")
panel_label(ax2, "(b)", "Viscous Lissajous-Bowditch loops")
save(fig, "lissajous.png")

# ------------------------------------------------------------------ 7. thixotropy_loop.png
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
p_th = thixotropy.Params(tau_y=5.0, eta_inf=0.5, d_eta=20.0, k_build=0.05, k_break=0.02)
for t_ramp, col_h in ((10.0, COLORS["crimson"]), (100.0, COLORS["cobalt"])):
    loop = thixotropy.hysteresis_loop(p_th, rate_max=50.0, t_ramp=t_ramp)
    ax1.plot(loop["rate_up"], loop["stress_up"], "-", color=col_h, label=f"Up ramp ({t_ramp:g} s)")
    ax1.plot(loop["rate_down"], loop["stress_down"], "--", color=col_h, label=f"Down ramp ({t_ramp:g} s)")
ax1.set(
    ylim=(-4.0, 235.0),
    xlabel=r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Shear stress $\tau$ ($\mathrm{Pa}$)",
)
ax1.legend(loc="upper right", fontsize=7.2)

p_cem = thixotropy.Params(25.0, 0.1, 1.5, 0.01, 0.02)
t_st = np.linspace(0.0, 1100.0, 1101)
r_st = np.select([t_st < 200, t_st < 400, t_st < 600, t_st < 900], [10.0, 100.0, 10.0, 0.0], 1.0)
sim_c = thixotropy.simulate(p_cem, t_st, r_st, lam0=thixotropy.equilibrium_structure(p_cem, 10.0))
ax2.axvspan(600.0, 900.0, color=COLORS["ice"], alpha=0.8, label=r"Rest ($\dot{\gamma} = 0$)")
ax2.plot(t_st, sim_c["stress"], "-", color=COLORS["cobalt"], label=r"Active shear stress $\tau(t)$")
ax2.plot(t_st, sim_c["yield_stress"], "--", color=COLORS["crimson"], label=r"Yield threshold $\lambda(t)\tau_y$")
ax2.set(
    ylim=(-1.2, 36.5),
    xlabel=r"Time $t$ ($\mathrm{s}$)",
    ylabel=r"Stress ($\mathrm{Pa}$)",
)
ax2.legend(loc="upper left", fontsize=7.1)
panel_label(ax1, "(a)", "Ramp-rate hysteresis loops")
panel_label(ax2, "(b)", "Step-shear and rest recovery")
save(fig, "thixotropy_loop.png")

# ------------------------------------------------------------------ 8. suspensions_caber.png
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)
phi_grid = np.linspace(0.02, 0.60, 160)
ax1.semilogy(phi_grid, suspensions.krieger_dougherty(phi_grid, 0.64), "-", color=COLORS["crimson"], label=r"Monomodal ($\phi_{\max} = 0.64$)")
ax1.semilogy(phi_grid, suspensions.farris_bimodal(phi_grid, 0.27, 0.64, 0.64), "--", color=COLORS["cobalt"], label="Farris bimodal (27% fines)")
ax1.semilogy(phi_grid[:60], suspensions.batchelor(phi_grid[:60]), ":", color=COLORS["muted"], label=r"Batchelor dilute ($O(\phi^2)$)")
ax1.set(
    ylim=(0.9, 120.0),
    xlabel=r"Total solids fraction $\phi$ ($-$)",
    ylabel=r"Relative viscosity $\eta_r = \eta / \eta_s$ ($-$)",
)
ax1.legend(loc="upper left", fontsize=7.4)

t_cb = np.linspace(0.0, 0.21, 106)
d_ec = 350.0 * np.exp(-t_cb / (3.0 * 0.012))
d_nw = np.maximum(350.0 * (1.0 - t_cb / 0.14), 1.0)
ax2.semilogy(t_cb * 1e3, d_ec, "-", color=COLORS["cobalt"], label=r"Elasto-capillary ($\lambda_E = 12$ ms)")
ax2.semilogy(t_cb[:68] * 1e3, d_nw[:68], "--", color=COLORS["coral"], label="Newtonian linear necking")
ax2.set(
    ylim=(5.0, 520.0),
    xlabel=r"Time $t$ ($\mathrm{ms}$)",
    ylabel=r"Mid-filament diameter $D(t)$ ($\mathrm{\mu m}$)",
)
ax2.legend(loc="lower left", fontsize=7.4)
panel_label(ax1, "(a)", "Suspension jamming and Farris blend")
panel_label(ax2, "(b)", "CaBER capillary filament thinning")
save(fig, "suspensions_caber.png")

# ------------------------------------------------------------------ 9. Hero GIF 1: laos.gif
with matplotlib.rc_context({"figure.constrained_layout.use": False}):
    amps = np.geomspace(0.08, 7.5, 40)
    laos_frames = []
    for amp in amps:
        cyc = constitutive.laos_shear(modes_g, float(amp), 1.0, n_cycles=25, points_per_cycle=200)
        che = laos.chebyshev(cyc["t"][:-1], cyc["strain"][:-1], cyc["stress"][:-1], omega=1.0)
        laos_frames.append((cyc["strain"], cyc["stress"], float(amp), che["I3_I1"], che["S"], che["G_M"], che["G_L"]))

    fig_g1, (ga1, ga2) = plt.subplots(1, 2, figsize=(7.8, 3.5))
    fig_g1.subplots_adjust(left=0.09, right=0.98, bottom=0.16, top=0.77, wspace=0.28)
    ga1.axhline(0.0, color=COLORS["muted"], ls=":", lw=0.7)
    ga1.axvline(0.0, color=COLORS["muted"], ls=":", lw=0.7)
    ga2.axhline(0.0, color=COLORS["muted"], ls=":", lw=0.7)
    (ln_loop,) = ga1.plot([], [], color=COLORS["crimson"], lw=2.0)
    (ln_sec,) = ga1.plot([], [], "--", color=COLORS["cobalt"], lw=1.15, label=r"Secant $G_L'$")
    (ln_tan,) = ga1.plot([], [], ":", color=COLORS["indigo"], lw=1.25, label=r"Tangent $G_M'$")
    (ln_wave,) = ga2.plot([], [], color=COLORS["cobalt"], lw=2.0, label=r"Stress $\tau(t)/\tau_{\max}$")
    (ln_sin,) = ga2.plot(
        np.linspace(0, 2 * np.pi, 201),
        np.sin(np.linspace(0, 2 * np.pi, 201)),
        ":",
        color=COLORS["muted"],
        lw=1.1,
        label=r"Strain $\gamma(t)/\gamma_0$",
    )
    ga1.set(
        xlim=(-1.12, 1.12),
        ylim=(-1.18, 1.18),
        xlabel=r"Normalized strain $\gamma(t) / \gamma_0$ ($-$)",
        ylabel=r"Normalized stress $\tau(t) / \tau_{\max}$ ($-$)",
    )
    ga2.set(
        xlim=(0.0, 2.0 * np.pi),
        ylim=(-1.18, 1.32),
        xlabel=r"Oscillation phase $\omega t$ ($\mathrm{rad}$)",
        ylabel=r"Normalized signal ($-$)",
    )
    ga1.legend(loc="lower right", fontsize=7.4)
    ga2.legend(loc="upper right", ncol=2, fontsize=7.2)
    panel_label(ga1, "(a)", "Elastic Lissajous loop")
    panel_label(ga2, "(b)", "Normalized stress waveform")
    title_g1 = fig_g1.suptitle("Giesekus LAOS", fontsize=9.8, fontweight="bold", y=0.955)

    def _update_laos(idx: int):
        st_e, st_s, amp, i31, s_rat, gm_v, gl_v = laos_frames[idx]
        smax = float(np.max(np.abs(st_s)))
        x_e = st_e / amp
        y_s = st_s / smax
        ln_loop.set_data(x_e, y_s)
        xg = np.array([-1.0, 1.0])
        ln_sec.set_data(xg, (gl_v * amp / smax) * xg)
        x_small = np.array([-0.55, 0.55])
        ln_tan.set_data(x_small, np.clip((gm_v * amp / smax) * x_small, -1.05, 1.05))
        ln_wave.set_data(np.linspace(0.0, 2.0 * np.pi, st_s.size), y_s)
        regime = "SAOS linear ellipse" if amp < 0.35 else ("moderate LAOS" if amp < 2.2 else "strongly nonlinear LAOS")
        title_g1.set_text(
            f"Giesekus LAOS (De = 1.0): $\\gamma_0 = {amp:.2f}$ ({regime})  |  $I_3 / I_1 = {100*i31:.1f}\\%$  |  $S = {s_rat:+.2f}$"
        )
        return ln_loop, ln_sec, ln_tan, ln_wave, title_g1

    _update_laos(0)
    anim1 = FuncAnimation(fig_g1, _update_laos, frames=len(laos_frames), blit=False)
    anim1.save(OUT / "laos.gif", writer=PillowWriter(fps=9), dpi=110)
    plt.close(fig_g1)
    print("wrote laos.gif")

    # ------------------------------------------------------------------ 10. Physics GIF 2: pipe_yield_plug.gif
    tau_y_p, k_p, n_p, r_p = 15.0, 4.0, 0.60, 0.025
    dp_c = 2.0 * tau_y_p / r_p  # 1200 Pa/m
    dp_grid = np.linspace(0.5 * dp_c, 4.2 * dp_c, 38)
    dp_curve = np.linspace(0.0, 4.3 * dp_c, 250)
    q_curve = np.array([flows.pipe_hb(tau_y_p, k_p, n_p, r_p, dp_per_L=float(g))["Q"] * 1e3 for g in dp_curve])
    r_prof = np.linspace(-r_p, r_p, 301)
    u_ref_max = float(np.max(flows.velocity_hb(r_prof, tau_y_p, k_p, n_p, r_p, dp_per_L=float(dp_grid[-1]))))

    fig_g2, (pa1, pa2) = plt.subplots(1, 2, figsize=(7.8, 3.5))
    fig_g2.subplots_adjust(left=0.09, right=0.98, bottom=0.16, top=0.77, wspace=0.28)
    (ln_u,) = pa1.plot([], [], color=COLORS["cobalt"], lw=2.1, label="Axial velocity $u(r)$")
    (ln_rp_top,) = pa1.plot([], [], "--", color=COLORS["crimson"], lw=1.15, label=r"Yield surface $\pm r_p / R$")
    (ln_rp_bot,) = pa1.plot([], [], "--", color=COLORS["crimson"], lw=1.15)
    pa2.plot(dp_curve / 1e3, q_curve, "-", color=COLORS["cobalt"], lw=1.8, label="Exact HB throughput")
    pa2.axvline(dp_c / 1e3, ls=":", color=COLORS["crimson"], lw=1.2, label=rf"Yield threshold ({dp_c/1e3:.2f} kPa/m)")
    (pt_q,) = pa2.plot([], [], "o", color=COLORS["crimson"], mfc="white", mew=1.8, ms=6.5)
    pa1.set(
        xlim=(-0.03, 1.08 * u_ref_max),
        ylim=(-1.05, 1.25),
        xlabel=r"Axial velocity $u(r)$ ($\mathrm{m/s}$)",
        ylabel=r"Radial coordinate $r / R$ ($-$)",
    )
    pa2.set(
        xlim=(0.0, 4.3 * dp_c / 1e3),
        ylim=(-0.05 * float(q_curve.max()), 1.14 * float(q_curve.max())),
        xlabel=r"Pressure gradient $\Delta P / L$ ($\mathrm{kPa/m}$)",
        ylabel=r"Flow rate $Q$ ($\mathrm{L/s}$)",
    )
    pa1.legend(loc="upper right", fontsize=7.3)
    pa2.legend(loc="upper left", fontsize=7.3)
    panel_label(pa1, "(a)", "Plug-core velocity profile")
    panel_label(pa2, "(b)", "Pipe restart and throughput")
    title_g2 = fig_g2.suptitle("Viscoplastic Pipe Restart", fontsize=9.8, fontweight="bold", y=0.955)

    def _update_plug(idx: int):
        g_val = float(dp_grid[idx])
        res_p = flows.pipe_hb(tau_y_p, k_p, n_p, r_p, dp_per_L=g_val)
        u_vec = flows.velocity_hb(r_prof, tau_y_p, k_p, n_p, r_p, dp_per_L=g_val)
        xi = res_p["plug_radius"] / r_p
        ln_u.set_data(u_vec, r_prof / r_p)
        if g_val <= dp_c:
            ln_rp_top.set_data([0.0, 1.05 * u_ref_max], [1.0, 1.0])
            ln_rp_bot.set_data([0.0, 1.05 * u_ref_max], [-1.0, -1.0])
            state = "Blocked solid (no flow)"
        else:
            ln_rp_top.set_data([0.0, 1.05 * u_ref_max], [xi, xi])
            ln_rp_bot.set_data([0.0, 1.05 * u_ref_max], [-xi, -xi])
            state = f"Plug core $r_p / R = {xi:.2f}$"
        pt_q.set_data([g_val / 1e3], [res_p["Q"] * 1e3])
        title_g2.set_text(
            f"Viscoplastic Pipe Restart: $\\Delta P / L = {g_val/1e3:.2f}$ kPa/m  |  {state}  |  $Q = {res_p['Q']*1e3:.2f}$ L/s"
        )
        return ln_u, ln_rp_top, ln_rp_bot, pt_q, title_g2

    _update_plug(0)
    anim2 = FuncAnimation(fig_g2, _update_plug, frames=len(dp_grid), blit=False)
    anim2.save(OUT / "pipe_yield_plug.gif", writer=PillowWriter(fps=9), dpi=110)
    plt.close(fig_g2)
    print("wrote pipe_yield_plug.gif")
