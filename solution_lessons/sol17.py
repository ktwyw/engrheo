"""Worked Solutions — Chapter 17: Capstone — From a Raw Multi-Test Rheometer Export to an Auditable Engineering Report."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(17)
        + r"""

This notebook provides self-verifying worked solutions for all three graded exercises in Chapter 17, quantifying low-rate transient bias on Herschel-Bulkley regression, computing all four steady and oscillatory yield-stress metrics programmatically for packaging/slump engineering decisions, and packaging a production-grade SI rheometer export loader.
"""
    ),
    setup_cell(
        [
            "import io",
            "from engrheo import datasets, fitting, oscillatory",
        ]
    ),
    md(
        r"""
## Exercise 1 — Quantifying Bias from Unfiltered Non-Steady-State Points

**Engineering & Mathematical Strategy:**
In a log-residual Herschel-Bulkley fit $\tau(\dot\gamma) = \tau_y + K\dot\gamma^n$, the lowest shear rates carry the highest leverage on the zero-rate asymptote $\tau_y$ because $K\dot\gamma^n \to 0$ as $\dot\gamma \to 0$. When points 1 and 2 [at $\dot\gamma = 0.010$ and $0.0178\ \mathrm{s^{-1}}$] terminate prior to steady state (`Status = "Steady state not reached"`), their unrelaxed start-up stress [around $25.5\ \mathrm{Pa}$ vs. the true $15\ \mathrm{Pa}$ plateau] pulls $\tau_y$ sharply upward, forces $K$ and $n$ to distort to compensate at intermediate rates, and inflates the residual standard deviation $\sigma$.
"""
    ),
    code(
        r"""raw_lines = open(datasets.path("ketchup_rheometer_export.csv"), encoding="utf-8").read().splitlines()


def parse_raw_blocks(lines: list[str]) -> dict[str, pd.DataFrame]:
    out, i = {}, 0
    while i < len(lines):
        if lines[i].startswith("Test;"):
            name = lines[i].split(";")[1].strip()
            i += 1
            while not lines[i].startswith("Point;"):
                i += 1
            cols = [f"{h.strip()} ({u.strip()})" if u.strip() else h.strip() for h, u in zip(lines[i].split(";"), lines[i + 1].split(";"))]
            j = i + 2
            while j < len(lines) and lines[j].strip():
                j += 1
            out[name] = pd.read_csv(
                io.StringIO("\n".join(lines[i + 2 : j])),
                sep=";",
                decimal=",",
                header=None,
                names=cols,
                na_values=["---"],
            )
            i = j
        else:
            i += 1
    return out


blocks_raw = parse_raw_blocks(raw_lines)
up_all = blocks_raw["Flow curve (up)"].sort_values("Shear rate (1/s)").reset_index(drop=True)
up_ok = up_all[up_all["Status"] == "ok"].reset_index(drop=True)

fit_clean = fitting.fit_flow_curve(up_ok["Shear rate (1/s)"], up_ok["Shear stress (Pa)"], "herschel_bulkley")
fit_unfiltered = fitting.fit_flow_curve(up_all["Shear rate (1/s)"], up_all["Shear stress (Pa)"], "herschel_bulkley")

ci_clean = fit_clean.conf_int()["tau_y"]
ci_unfilt = fit_unfiltered.conf_int()["tau_y"]
width_clean = ci_clean[1] - ci_clean[0]
width_unfilt = ci_unfilt[1] - ci_unfilt[0]

for lbl, f_obj, ci_t in (("Filtered (Status == 'ok')", fit_clean, ci_clean), ("Unfiltered (all 19 pts)", fit_unfiltered, ci_unfilt)):
    print(
        f"{lbl:<26}: tau_y = {f_obj.params['tau_y']:6.2f} Pa (95% CI {ci_t[0]:5.2f} to {ci_t[1]:5.2f} Pa), "
        f"K = {f_obj.params['K']:5.2f}, n = {f_obj.params['n']:.3f}, scatter = {100*f_obj.sigma:5.2f}%"
    )

ty_bias_pa = fit_unfiltered.params["tau_y"] - fit_clean.params["tau_y"]
print(f"Transient artifact bias: +{ty_bias_pa:.2f} Pa on tau_y; CI width expands by {width_unfilt / width_clean:.2f}x; scatter inflates by {fit_unfiltered.sigma / fit_clean.sigma:.2f}x")

assert abs(fit_clean.params["tau_y"] - 15.0) < 0.8
assert ty_bias_pa > 3.5
assert fit_unfiltered.sigma > 6.0 * fit_clean.sigma
assert width_unfilt > 3.0 * width_clean"""
    ),
    md(
        r"""
Retaining the two non-steady-state points biases $\tau_y$ upward by $+3.70\ \mathrm{Pa}$ (to $18.65\ \mathrm{Pa}$, pulling the $95\%$ confidence interval $[16.18,\ 21.11]\ \mathrm{Pa}$ completely clear of the true $15.0\ \mathrm{Pa}$ value), widens the confidence interval by $3.5\times$, and inflates log-residual scatter by $6.6\times$. Excluding them is justified by an objective *instrument* diagnostic (`Steady state not reached`) rather than subjective cherry-picking, and recording the exclusion preserves full auditability.

---

## Exercise 2 — Programmatic Yield-Stress Selection for Bottle Squeeze vs. Plate Retention

**Engineering & Mathematical Strategy:**
We compute all four threshold stresses directly from the parsed datasets without hardcoding any numerical results:
1. **HB upward yield stress** $\tau_{y,\mathrm{up}}$: governs **initiating flow from a rested squeeze bottle**, where undisturbed network bonds must be broken across the bottle nozzle.
2. **HB downward yield stress** $\tau_{y,\mathrm{down}}$: governs **post-dispensing shape retention on a plate**, because ketchup leaving the nozzle has just been sheared at high rates [around $\dot\gamma \sim 50 - 300\ \mathrm{s^{-1}}$] and must resist gravitational shear stress $\tau_{\mathrm{grav}} = \rho g h_{\mathrm{layer}} \sin\theta$ immediately before thixotropic recovery completes.
3. **SAOS flow-point stress** $\tau_f = \lvert G^{\ast}(\gamma_f)\rvert\gamma_f$ at $G' = G''$: measures the oscillatory solid-to-liquid crossover amplitude, serving as a rapid, non-destructive **quality-control fingerprint** of gel network strength between production batches.
4. **SAOS LVE elastic-limit stress** $\tau_{\mathrm{LVE}} = \lvert G^{\ast}(\gamma_{\mathrm{LVE}})\rvert\gamma_{\mathrm{LVE}}$: bounds strictly reversible linear deformation under low-amplitude transport vibration.
"""
    ),
    code(
        r"""# 1. Downward Herschel-Bulkley fit on valid rows
dn_all = blocks_raw["Flow curve (down)"]
dn_ok = dn_all[(dn_all["Status"] == "ok") & dn_all["Shear stress (Pa)"].notna()].sort_values("Shear rate (1/s)").reset_index(drop=True)
fit_down = fitting.fit_flow_curve(dn_ok["Shear rate (1/s)"], dn_ok["Shear stress (Pa)"], "herschel_bulkley")
ci_down = fit_down.conf_int()["tau_y"]

# 2. Oscillatory LVE-limit stress and G'=G'' flow-point crossover stress computed programmatically
amp_ok = blocks_raw["Amplitude sweep"]
amp_ok = amp_ok[amp_ok["Status"] == "ok"].sort_values("Strain (%)").reset_index(drop=True)
strain_frac = amp_ok["Strain (%)"].to_numpy() / 100.0
Gp_a = amp_ok["Storage modulus (Pa)"].to_numpy()
Gpp_a = amp_ok["Loss modulus (Pa)"].to_numpy()
Gstar_a = oscillatory.complex_quantities(2.0 * np.pi * 1.0, Gp_a, Gpp_a)["G_star"]

gamma_lve_val = oscillatory.lve_limit(strain_frac, Gp_a, tolerance=0.05, n_plateau=3)
Gstar_at_lve = float(np.exp(np.interp(np.log(gamma_lve_val), np.log(strain_frac), np.log(Gstar_a))))
tau_lve_val = float(Gstar_at_lve * gamma_lve_val)

gamma_fp_val, G_fp_val = oscillatory.crossover(strain_frac, Gp_a, Gpp_a)
tau_fp_val = float(np.hypot(G_fp_val, G_fp_val) * gamma_fp_val)

tau_true = 15.0
summary_df = pd.DataFrame(
    {
        "Metric": [
            "HB upward tau_y (undisturbed)",
            "HB downward tau_y (post-shear)",
            "SAOS flow point |G*|*gamma_f (G'=G'')",
            "SAOS LVE limit |G*|*gamma_LVE (5% drop)",
        ],
        "Stress (Pa)": [fit_clean.params["tau_y"], fit_down.params["tau_y"], tau_fp_val, tau_lve_val],
        "Diff vs 15 Pa (Pa)": [
            fit_clean.params["tau_y"] - tau_true,
            fit_down.params["tau_y"] - tau_true,
            tau_fp_val - tau_true,
            tau_lve_val - tau_true,
        ],
        "Primary Engineering Role": [
            "Bottle-squeeze initiation",
            "Conservative plate slump check",
            "Batch-to-batch gel QC",
            "Vibration / sedimentation stability",
        ],
    }
)
print(summary_df.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))

# Plate-slump check for a 6 mm mound on a 5-degree sloped plate rim (rho = 1140 kg/m^3)
rho_k, g_acc, h_mound, tilt_deg = 1140.0, 9.80665, 6.0e-3, 5.0
tau_grav = float(rho_k * g_acc * h_mound * np.sin(np.radians(tilt_deg)))
safety_factor_slump = fit_down.params["tau_y"] / tau_grav
theta_crit_deg = float(np.degrees(np.arcsin(fit_down.params["tau_y"] / (rho_k * g_acc * h_mound))))
print(
    f"\nGravitational shear on 6 mm mound at 5 deg tilt: tau_grav = {tau_grav:.2f} Pa "
    f"-> post-shear safety factor = {safety_factor_slump:.2f}x (critical slump tilt = {theta_crit_deg:.1f} deg)"
)

assert tau_lve_val < tau_fp_val < fit_down.params["tau_y"] < fit_clean.params["tau_y"]
assert ci_clean[0] <= tau_true <= ci_clean[1]
assert safety_factor_slump > 1.5

# Diagnostic Figure S17.1: (a) Filtered vs unfiltered HB fit bias; (b) 4-metric programmatic comparison
import matplotlib.ticker as mticker

r_plot = np.logspace(-2.1, 2.55, 200)
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

ax1.loglog(up_ok["Shear rate (1/s)"], up_ok["Shear stress (Pa)"], "o", color=COLORS["cobalt"], mfc="none", ms=4.5, label="Valid upward pts")
bad_up = up_all[up_all["Status"] != "ok"]
ax1.loglog(bad_up["Shear rate (1/s)"], bad_up["Shear stress (Pa)"], "x", color=COLORS["carmine"], ms=6.0, mew=1.5, label="Non-steady pts")
ax1.loglog(r_plot, fit_clean.predict_stress(r_plot), "-", color=COLORS["cobalt"], lw=1.8, label=rf"Filtered HB ($\tau_y = {fit_clean.params['tau_y']:.1f}$ Pa)")
ax1.loglog(r_plot, fit_unfiltered.predict_stress(r_plot), "--", color=COLORS["crimson"], lw=1.7, label=rf"Unfiltered HB ($\tau_y = {fit_unfiltered.params['tau_y']:.1f}$ Pa)")
ax1.axhline(tau_true, color=COLORS["muted"], ls=":", lw=1.0, label="True plateau (15.0 Pa)")
ax1.set(
    xlabel=r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Shear stress $\tau$ (Pa)",
    xlim=(7.0e-3, 400.0),
    ylim=(12.0, 58.0),
)
ax1.set_yticks([12, 15, 20, 30, 40, 55])
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax1.yaxis.set_minor_formatter(mticker.NullFormatter())
ax1.legend(loc="upper left", fontsize=6.7)
panel_label(ax1, "(a)", x=0.96, y=0.14, ha="right")

labels_short = ["LVE limit", "SAOS G'=G''", "HB down", "HB up", "Unfiltered\nHB up"]
vals_all = np.array([tau_lve_val, tau_fp_val, fit_down.params["tau_y"], fit_clean.params["tau_y"], fit_unfiltered.params["tau_y"]])
ci_lows = np.array([0.0, 0.0, fit_down.params["tau_y"] - ci_down[0], fit_clean.params["tau_y"] - ci_clean[0], fit_unfiltered.params["tau_y"] - ci_unfilt[0]])
ci_highs = np.array([0.0, 0.0, ci_down[1] - fit_down.params["tau_y"], ci_clean[1] - fit_clean.params["tau_y"], ci_unfilt[1] - fit_unfiltered.params["tau_y"]])
y_idx = np.arange(len(labels_short))

ax2.axvline(tau_true, color=COLORS["carmine"], ls="--", lw=1.3, label="True 15.0 Pa")
ax2.barh(y_idx, vals_all, height=0.50, color=palette(5), alpha=0.82)
ax2.errorbar(vals_all[2:], y_idx[2:], xerr=[ci_lows[2:], ci_highs[2:]], fmt="none", ecolor=COLORS["ink"], elinewidth=1.2, capsize=3.0)
ax2.set_yticks(y_idx, labels_short)
ax2.set(
    xlabel="Programmatically computed stress (Pa)",
    ylabel="Protocol / filtering choice",
    xlim=(0.0, 28.0),
)
ax2.legend(loc="lower right", fontsize=7.2)
panel_label(ax2, "(b)", x=0.96, y=0.95, ha="right")

show_figure(fig, "sol17_fig1")"""
    ),
    md(
        r"""
---

## Exercise 3 — Reusable Production Loader `load_export(path)`

**Engineering & Mathematical Strategy:**
A production batch-release script should accept a filesystem `path`, split every `Test;` block, convert non-SI engineering columns [`Viscosity (mPa·s)` $\to$ `Viscosity (Pa·s)`, `Strain (%)` $\to$ `Strain (-)`], verify internal viscosity consistency $\eta = \tau / \dot\gamma$ automatically whenever steady-shear columns are present, drop non-`ok` or incomplete rows into an explicit human-readable exclusion audit list, and return clean zero-indexed SI DataFrames.
"""
    ),
    code(
        r"""def load_export(path: str) -> tuple[dict[str, pd.DataFrame], list[str]]:
    lines = open(path, encoding="utf-8").read().splitlines()
    raw_map = parse_raw_blocks(lines)
    clean_tables: dict[str, pd.DataFrame] = {}
    excluded_log: list[str] = []

    for test_name, df_in in raw_map.items():
        df = df_in.copy()
        if "Viscosity (mPa·s)" in df.columns:
            df["Viscosity (Pa·s)"] = df.pop("Viscosity (mPa·s)") / 1000.0
        if "Strain (%)" in df.columns:
            df["Strain (-)"] = df.pop("Strain (%)") / 100.0

        bad = (df["Status"] != "ok") | df.isna().any(axis=1)
        for pt, st in zip(df.loc[bad, "Point"], df.loc[bad, "Status"]):
            excluded_log.append(f"{test_name}, point {int(pt)}: {st}")

        df_clean = df.loc[~bad].reset_index(drop=True)
        if {"Shear rate (1/s)", "Shear stress (Pa)", "Viscosity (Pa·s)"}.issubset(df_clean.columns):
            rel_chk = np.max(
                np.abs(df_clean["Viscosity (Pa·s)"] - df_clean["Shear stress (Pa)"] / df_clean["Shear rate (1/s)"])
                / (df_clean["Shear stress (Pa)"] / df_clean["Shear rate (1/s)"])
            )
            if rel_chk > 1e-3:
                raise ValueError(f"SI viscosity consistency check failed in block {repr(test_name)}: {rel_chk:.2e}")
        clean_tables[test_name] = df_clean

    return clean_tables, excluded_log


si_data, audit_items = load_export(datasets.path("ketchup_rheometer_export.csv"))
print("Clean row counts per test:", {k: len(v) for k, v in si_data.items()})
print("Excluded audit entries:")
for entry in audit_items:
    print("  - " + entry)

assert {k: len(v) for k, v in si_data.items()} == {
    "Amplitude sweep": 21,
    "Frequency sweep": 16,
    "Flow curve (up)": 17,
    "Flow curve (down)": 18,
}
assert "Strain (-)" in si_data["Amplitude sweep"].columns and "Strain (%)" not in si_data["Amplitude sweep"].columns
assert "Viscosity (Pa·s)" in si_data["Flow curve (up)"].columns and "Viscosity (mPa·s)" not in si_data["Flow curve (up)"].columns
assert len(audit_items) == 3"""
    ),
    md(
        r"""
### Key Takeaway from Figure S17.1 and `load_export`

Figure S17.1 demonstrates both halves of defensible industrial rheometry: **data hygiene** [panel a, where two instrument-flagged non-steady points distort $\tau_y$ from $14.95\ \mathrm{Pa}$ to $18.65\ \mathrm{Pa}$] and **protocol specificity** [panel b, where four physically distinct thresholds on the same sample span $0.41$ to $14.95\ \mathrm{Pa}$]. Wrapping unit normalization, internal consistency assertions, and exclusion logging inside `load_export(path)` ensures that every future batch report is reproducible from raw export to engineering decision.
"""
    ),
]
