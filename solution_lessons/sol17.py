"""Worked Solutions — Chapter 17: Capstone — From a Raw Multi-Test Rheometer Export to an Auditable Engineering Report."""

from __future__ import annotations

from lessons._shared import code, md, setup_cell, solution_header

CELLS = [
    md(
        solution_header(17)
        + r"""

This self-study tutor guide presents step-by-step worked solutions for all three graded capstone exercises in Chapter 17, completing an end-to-end industrial rheology quality-assurance pipeline:

1. **Exercise 1 (`[Verify]`)** quantifies how retaining two instrument-flagged non-steady-state startup points biases Herschel-Bulkley yield-stress regression, distorts $(K, n)$, and invalidates confidence intervals.
2. **Exercise 2 (`[Diagnose]`)** computes all four oscillatory and steady-shear threshold stresses programmatically from raw blocks, maps each metric to its governing mechanical failure mode (squeeze initiation, tilted-plate slump retention, batch gel QC, and transit vibration), and builds a two-panel audit chart.
3. **Exercise 3 (`[Extend]`)** packages block splitting, European-locale decimal conversion, strict SI column replacement, internal viscometric consistency verification, and exclusion logging into a reusable production loader `load_export(path)`.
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
## Exercise 1 — [Verify] Quantifying Bias from Unfiltered Non-Steady-State Points

### Engineering & Mathematical Strategy

In a logarithmic-residual Herschel-Bulkley fit $\tau(\dot\gamma) = \tau_y + K\dot\gamma^n$ minimizing $\sum [\ln((\tau_y + K\dot\gamma_i^n)/\tau_i)]^2$, sensitivity to $\tau_y$ equals $1 / (\tau_y + K\dot\gamma_i^n)$, which peaks at the lowest shear rates where $K\dot\gamma_i^n \to 0$. In `ketchup_rheometer_export.csv`, points $1$ and $2$ of `Flow curve (up)` [at $\dot\gamma = 0.0100$ and $0.0178\ \mathrm{s^{-1}}$] carry `Status = "Steady state not reached"` because per-point dwell ended during startup stress overshoot [around $25.5\ \mathrm{Pa}$ vs. the equilibrated $15\ \mathrm{Pa}$ plateau]. Retaining those two rows pulls $\tau_y$ upward, forces $K$ downward and $n$ upward to compensate across mid-rates, and inflates residual scatter $\sigma$ and Wald covariance bounds.
"""
    ),
    code(
        r"""with open(datasets.path("ketchup_rheometer_export.csv"), encoding="utf-8") as fh:
    raw_lines = fh.read().splitlines()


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
### Engineering Interpretation

1. **Correlated three-parameter distortion:** Retaining the two non-steady points biases $\tau_y$ upward by $+3.70\ \mathrm{Pa}$ [+$24.7\%$, from $14.95$ to $18.65\ \mathrm{Pa}$, shifting the unfiltered $95\%$ CI $[16.18, 21.11]\ \mathrm{Pa}$ completely clear of the true $15.00\ \mathrm{Pa}$ generating value], depresses consistency $K$ by $60\%$ [from $4.67$ down to $1.85\ \mathrm{Pa\cdot s^n}$], and artificially steepens flow exponent $n$ from $0.341$ to $0.495$. Notice the vital statistical lesson: a $95\%$ confidence interval quantifies random-noise uncertainty *assuming the model is unbiased*; it offers zero protection against systematic non-steady-state experimental bias.
2. **Objective quality gating with full auditability:** Log-residual scatter inflates by $6.63\times$ [from $1.96\%$ to $13.04\%$] and confidence-interval width widens by $3.51\times$ when the non-equilibrated rows are retained. Filtering on `Status == "ok"` relies on an objective, pre-registered instrument equilibration diagnostic rather than subjective visual cherry-picking, while printing the excluded rows in the audit report prompts the rheologist to lengthen per-point dwell times [$t_{\mathrm{dwell}} \gtrsim 100\ \mathrm{s}$ at $0.01\ \mathrm{s^{-1}}$] in future SOP revisions.

---

## Exercise 2 — [Diagnose] Programmatic Yield-Stress Selection for Bottle Squeeze vs. Plate Retention

### Engineering & Mathematical Strategy

We compute all four physical threshold stresses programmatically from `blocks_raw` and map each to its governing mechanical balance:
1. **HB upward yield stress** [denoted $\tau_{y,\mathrm{up}}$]: governs **bottle-squeeze initiation** from an undisturbed rest state.
2. **HB downward yield stress** [denoted $\tau_{y,\mathrm{down}}$]: governs **post-dispensing plate-slump retention** right after high-rate nozzle shear. For a mound of thickness $h_{\mathrm{layer}} = 6.0\ \mathrm{mm}$ and density $\rho = 1140\ \mathrm{kg\cdot m^{-3}}$ on a plate tilted by $\theta = 5.0^{\circ}$, basal gravitational shear stress is

   $$\tau_{\mathrm{grav}}(\theta) = \rho g h_{\mathrm{layer}} \sin\theta, \qquad \mathrm{SF}_{\mathrm{slump}} = \frac{\tau_{y,\mathrm{down}}}{\tau_{\mathrm{grav}}(\theta)}, \qquad \theta_{\mathrm{crit}} = \arcsin\left(\frac{\tau_{y,\mathrm{down}}}{\rho g h_{\mathrm{layer}}}\right)$$

3. **SAOS flow-point stress** [where $\tau_f = \lvert G^{\ast}(\gamma_f)\rvert\gamma_f$ at $G' = G''$]: rapid non-destructive **batch-to-batch gel QC fingerprint**.
4. **SAOS five-percent LVE elastic-limit stress** [where $\tau_{\mathrm{LVE}} = \lvert G^{\ast}(\gamma_{\mathrm{LVE}})\rvert\gamma_{\mathrm{LVE}}$ at $5\%$ modulus drop]: bounds strictly reversible elastic deformation under **transit vibration and shelf storage**, requiring `Strain (%)` to be converted to dimensionless fraction $\gamma = \gamma_{\%} / 100$ before multiplying by $\lvert G^{\ast}\rvert$ in $\mathrm{Pa}$.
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

# Diagnostic Figure S17.1: (a) Filtered vs unfiltered HB fit bias; (b) 5-bar programmatic comparison
import matplotlib.ticker as mticker

r_plot = np.logspace(-2.1, 2.55, 200)
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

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
    ylim=(11.5, 65.0),
)
ax1.set_yticks([12, 15, 20, 30, 40, 60])
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax1.yaxis.set_minor_formatter(mticker.NullFormatter())
ax1.legend(loc="upper left", fontsize=6.6)
panel_label(ax1, "(a)", "Non-steady artifact fit bias")

labels_short = ["LVE limit", "SAOS $G' = G''$", "HB down", "HB up", "Unfiltered\nHB up"]
vals_all = np.array([tau_lve_val, tau_fp_val, fit_down.params["tau_y"], fit_clean.params["tau_y"], fit_unfiltered.params["tau_y"]])
ci_lows = np.array([0.0, 0.0, fit_down.params["tau_y"] - ci_down[0], fit_clean.params["tau_y"] - ci_clean[0], fit_unfiltered.params["tau_y"] - ci_unfilt[0]])
ci_highs = np.array([0.0, 0.0, ci_down[1] - fit_down.params["tau_y"], ci_clean[1] - fit_clean.params["tau_y"], ci_unfilt[1] - fit_unfiltered.params["tau_y"]])
y_idx = np.arange(len(labels_short))

ax2.axvline(tau_true, color=COLORS["carmine"], ls="--", lw=1.3, label="True 15.0 Pa")
ax2.barh(y_idx, vals_all, height=0.50, color=palette(5), alpha=0.82)
ax2.errorbar(
    vals_all[2:],
    y_idx[2:],
    xerr=[ci_lows[2:], ci_highs[2:]],
    fmt="none",
    ecolor=COLORS["ink"],
    elinewidth=1.2,
    capsize=3.0,
    label="95% Wald CI",
)
ax2.set_yticks(y_idx, labels_short)
ax2.set(
    xlabel="Programmatically computed stress (Pa)",
    xlim=(0.0, 28.0),
)
ax2.legend(loc="lower right", fontsize=6.8)
panel_label(ax2, "(b)", "Multi-protocol stress audit")

show_figure(fig, "sol17_fig1")"""
    ),
    md(
        r"""
### Engineering Interpretation

1. **Why protocol matching matters quantitatively:** On a $5.0^{\circ}$ sloped plate rim, a $6.0\ \mathrm{mm}$ ketchup mound experiences basal gravitational shear $\tau_{\mathrm{grav}} = 5.85\ \mathrm{Pa}$. Had a packaging or formulation engineer mistakenly inserted the oscillatory crossover stress $\tau_f = 5.20\ \mathrm{Pa}$ into the slump criterion, they would have falsely concluded that the mound slides down the rim [since $5.20 < 5.85\ \mathrm{Pa}$], overlooking that $\tau_f$ only marks $2.93\%$ first-harmonic modulus crossover rather than continuous gravitational flow. Using the physically governing post-shear dynamic yield stress $\tau_{y,\mathrm{down}} = 13.51\ \mathrm{Pa}$ confirms a $2.31\times$ anti-slump safety factor, holding firm up to a critical plate tilt of $\theta_{\mathrm{crit}} = 11.6^{\circ}$.
2. **Built-in threshold ordering check:** Across structured colloidal and fibrous gels, the monotonic hierarchy $\tau_{\mathrm{LVE}} < \tau_f < \tau_{y,\mathrm{down}} \le \tau_{y,\mathrm{up}}$ [$0.41 < 5.20 < 13.51 < 14.95\ \mathrm{Pa}$] provides an automatic cross-protocol sanity check that immediately exposes $100\times$ percent-strain bugs or corrupted low-rate regressions.

### How to Read the Solution Figure (`Figure S17.1`)

- **Panel (a) — Visual Diagnosis of Startup Timeout Bias:** Plotted across clean logarithmic stress ticks $[12, 15, 20, 30, 40, 60]\ \mathrm{Pa}$, the unfiltered Herschel-Bulkley fit (dashed crimson curve) is pulled upward by the two carmine `x` startup transients near $25.5\ \mathrm{Pa}$ at $0.010 - 0.018\ \mathrm{s^{-1}}$, causing it to overshoot accurate equilibrated points across $0.03 - 0.5\ \mathrm{s^{-1}}$ and plateau artificially at $18.6\ \mathrm{Pa}$ well above the dotted $15.0\ \mathrm{Pa}$ ground-truth line. Filtering on `Status == "ok"` (solid cobalt curve) tracks every valid observation smoothly onto the $15.0\ \mathrm{Pa}$ plateau.
- **Panel (b) — Multi-Protocol and Data-Hygiene Bar Audit:** Horizontal bars compare all four clean physical thresholds (`LVE limit`, `SAOS G' = G''`, `HB down`, `HB up`) alongside the biased `Unfiltered HB up` estimate against the vertical dashed carmine $15.0\ \mathrm{Pa}$ reference. `HB up` [at $14.95\ \mathrm{Pa}$] lands directly on the benchmark with tight symmetric error bars, `HB down` [at $13.51\ \mathrm{Pa}$] quantifies $9.6\%$ post-shear thixotropic softening, and `Unfiltered HB up` [at $18.65\ \mathrm{Pa}$] sits completely to the right of the true value with wide error bars that fail to cover $15.0\ \mathrm{Pa}$.

---

## Exercise 3 — [Extend] Reusable Production Loader `load_export(path)`

### Engineering & Mathematical Strategy

A production LIMS ingestion function `load_export(path)` enforces four invariants at the data boundary:
1. **In-place SI column replacement:** Pop raw `Viscosity (mPa·s)` and `Strain (%)` columns and replace them with `Viscosity (Pa·s)` [divided by $1000$] and `Strain (-)` [divided by $100$] so unscaled columns cannot leak downstream.
2. **Explicit exclusion audit list:** Strip rows where `Status != "ok"` or any entry is `NaN`, resetting clean indices to `0..N-1` and recording `"<Test>, point <N>: <Status>"` in `excluded_log`.
3. **Fail-fast viscometric consistency check:** Assert Eq. (17.6) to relative tolerance $10^{-3}$ automatically on every steady-shear table.
"""
    ),
    code(
        r"""def load_export(path: str) -> tuple[dict[str, pd.DataFrame], list[str]]:
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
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
### Engineering Interpretation

1. **Eliminating silent unit bugs at ingestion:** Popping `Strain (%)` and `Viscosity (mPa·s)` while asserting $\eta_{\mathrm{SI}} = \tau / \dot\gamma$ across both `Flow curve (up)` [$17$ clean points] and `Flow curve (down)` [$18$ clean points] guarantees strict SI inputs for every downstream fitter. By removing the unscaled columns completely rather than retaining parallel percent and fraction columns, `load_export` makes downstream unit-mixup bugs structurally impossible even when new analysts write custom plotting or regression scripts against the cleaned dictionary.
2. **End-to-end auditability across the product lifecycle:** Returning `(clean_tables, excluded_log)` as an atomic tuple ensures that all three exclusions (`Flow curve (up)` points $1$ and $2$ for non-steady timeout, plus `Flow curve (down)` point $7$ for failed torque measurement) remain permanently attached to batch QC certificates, LIMS database records, and customer specification reports. Whenever exclusion counts drift upward across successive production campaigns, QA engineers receive an immediate early warning of sample loading issues, edge drying, or insufficient low-rate dwell times before biased regressions ever reach release specifications.
"""
    ),
]
