"""Chapter 17 — Capstone: From a Raw Multi-Test Rheometer Export to an Auditable Engineering Report."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(17)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Industrial rheology rarely begins with a clean two-column NumPy array in SI units. A commercial rotational rheometer executing an automated quality-control or formulation sequence typically exports a single locale-formatted text file bundling multiple test blocks—for example, an oscillatory amplitude sweep, an oscillatory frequency sweep, an upward steady-shear ramp, and a downward steady-shear ramp—separated by instrument metadata lines, unit sub-headers (`%`, `mPa·s`), European decimal commas (`25,0 °C`), missing-value placeholders (`---`), and per-point status flags (`Steady state not reached`, `Measurement failed`).

Turning that raw instrument export into a defensible engineering specification requires an **auditable end-to-end pipeline**: deterministic block parsing, explicit SI unit normalization, automated quality-control filtering with a complete exclusion log, cross-protocol rheological synthesis (oscillatory LVE/flow-point diagnostics vs. steady viscoplastic flow curves and thixotropic breakdown), and uncertainty-quantified reporting where every quoted yield-stress metric states its exact experimental protocol.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Synthesize small-amplitude oscillatory shear (SAOS) weak-gel criteria [$G' > G''$, $\tan\delta < 1$, power-law slope $d\ln G'/d\ln\omega \ll 1$], oscillatory LVE and $G' = G''$ flow-point stresses [$\tau_f = \lvert G^{\ast}\rvert\gamma_f = \sqrt{2}\ G_f\ \gamma_f$], upward/downward Herschel-Bulkley flow curves, and thixotropic hysteresis loop areas into a coherent material specification.
- **Algorithmic & Practical:** Build a state-machine parser for multi-block European-locale CSV exports, normalize `%` and `mPa·s` columns into strict SI units, filter non-steady-state and failed readings into an explicit audit log, and generate a reproducible Markdown engineering report directly from code.
- **Verification:** Audit internal unit consistency $\eta_{\mathrm{SI}} = \tau / \dot\gamma$, verify log-log LVE and crossover interpolations from scratch against `engrheo.oscillatory`, and benchmark four distinct yield/threshold stress estimates against the known generating parameters of a Tier-2 synthetic benchmark dataset.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Oscillatory At-Rest Network Characterization: LVE Limit, Weak-Gel Dispersion, and Flow Point

Under sinusoidal shear strain $\gamma(t) = \gamma_0 \sin(\omega t)$, the linear-viscoelastic (LVE) storage modulus $G'(\omega)$ and loss modulus $G''(\omega)$ define the complex modulus magnitude $\lvert G^{\ast}(\omega)\rvert$ and loss tangent $\tan\delta(\omega)$:

$$\lvert G^{\ast}(\omega)\rvert = \sqrt{(G')^2 + (G'')^2}, \qquad \tan\delta(\omega) = \frac{G''(\omega)}{G'(\omega)} \tag{17.1}$$

A structured physical dispersion at rest (such as tomato ketchup, mayonnaise, or concentrated pigment paste) behaves as a **weak physical gel** when $G'(\omega) > G''(\omega)$ [so $\tan\delta < 1$] across decades of angular frequency $\omega$ with a small power-law exponent $G'(\omega) \propto \omega^{\beta}$ [typically $\beta \approx 0.05 - 0.20$], valid provided the frequency sweep strain amplitude $\gamma_{\mathrm{freq}}$ lies within the LVE plateau $\gamma_{\mathrm{freq}} \le \gamma_{\mathrm{LVE}}$.

In an amplitude sweep at fixed $\omega_0$, two stress thresholds bracket progressive breakdown of the rest network:
1. **LVE elastic-limit stress** $\tau_{\mathrm{LVE}}$: defined at the strain $\gamma_{\mathrm{LVE}}$ where $G'(\gamma_0)$ drops by a specified tolerance $\alpha_{\mathrm{tol}} = 5\%$ below its low-strain plateau $G_{\mathrm{LVE}}'$:

   $$G'(\gamma_{\mathrm{LVE}}) = (1 - \alpha_{\mathrm{tol}})G_{\mathrm{LVE}}', \qquad \tau_{\mathrm{LVE}} = \lvert G^{\ast}(\gamma_{\mathrm{LVE}})\rvert\ \gamma_{\mathrm{LVE}} \tag{17.2}$$

2. **Oscillatory flow-point stress** $\tau_f$: defined at the crossover strain $\gamma_f$ where $G'(\gamma_f) = G''(\gamma_f) = G_f$, marking transition from solid-like [$G' > G''$] to liquid-like [$G'' > G'$] first-harmonic response:

   $$\tau_f = \lvert G^{\ast}(\gamma_f)\rvert\ \gamma_f = \sqrt{2}\ G_f\ \gamma_f \tag{17.3}$$

### 2.2 Steady-Shear Viscoplasticity, Start-Up Transients, and Thixotropic Hysteresis

Once continuously flowing at $\dot\gamma > 0$, structured suspensions follow the **Herschel-Bulkley** constitutive model fitted via log-stress residuals $r_i = \ln[\tau_{\mathrm{HB}}(\dot\gamma_i) / \tau_i]$:

$$\tau_{\mathrm{HB}}(\dot\gamma) = \tau_y + K\dot\gamma^n \qquad (\dot\gamma > 0) \tag{17.4}$$

At ultra-low shear rates where $\dot\gamma \lesssim 0.03\ \mathrm{s^{-1}}$, accumulating even $\gamma = \dot\gamma\ t_{\mathrm{dwell}} \sim 1$ strain unit of structural equilibration requires dwell times exceeding $30 - 100\ \mathrm{s}$ per point. If the instrument steps forward before stress relaxation finishes, it flags `Steady state not reached` and records an inflated transient stress that artificially biases $\tau_y$ upward if retained.

Comparing the valid upward ramp $\tau_{\mathrm{up}}(\dot\gamma)$ (undisturbed structure) against the subsequent downward ramp $\tau_{\mathrm{down}}(\dot\gamma)$ (sheared structure) quantifies structural breakdown via both the relative drop in dynamic yield stress $(\tau_{y,\mathrm{down}} - \tau_{y,\mathrm{up}}) / \tau_{y,\mathrm{up}}$ and the enclosed hysteresis loop power density:

$$A_{\mathrm{loop}} = \frac{1}{2}\left\lvert \sum_{k=1}^{M} \left(\dot\gamma_k\ \tau_{k+1} - \dot\gamma_{k+1}\ \tau_k\right) \right\rvert \approx \int_{\dot\gamma_{\min}}^{\dot\gamma_{\max}} \left[\tau_{\mathrm{up}}(\dot\gamma) - \tau_{\mathrm{down}}(\dot\gamma)\right] d\dot\gamma \tag{17.5}$$

### 2.3 Dimensional & Internal-Consistency Audit Relation

Every imported steady-shear block reporting stress $\tau$ in Pa, shear rate $\dot\gamma$ in $\mathrm{s^{-1}}$, and viscosity in $\mathrm{mPa\cdot s}$ must satisfy the internal identity

$$\eta_{\mathrm{SI}} = 10^{-3}\ \eta_{\mathrm{mPa\cdot s}} = \frac{\tau}{\dot\gamma} \tag{17.6}$$

to within instrument rounding digits before any constitutive regression is performed.

### Notation & SI Units

| Symbol | Meaning | SI Unit |
| :--- | :--- | :--- |
| $\gamma_0,\ \gamma_{\mathrm{LVE}},\ \gamma_f$ | Strain amplitude, $5\%$ LVE limit strain, and $G' = G''$ flow-point strain | dimensionless (fraction) |
| $\omega,\ G',\ G'',\ \lvert G^{\ast}\rvert$ | Angular frequency, storage, loss, and complex modulus magnitude | $\mathrm{rad\cdot s^{-1}}$, $\mathrm{Pa}$, $\mathrm{Pa}$, $\mathrm{Pa}$ |
| $\tan\delta,\ \beta$ | Loss tangent $G'' / G'$ and log-log frequency exponent $d\ln G'/d\ln\omega$ | dimensionless |
| $\tau_{\mathrm{LVE}},\ \tau_f$ | Oscillatory LVE-limit stress and $G' = G''$ crossover flow-point stress | $\mathrm{Pa}$ |
| $\tau_{y,\mathrm{up}},\ \tau_{y,\mathrm{down}}$ | Upward (undisturbed) and downward (sheared) Herschel-Bulkley yield stresses | $\mathrm{Pa}$ |
| $K,\ n,\ A_{\mathrm{loop}}$ | Consistency index, flow index, and thixotropic hysteresis area | $\mathrm{Pa\cdot s^n}$, dimensionless, $\mathrm{Pa\cdot s^{-1}}$ [or $\mathrm{W\cdot m^{-3}}$] |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

We inspect `ketchup_rheometer_export.csv` [**Tier 2 — Synthetic Teaching Dataset** emulating a four-test German-locale rheometer export generated from a Herschel-Bulkley tomato-ketchup model with $\tau_{y,\mathrm{true}} = 15.0\ \mathrm{Pa}$, $K = 4.5\ \mathrm{Pa\cdot s^n}$, $n = 0.35$, non-steady-state start-up artifacts below $0.03\ \mathrm{s^{-1}}$, and a failed downward point].

We construct two transparent algorithms from scratch and verify them quantitatively:
1. **Multi-block state-machine parser and SI normalizer (`parse_rheometer_export`):** Scans line-by-line for `Test;` delimiters, extracts block metadata up to `Point;`, pairs column names with the sub-header unit row, parses European decimal commas (`decimal=","`) and `---` missing markers via `io.StringIO`, converts `%` strain to dimensionless fraction and `mPa·s` to `Pa·s`, records every non-`ok` row in an explicit audit table, and verifies Eq. (17.6).
2. **From-scratch log-log linear interpolation** of $\gamma_{\mathrm{LVE}}$ and $\gamma_f, G_f, \tau_f$: Verified directly against `oscillatory.lve_limit` and `oscillatory.crossover`.

> **Numerical & Experimental Watch-Outs:**
> - **Locale and unit-row corruption:** Calling `pd.read_csv` blindly on a multi-block European export either crashes on varying semicolon counts or coerces decimal-comma numbers into strings. Always parse the explicit unit row: confusing `mPa·s` with `Pa·s` shifts viscosity by $10^3$, while multiplying $\lvert G^{\ast}\rvert$ by strain in `%` rather than dimensionless fraction inflates $\tau_f$ by $100\times$.
> - **Silent vs. documented outlier removal:** Never delete flagged low-rate points silently from raw CSV files on disk. Filter programmatically via the `Status` column and print the excluded points and reasons in the report so any auditor can re-run both filtered and unfiltered fits.
> - **Frequency sweep strain-amplitude audit:** Always compare the frequency sweep's commanded strain metadata against $\gamma_{\mathrm{LVE}}$ from the amplitude sweep. Pre-programmed automated sequences often default to $0.5\%$, which may sit near the $10\%$ ISO engineering LVE boundary rather than the stricter $5\%$ research threshold—a nuance your parser should flag automatically while verifying $\gamma_{\mathrm{freq}} \ll \gamma_f$.
> - **Protocol-dependent yield stress:** Never quote "yield stress = $X\ \mathrm{Pa}$" without naming the protocol (HB upward, HB downward, SAOS crossover, or creep). Different industrial failure modes probe different physical thresholds.
"""
    ),
    setup_cell(
        [
            "import io",
            "from engrheo import datasets, fitting, oscillatory",
        ]
    ),
    code(
        r"""# 1. Inspect raw file structure and run deterministic state-machine block parser
export_path = datasets.path("ketchup_rheometer_export.csv")
with open(export_path, encoding="utf-8") as fh:
    raw_lines = fh.read().splitlines()

print(f"Loaded {len(raw_lines)} lines from ketchup_rheometer_export.csv. Sample header & block transition:")
for preview_line in raw_lines[:12] + ["..."] + raw_lines[55:63]:
    print("  " + preview_line)


def parse_rheometer_export(lines: list[str]) -> tuple[dict, list[dict]]:
    blocks = {}
    audit_exclusions = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("Test;"):
            test_name = lines[i].split(";")[1].strip()
            meta = {}
            i += 1
            while i < len(lines) and not lines[i].startswith("Point;"):
                parts = lines[i].split(";")
                if len(parts) >= 2 and parts[0].strip():
                    meta[parts[0].strip()] = parts[1].strip()
                i += 1
            headers = [h.strip() for h in lines[i].split(";")]
            units = [u.strip() for u in lines[i + 1].split(";")]
            cols = [f"{h} ({u})" if u else h for h, u in zip(headers, units)]
            j = i + 2
            while j < len(lines) and lines[j].strip():
                j += 1
            df_raw = pd.read_csv(
                io.StringIO("\n".join(lines[i + 2 : j])),
                sep=";",
                decimal=",",
                header=None,
                names=cols,
                na_values=["---"],
            )
            # Normalize to strict SI columns while retaining raw table for audit inspection
            df_si = df_raw.copy()
            if "Strain (%)" in df_si.columns:
                df_si["Strain (-)"] = df_si["Strain (%)"] / 100.0
            if "Viscosity (mPa·s)" in df_si.columns:
                df_si["Viscosity (Pa·s)"] = df_si["Viscosity (mPa·s)"] / 1000.0

            bad_mask = (df_si["Status"] != "ok") | df_si.isna().any(axis=1)
            for _, row in df_si.loc[bad_mask].iterrows():
                audit_exclusions.append(
                    {"test": test_name, "point": int(row["Point"]), "status": str(row["Status"])}
                )

            blocks[test_name] = {
                "meta": meta,
                "raw": df_raw,
                "clean": df_si.loc[~bad_mask].reset_index(drop=True),
                "excluded": df_si.loc[bad_mask].reset_index(drop=True),
            }
            i = j
        else:
            i += 1
    return blocks, audit_exclusions


tests, exclusions = parse_rheometer_export(raw_lines)
print("\nParsed blocks and clean/excluded point counts:")
for bname, binfo in tests.items():
    print(f"  {bname:<20}: {len(binfo['clean']):2d} clean, {len(binfo['excluded']):1d} excluded | meta = {binfo['meta']}")
print("Audit exclusion log:", exclusions)

# Verify Eq. (17.6) SI viscosity consistency on upward flow curve
up_clean = tests["Flow curve (up)"]["clean"]
visc_rel_discrepancy = float(
    np.max(
        np.abs(up_clean["Viscosity (Pa·s)"] - up_clean["Shear stress (Pa)"] / up_clean["Shear rate (1/s)"])
        / (up_clean["Shear stress (Pa)"] / up_clean["Shear rate (1/s)"])
    )
)
print(f"Max relative discrepancy between SI Viscosity (Pa s) and tau / rate: {visc_rel_discrepancy:.2e}")
assert visc_rel_discrepancy < 1e-4
assert len(exclusions) == 3

# 2. From-scratch log-log LVE limit and G'=G'' flow-point crossover vs engrheo.oscillatory
amp_df = tests["Amplitude sweep"]["clean"]
gamma_amp = amp_df["Strain (-)"].to_numpy()
Gp_amp = amp_df["Storage modulus (Pa)"].to_numpy()
Gpp_amp = amp_df["Loss modulus (Pa)"].to_numpy()

# Scratch LVE limit (5% drop below mean of first 3 plateau points)
Gp_plat = float(np.mean(Gp_amp[:3]))
Gp_target = 0.95 * Gp_plat
k_lve = int(np.nonzero((Gp_amp[:-1] >= Gp_target) & (Gp_amp[1:] < Gp_target))[0][0])
frac_lve = (np.log(Gp_amp[k_lve]) - np.log(Gp_target)) / (np.log(Gp_amp[k_lve]) - np.log(Gp_amp[k_lve + 1]))
gamma_lve_scratch = float(np.exp(np.log(gamma_amp[k_lve]) + frac_lve * np.log(gamma_amp[k_lve + 1] / gamma_amp[k_lve])))
Gpp_at_lve = float(np.exp(np.log(Gpp_amp[k_lve]) + frac_lve * np.log(Gpp_amp[k_lve + 1] / Gpp_amp[k_lve])))
tau_lve_scratch = float(np.hypot(Gp_target, Gpp_at_lve) * gamma_lve_scratch)

# Scratch G' = G'' flow-point interpolation
d_logG = np.log(Gp_amp) - np.log(Gpp_amp)
k_cr = int(np.nonzero(np.sign(d_logG[:-1]) * np.sign(d_logG[1:]) < 0)[0][0])
frac_cr = d_logG[k_cr] / (d_logG[k_cr] - d_logG[k_cr + 1])
gamma_flow_scratch = float(np.exp(np.log(gamma_amp[k_cr]) + frac_cr * np.log(gamma_amp[k_cr + 1] / gamma_amp[k_cr])))
G_flow_scratch = float(np.exp(np.log(Gp_amp[k_cr]) + frac_cr * np.log(Gp_amp[k_cr + 1] / Gp_amp[k_cr])))
tau_flow_scratch = float(np.sqrt(2.0) * G_flow_scratch * gamma_flow_scratch)

gamma_lve_pkg = oscillatory.lve_limit(gamma_amp, Gp_amp, tolerance=0.05, n_plateau=3)
gamma_flow_pkg, G_flow_pkg = oscillatory.crossover(gamma_amp, Gp_amp, Gpp_amp)
tau_flow_pkg = float(np.hypot(G_flow_pkg, G_flow_pkg) * gamma_flow_pkg)

assert np.isclose(gamma_lve_scratch, gamma_lve_pkg, rtol=1e-12)
assert np.isclose(gamma_flow_scratch, gamma_flow_pkg, rtol=1e-12)
assert np.isclose(tau_flow_scratch, tau_flow_pkg, rtol=1e-12)
print(f"LVE limit: strain = {100*gamma_lve_pkg:.3f} %, stress tau_LVE = {tau_lve_scratch:.2f} Pa")
print(f"Flow point (G'=G''): strain = {100*gamma_flow_pkg:.2f} %, G_f = {G_flow_pkg:.1f} Pa, stress tau_f = {tau_flow_pkg:.2f} Pa")"""
    ),
    md(
        r"""
## 4. Analysis, Visualization & Benchmark Verification

### 4.1 At-Rest Microstructure: Amplitude and Frequency Sweep Diagnostics

Before interpreting the frequency sweep, we audit its commanded strain metadata [`0,5 %`, i.e., $\gamma_{\mathrm{freq}} = 0.005$] against the amplitude sweep thresholds: $\gamma_{\mathrm{freq}} = 0.50\%$ sits right at the $10\%$ engineering LVE tolerance [$0.47\%$]—slightly past the strict $5\%$ threshold [$0.17\%$, causing $\sim 11\%$ modulus softening] while remaining almost sixfold below the $G' = G''$ flow point [$2.93\%$]. Figure 17.1 pairs the $1\ \mathrm{Hz}$ amplitude sweep in panel (a) with the frequency sweep over $\omega \in [0.1,\ 100]\ \mathrm{rad\cdot s^{-1}}$ in panel (b), confirming weak-gel behavior [$G' > G''$ everywhere, $\tan\delta \approx 0.22 - 0.28$, and weak power-law dispersion $G' \propto \omega^{0.12}$].
"""
    ),
    code(
        r"""frq_df = tests["Frequency sweep"]["clean"]
omega_frq = frq_df["Angular frequency (rad/s)"].to_numpy()
Gp_frq = frq_df["Storage modulus (Pa)"].to_numpy()
Gpp_frq = frq_df["Loss modulus (Pa)"].to_numpy()

# Programmatic audit of frequency-sweep strain metadata against 5% LVE, 10% ISO LVE, and flow point
freq_strain_pct = float(tests["Frequency sweep"]["meta"]["Strain"].replace("%", "").replace(",", ".").strip())
freq_strain_frac = freq_strain_pct / 100.0
gamma_lve_10pct = oscillatory.lve_limit(gamma_amp, Gp_amp, tolerance=0.10, n_plateau=3)
assert gamma_lve_pkg < freq_strain_frac < 0.25 * gamma_flow_pkg

cq_frq = oscillatory.complex_quantities(omega_frq, Gp_frq, Gpp_frq)
tan_d_frq = cq_frq["tan_delta"]
beta_gel, ln_G0 = np.polyfit(np.log(omega_frq), np.log(Gp_frq), 1)

fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

# Panel (a): SAOS/LAOS amplitude sweep at 1 Hz
ax1.loglog(gamma_amp * 100.0, Gp_amp, "o-", color=COLORS["cobalt"], mfc="none", ms=4.2, label="$G'$ (synthetic observations)")
ax1.loglog(gamma_amp * 100.0, Gpp_amp, "s--", color=COLORS["crimson"], mfc="none", ms=4.0, label="$G''$ (synthetic observations)")
ax1.axvline(gamma_lve_pkg * 100.0, color=COLORS["indigo"], ls=":", lw=1.2, label=rf"LVE limit ({gamma_lve_pkg*100:.2f}%)")
ax1.axvline(gamma_flow_pkg * 100.0, color=COLORS["carmine"], ls="--", lw=1.2, label=rf"Flow point ({gamma_flow_pkg*100:.1f}%)")
ax1.loglog([gamma_flow_pkg * 100.0], [G_flow_pkg], "o", color=COLORS["carmine"], ms=5.5)
ax1.set(
    xlabel=r"Strain amplitude $\gamma_0$ (%)",
    ylabel="Modulus $G', G''$ (Pa)",
    xlim=(8.0e-3, 120.0),
    ylim=(1.2, 750.0),
)
ax1.legend(loc="lower left", fontsize=6.9)
panel_label(ax1, "(a)")

# Panel (b): LVE frequency sweep at 0.5% strain (explicit ylabel with SI units)
ax2.loglog(omega_frq, Gp_frq, "o-", color=COLORS["cobalt"], mfc="none", ms=4.2, label="$G'$ (synthetic observations)")
ax2.loglog(omega_frq, Gpp_frq, "s--", color=COLORS["crimson"], mfc="none", ms=4.0, label="$G''$ (synthetic observations)")
slope_triangle(ax2, 0.8, 170.0, float(beta_gel), width_decades=0.8, label=f"{beta_gel:.2f}", above=False, color=COLORS["indigo"])
ax2.set(
    xlabel=r"Angular frequency $\omega$ ($\mathrm{rad\cdot s^{-1}}$)",
    ylabel="Modulus $G', G''$ (Pa)",
    xlim=(0.08, 130.0),
    ylim=(10.0, 1000.0),
)
ax2.legend(loc="lower right", fontsize=7.2)
panel_label(ax2, "(b)")

show_figure(fig, "ch17_saos_characterization")

print(f"Frequency-sweep strain audit: {freq_strain_pct:.2f}% (5% LVE = {gamma_lve_pkg*100:.2f}%, 10% LVE = {gamma_lve_10pct*100:.2f}%, flow point = {gamma_flow_pkg*100:.2f}%)")
print(f"Weak-gel check: G' > G'' everywhere = {bool(np.all(tan_d_frq < 1.0))}, tan(delta) in [{tan_d_frq.min():.3f}, {tan_d_frq.max():.3f}], slope beta = {beta_gel:.3f}")
assert bool(np.all(tan_d_frq < 1.0))
assert 0.08 < beta_gel < 0.18"""
    ),
    md(
        r"""
### How to Read Figure 17.1

- **Panel (a):** Open blue circles for $G'$ and open crimson squares for $G''$ trace the $1\ \mathrm{Hz}$ amplitude sweep of the Tier-2 synthetic ketchup benchmark. Inside the strict $5\%$ linear plateau [$\gamma_0 \le \gamma_{\mathrm{LVE}} = 0.17\%$, vertical dotted line], $G' \approx 253\ \mathrm{Pa}$ dominates $G'' \approx 61\ \mathrm{Pa}$ by more than $4:1$. Above $\gamma_{\mathrm{LVE}}$, $G'$ softens gradually while $G''$ passes through a micro-yielding dissipation peak before crossing $G'$ at the flow point $\gamma_f = 2.93\%$ [where $G_f = 125.5\ \mathrm{Pa}$ and $\tau_f = 5.20\ \mathrm{Pa}$].
- **Panel (b):** Conducted at $\gamma_0 = 0.50\%$ [near the $10\%$ engineering LVE boundary and well below $\gamma_f = 2.93\%$], both $G'$ and $G''$ scale gently as parallel power laws with $G' \propto \omega^{0.12}$ over three decades of frequency without crossing, confirming a space-spanning physical gel network at rest rather than an entangled polymer solution [which would approach terminal slopes $2$ and $1$].

---

### 4.2 Upward/Downward Flow Curves, Multi-Protocol Yield Stresses, and Auditable Report

Next we fit Herschel-Bulkley models (`fitting.fit_flow_curve(..., "herschel_bulkley")`) to the quality-filtered upward and downward flow curves, compute the thixotropic hysteresis loop area Eq. (17.5), compare all four structural/yield stress metrics against the generating Tier-2 benchmark parameter $\tau_{y,\mathrm{true}} = 15.0\ \mathrm{Pa}$ in Figure 17.2, and generate a self-contained Markdown specification report.
"""
    ),
    code(
        r"""up_valid = tests["Flow curve (up)"]["clean"].sort_values("Shear rate (1/s)")
up_excl = tests["Flow curve (up)"]["excluded"].sort_values("Shear rate (1/s)")
dn_valid = tests["Flow curve (down)"]["clean"].sort_values("Shear rate (1/s)")

r_up, t_up = up_valid["Shear rate (1/s)"].to_numpy(), up_valid["Shear stress (Pa)"].to_numpy()
r_dn, t_dn = dn_valid["Shear rate (1/s)"].to_numpy(), dn_valid["Shear stress (Pa)"].to_numpy()

hb_up = fitting.fit_flow_curve(r_up, t_up, "herschel_bulkley")
hb_dn = fitting.fit_flow_curve(r_dn, t_dn, "herschel_bulkley")
ci_up = hb_up.conf_int()
ci_dn = hb_dn.conf_int()

# Thixotropic hysteresis loop area over common shear-rate envelope via polygon shoelace Eq. (17.5)
x_poly = np.concatenate([r_up, r_dn[::-1]])
y_poly = np.concatenate([t_up, t_dn[::-1]])
loop_area = 0.5 * float(np.abs(np.dot(x_poly, np.roll(y_poly, -1)) - np.dot(y_poly, np.roll(x_poly, -1))))
rel_ty_drop = (hb_dn.params["tau_y"] - hb_up.params["tau_y"]) / hb_up.params["tau_y"]

import matplotlib.ticker as mticker

r_smooth = np.logspace(-2.1, 2.55, 220)
fig, (ax1, ax2) = figure(1, 2, width=7.2, height=3.0)

# Panel (a): Upward and downward flow curves + excluded transient points
ax1.loglog(r_up, t_up, "o", color=COLORS["cobalt"], mfc="none", ms=4.5, label="Upward (valid synthetic)")
ax1.loglog(r_dn, t_dn, "s", color=COLORS["crimson"], mfc="none", ms=4.2, label="Downward (valid synthetic)")
ax1.loglog(
    up_excl["Shear rate (1/s)"],
    up_excl["Shear stress (Pa)"],
    "x",
    color=COLORS["muted"],
    ms=5.8,
    mew=1.4,
    label="Excluded (non-steady)",
)
ax1.loglog(r_smooth, hb_up.predict_stress(r_smooth), "-", color=COLORS["cobalt"], lw=1.7, label="HB fit (up)")
ax1.loglog(r_smooth, hb_dn.predict_stress(r_smooth), "--", color=COLORS["crimson"], lw=1.7, label="HB fit (down)")
ax1.set(
    xlabel=r"Shear rate $\dot{\gamma}$ ($\mathrm{s^{-1}}$)",
    ylabel=r"Shear stress $\tau$ (Pa)",
    xlim=(7.0e-3, 400.0),
    ylim=(10.0, 62.0),
)
ax1.set_yticks([10, 15, 20, 30, 45, 60])
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax1.yaxis.set_minor_formatter(mticker.NullFormatter())
ax1.legend(loc="upper left", fontsize=6.8)
panel_label(ax1, "(a)", x=0.96, y=0.14, ha="right")

# Panel (b): Multi-protocol yield & structural threshold comparison vs true generating 15.0 Pa
methods = ["LVE elastic\nlimit", "SAOS flow\npoint (G'=G'')", "HB dynamic\n(downward)", "HB undisturbed\n(upward)"]
vals_pa = np.array([tau_lve_scratch, tau_flow_pkg, hb_dn.params["tau_y"], hb_up.params["tau_y"]])
err_lo = np.array([0.0, 0.0, hb_dn.params["tau_y"] - ci_dn["tau_y"][0], hb_up.params["tau_y"] - ci_up["tau_y"][0]])
err_hi = np.array([0.0, 0.0, ci_dn["tau_y"][1] - hb_dn.params["tau_y"], ci_up["tau_y"][1] - hb_up.params["tau_y"]])
y_pos = np.arange(len(methods))

ax2.axvline(15.0, color=COLORS["carmine"], ls="--", lw=1.3, label="True generating HB (15.0 Pa)")
ax2.barh(y_pos, vals_pa, height=0.48, color=palette(4), alpha=0.82)
ax2.errorbar(
    vals_pa[2:],
    y_pos[2:],
    xerr=[err_lo[2:], err_hi[2:]],
    fmt="none",
    ecolor=COLORS["ink"],
    elinewidth=1.3,
    capsize=3.5,
    label="95% Wald CI",
)
ax2.set_yticks(y_pos, methods)
ax2.set(
    xlabel="Threshold / yield stress (Pa)",
    ylabel="Characterization protocol",
    xlim=(0.0, 20.0),
)
ax2.legend(loc="lower right", fontsize=7.0)
panel_label(ax2, "(b)", x=0.96, y=0.95, ha="right")

show_figure(fig, "ch17_flow_curves_and_report")

# Generate auditable Markdown specification summary
report_md = (
    f"### Auditable Rheological Specification Summary — Ketchup Benchmark (25 degC)\n"
    f"- **Dataset Provenance:** Tier-2 synthetic teaching export (`ketchup_rheometer_export.csv`, PP25/S sandblasted plate, 1.000 mm gap).\n"
    f"- **At-Rest Gel Structure (SAOS):** Weak physical gel (`G' > G''` across {omega_frq.min():g}-{omega_frq.max():g} rad/s, "
    f"`tan(delta)` = {tan_d_frq.min():.2f}-{tan_d_frq.max():.2f}, `G' ~ omega^{beta_gel:.2f}`). "
    f"Linear up to {gamma_lve_pkg*100:.2f}% strain (`tau_LVE` = {tau_lve_scratch:.2f} Pa); "
    f"oscillatory flow point (`G' = G''`) at {gamma_flow_pkg*100:.2f}% strain (`tau_f` = {tau_flow_pkg:.2f} Pa).\n"
    f"- **Undisturbed Steady Yield & Flow (HB Upward, n = {len(r_up)} valid points):** "
    f"`tau_y,up` = {hb_up.params['tau_y']:.2f} Pa (95% CI {ci_up['tau_y'][0]:.2f}-{ci_up['tau_y'][1]:.2f} Pa), "
    f"`K` = {hb_up.params['K']:.2f} Pa s^n, `n` = {hb_up.params['n']:.3f}, residual scatter = {100*hb_up.sigma:.2f}%.\n"
    f"- **Post-Shear Recovery & Thixotropy (HB Downward, n = {len(r_dn)} valid points):** "
    f"`tau_y,down` = {hb_dn.params['tau_y']:.2f} Pa (95% CI {ci_dn['tau_y'][0]:.2f}-{ci_dn['tau_y'][1]:.2f} Pa; "
    f"{rel_ty_drop:+.1%} vs. upward), hysteresis loop area = {loop_area:.0f} Pa/s.\n"
    f"- **Documented Quality-Control Exclusions ({len(exclusions)} points):** "
    + ", ".join(f"{e['test']} pt {e['point']} ({e['status']})" for e in exclusions)
    + "."
)

print(report_md)

assert ci_up["tau_y"][0] <= 15.0 <= ci_up["tau_y"][1]
assert abs(hb_up.params["tau_y"] - 15.0) < 0.8
assert hb_dn.params["tau_y"] < hb_up.params["tau_y"]
assert tau_lve_scratch < tau_flow_pkg < hb_dn.params["tau_y"] < hb_up.params["tau_y"]"""
    ),
    md(
        r"""
### How to Read Figure 17.2

- **Panel (a):** Valid upward synthetic observations (open cobalt circles) and downward observations (open crimson squares) follow smooth Herschel-Bulkley master curves separated by a moderate thixotropic breakdown gap [$\tau_{y,\mathrm{down}} \approx 13.5\ \mathrm{Pa}$ vs. $\tau_{y,\mathrm{up}} \approx 14.9\ \mathrm{Pa}$]. The two excluded low-rate points [`x` markers at $0.010$ and $0.018\ \mathrm{s^{-1}}$] sit more than $10\ \mathrm{Pa}$ above the true plateau because the instrument logged them before start-up stress decay had equilibrated.
- **Panel (b):** The four stress metrics span well over an order of magnitude—from $\tau_{\mathrm{LVE}} \approx 0.41\ \mathrm{Pa}$ [$5\%$ LVE onset of reversible bond bending] and $\tau_f \approx 5.20\ \mathrm{Pa}$ [oscillatory $G' = G''$ network crossover at $1\ \mathrm{Hz}$] up to $\tau_{y,\mathrm{down}} \approx 13.51\ \mathrm{Pa}$ and $\tau_{y,\mathrm{up}} \approx 14.95\ \mathrm{Pa}$ [whose $95\%$ Wald confidence interval brackets the exact $15.0\ \mathrm{Pa}$ generating parameter]. Quoting any one value without its protocol name makes cross-lab comparison meaningless.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Matching Rheological Protocols to Product Failure Modes

Why do four valid analyses on the *same* sample produce $0.41\ \mathrm{Pa}$, $5.20\ \mathrm{Pa}$, $13.51\ \mathrm{Pa}$, and $14.95\ \mathrm{Pa}$? Yielding in soft glassy and colloidal networks is a progressive, strain-dependent transition rather than an instantaneous brittle fracture. Small-amplitude oscillation probes localized bond stretching at strains of $0.17 - 2.9\%$, whereas steady viscometric flow requires continuous cage breaking across hundreds of percent strain where $\gamma \gg 1$.

<details>
<summary><b>Self-Check Question 1:</b> Suppose a technician forgets to convert the `Strain (%)` column to a dimensionless strain fraction when computing the oscillatory flow-point stress $\tau_f = \lvert G^{\ast}(\gamma_f)\rvert\ \gamma_f$, while correctly converting `mPa·s` to `Pa·s` elsewhere. What value of $\tau_f$ would be reported, and how can a quick physical sanity check catch the error immediately?</summary>

Multiplying $\lvert G^{\ast}(\gamma_f)\rvert = \sqrt{2}\ G_f \approx 177.5\ \mathrm{Pa}$ by $\gamma_f = 2.93$ (percent) instead of $0.0293$ (dimensionless) produces $\tau_f \approx 520\ \mathrm{Pa}$—a $100\times$ overestimate. A sanity check against the steady-shear flow curve immediately exposes the bug: at $\dot\gamma = 316\ \mathrm{s^{-1}}$ the flowing ketchup carries less than $49\ \mathrm{Pa}$, so its oscillatory yielding stress at rest cannot possibly be $520\ \mathrm{Pa}$.
</details>

<details>
<summary><b>Self-Check Question 2:</b> During product transport in a delivery truck, tomato ketchup experiences low-amplitude $1 - 5\ \mathrm{Hz}$ vibrations. Which metric from Figure 17.2 best predicts whether suspended spice particulates remain elastically trapped during transit versus settling over time?</summary>

The **LVE elastic-limit stress** $\tau_{\mathrm{LVE}}$ [together with $\gamma_{\mathrm{LVE}}$ and the LVE storage plateau $G_{\mathrm{LVE}}'$]. As long as vibrational plus gravitational particle stresses remain below $\tau_{\mathrm{LVE}} \approx 0.41\ \mathrm{Pa}$ [where $\gamma_0 < 0.17\%$], the colloidal network deforms elastically without irreversible bond breakage; repeated vibration above $\tau_f \approx 5.20\ \mathrm{Pa}$ fluidizes the matrix and accelerates phase separation or syneresis.
</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Quantifying Bias from Unfiltered Non-Steady-State Points:** Refit the upward Herschel-Bulkley flow curve of `ketchup_rheometer_export.csv` *including* the two low-rate points flagged `Steady state not reached`. Quantify the upward bias in $\tau_y$, the change in consistency $K$ and exponent $n$, the widening of the $95\%$ confidence interval on $\tau_y$, and the inflation of log-residual scatter $\sigma$. Explain why instrument-flagged exclusion is physically justified and why reporting that exclusion is mandatory.
2. **[Diagnose] Programmatic Yield-Stress Selection for Bottle Squeeze vs. Plate Retention:** Compute all four stress thresholds programmatically from `ketchup_rheometer_export.csv`—(i) upward Herschel-Bulkley $\tau_{y,\mathrm{up}}$, (ii) downward Herschel-Bulkley $\tau_{y,\mathrm{down}}$, (iii) SAOS $G' = G''$ crossover stress $\tau_f = \lvert G^{\ast}(\gamma_f)\rvert\gamma_f$, and (iv) SAOS LVE-limit stress $\tau_{\mathrm{LVE}} = \lvert G^{\ast}(\gamma_{\mathrm{LVE}})\rvert\gamma_{\mathrm{LVE}}$. Map each metric to its industrial design requirement: initiating flow from a rested squeeze bottle, preventing post-dispensing slump on a tilted plate of layer thickness $h_{\mathrm{layer}} = 6\ \mathrm{mm}$ [where $\tau_{\mathrm{grav}} = \rho g h_{\mathrm{layer}} \sin\theta$], and batch-to-batch network QC. Visualize both the filtered/unfiltered flow curves and the four-metric comparison with error bars.
3. **[Extend — Implement It Yourself] Reusable Production Loader `load_export(path)`:** Package block parsing, strict SI column normalization [`Viscosity (mPa·s)` $\to$ `Viscosity (Pa·s)`, `Strain (%)` $\to$ `Strain (-)`], internal viscosity-ratio verification Eq. (17.6), and `Status` / `NaN` filtering into a single reusable function `load_export(path)` returning `(clean_tables_dict, excluded_audit_list)`, and verify its outputs with quantitative `assert` checks across all four test blocks.
"""
    ),
]
