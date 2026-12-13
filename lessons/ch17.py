"""Chapter 17 — Capstone: From a Raw Multi-Test Rheometer Export to an Auditable Engineering Report."""

from __future__ import annotations

from lessons._shared import chapter_header, code, md, setup_cell

CELLS = [
    md(
        chapter_header(17)
        + r"""

## 1. Context, Industrial Motivation & Learning Objectives

Industrial rheology rarely begins with a clean two-column NumPy array in base SI units. When an automated rotational rheometer completes a product-release sequence on a structured consumer, pharmaceutical, coatings, or food suspension—such as tomato ketchup, topical hydrogel, automotive seam sealer, or battery electrode slurry—its software exports a **single multi-block text file** shaped by local operating-system settings and instrument conventions:

- **Bundled multi-protocol blocks:** One file concatenates four distinct experiments—typically (1) an oscillatory **amplitude sweep** to probe the undisturbed rest network and yielding crossover, (2) an oscillatory **frequency sweep** to classify gel versus liquid dispersion, (3) an **upward steady-shear ramp** starting from ultra-low shear rates to characterize undisturbed flow initiation, and (4) an immediate **downward steady-shear ramp** to quantify thixotropic structural breakdown and post-dispensing recovery.
- **Locale, unit-row, and status hazards:** Laboratories operating under European locale settings export semicolon-delimited files (`;`) with **decimal commas** (`25,0 °C`, `0,0178`), secondary unit rows reporting strain in percent (`%`) instead of dimensionless fraction and viscosity in `mPa·s` instead of `Pa·s`, missing-value placeholders (`---`), and per-point flags (`Steady state not reached`, `Measurement failed`). Manual spreadsheet copy-pasting invites $100\times$ percent-strain or $1000\times$ `mPa·s` unit errors and destroys audit traceability when operators delete low-rate points by hand without recording why.
- **Protocol ambiguity in yield-stress specifications:** If Plant A rejects a ketchup batch because "yield stress is $5.2\ \mathrm{Pa}$, below the $15.0\ \mathrm{Pa}$ spec," while the formulation lab measures the *exact same jar* at "$15.0\ \mathrm{Pa}$," neither rheometer failed: Plant A quoted the oscillatory $G' = G''$ crossover stress at $1\ \mathrm{Hz}$, whereas R&D quoted the upward Herschel-Bulkley yield stress. Without a **protocol-explicit engineering report** linking each threshold stress to the failure mode it governs—long-term shelf sedimentation, squeeze-bottle initiation, or post-dispensing plate slump—cross-site specifications fail completely.

This capstone chapter synthesizes the unit discipline (Chapter 00), fixture and slip hygiene (Chapter 02), log-residual flow-curve fitting and confidence intervals (Chapters 03 and 04), thixotropic breakdown analysis (Chapter 06), and oscillatory network characterization (Chapter 08) into one end-to-end, auditable Python workflow. Mastering this workflow gives an independent industrial engineer a complete blueprint for turning messy instrument exports from food plants, coatings lines, pharmaceutical QC labs, or battery-slurry coaters into clear, defensible release decisions that hold up across sites, customers, and regulatory audits.

### Learning Objectives

By the end of this chapter, you will be able to:
- **Conceptual & Mathematical:** Synthesize small-amplitude oscillatory shear (SAOS) weak-gel criteria [$G' > G''$, $\tan\delta < 1$, shallow frequency slope $d\ln G' / d\ln\omega \ll 1$], oscillatory LVE elastic-limit stress $\tau_{\mathrm{LVE}} = \lvert G^{\ast}(\gamma_{\mathrm{LVE}})\rvert\gamma_{\mathrm{LVE}}$, $G' = G''$ flow-point stress $\tau_f = \sqrt{2}\ G_f\ \gamma_f$, upward/downward Herschel-Bulkley flow curves, and thixotropic hysteresis loop power density into a unified product specification.
- **Algorithmic & Practical:** Build a deterministic state-machine parser for multi-block European-locale CSV exports, normalize `%` and `mPa·s` columns into strict SI units, audit commanded frequency-sweep strain metadata against the amplitude-sweep LVE limit, log non-steady and failed rows explicitly, and emit a reproducible Markdown engineering report from Python.
- **Verification:** Audit internal unit consistency $\eta_{\mathrm{SI}} = \tau / \dot\gamma$, verify log-log LVE and crossover interpolations from scratch against `engrheo.oscillatory`, and benchmark four protocol-distinct threshold stresses against the generating parameters of a Tier-2 synthetic benchmark dataset.
"""
    ),
    md(
        r"""
## 2. Physical Principles & Governing Equations

### 2.1 Oscillatory At-Rest Network Characterization: LVE Limit, Weak-Gel Dispersion, and Flow Point

Under sinusoidal shear strain $\gamma(t) = \gamma_0 \sin(\omega t)$ of dimensionless strain amplitude $\gamma_0 = \gamma_{\%} / 100$ and angular frequency $\omega$ [in $\mathrm{rad\cdot s^{-1}}$], storage modulus $G'$ and loss modulus $G''$ define the complex modulus magnitude $\lvert G^{\ast}\rvert$ and loss tangent $\tan\delta$:

$$\lvert G^{\ast}(\omega, \gamma_0)\rvert = \sqrt{(G')^2 + (G'')^2}, \qquad \tan\delta(\omega, \gamma_0) = \frac{G''(\omega, \gamma_0)}{G'(\omega, \gamma_0)} \tag{17.1}$$

A structured physical dispersion at rest behaves as a **weak physical gel** when $G'(\omega) > G''(\omega)$ [so $\tan\delta < 1$] across decades of $\omega$ with a shallow power-law slope $G'(\omega) \propto \omega^{\beta}$ [typically $\beta \approx 0.05 - 0.20$], valid provided the frequency-sweep strain $\gamma_{\mathrm{freq}}$ lies inside the LVE plateau.

In an amplitude sweep at fixed $\omega_0$, two stress thresholds bracket progressive yielding of the rest network (Mezger 2020; Ewoldt, Johnston & Caretta 2015):
1. **LVE elastic-limit stress:** Evaluated at the strain fraction $\gamma_{\mathrm{LVE}}$ where $G'(\gamma_0)$ drops by tolerance $\alpha_{\mathrm{tol}} = 5\%$ below its low-strain plateau $G_{\mathrm{LVE}}'$:

   $$G'(\gamma_{\mathrm{LVE}}) = (1 - \alpha_{\mathrm{tol}}) G_{\mathrm{LVE}}', \qquad \tau_{\mathrm{LVE}} = \lvert G^{\ast}(\gamma_{\mathrm{LVE}})\rvert\ \gamma_{\mathrm{LVE}} \tag{17.2}$$

2. **Oscillatory flow-point crossover stress:** Evaluated at the crossover strain fraction $\gamma_f$ where $G'(\gamma_f) = G''(\gamma_f) = G_f$, marking transition from solid-like [$G' > G''$] to liquid-like [$G'' > G'$] first-harmonic response:

   $$\tau_f = \lvert G^{\ast}(\gamma_f)\rvert\ \gamma_f = \sqrt{2}\ G_f\ \gamma_f \tag{17.3}$$

### 2.2 Steady-Shear Viscoplasticity, Start-Up Transients, and Thixotropic Hysteresis

Under continuous unidirectional shear $\dot\gamma > 0$, viscoplastic suspensions follow the **Herschel-Bulkley** model fitted via logarithmic stress residuals $r_i = \ln[\tau_{\mathrm{HB}}(\dot\gamma_i) / \tau_i]$:

$$\tau_{\mathrm{HB}}(\dot\gamma) = \tau_y + K\dot\gamma^n \qquad (\dot\gamma > 0) \tag{17.4}$$

At ultra-low shear rates [where $\dot\gamma \lesssim 0.02\ \mathrm{s^{-1}}$], short per-point dwell timeouts [$20\ \mathrm{s}$, accumulating only $\Delta\gamma \approx 0.2 - 0.35$ strain units] capture unrelaxed startup stress overshoot rather than steady flow. The instrument flags `Steady state not reached`; retaining those points artificially inflates $\tau_y$.

Comparing the clean upward curve $\tau_{\mathrm{up}}(\dot\gamma)$ (rested structure) against the subsequent downward curve $\tau_{\mathrm{down}}(\dot\gamma)$ (sheared structure) quantifies thixotropic breakdown via both the relative drop $(\tau_{y,\mathrm{down}} - \tau_{y,\mathrm{up}}) / \tau_{y,\mathrm{up}}$ and the enclosed polygon shoelace hysteresis loop power density:

$$A_{\mathrm{loop}} = \frac{1}{2}\left\lvert \sum_{k=1}^{M} \left(\dot\gamma_k\ \tau_{k+1} - \dot\gamma_{k+1}\ \tau_k\right) \right\rvert \approx \int_{\dot\gamma_{\min}}^{\dot\gamma_{\max}} \left[\tau_{\mathrm{up}}(\dot\gamma) - \tau_{\mathrm{down}}(\dot\gamma)\right] d\dot\gamma \tag{17.5}$$

Notice the physical SI dimensions of $A_{\mathrm{loop}}$: multiplying stress in $\mathrm{Pa}$ by shear rate in $\mathrm{s^{-1}}$ yields $\mathrm{Pa\cdot s^{-1}} = \mathrm{J\cdot m^{-3}\cdot s^{-1}} = \mathrm{W\cdot m^{-3}}$, which represents the characteristic **volumetric power density dissipated in disrupting flocculated microstructure** across the ramp cycle (keeping in mind from Chapter 06 that loop area scales with ramp sweep speed as well as intrinsic structural kinetics).

### 2.3 Dimensional & Internal-Consistency Audit Relation

Every imported steady-shear block reporting stress $\tau$ in $\mathrm{Pa}$, shear rate $\dot\gamma$ in $\mathrm{s^{-1}}$, and viscosity in `mPa·s` must satisfy the internal identity

$$\eta_{\mathrm{SI}} = 10^{-3}\ \eta_{\mathrm{mPa\cdot s}} = \frac{\tau}{\dot\gamma} \tag{17.6}$$

to within exported rounding digits before constitutive regression runs.

### 2.4 Worked Engineering Hand Calculation

Let us audit three capstone checks by pocket calculator in strict SI units before running code:

1. **Unit & consistency check Eq. (17.6):** A row reporting `Shear rate = 10,0` [$1/\mathrm{s}$], `Shear stress = 25,1` [$\mathrm{Pa}$], and `Viscosity = 2510` [$\mathrm{mPa\cdot s}$] normalizes to $\dot\gamma = 10.0\ \mathrm{s^{-1}}$, $\tau = 25.1\ \mathrm{Pa}$, and $\eta_{\mathrm{SI}} = 2.51\ \mathrm{Pa\cdot s} \equiv \tau / \dot\gamma$.
2. **Log-log flow-point check Eq. (17.3):** Between $\gamma_A = 0.0215$ [$G_A' = 152.0\ \mathrm{Pa}$, $G_A'' = 118.0\ \mathrm{Pa}$, $\Delta_A = \ln(G_A'/G_A'') = +0.2532$] and $\gamma_B = 0.0464$ [$G_B' = 92.0\ \mathrm{Pa}$, $G_B'' = 134.0\ \mathrm{Pa}$, $\Delta_B = -0.3761$], interpolation weight $w = 0.2532 / (0.2532 + 0.3761) = 0.4024$ gives $\gamma_f = 0.0215 \times (0.0464 / 0.0215)^{0.4024} = 0.0293$ [$2.93\%$] and $G_f = 152.0 \times (92.0 / 152.0)^{0.4024} = 124.2\ \mathrm{Pa}$, yielding $\tau_f = \sqrt{2}(124.2)(0.0293) = 5.15\ \mathrm{Pa}$.
3. **Post-dispensing plate-slump check:** A $h_{\mathrm{layer}} = 6.0 \times 10^{-3}\ \mathrm{m}$ mound of ketchup [with $\rho = 1140\ \mathrm{kg\cdot m^{-3}}$] on a $\theta = 5.0^{\circ}$ sloped plate rim experiences basal gravitational shear stress $\tau_{\mathrm{grav}} = \rho g h_{\mathrm{layer}} \sin\theta = 1140 \times 9.807 \times 0.006 \times \sin(5.0^{\circ}) = 5.85\ \mathrm{Pa}$. Comparing against post-shear downward yield stress $\tau_{y,\mathrm{down}} \approx 13.5\ \mathrm{Pa}$ confirms a $13.5 / 5.85 = 2.31\times$ anti-slump safety factor.

### Notation & SI Units

| Symbol | Meaning | SI Unit |
| :--- | :--- | :--- |
| $\gamma_0,\ \gamma_{\mathrm{LVE}},\ \gamma_f$ | Strain amplitude, $5\%$ LVE limit strain, and $G' = G''$ flow-point strain | dimensionless (fraction) |
| $\omega,\ G',\ G'',\ \lvert G^{\ast}\rvert$ | Angular frequency, storage, loss, and complex modulus magnitude | $\mathrm{rad\cdot s^{-1}}$, $\mathrm{Pa}$, $\mathrm{Pa}$, $\mathrm{Pa}$ |
| $\tan\delta,\ \beta$ | Loss tangent $G'' / G'$ and log-log frequency exponent $d\ln G'/d\ln\omega$ | dimensionless |
| $\tau_{\mathrm{LVE}},\ \tau_f$ | Oscillatory LVE-limit stress and $G' = G''$ crossover flow-point stress | $\mathrm{Pa}$ |
| $\tau_{y,\mathrm{up}},\ \tau_{y,\mathrm{down}}$ | Upward (undisturbed) and downward (post-shear) Herschel-Bulkley yield stresses | $\mathrm{Pa}$ |
| $K,\ n,\ A_{\mathrm{loop}}$ | Consistency index, flow index, and thixotropic hysteresis power density | $\mathrm{Pa\cdot s^n}$, dimensionless, $\mathrm{Pa\cdot s^{-1}}$ [$\mathrm{W\cdot m^{-3}}$] |
"""
    ),
    md(
        r"""
## 3. Inside the Algorithm

### Computational Roadmap

We process `ketchup_rheometer_export.csv` [**Tier 2 — Synthetic Multi-Protocol Export** generated from a Herschel-Bulkley ketchup baseline with $\tau_{y,\mathrm{true}} = 15.0\ \mathrm{Pa}$, $K = 4.5\ \mathrm{Pa\cdot s^{0.35}}$, and $n = 0.35$, including low-rate non-steady startup artifacts and a failed downward point] in three auditable stages:
1. **Stage 1 — State-Machine Parsing, SI Normalization & Scratch SAOS Verification (Cells 1-2):** We inspect the raw semicolon/comma text structure, run `parse_rheometer_export` to split blocks, normalize `%` and `mPa·s` to SI, log all non-`ok` rows without silent deletion, assert Eq. (17.6), and verify log-log LVE and crossover interpolation from scratch against `engrheo.oscillatory`.
2. **Stage 2 — SAOS At-Rest Gel Audit (Section 4.1):** We audit the frequency sweep's commanded strain metadata [`0,5 %`] against the $5\%$ and $10\%$ LVE limits and flow point, then evaluate weak-gel dispersion criteria (`Figure 17.1`).
3. **Stage 3 — Viscoplastic Synthesis, Multi-Protocol Yield Comparison & Report (Section 4.2):** We regress upward and downward Herschel-Bulkley flow curves with $95\%$ Wald confidence intervals, evaluate hysteresis loop area Eq. (17.5), compare all four structural/yield stress thresholds against the $15.0\ \mathrm{Pa}$ benchmark (`Figure 17.2`), and emit an auditable Markdown specification summary.

### Step-by-Step Numerical Mechanics

1. **Deterministic state-machine parser:** Rather than brittle row-number slicing, `parse_rheometer_export` scans for `Test;` block headers, collects metadata key-value pairs up to `Point;`, pairs column headers with the unit sub-row, parses decimal commas and `---` tokens via `io.StringIO`, adds strict SI columns `"Strain (-)"` and `"Viscosity (Pa·s)"`, and partitions `Status == "ok"` rows from logged exclusions.
2. **Log-log linear interpolation:** Because oscillatory sweeps step geometrically in $\gamma_0$ and moduli vary as power laws, interpolating linearly in $(\ln\gamma_0, \ln G)$ brackets $\ln G' - \ln G'' = 0$ accurately and matches `oscillatory.crossover` to $12$ digits.

> **Numerical & Experimental Watch-Outs:**
> - **Locale and unit-row corruption:** Calling `pd.read_csv` blindly on a multi-block European export fails on varying semicolon counts or decimal-comma strings. Confusing `mPa·s` with `Pa·s` shifts viscosity by $10^3$, while using `%` instead of dimensionless strain fraction inflates $\tau_{\mathrm{LVE}}$ and $\tau_f$ by $100\times$.
> - **Documented vs. silent outlier exclusion:** Never delete flagged points manually from raw data files on disk; filter programmatically via `Status == "ok"` and print every excluded point number and status flag in the report.
> - **Frequency-sweep strain audit:** Automated sequences often default to $0.5\%$ strain, which here sits right at the $10\%$ ISO engineering LVE limit [$0.47\%$] slightly past the strict $5\%$ threshold [$0.17\%$] while remaining $6\times$ below the $2.93\%$ flow point.
> - **Protocol-explicit yield reporting:** Never quote a bare yield stress without naming its protocol (HB upward, HB downward, SAOS crossover, or creep), fixture geometry, and uncertainty interval.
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
                parts = lines[i].split(";")[0:2]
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

Our parser automatically confirmed sandblasted parallel-plate geometry [`PP25/S`, $1.000\ \mathrm{mm}$ gap at $25.0\ \mathrm{^{\circ}C}$, suppressing smooth-wall depletion slip], isolated all $3$ non-`ok` points [`Flow curve (up)` points $1$ and $2$, plus `Flow curve (down)` point $7$], and verified Eq. (17.6) to $2.54 \times 10^{-5}$. Before plotting Figure 17.1, we programmatically audit the frequency sweep's commanded strain metadata [`0,5 %`] against the $5\%$ LVE limit [$0.17\%$], $10\%$ ISO engineering LVE limit [$0.47\%$], and flow point [$2.93\%$].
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

fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

# Panel (a): SAOS/LAOS amplitude sweep at 1 Hz
ax1.loglog(gamma_amp * 100.0, Gp_amp, "o-", color=COLORS["cobalt"], mfc="none", ms=4.2, label="$G'$ (synthetic data)")
ax1.loglog(gamma_amp * 100.0, Gpp_amp, "s--", color=COLORS["crimson"], mfc="none", ms=4.0, label="$G''$ (synthetic data)")
ax1.axvline(gamma_lve_pkg * 100.0, color=COLORS["indigo"], ls=":", lw=1.2, label=rf"LVE limit ({gamma_lve_pkg*100:.2f}%)")
ax1.axvline(gamma_flow_pkg * 100.0, color=COLORS["carmine"], ls="--", lw=1.2, label=rf"Flow point ({gamma_flow_pkg*100:.1f}%)")
ax1.loglog([gamma_flow_pkg * 100.0], [G_flow_pkg], "o", color=COLORS["carmine"], ms=5.5, label="_nolegend_")
ax1.set(
    xlabel=r"Strain amplitude $\gamma_0$ (%)",
    ylabel="Modulus $G', G''$ (Pa)",
    xlim=(8.0e-3, 120.0),
    ylim=(1.2, 750.0),
)
ax1.legend(loc="lower left", fontsize=6.8)
panel_label(ax1, "(a)", "Amplitude sweep and flow point")

# Panel (b): LVE frequency sweep at 0.5% strain (explicit ylabel with SI units)
ax2.loglog(omega_frq, Gp_frq, "o-", color=COLORS["cobalt"], mfc="none", ms=4.2, label="$G'$ (synthetic data)")
ax2.loglog(omega_frq, Gpp_frq, "s--", color=COLORS["crimson"], mfc="none", ms=4.0, label="$G''$ (synthetic data)")
slope_triangle(ax2, 0.8, 170.0, float(beta_gel), width_decades=0.8, label=f"{beta_gel:.2f}", above=False, color=COLORS["indigo"])
ax2.set(
    xlabel=r"Angular frequency $\omega$ ($\mathrm{rad\cdot s^{-1}}$)",
    ylabel="Modulus $G', G''$ (Pa)",
    xlim=(0.08, 130.0),
    ylim=(10.0, 1000.0),
)
ax2.legend(loc="lower right", fontsize=7.0)
panel_label(ax2, "(b)", "Frequency sweep weak-gel spectrum")

show_figure(fig, "ch17_saos_characterization")

print(f"Frequency-sweep strain audit: {freq_strain_pct:.2f}% (5% LVE = {gamma_lve_pkg*100:.2f}%, 10% LVE = {gamma_lve_10pct*100:.2f}%, flow point = {gamma_flow_pkg*100:.2f}%)")
print(f"Weak-gel check: G' > G'' everywhere = {bool(np.all(tan_d_frq < 1.0))}, tan(delta) in [{tan_d_frq.min():.3f}, {tan_d_frq.max():.3f}], slope beta = {beta_gel:.3f}")
assert bool(np.all(tan_d_frq < 1.0))
assert 0.08 < beta_gel < 0.18"""
    ),
    md(
        r"""
### How to Read Figure 17.1

- **Panel (a) — Progressive Yielding in the Amplitude Sweep:** Up to the $5\%$ LVE boundary $\gamma_{\mathrm{LVE}} = 0.17\%$ [vertical dotted indigo line, $\tau_{\mathrm{LVE}} = 0.41\ \mathrm{Pa}$], $G' \approx 253\ \mathrm{Pa}$ exceeds $G'' \approx 61\ \mathrm{Pa}$ by more than $4:1$. Between $0.17\%$ and $2.93\%$, $G''$ passes through a Type-III micro-yielding dissipation peak while $G'$ softens, crossing $G' = G''$ at the flow point $\gamma_f = 2.93\%$ [vertical dashed carmine line and filled circle, $G_f = 125.5\ \mathrm{Pa}$, $\tau_f = 5.20\ \mathrm{Pa}$].
- **Panel (b) — Weak-Gel Dispersion and Strain Metadata Audit:** Across $\omega \in [0.1, 100]\ \mathrm{rad\cdot s^{-1}}$, $G'$ stays strictly above and parallel to $G''$ [with $\tan\delta \in [0.221, 0.276]$ and power-law slope $\beta = 0.120$], confirming a space-spanning physical gel network at rest. Because $\gamma_{\mathrm{freq}} = 0.50\%$ sits right on the $10\%$ engineering LVE boundary [$0.47\%$], lowering template strain to $0.10\%$ in future runs would keep the frequency sweep strictly inside the $5\%$ LVE plateau.

---

### 4.2 Upward/Downward Flow Curves, Multi-Protocol Yield Stresses, and Auditable Report

Next we fit Herschel-Bulkley models to the clean upward and downward flow curves, compute the shoelace hysteresis loop area Eq. (17.5), compare all four structural/yield thresholds against the generating benchmark $\tau_{y,\mathrm{true}} = 15.0\ \mathrm{Pa}$ in Figure 17.2, and generate a self-contained Markdown specification report.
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
fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

# Panel (a): Upward and downward flow curves + excluded transient points
ax1.loglog(r_up, t_up, "o", color=COLORS["cobalt"], mfc="none", ms=4.5, label="Upward (valid data)")
ax1.loglog(r_dn, t_dn, "s", color=COLORS["crimson"], mfc="none", ms=4.2, label="Downward (valid data)")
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
    ylim=(10.0, 68.0),
)
ax1.set_yticks([10, 15, 20, 30, 45, 60])
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax1.yaxis.set_minor_formatter(mticker.NullFormatter())
ax1.legend(loc="upper left", fontsize=6.7)
panel_label(ax1, "(a)", "Thixotropic flow curves")

# Panel (b): Multi-protocol yield & structural threshold comparison vs true generating 15.0 Pa
methods = ["LVE elastic\nlimit", "SAOS flow\npoint ($G' = G''$)", "HB dynamic\n(downward)", "HB undisturbed\n(upward)"]
vals_pa = np.array([tau_lve_scratch, tau_flow_pkg, hb_dn.params["tau_y"], hb_up.params["tau_y"]])
err_lo = np.array([0.0, 0.0, hb_dn.params["tau_y"] - ci_dn["tau_y"][0], hb_up.params["tau_y"] - ci_up["tau_y"][0]])
err_hi = np.array([0.0, 0.0, ci_dn["tau_y"][1] - hb_dn.params["tau_y"], ci_up["tau_y"][1] - hb_up.params["tau_y"]])
y_pos = np.arange(len(methods))

ax2.axvline(15.0, color=COLORS["carmine"], ls="--", lw=1.3, label="True HB (15.0 Pa)")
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
    xlim=(0.0, 27.5),
)
ax2.legend(loc="lower right", fontsize=6.9)
panel_label(ax2, "(b)", "Protocol-dependent yield stresses")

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

- **Panel (a) — Steady Viscoplasticity and Startup Artifact Removal:** Across more than four decades of shear rate $\dot\gamma \in [0.03, 316]\ \mathrm{s^{-1}}$, the $17$ valid upward points (open cobalt circles) and $18$ valid downward points (open crimson squares) follow smooth Herschel-Bulkley master curves approaching flat low-rate yield plateaus. Excluding the two instrument-flagged non-steady startup points [gray `x` markers at $0.010$ and $0.0178\ \mathrm{s^{-1}}$ sitting near $25.5\ \mathrm{Pa}$ because the test stepped forward before viscoelastic startup overshoot relaxed] lets the upward regression recover $\tau_{y,\mathrm{up}} = 14.95\ \mathrm{Pa}$ [$95\%$ CI $14.25 - 15.65\ \mathrm{Pa}$], $K = 4.67\ \mathrm{Pa\cdot s^n}$, and $n = 0.341$ with only $1.96\%$ log-stress residual scatter—matching the Tier-2 generating baseline [$15.0\ \mathrm{Pa}$, $4.50$, $0.350$] closely. On the return ramp, prior high-rate shearing at $316\ \mathrm{s^{-1}}$ temporarily disrupts weak secondary fiber flocs, lowering the dynamic yield plateau by $9.6\%$ to $\tau_{y,\mathrm{down}} = 13.51\ \mathrm{Pa}$ and enclosing a moderate hysteresis loop power density of $781\ \mathrm{Pa\cdot s^{-1}}$ [$\mathrm{W\cdot m^{-3}}$]—desirable formulation rheology that eases squeeze dispensing while recovering shape rapidly on a plate.
- **Panel (b) — Protocol-Specific Threshold Hierarchy:** The four valid metrics harvested from the exact same sample file span $36\times$ in magnitude—from $\tau_{\mathrm{LVE}} = 0.41\ \mathrm{Pa}$ [reversible $5\%$ LVE bond-bending limit at $0.17\%$ strain, governing shelf suspension stability] and $\tau_f = 5.20\ \mathrm{Pa}$ [oscillatory $G' = G''$ crossover at $2.93\%$ strain, serving as a fast batch-to-batch gel QC check] up to $\tau_{y,\mathrm{down}} = 13.51\ \mathrm{Pa}$ [conservative post-dispensing sag/slump threshold] and $\tau_{y,\mathrm{up}} = 14.95\ \mathrm{Pa}$ [undisturbed squeeze/pump breakout threshold whose $95\%$ Wald confidence interval brackets the vertical dashed $15.0\ \mathrm{Pa}$ ground truth].

### Four Habits of Auditable Industrial Rheometry

Synthesizing this capstone pipeline highlights four engineering practices applicable to any commercial rheometer export:
1. **Immutable raw archives with programmatic normalization:** Store raw CSV exports untouched under version control or LIMS archival, performing locale parsing, SI conversion, and quality filtering deterministically in code.
2. **Cross-block metadata validation:** Verify fixture roughness and gap size alongside cross-checking frequency-sweep strain metadata against the sample's own amplitude-sweep LVE plateau.
3. **Logarithmic stress weighting with confidence intervals:** Fit multi-decade viscoplastic data using relative log-stress residuals paired with $95\%$ Wald intervals so low-rate yield plateaus and high-rate thinning slopes receive balanced statistical weight.
4. **Failure-mode-aligned specifications:** Pair every quoted threshold stress with the exact kinematics of the manufacturing or consumer failure mode it controls.
"""
    ),
    md(
        r"""
## 5. Conceptual Exploration & Self-Check Questions

### Matching Rheological Protocols to Product Failure Modes

Yielding in colloidal and fibrous dispersions unfolds progressively across strain rather than snapping brittlely at one universal number. Small-amplitude oscillation probes localized bond bending at $0.17 - 2.9\%$ strain, whereas steady viscometric flow requires continuous cage breaking across hundreds of percent strain where $\gamma \gg 1$. Recognizing this progressive strain hierarchy resolves everyday disagreements between formulation laboratories, manufacturing plants, and packaging suppliers: an oscillatory amplitude sweep characterizes how stiffly the resting gel resists micro-deformation during warehouse storage, whereas upward and downward steady-shear ramps bracket the macroscopic pressure needed to initiate pumping and the residual yield stress available to hold shape immediately after high-shear dispensing.

### Key Takeaways for Industrial Practice

- **Enforce automated SI unit checks on import:** Assert $\eta_{\mathrm{SI}} = \tau / \dot\gamma$ programmatically on every viscometric table and convert `%` strain to dimensionless fraction immediately so $100\times$ and $1000\times$ unit bugs fail fast.
- **Filter on objective instrument status flags with an explicit exclusion log:** Keep raw exports immutable on disk, filter `Status == "ok"` in Python, print excluded point IDs in the report, and lengthen low-rate dwell times in future test templates.
- **Audit frequency-sweep strain metadata against the LVE plateau:** Verify $\gamma_{\mathrm{freq}} \le \gamma_{\mathrm{LVE}}$ programmatically on every batch rather than trusting default $0.5\%$ macros.
- **Name protocol, fixture, and confidence bounds in every specification:** Pair $\tau_{\mathrm{LVE}}$ with shelf sedimentation/vibration specs, $\tau_{y,\mathrm{up}}$ with squeeze/pump breakout, and $\tau_{y,\mathrm{down}}$ with post-dispensing sag/slump retention.

<details>
<summary><b>Self-Check Question 1:</b> Suppose an analyst forgets to convert `Strain (%)` to dimensionless fraction when computing $\tau_f = \lvert G^{\ast}(\gamma_f)\rvert\ \gamma_f$, while converting `mPa·s` to `Pa·s` correctly elsewhere. What $\tau_f$ would be reported, and how does Figure 17.2(a) expose the error immediately?</summary>

Multiplying $\lvert G^{\ast}(\gamma_f)\rvert = \sqrt{2}\ G_f = 177.5\ \mathrm{Pa}$ by $\gamma_f = 2.93$ (percent) instead of $0.0293$ (dimensionless) yields $\tau_f = 520\ \mathrm{Pa}$—a $100\times$ overestimate. Checking Figure 17.2(a) exposes the bug immediately: even at $\dot\gamma = 316\ \mathrm{s^{-1}}$, the flowing ketchup carries less than $49\ \mathrm{Pa}$, so its resting crossover stress cannot be $520\ \mathrm{Pa}$.

</details>

<details>
<summary><b>Self-Check Question 2:</b> During truck transport, sealed ketchup bottles experience continuous low-amplitude $2 - 5\ \mathrm{Hz}$ vibrations. Which metric in Figure 17.2(b) predicts whether suspended spice particles remain elastically trapped versus settling over time?</summary>

The **LVE elastic-limit stress** $\tau_{\mathrm{LVE}} = 0.41\ \mathrm{Pa}$ [together with $\gamma_{\mathrm{LVE}} = 0.17\%$ and $G_{\mathrm{LVE}}' \approx 253\ \mathrm{Pa}$]. While combined buoyant and vibrational stresses remain below $0.41\ \mathrm{Pa}$, the fiber network deforms elastically without irreversible bond breakage; cyclic stresses exceeding $\tau_f = 5.20\ \mathrm{Pa}$ fluidize the matrix and accelerate sedimentation or syneresis.

</details>

<details>
<summary><b>Self-Check Question 3:</b> A vertical food-coating nozzle applies a uniform wet ketchup layer [with $\rho = 1140\ \mathrm{kg\cdot m^{-3}}$] onto a vertical surface [tilt $\theta = 90^{\circ}$] right after high-shear pumping. Using $\tau_{y,\mathrm{down}} = 13.51\ \mathrm{Pa}$ and a $1.5\times$ anti-sag safety factor, what is the maximum allowable wet layer thickness $h_{\max}$?</summary>

On a vertical surface, basal wall shear stress is $\tau_{\mathrm{wall}} = \rho g h$. With a $1.5\times$ safety factor against post-shear yield stress $\tau_{y,\mathrm{down}} = 13.51\ \mathrm{Pa}$, allowable stress is $\tau_{\mathrm{allow}} = 13.51 / 1.5 = 9.007\ \mathrm{Pa}$, giving $h_{\max} = 9.007 / (1140 \times 9.807) = 8.06 \times 10^{-4}\ \mathrm{m} = 0.81\ \mathrm{mm}$.

</details>
"""
    ),
    md(
        r"""
## 6. Exercises

1. **[Verify] Quantifying Bias from Unfiltered Non-Steady-State Points:** Refit the upward Herschel-Bulkley flow curve of `ketchup_rheometer_export.csv` *retaining* the two low-rate points flagged `Steady state not reached`. Quantify the upward bias in $\tau_y$, the distortion in $K$ and $n$, the expansion of the $95\%$ confidence interval on $\tau_y$, and the inflation of log-residual scatter $\sigma$. Explain why instrument-flagged exclusion is physically justified and why logging it is mandatory.
2. **[Diagnose] Programmatic Yield-Stress Selection for Bottle Squeeze vs. Plate Retention:** Compute all four stress thresholds programmatically from `ketchup_rheometer_export.csv`—upward HB $\tau_{y,\mathrm{up}}$, downward HB $\tau_{y,\mathrm{down}}$, SAOS $G' = G''$ crossover $\tau_f$, and SAOS $5\%$ LVE limit $\tau_{\mathrm{LVE}}$. Evaluate the slump safety factor and critical tilt angle for a $h_{\mathrm{layer}} = 6.0\ \mathrm{mm}$ mound [with $\rho = 1140\ \mathrm{kg\cdot m^{-3}}$] on a $5.0^{\circ}$ plate rim, and visualize both filtered/unfiltered flow curves and the five-bar stress comparison with error bars.
3. **[Extend — Implement It Yourself] Reusable Production Loader `load_export(path)`:** Package multi-block parsing, strict SI column replacement [`Viscosity (mPa·s)` $\to$ `Viscosity (Pa·s)`, `Strain (%)` $\to$ `Strain (-)`], internal Eq. (17.6) consistency verification, and `Status` / `NaN` filtering into `load_export(path)` returning `(clean_tables_dict, excluded_audit_list)`, verified with `assert` checks across all four blocks.
"""
    ),
]
