# Worked Solutions (`solutions/`)

Eighteen executed, self-verifying worked-solution notebooks (`00_solutions.ipynb`–`17_solutions.ipynb`), paired 1-to-1 with the **54 graded `Verify`, `Diagnose`, and `Extend` exercises** across [`../notebooks/`](../notebooks/).

Every solution notebook is authored as a complete **self-study tutor manual**: it derives the **Engineering & Mathematical Strategy** before running code, verifies every calculation with quantitative `assert` checks, renders a publication-quality two-panel diagnostic figure (`Figure S00.1`–`S17.1`), and concludes with an **Engineering Interpretation** and **How to Read the Solution Figure** guide.

## Solution Manual Index

| Solution Manual | Companion Chapter | Solved Exercises (`[Verify]` · `[Diagnose]` · `[Extend]`) |
|---|---|---|
| [`00_solutions.ipynb`](00_solutions.ipynb) | [Ch. 00 — Python for Rheology Data](../notebooks/00_python_for_rheology_data.ipynb) | Unit-conversion traps (`mN·m`, `cP`, `rpm`) · Low-torque floor filtering · Piecewise log-log interpolator & convergence |
| [`01_solutions.ipynb`](01_solutions.ipynb) | [Ch. 01 — What Rheology Measures](../notebooks/01_what_rheology_measures.ipynb) | Parallel-plate Newtonian torque quadrature · Gravity leveling vs. pipe-entry $De$ & $Wi$ · Planar slot-die kinematics |
| [`02_solutions.ipynb`](02_solutions.ipynb) | [Ch. 02 — Rheometers & Pitfalls](../notebooks/02_rheometers_and_pitfalls.ipynb) | Soskey–Winter rim-stress proof · Parallel-plate Mooney wall-slip stripping · Multi-rate capillary Bagley + Rabinowitsch |
| [`03_solutions.ipynb`](03_solutions.ipynb) | [Ch. 03 — Shear-Thinning Fluids](../notebooks/03_shear_thinning_fluids.ipynb) | Linear- vs. log-residual low-rate corruption · Small-sample $\mathrm{AIC}_c$ vs. $\mathrm{AIC}$ · Parametric Jacobian bootstrap envelope |
| [`04_solutions.ipynb`](04_solutions.ipynb) | [Ch. 04 — Yield-Stress Fluids](../notebooks/04_yield_stress_fluids.ipynb) | API 2-point Bingham bias & cuttings sag · Concrete pump pressure sensitivity · Exact Reiner–Riwlin wide-gap Couette yield |
| [`05_solutions.ipynb`](05_solutions.ipynb) | [Ch. 05 — Temperature & TTS](../notebooks/05_temperature_and_tts.ipynb) | Exact WLF reference-temperature invariance · Missing entropic $b_T$ high-$T$ bias · WLF-to-Arrhenius apparent $E_a(T)$ |
| [`06_solutions.ipynb`](06_solutions.ipynb) | [Ch. 06 — Thixotropy](../notebooks/06_thixotropy.ipynb) | Peak hysteresis-loop ramp time $t_{\mathrm{ramp}}^{\ast}$ · Thixotropic pipeline shutdown restart head · Stretched-exponential aging |
| [`07_solutions.ipynb`](07_solutions.ipynb) | [Ch. 07 — Linear Viscoelasticity](../notebooks/07_linear_viscoelasticity.ipynb) | Closed-form Zener SLS creep proof · Short-creep $\eta_1$ unidentifiability · Multi-step triangular Boltzmann superposition |
| [`08_solutions.ipynb`](08_solutions.ipynb) | [Ch. 08 — Oscillatory Rheology](../notebooks/08_oscillatory_rheology.ipynb) | Phase-corrupted trigger error vs. orthogonal projection · Pre-gel/critical-gel/post-gel sweeps · Structured vs. polymeric Cox–Merz |
| [`09_solutions.ipynb`](09_solutions.ipynb) | [Ch. 09 — Relaxation Spectra](../notebooks/09_relaxation_spectra.ipynb) | Prony moment identities $(\eta_0, J_e^0)$ · Unregularized spike jitter vs. moment stability · Truncated frequency-window failure |
| [`10_solutions.ipynb`](10_solutions.ipynb) | [Ch. 10 — Nonlinear Viscoelasticity](../notebooks/10_nonlinear_viscoelasticity.ipynb) | Analytical UCM start-up stress & $N_1$ · Cone-plate edge-fracture ceiling · Linear vs. exponential PTT overshoot tuning |
| [`11_solutions.ipynb`](11_solutions.ipynb) | [Ch. 11 — LAOS](../notebooks/11_laos.ipynb) | Exact Chebyshev $(e_1, e_3, G_M', G_L', S)$ of cubic spring · Single-harmonic $G_1'$ misdiagnosis · Trigger phase invariance |
| [`12_solutions.ipynb`](12_solutions.ipynb) | [Ch. 12 — Polymer Melts](../notebooks/12_polymer_melts.ipynb) | ISO 1133 MFI geometry & stress audit · Ferry vs. Doi–Edwards $4/5$ $M_e$ trap · Crossover-MFI linear vs. LCB resins |
| [`13_solutions.ipynb`](13_solutions.ipynb) | [Ch. 13 — Suspensions & Emulsions](../notebooks/13_suspensions_and_emulsions.ipynb) | Dilute Taylor expansion vs. Batchelor/KD · Aspect-ratio $\phi_{\max}$ jamming crash · Farris bimodal optimum fines solver |
| [`14_solutions.ipynb`](14_solutions.ipynb) | [Ch. 14 — Extensional Rheology](../notebooks/14_extensional_rheology.ipynb) | Planar vs. uniaxial Newtonian Trouton ratios ($4$ vs. $3$) · CaBER axial-factor ($X = 0.7127$ vs. $1.0$) bias · Multi-mode filament life |
| [`15_solutions.ipynb`](15_solutions.ipynb) | [Ch. 15 — Non-Newtonian Pipe Flow](../notebooks/15_pipe_flow_of_non_newtonian_fluids.ipynb) | Exact HB plug quadrature & $n=1$ Bingham limit · Shear-thinning transition & turbulent drag reduction · Bingham pump curve & $He$ |
| [`16_solutions.ipynb`](16_solutions.ipynb) | [Ch. 16 — Mixing & Processing](../notebooks/16_mixing_and_processing.ipynb) | Metzner–Otto power & torque scaling exponents · Sheet-die lip opening & sharkskin clearance · Closed-form Tanner swell inversion |
| [`17_solutions.ipynb`](17_solutions.ipynb) | [Ch. 17 — Raw File to Report](../notebooks/17_rheometer_file_to_report.ipynb) | Locale/status parser edge-case unit tests · Unfiltered transient yield overestimate · Automated Markdown + JSON QC card |

## Rebuilding All Solution Manuals

Rebuilt and executed deterministically from `solution_lessons/sol00.py`–`solution_lessons/sol17.py` via:

```bash
python tools/build_all_notebooks.py
```
