<div align="center">

# Rheology for Engineers (`engrheo`)

**Measurement, Formulation, and Process Design — an industrial practitioner's open book and validated Python toolkit in 36 executed Jupyter notebooks.**

[![tests](https://github.com/ktwyw/engrheo/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engrheo/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/engrheo/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engrheo/)
[![validation](https://img.shields.io/badge/validation-130%2F130%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/executed%20notebooks-36-orange)](notebooks)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<a href="docs/images/laos.gif"><img src="docs/images/laos.gif" width="800" alt="Large-amplitude oscillatory shear of a Giesekus viscoelastic fluid showing the normalized Lissajous-Bowditch loop with tangent and secant moduli alongside the distorted stress waveform"></a>

*Nonlinear viscoelasticity in motion (Chapters 10–11): ramping oscillatory strain amplitude γ<sub>0</sub> from 0.08 to 7.5 at De = ωλ = 1 deforms the small-strain linear ellipse of a Giesekus fluid into a nonlinear parallelogram with growing odd harmonics I<sub>3</sub>/I<sub>1</sub> and divergence between tangent modulus G′<sub>M</sub> and secant modulus G′<sub>L</sub> (`tools/make_images.py`).*

</div>

`engrheo` (*Rheology for Engineers — Learning by Computing*) is a practical, self-verifying introduction to **rheology as a complete engineering discipline** — built primarily for **industrial professionals, formulation scientists, QA/QC rheometry specialists, and process engineers**. Across **18 executed chapter notebooks** and **18 executed worked-solution notebooks** backed by a lightweight NumPy/SciPy package (`engrheo`), it connects what a rheometer actually measures (and where experimental artifacts corrupt the signal) to formulation behavior and plant equipment sizing across polymers, food and beverages, coatings, cosmetics, oilfield drilling fluids, cement pastes, and fresh concrete.

## Start in 60 seconds

```bash
git clone https://github.com/ktwyw/engrheo.git
cd engrheo
pip install -e ".[notebooks]"
jupyter lab notebooks/00_python_for_rheology_data.ipynb
```

Or read all 36 executed notebooks directly on the [live Jupyter Book site](https://ktwyw.github.io/engrheo/).

## Quick start

```python
import numpy as np
from engrheo import datasets, fitting, flows

# 1. Fit a Carreau flow curve in log space with standard errors (synthetic xanthan benchmark)
rate, stress, *_ = np.loadtxt(
    datasets.path("xanthan_flow_curve.csv"), delimiter=",", comments="#", skiprows=3, unpack=True
)
fit = fitting.fit_flow_curve(rate, stress, "carreau")
print(f"eta0 = {fit.params['eta0']:.2f} +/- {fit.se['eta0']:.2f} Pa s | n = {fit.params['n']:.3f} +/- {fit.se['n']:.3f}")
# -> eta0 = 34.89 +/- 0.28 Pa s | n = 0.251 +/- 0.002

# 2. Fresh concrete pumping (Bingham: tau_y = 600 Pa, mu_p = 45 Pa s) in a 125 mm line at 30 m^3/h
pipe = flows.pipe_hb(tau_y=600.0, K=45.0, n=1.0, R=0.0625, Q=30.0 / 3600.0)
print(f"dp/L = {pipe['dp_per_L']/1e3:.2f} kPa/m (100 m: {pipe['dp_per_L']*100/1e5:.2f} bar) | plug r_p/R = {pipe['plug_radius']/0.0625:.2f}")
# -> dp/L = 88.12 kPa/m (100 m: 88.12 bar) | plug r_p/R = 0.22
```

## Place in the Rheology Book Suite

| Book | Audience & Focus | Core Scope |
|---|---|---|
| **[Rheology for Engineers (`engrheo`)](https://github.com/ktwyw/engrheo)** *(this book)* | Industrial professionals, formulators, QA/QC & process engineers, newcomers to rheology | Rheometry fixtures & operating windows, experimental corrections, flow-curve & LVE inference with uncertainties, thixotropy, suspensions, polymers, CaBER, pipe/mixing/die design, and raw-file-to-report workflows |
| **Volume I — [Computational Rheology: Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals)** | Upper-level undergraduate & entry graduate | Tensor kinematics $\mathbf{L} = \mathbf{D} + \mathbf{W}$, momentum balances, wall-to-axis quadratures, stiff $\theta$-method ODE time-stepping, NNLS Prony theory, rotating-frame objectivity & Langevin bridges |
| **Volume II — [Computational Rheology: Applied](https://github.com/ktwyw/computational-rheology-applied)** | Graduate & R&D modeling engineers | 3D frame-indifferent tensor constitutive closures (Oldroyd-B, Giesekus, FENE-P, PTT), Brownian dynamics of dumbbells & active suspensions, complex process simulations |
| **Volume III — [Computational Rheology: Advanced](https://github.com/ktwyw/computational-rheology-advanced)** | Research & viscoelastic CFD (after Owens & Phillips) | Chebyshev spectral methods, LBB-stable mixed FEM, DEVSS-G / SUPG / log-conformation high-$\mathrm{Wi}$ stabilization, augmented-Lagrangian viscoplasticity |

## Physics in motion

<p align="center">
<a href="docs/images/pipe_yield_plug.gif"><img src="docs/images/pipe_yield_plug.gif" width="800" alt="Viscoplastic Herschel-Bulkley pipe velocity profile and shrinking central plug core as pressure gradient crosses the yield threshold"></a>
</p>

*Parts I & IV in motion (Chapters 04, 06, 15): below the static restart gradient ΔP<sub>start</sub>/L = 2τ<sub>y</sub>/R = 1.20 kPa/m a yield-stress slurry remains completely blocked; exceeding ΔP<sub>start</sub>/L unlocks wall shear and shrinks the central rigid plug core r<sub>p</sub>/R = τ<sub>y</sub>/τ<sub>w</sub> along the exact Herschel–Bulkley throughput curve (`tools/make_images.py`).*

## Gallery

Every figure is computed directly from `engrheo` using the lazy-loaded `engrheo.plotting` house style (`python tools/make_images.py`).

| | |
|---|---|
| [<img src="docs/images/flow_curves.png" width="400" alt="Steady viscosity and shear stress curves of Newtonian, power-law, Carreau, and Herschel-Bulkley fluids">](docs/images/flow_curves.png) | [<img src="docs/images/rheometry_window.png" width="400" alt="Cone-plate measurable viscosity window bounded by torque and inertia limits alongside capillary Bagley plots">](docs/images/rheometry_window.png) |
| Chs. 03–04: Classical steady-shear viscosity and stress laws | Ch. 02: Cone-plate measurable operating window and multi-die Bagley plots |
| [<img src="docs/images/pipe_profiles.png" width="400" alt="Symmetric laminar pipe velocity profiles with shaded yield-stress plug and Dodge-Metzner friction chart">](docs/images/pipe_profiles.png) | [<img src="docs/images/frequency_sweep.png" width="400" alt="WLF time-temperature master curve of a polymer melt and Winter-Chambon multi-frequency gelation crossing">](docs/images/frequency_sweep.png) |
| Ch. 15: Viscoplastic plug profiles and Dodge–Metzner friction factors | Chs. 05 & 08: WLF master curve collapse and Winter–Chambon gel point |
| [<img src="docs/images/startup_overshoot.png" width="400" alt="Giesekus start-up shear stress overshoot and steady shear viscosity and first normal-stress coefficient">](docs/images/startup_overshoot.png) | [<img src="docs/images/lissajous.png" width="400" alt="Elastic and viscous LAOS Lissajous-Bowditch projections across small to large strain amplitudes">](docs/images/lissajous.png) |
| Ch. 10: Giesekus start-up overshoot and steady $\eta(\dot\gamma), \Psi_1(\dot\gamma)$ | Ch. 11: Elastic and viscous LAOS Lissajous–Bowditch projections |
| [<img src="docs/images/thixotropy_loop.png" width="400" alt="Ramp-rate-dependent thixotropic hysteresis loops and zero-stress rest-probe step test">](docs/images/thixotropy_loop.png) | [<img src="docs/images/suspensions_caber.png" width="400" alt="Krieger-Dougherty monomodal vs Farris bimodal suspension viscosity and CaBER elasto-capillary filament decay">](docs/images/suspensions_caber.png) |
| Ch. 06: Thixotropic hysteresis loops and rest-probe yield recovery | Chs. 13–14: Farris bimodal packing and CaBER elasto-capillary thinning |

## Course structure (18 chapters + 18 worked solutions)

**Part I — Rheometry, Experimental Windows & Steady Flow Curves**

| Chapter | Industrial Cases & Core Methods | Verified Against |
|---|---|---|
| [00. Python for Rheology Data and Unit Discipline](notebooks/00_python_for_rheology_data.ipynb) | CSV metadata audit, torque-to-stress consistency, log-scale local slopes | Cone-plate torque identity; 2nd-order `np.gradient` stencil |
| [01. What Rheology Measures: Process Rates, $\mathrm{De}$, and $\mathrm{Wi}$](notebooks/01_what_rheology_measures.ipynb) | Coating/pumping/spraying shear rates, Deborah vs. Weissenberg numbers | Exact cone-plate & parallel-plate radial torque quadratures |
| [02. Rheometers, Measurable Windows, and Experimental Artifacts](notebooks/02_rheometers_and_pitfalls.ipynb) | Fixture selection matrix, torque/inertia window, Bagley, Rabinowitsch, Mooney slip | Soskey–Winter, Krieger (1968), Bagley & Mooney synthetic recoveries |
| [03. Shear-Thinning Fluids: Constitutive Fitting, Log Residuals, and AIC](notebooks/03_shear_thinning_fluids.ipynb) | Xanthan thickener: Carreau/Cross/power-law log-space covariance, AIC/$\mathrm{AIC}_c$, extrapolation traps | Exact Gauss–Newton vs. `scipy.optimize.curve_fit`; 2000-run 95% CI coverage |
| [04. Yield-Stress Fluids: Field Formulas vs. Viscoplastic Protocols](notebooks/04_yield_stress_fluids.ipynb) | Yield protocol matrix, Fann 35 / API drilling mud, ICA Casson chocolate, Bingham concrete | Exact Reiner–Riwlin partially sheared Couette gap integral |

**Part II — Temperature, Thixotropy & Linear Viscoelasticity**

| Chapter | Industrial Cases & Core Methods | Verified Against |
|---|---|---|
| [05. Temperature Dependence and Time–Temperature Superposition](notebooks/05_temperature_and_tts.ipynb) | Engine oil (Arrhenius vs. VFT), 6-isotherm polymer melt master curve (WLF $a_T$ & vertical $b_T$) | Pairwise log-overlap shift recovery of exact WLF $(C_1, C_2)$ |
| [06. Thixotropy: Hysteresis Artifacts, Rest-Probe Step Tests, and Gel Strength](notebooks/06_thixotropy.ipynb) | Architectural paint hysteresis vs. ramp rate, cement-paste step + rest-probe protocol, restart head | Piecewise-exact $\lambda(t)$ vs. `solve_ivp`; zero active rest stress |
| [07. Linear Viscoelasticity: Creep–Recovery Design and Interconversion](notebooks/07_linear_viscoelasticity.ipynb) | Bread-dough Burgers creep–recovery identifiability, Boltzmann superposition, $G(t) \to J(t)$ | Exact Maxwell, Zener SLS & 9-decade Prony Volterra interconversion |
| [08. Oscillatory Rheology (SAOS): LVE Limits, Gelation, and Cox–Merz](notebooks/08_oscillatory_rheology.ipynb) | Cosmetic cream LVE limit & flow point, protein Winter–Chambon gelation $(t_{\mathrm{gel}}, n, S)$, Cox–Merz | Phase-shifted Fourier waveform projection; exact Winter–Chambon crossing |
| [09. Discrete Relaxation Spectra: Ill-Posed Inversion and Robust Moments](notebooks/09_relaxation_spectra.ipynb) | Polystyrene Prony inversion, unregularized spikes vs. Tikhonov smoothing, invariant $(\eta_0, J_e^0)$ | Exact NNLS mode recovery; noise-floor RMS & invariant $\eta_0$ check |

**Part III — Nonlinear, Extensional & Formulated Material Systems**

| Chapter | Industrial Cases & Core Methods | Verified Against |
|---|---|---|
| [10. Nonlinear Viscoelasticity: Start-Up Overshoot, Normal Stresses, and Giesekus/PTT](notebooks/10_nonlinear_viscoelasticity.ipynb) | Polymer start-up stress overshoot, $N_1$ rod climbing & $N_2$ edge fracture, multi-mode Giesekus/PTT | Bird, Armstrong & Hassager closed-form steady Giesekus & PTT equations |
| [11. Large-Amplitude Oscillatory Shear (LAOS): Lissajous Loops and Chebyshev Measures](notebooks/11_laos.ipynb) | Stirred yoghurt LAOS: phase-aligned odd harmonics $I_3/I_1$, Chebyshev $(G_M', G_L', S, T)$ | Exact cubic stiffening spring ($S, G_M', G_L'$) under arbitrary trigger phase $\phi_0$ |
| [12. Polymer Melts and Solutions: Molar-Mass Scaling and Melt Flow Index Limits](notebooks/12_polymer_melts.ipynb) | Polyethylene $\eta_0 \propto M_w^{3.4}$, Ferry vs. Doi–Edwards $M_e$, why single-point ISO 1133 MFI misleads | Hagen–Poiseuille exact check in ISO 1133 / ASTM D1238 MFI die |
| [13. Suspensions and Emulsions: Maximum Packing, Farris Design, and Shear Thickening](notebooks/13_suspensions_and_emulsions.ipynb) | Glass-bead $\phi_{\max}$ inversion, Farris bimodal slurry viscosity reduction, cornstarch thickening | Einstein dilute slope $2.5$; Quemada equivalence; Farris bimodal bound |
| [14. Extensional Rheology: Trouton Ratio, Strain Hardening, and CaBER Thinning](notebooks/14_extensional_rheology.ipynb) | Melt strain hardening (UCM vs. linear/exponential PTT), inkjet PEO CaBER ($X = 1.0$ vs. $0.7127$) | Exact UCM extensional pole $\mathrm{Wi}=0.5$; Anna–McKinley elasto-capillary $\lambda_E$ |

**Part IV — Process Equipment Design & Industrial Reporting**

| Chapter | Industrial Cases & Core Methods | Verified Against |
|---|---|---|
| [15. Pipe Flow of Non-Newtonian Fluids: Plug Profiles, Turbulence, and Restart](notebooks/15_pipe_flow_of_non_newtonian_fluids.ipynb) | Concrete pumping, drilling-mud Metzner–Reed / Dodge–Metzner hydraulics, high-$\mathrm{Bn}$ friction, line restart | Radial velocity quadrature; Buckingham–Reiner; smooth-pipe Colebrook limit |
| [16. Mixing and Polymer Processing: Metzner–Otto Power, Yield Caverns, Slit Dies, and Swell](notebooks/16_mixing_and_processing.ipynb) | Impeller power, Solomon–Elson–Nienow stagnant caverns, iterative sheet-die curve, Tanner die swell | Planar slit Poiseuille & inverse round-trip; cavern torque balance |
| [17. Capstone — From a Raw Multi-Test Rheometer Export to an Auditable Engineering Report](notebooks/17_rheometer_file_to_report.ipynb) | Parsing European locale multi-block ketchup CSV, status filtering, SAOS-vs-flow-curve cross-audit | Programmatic multi-protocol yield-stress reconciliation & QC checks |

Executed worked solutions: [Ch. 00](solutions/00_solutions.ipynb) · [Ch. 01](solutions/01_solutions.ipynb) · [Ch. 02](solutions/02_solutions.ipynb) · [Ch. 03](solutions/03_solutions.ipynb) · [Ch. 04](solutions/04_solutions.ipynb) · [Ch. 05](solutions/05_solutions.ipynb) · [Ch. 06](solutions/06_solutions.ipynb) · [Ch. 07](solutions/07_solutions.ipynb) · [Ch. 08](solutions/08_solutions.ipynb) · [Ch. 09](solutions/09_solutions.ipynb) · [Ch. 10](solutions/10_solutions.ipynb) · [Ch. 11](solutions/11_solutions.ipynb) · [Ch. 12](solutions/12_solutions.ipynb) · [Ch. 13](solutions/13_solutions.ipynb) · [Ch. 14](solutions/14_solutions.ipynb) · [Ch. 15](solutions/15_solutions.ipynb) · [Ch. 16](solutions/16_solutions.ipynb) · [Ch. 17](solutions/17_solutions.ipynb).

**Industry learning paths:** Polymers & extrusion `00–03, 05, 08–10, 12, 14, 16` · Food, cosmetics & consumer `00–04, 06–08, 11, 13, 17` · Coatings, inks & adhesives `00–06, 08, 13–14, 16–17` · Oilfield drilling fluids `00–04, 06, 13, 15` · Concrete, cement & mineral slurries `00–02, 04, 06, 13, 15–16`.

## The package (`engrheo`)

| Module | Methods |
|---|---|
| `engrheo.models` | Signed Newtonian, power law, Cross, Carreau, Carreau–Yasuda, Sisko, Bingham, Herschel–Bulkley, Casson (`stress`, `viscosity`, scale-invariant `rate_from_stress`) |
| `engrheo.fitting` | Log-residual flow-curve fitting with Jacobian covariance, Wald 95% intervals, bound detection, AIC & $\mathrm{AIC}_c$ ranking |
| `engrheo.geometry` | Cone-plate, parallel plates (Soskey–Winter), Couette (power-law & 2nd-order Krieger 1968 curvature + Reiner–Riwlin gap simulator), capillary (Bagley, Weissenberg–Rabinowitsch), Mooney slip, Dzuy–Boger `vane`, Fann 35 / API, `measurable_window` |
| `engrheo.flows` | Power-law and Herschel–Bulkley pipe & slit flows, Metzner–Reed $\mathrm{Re}_{\mathrm{MR}}$, Ryan–Johnson $\mathrm{Re}_c$, Dodge–Metzner turbulent friction, high-$\mathrm{Bn}$ Buckingham–Reiner friction, Metzner–Otto mixing power, `cavern_diameter`, modern Tanner (`0.13`) extrudate swell |
| `engrheo.tts` | Horizontal shift factors, multi-temperature master curves, WLF, Arrhenius, Vogel–Fulcher–Tammann (`vft`, `fit_vft`), entropic vertical modulus shift $b_T$ |
| `engrheo.viscoelastic` | Maxwell, Kelvin–Voigt, Zener SLS, Burgers; discrete Prony spectra; Boltzmann superposition; Volterra $G(t) \to J(t)$ interconversion; Tikhonov-regularized NNLS spectrum inversion |
| `engrheo.oscillatory` | Complex quantities, ascending/descending crossover, noise-hardened LVE limit, `winter_chambon` $(t_{\mathrm{gel}}, n, S)$, waveform Fourier projection, Cox–Merz ratio |
| `engrheo.constitutive` | Multi-mode UCM / Oldroyd-B, Giesekus, linear & exponential PTT: start-up & steady shear, uniaxial extension, auto-converged high-$\mathrm{De}$ LAOS |
| `engrheo.laos` | Phase-aligned odd-harmonic Fourier rheology and Ewoldt–Hosoi–McKinley Chebyshev measures $(e_n, v_n, G_M', G_L', \eta_M', \eta_L', S, T)$ |
| `engrheo.thixotropy` | Structural-kinetics step tests (zero active stress at rest + silent yield-strength recovery), equilibrium flow curves, stiff-integrated hysteresis loops |
| `engrheo.suspensions` | Einstein, Batchelor, Krieger–Dougherty, Quemada, Farris bimodal packing, log-residual $\phi_{\max}$ fitting |
| `engrheo.extensional` | Trouton ratio, Papageorgiou Newtonian & Entov–Hinch / Anna–McKinley CaBER elasto-capillary ($X = 1.0$ vs. $0.7127$) analysis |
| `engrheo.polymers` | Rouse-to-entangled $\eta_0(M_w)$, Ferry & Doi–Edwards entanglement molar mass $M_e$, ISO 1133 / ASTM D1238 MFI conditions |
| `engrheo.datasets` | 21 deterministic synthetic teaching CSV datasets (`[SYNTHETIC TEACHING DATASET]`) modeled after industrial materials |
| `engrheo.plotting` | Lazy-loaded publication figure style: 14-stop Josey et al. (*Nature* 636, 2024) palette, boxed 1.0 pt axes, 4-side inward ticks, `panel_label`, `slope_triangle`, `figure` |

## Installation

Requires Python 3.10 or later. Core scientific dependencies are strictly **NumPy and SciPy**.

```bash
pip install -e .               # core scientific package only (NumPy + SciPy)
pip install -e ".[notebooks]"  # plus Matplotlib, pandas, Pillow, and JupyterLab
pip install -e ".[dev]"        # plus pytest, ruff, nbclient, and CommonMark math checker
pip install -e ".[book]"       # plus Jupyter Book 2 (MyST)
pytest -q
python docs/validate.py --check
```

## Validation at a glance (`130 / 130` checks)

Every method in `engrheo` is checked deterministically in [`docs/VALIDATION.md`](docs/VALIDATION.md) (`python docs/validate.py --check`, rerun on every CI push):

| Verification Category | Representative Benchmarks | Agreement |
|---|---|---|
| Exact steady & rheometric solutions | Power-law parallel-plate (Soskey–Winter), Couette (1st- & 2nd-order Krieger), capillary (Rabinowitsch), Bagley, Mooney, odd signed-rate parity | $\le 10^{-8}$ (exact); $< 0.4\%$ wide-gap Carreau |
| Viscoplastic & turbulent pipe hydraulics | Hagen–Poiseuille, Buckingham–Reiner, Reiner–Riwlin partially sheared Couette, high-$\mathrm{Bn}$ Bingham friction, Colebrook smooth-pipe limit, 27-decade scale invariance | $\le 10^{-9}$; $\le 1\%$ vs. Colebrook |
| Linear viscoelasticity & TTS | Fourier integrals of $G(t)$, Volterra $G(t) \to J(t)$ across 9 relaxation decades, WLF shift recovery, Winter–Chambon $(t_{\mathrm{gel}}, n, S)$ | $\le 10^{-5}$ |
| Nonlinear constitutive & LAOS | Analytical UCM start-up/extension, Bird et al. steady Giesekus, linear & exponential PTT, phase-shifted ($\phi_0 \ne 0$) Chebyshev cubic spring | $\le 10^{-6}$ |
| Thixotropy, suspensions, CaBER & melts | Zero-rate rest passivity, Farris bimodal bound, Anna–McKinley ($X = 1.0$) & Papageorgiou ($X = 0.7127$) CaBER, ISO 1133 MFI, cavern torque balance | $\le 10^{-6}$ to $10^{-3}$ |
| Statistical inference | Gauss–Newton covariance vs. `scipy.optimize.curve_fit`; 2000-trial Monte Carlo 95% confidence-interval coverage | $\le 10^{-5}$; $95.7\%$ nominal coverage |

## Companion books

Other *Learning by Computing* open books by the same author on [github.com/ktwyw](https://github.com/ktwyw) include [Computational Rheology: Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals), [Computational Rheology: Applied](https://github.com/ktwyw/computational-rheology-applied), [Computational Rheology: Advanced](https://github.com/ktwyw/computational-rheology-advanced), [Herschel & Bulkley (1926) Centenary Edition](https://github.com/ktwyw/hb1926), [Printing Molten Plastic](https://github.com/ktwyw/melt-printing), [Coat-Hanger Sheet Dies](https://github.com/ktwyw/sheet-die-design), and [Polymer Physics](https://github.com/ktwyw/polyphys).

## Author

**Yanwei Wang** · School of Engineering, Nazarbayev University, Astana, Kazakhstan  
[wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or `engrheo` in teaching, R&D, or engineering design, please cite it via [CITATION.cff](CITATION.cff) or:

```bibtex
@software{Wang2026engrheo,
  author  = {Wang, Yanwei},
  title   = {Rheology for Engineers --- Learning by Computing (engrheo)},
  year    = {2026},
  version = {1.2.0},
  url     = {https://github.com/ktwyw/engrheo}
}
```

## License

- **Code** (`src/engrheo/`, `lessons/`, `solution_lessons/`, `tests/`, `tools/`): MIT ([LICENSE](LICENSE))
- **Text, figures, notebook outputs, and synthetic teaching datasets** (`docs/`, `notebooks/`, `solutions/`, `src/engrheo/data/`): CC BY 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md))
