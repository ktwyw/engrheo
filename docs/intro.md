# Rheology for Engineers

**Measurement, Formulation, and Process Design — Learning by Computing (`engrheo` v1.0.0)**

Welcome to *Rheology for Engineers*. This open book and validated Python package (`engrheo`) provide a practical, rigorous introduction to **experimental, formulation, and process rheology** designed primarily for **industrial professionals** — formulation scientists, QA/QC rheometry specialists, and process engineers working with polymers, food and beverages, coatings and paints, cosmetics, oilfield drilling fluids, cement pastes, concrete, and dense slurries.

![Large-amplitude oscillatory shear Lissajous-Bowditch curve and stress waveform of a Giesekus fluid](images/laos.gif)

**Nonlinear viscoelasticity in motion (Chapters 10–11):** sweeping oscillatory strain amplitude $\gamma_0$ from $0.08$ to $7.5$ at $De = \omega\lambda = 1$ deforms the small-strain elliptical Lissajous–Bowditch loop of a Giesekus fluid into a distorted parallelogram with growing odd Fourier harmonics $I_3/I_1 > 0$ and intracycle strain-rate thinning (`tools/make_images.py`).

## Built for Industrial Practice

Most introductory rheology courses stop either at abstract tensor continuum mechanics or at qualitative vendor brochures. In industrial laboratories and manufacturing plants, engineers face three concrete questions every day:

1. **Measurement & Operating Windows (Part I, Chapters 00–04):** *Which rheometer geometry and test protocol fit my sample, how do I convert raw torque, angular speed, pressure drop, and flow rate into true material functions, and where do low-torque floors, sample inertia, wall slip, edge fracture, solvent evaporation, or partially sheared gaps invalidate the instrument export?*
2. **Time, Temperature & Identifiability (Part II, Chapters 05–09):** *How do temperature shifting (Arrhenius, VFT, WLF), thixotropic breakdown and rest recovery, creep–recovery compliance, oscillatory gelation (Winter–Chambon), and discrete relaxation spectra work—and when does an incomplete protocol leave key parameters unidentifiable?*
3. **Microstructure to Plant Equipment (Parts III–IV, Chapters 10–17):** *How do normal-stress differences, LAOS Chebyshev fingerprints, polymer molar-mass distributions (versus single-point MFI), Farris bimodal particle packing, and CaBER filament thinning translate into pipeline pumping and restart pressure, laminar/turbulent drilling hydraulics, mixer power and yield-stress cavern size, slit-die pressure drop, extrudate swell, and auditable batch QC reports?*

## Place in the Rheology Book Suite

| Book | Primary Audience | Core Focus |
|---|---|---|
| **[Rheology for Engineers (`engrheo`)](https://github.com/ktwyw/engrheo)** *(this book)* | Industrial professionals, formulators, QA/QC & process engineers, newcomers to rheology | Rheometry fixtures & operating windows, experimental corrections, flow-curve & LVE inference with uncertainties, thixotropy, suspensions, polymers, CaBER, pipe/mixing/die design, and raw-file-to-report workflows |
| **Vol. I — [Computational Rheology: Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals)** | Upper-level undergraduate & entry graduate | Tensor kinematics $\mathbf{L} = \mathbf{D} + \mathbf{W}$, momentum balances, wall-to-axis quadratures, stiff $\theta$-method ODE time-stepping, NNLS Prony theory, rotating-frame objectivity & Langevin bridges |
| **Vol. II — [Computational Rheology: Applied](https://github.com/ktwyw/computational-rheology-applied)** | Graduate & R&D modeling engineers | 3D frame-indifferent tensor constitutive closures (Oldroyd-B, Giesekus, FENE-P, PTT), Brownian dynamics of dumbbells & active matter, complex process simulations |
| **Vol. III — [Computational Rheology: Advanced](https://github.com/ktwyw/computational-rheology-advanced)** | Research & viscoelastic CFD specialists | Chebyshev spectral methods, LBB-stable mixed FEM, DEVSS-G / SUPG / log-conformation high-$\mathrm{Wi}$ stabilization, augmented-Lagrangian viscoplasticity |

## Industry Learning Paths

- **Polymers, Extrusion & Molding:** Chapters `00`–`03`, `05`, `08`–`10`, `12`, `14`, `16`
- **Food, Cosmetics & Personal Care:** Chapters `00`–`04`, `06`–`08`, `11`, `13`, `17`
- **Coatings, Inks & Adhesives:** Chapters `00`–`06`, `08`, `13`–`14`, `16`–`17`
- **Oilfield Drilling & Completion Fluids:** Chapters `00`–`04`, `06`, `13`, `15`
- **Cement, Concrete, Mining & Ceramic Slurries:** Chapters `00`–`02`, `04`, `06`, `13`, `15`–`16`

## Provenance of Course Datasets

Every chapter implements its core numerical method transparently in NumPy/SciPy (*Inside the Algorithm*) before calling `engrheo`, and verifies every calculation with quantitative `assert` checks against **124 independent analytical and quadrature benchmarks** ([Validation Report](VALIDATION.md)). All 21 bundled CSV files in `engrheo.datasets` are **Tier 2 — Synthetic Teaching Datasets** generated deterministically by `tools/make_course_data.py` with realistic instrument noise, quantization, and non-steady-state artifacts, explicitly tagged `[SYNTHETIC TEACHING DATASET]` so parameter-recovery accuracy can be audited against known ground truth without confusing synthetic benchmarks with primary experimental certification.

## Author

**Yanwei Wang** · School of Engineering, Nazarbayev University, Astana, Kazakhstan  
[wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)
