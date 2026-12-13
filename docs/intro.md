# Rheology for Engineers

**Measurement, Formulation, and Process Design — Learning by Computing (`engrheo` v1.2.0)**

Welcome to *Rheology for Engineers*. This open self-study textbook and validated Python package (`engrheo`) provide a practical, rigorous introduction to **experimental, formulation, and process rheology** written primarily for **industrial professionals and engineering newcomers** — formulation scientists, QA/QC rheometry specialists, and chemical, mechanical, civil, petroleum, food, coatings, and polymer engineers who want to master rheology through physical intuition, worked calculations, and reproducible Python computation.

![Large-amplitude oscillatory shear Lissajous-Bowditch curve and stress waveform of a Giesekus fluid](images/laos.gif)

**Nonlinear viscoelasticity in motion (Chapters 10–11):** sweeping oscillatory strain amplitude $\gamma_0$ from $0.08$ to $7.5$ at Deborah number $\mathrm{De} = \omega\lambda = 1$ deforms the small-strain elliptical Lissajous–Bowditch loop of a Giesekus fluid into a distorted parallelogram with growing third-harmonic intensity $I_3/I_1 > 0$ and intracycle strain-rate thinning (`tools/make_images.py`).

---

## Why Engineers Need More Than a Single "Viscosity" Number

Undergraduate fluid mechanics trains engineers to treat viscosity $\mu$ as a fixed material constant looked up in a handbook table at a given temperature. That assumption works well for water, air, simple solvents, and light mineral oils. Inside industrial plants and formulation laboratories, however, almost every high-value fluid violates Newton's linear law of viscosity:

- **Shear-rate dependence spanning six decades:** A waterborne architectural coating sits on a vertical wall at $\dot\gamma \sim 0.1\ \mathrm{s^{-1}}$ (where high viscosity prevents sagging), passes through a transfer pipe at $\dot\gamma \sim 200\ \mathrm{s^{-1}}$, and atomizes at a spray nozzle at $\dot\gamma \sim 10^5\ \mathrm{s^{-1}}$ (where viscosity must drop thousand-fold). Quoting a single spindle reading in centipoise at $20\ \mathrm{rpm}$ tells a process engineer almost nothing about sag or sprayability.
- **Yield stress and plug flow:** Cement pastes, drilling muds, chocolate, ketchup, and cosmetic creams behave as elastic solids below a critical yield stress $\tau_y$ and flow as shear-thinning liquids only where local stress exceeds $\tau_y$, creating rigid unyielded plugs in pipes and stagnant caverns around mixing impellers.
- **Thixotropy and structural memory:** When shear stops, colloidal networks rebuild over seconds to hours; static pipeline restart pressure after an unplanned shutdown depends directly on structural rest kinetics.
- **Viscoelasticity and normal stresses:** Entangled polymer melts, doughs, and gels store elastic energy alongside viscous dissipation, driving start-up torque spikes, extrudate die swell, rod climbing, and elastic filament stringing.

![Viscoplastic pipe restart and plug-core velocity profile as pressure gradient increases past the yield threshold](images/pipe_yield_plug.gif)

**Viscoplastic pipeline restart in motion (Chapters 04 & 15):** a Herschel–Bulkley slurry remains completely blocked with $Q = 0$ until the axial pressure gradient $\Delta P / L$ exceeds the wall yield threshold $2\tau_y / R$, after which an unyielded central plug of radius $r_p / R = \tau_y / \tau_w$ shrinks progressively toward the pipe centerline as throughput rises.

---

## How to Use This Book for Independent Self-Study

This course is structured specifically so you can work through it **independently at your own pace**, without needing prior coursework in tensor calculus or continuum mechanics. Every one of the **18 chapters** (`00`–`17`) follows the same predictable six-part pedagogical architecture:

1. **Context, Industrial Motivation & Physical Intuition:** Starts from concrete plant-floor and formulation failures, explaining *why* Newtonian intuition breaks down before introducing formal notation.
2. **Physical Principles, Derivations & Worked Engineering Hand Calculations:** Derives the governing equations from clear force, torque, and kinematic balances, explains what every parameter means physically, and walks through an explicit **pocket-calculator SI hand check** so you can verify orders of magnitude before running code.
3. **Inside the Algorithm & Computational Roadmap:** Opens the "black box" of rheometer software—implementing uneven-grid differentiation, non-uniform quadratures, log-residual MLE, Volterra creep inversion, regularized NNLS Prony spectra, and stiff constitutive ODE solvers transparently in ~25–45 lines of NumPy/SciPy, with explicit **Experimental & Numerical Watch-Outs**.
4. **Analysis, Visualization & Detailed Figure Walkthroughs:** Pairs publication-grade two-panel diagnostic figures with step-by-step **How to Read Figure** guides explaining how to diagnose healthy versus artifact-corrupted data on your own instrument and translate numbers into process decisions.
5. **Key Takeaways for Industrial Practice & Self-Check Questions:** Summarizes actionable rules of thumb followed by three collapsible `<details>` conceptual and quantitative self-test questions with full worked explanations.
6. **Three Graded Exercises (`Verify`, `Diagnose`, `Extend`) + Full Worked Solution Manuals:** Every chapter ends with three structured exercises paired with a dedicated, self-contained **Worked Solution Notebook** (`solutions/00_solutions.ipynb`–`17_solutions.ipynb`) featuring setup derivations, self-verifying `assert` checks, publication plots, and engineering interpretations.

### Recommended Self-Study Routine
- **Zero-install browser study:** Open any chapter on this site and click **Open in Google Colab** at the top of the page; every notebook installs `engrheo` automatically if not already present.
- **Local engineering workstation:** Clone [github.com/ktwyw/engrheo](https://github.com/ktwyw/engrheo), install with `pip install -e ".[dev]"`, and modify the parameters in the code cells to match your own fluid recipes, pipe diameters, or rheometer geometries.
- **Active recall:** Read the Worked Hand Calculation with pen and paper, answer the three collapsible Self-Check Questions before expanding the answers, and attempt the three end-of-chapter exercises before opening the corresponding Worked Solution Manual.

---

## Industry Self-Study Tracks

If you are studying rheology to solve an immediate industrial problem, start with **Chapters 00–03** (unit discipline, process shear rates, measurable rheometer windows, and log-residual flow-curve fitting), then follow the track closest to your sector:

- **Polymers, Extrusion, Film Blowing & Injection Molding:** Chapters `00`–`03`, `05` (WLF shifting), `08`–`10` (SAOS, Prony spectra, Giesekus/PTT normal stresses), `12` (molar-mass scaling vs. MFI limits), `14` (extensional hardening), `16` (slit dies, sharkskin, Tanner extrudate swell).
- **Coatings, Inks, Adhesives & Additive Print Pastes:** Chapters `00`–`06` (measurability windows, yield stress, temperature, thixotropic sag/leveling recovery), `08` (curing & Winter–Chambon gelation), `13`–`14` (pigment loading, CaBER misting/stringing), `16`–`17`.
- **Food, Cosmetics, Pharmaceuticals & Personal Care:** Chapters `00`–`04`, `06`–`08` (thixotropy, creep–recovery texture, LVE stability & flow point), `11` (LAOS Lissajous & Chebyshev mouthfeel/spreading fingerprints), `13` (emulsions), `17` (auditable QC reporting).
- **Oilfield Drilling, Cementing & Completion Fluids:** Chapters `00`–`02` (Couette curvature & Fann 35 viscometry), `04` (API two-point bias vs. full Herschel–Bulkley), `06` (static gel strength buildup), `13` (barite/bentonite solids loading), `15` (plug hydraulics, Dodge–Metzner turbulence & pump restart).
- **Cement, Concrete, Mining Tailings & Ceramic Slurries:** Chapters `00`–`02` (wall-slip Mooney diagnostics), `04` (Bingham/Herschel–Bulkley yield protocols), `06` (formwork rest recovery), `13` (Farris bimodal particle packing & frictional shear thickening), `15`–`16` (pipeline pressure drop & mixing yield caverns).

---

## Place in the Rheology Book Suite

| Book | Primary Audience | Core Focus |
|---|---|---|
| **[Rheology for Engineers (`engrheo`)](https://github.com/ktwyw/engrheo)** *(this book)* | Industrial professionals, formulators, QA/QC & process engineers, newcomers to rheology | Rheometry fixtures & operating windows, experimental corrections, flow-curve & LVE inference with uncertainties, thixotropy, suspensions, polymers, CaBER, pipe/mixing/die design, and raw-file-to-report workflows |
| **Vol. I — [Computational Rheology: Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals)** | Upper-level undergraduate & entry graduate | Tensor kinematics $\mathbf{L} = \mathbf{D} + \mathbf{W}$, momentum balances, wall-to-axis quadratures, stiff $\theta$-method ODE time-stepping, NNLS Prony theory, rotating-frame objectivity & Langevin bridges |
| **Vol. II — [Computational Rheology: Applied](https://github.com/ktwyw/computational-rheology-applied)** | Graduate & R&D modeling engineers | 3D frame-indifferent tensor constitutive closures (Oldroyd-B, Giesekus, FENE-P, PTT), Brownian dynamics of dumbbells & active matter, complex process simulations |
| **Vol. III — [Computational Rheology: Advanced](https://github.com/ktwyw/computational-rheology-advanced)** | Research & viscoelastic CFD specialists | Chebyshev spectral methods, LBB-stable mixed FEM, DEVSS-G / SUPG / log-conformation high-$\mathrm{Wi}$ stabilization, augmented-Lagrangian viscoplasticity |

## Provenance of Course Datasets

Every chapter implements its core numerical method transparently in NumPy/SciPy (*Inside the Algorithm*) before calling `engrheo`, and verifies every calculation with quantitative `assert` checks against **130 independent analytical and quadrature benchmarks** ([Validation Report](VALIDATION.md)). All 21 bundled CSV files in `engrheo.datasets` are **Tier 2 — Synthetic Teaching Datasets** generated deterministically by `tools/make_course_data.py` with realistic instrument noise, quantization, and non-steady-state artifacts, explicitly tagged `[SYNTHETIC TEACHING DATASET]` so parameter-recovery accuracy can be audited against known ground truth without confusing synthetic benchmarks with primary experimental certification.

## Author

**Yanwei Wang** · School of Engineering, Nazarbayev University, Astana, Kazakhstan  
[wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)
