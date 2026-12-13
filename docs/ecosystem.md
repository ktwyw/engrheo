# Place in the Rheology Ecosystem

*Rheology for Engineers* (`engrheo`) serves as the **broad industrial and experimental gateway** to the author's open rheology textbook collection.

## Complementary Roles Across the Collection

| Repository & Live Book | Pedagogical Role | When to Choose It |
|---|---|---|
| **[Rheology for Engineers (`engrheo`)](https://github.com/ktwyw/engrheo)** *(this book)* | Practical introduction to rheology as a physical, experimental, and engineering discipline (18 chapters + 18 solutions, 15-module toolkit) | You work in R&D formulation, rheometry QA/QC, or process engineering and want to select fixtures, diagnose artifacts, fit data with honest confidence intervals, characterize viscoelastic/thixotropic/particulate materials, and size pipes, mixers, and dies |
| **[Computational Rheology: Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals)** | Volume I of the *Computational Rheology* trilogy (16 chapters + 16 solutions) | You want to build numerical solvers from first principles: 3D kinematics, $O(h^2)$ channel quadratures, $A$-/$L$-stable ODE integrators, rotating-frame tensor objectivity, and thermal Langevin simulations |
| **[Computational Rheology: Applied](https://github.com/ktwyw/computational-rheology-applied)** | Volume II of the *Computational Rheology* trilogy | You are ready to simulate 3D objective tensor constitutive equations (Oldroyd-B, Giesekus, FENE-P, PTT) and Brownian dynamics ensembles |
| **[Computational Rheology: Advanced](https://github.com/ktwyw/computational-rheology-advanced)** | Volume III of the *Computational Rheology* trilogy (after Owens & Phillips) | You are implementing spectral methods, mixed finite elements, log-conformation high-$\mathrm{Wi}$ stabilization, or augmented-Lagrangian viscoplastic PDE solvers |
| **[Herschel & Bulkley (1926) Centenary Edition (`hb1926`)](https://github.com/ktwyw/hb1926)** | Primary-source multilingual archive & capillary rheology monographs | You want the complete 1926 ASTM and *Kolloid-Zeitschrift* primary papers, historical capillary data verification, and Papanastasiou FVM plug-flow solvers |
| **[Coat-Hanger Sheet Dies (`sheet-die-design`)](https://github.com/ktwyw/sheet-die-design)** & **[Printing Molten Plastic (`melt-printing`)](https://github.com/ktwyw/melt-printing)** | Domain-specific polymer processing monographs | You are designing manifold sheet extrusion dies or non-isothermal material-extrusion additive manufacturing processes |
| **[Polymer Physics (`polyphys`)](https://github.com/ktwyw/polyphys)** | Molecular foundations of polymer chains, solutions, networks, and dynamics | You want deeper statistical mechanics of chain conformations, scaling theory, rubber elasticity, Rouse/Zimm dynamics, and reptation |

## Four-Tier Result and Dataset Taxonomy

Across `engrheo` and its sibling books, every calculation and figure follows a strict four-tier epistemic classification:

1. **Tier 1 — Exact Analytical & Independent Quadrature Verification:** Closed-form solutions (Hagen–Poiseuille, Buckingham–Reiner, Reiner–Riwlin partially sheared Couette, Soskey–Winter rim stress, Weissenberg–Rabinowitsch wall rate, UCM start-up/extension, Bird et al. steady Giesekus, Ewoldt–Hosoi–McKinley cubic stiffening spring) compared against independent numerical integration or ODE solvers.
2. **Tier 2 — Synthetic Inverse & Identifiability Benchmarks:** All 21 CSV files in `engrheo.datasets` are generated deterministically by `tools/make_course_data.py` with stated constitutive parameters, instrument noise, quantization, and experimental pitfalls. Recovering known generating parameters tests an *analysis workflow* and exposes *unidentifiable protocols*, without claiming experimental certification of a commercial sample.
3. **Tier 3 — Empirical & Semi-Empirical Engineering Correlations:** Field and design correlations such as Dodge–Metzner turbulent pipe friction, Ryan–Johnson transition Reynolds number, Metzner–Otto impeller shear rate $\dot\gamma_{\mathrm{avg}} = k_s N$, Solomon–Elson–Nienow cavern scaling, Cox–Merz empirical equivalence, and Tanner extrudate swell, presented with explicit validity domains.
4. **Tier 4 — Kinematic & Operating-Window Schematics:** Conceptual regime maps and measurable-window envelopes explicitly labeled as diagnostic boundaries.
