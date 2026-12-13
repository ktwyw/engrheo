# Course Notebooks (`notebooks/`)

Eighteen executed *Learning by Computing* chapters organized into four industrial parts, designed for formulation scientists, QA/QC rheometry specialists, and process engineers across polymers, food and consumer products, coatings, cosmetics, oilfield drilling fluids, cement, concrete, and dense slurries.

Every chapter follows the 6-part *Learning by Computing* architecture (Learning Objectives, Physical Principles & Governing Equations, *Inside the Algorithm* with Numerical & Experimental Watch-Outs, Analysis & Visualization with quantitative `assert` checks and *How to Read Figure* guides, Conceptual Self-Check Q&A cards, and three graded `Verify` / `Diagnose` / `Extend` exercises paired 1-to-1 with [`../solutions/`](../solutions/)).

| Ch. | Notebook | Part | Time | Prerequisites | Worked Solutions |
|:--:|:--|:--|:--:|:--|:--:|
| [00](00_python_for_rheology_data.ipynb) | Python for Rheology Data and Unit Discipline | Part I | 45–60 min | Basic Python | [Solutions](../solutions/00_solutions.ipynb) |
| [01](01_what_rheology_measures.ipynb) | What Rheology Measures: Process Rates, $\mathrm{De}$, and $\mathrm{Wi}$ | Part I | 45–60 min | Ch. 00; basic mechanics | [Solutions](../solutions/01_solutions.ipynb) |
| [02](02_rheometers_and_pitfalls.ipynb) | Rheometers, Measurable Windows, and Experimental Artifacts | Part I | 75 min | Chs. 00–01 | [Solutions](../solutions/02_solutions.ipynb) |
| [03](03_shear_thinning_fluids.ipynb) | Shear-Thinning Fluids: Constitutive Fitting, Log Residuals, and AIC | Part I | 60 min | Chs. 00–02 | [Solutions](../solutions/03_solutions.ipynb) |
| [04](04_yield_stress_fluids.ipynb) | Yield-Stress Fluids: Field Formulas vs. Viscoplastic Protocols | Part I | 60–75 min | Chs. 02–03 | [Solutions](../solutions/04_solutions.ipynb) |
| [05](05_temperature_and_tts.ipynb) | Temperature Dependence and Time–Temperature Superposition | Part II | 60 min | Chs. 00, 03 | [Solutions](../solutions/05_solutions.ipynb) |
| [06](06_thixotropy.ipynb) | Thixotropy: Hysteresis Artifacts, Rest-Probe Step Tests, and Gel Strength | Part II | 60–75 min | Chs. 03–04 | [Solutions](../solutions/06_solutions.ipynb) |
| [07](07_linear_viscoelasticity.ipynb) | Linear Viscoelasticity: Creep–Recovery Design and Interconversion | Part II | 60–75 min | Chs. 01, 03 | [Solutions](../solutions/07_solutions.ipynb) |
| [08](08_oscillatory_rheology.ipynb) | Oscillatory Rheology (SAOS): LVE Limits, Gelation, and Cox–Merz | Part II | 75 min | Chs. 05, 07 | [Solutions](../solutions/08_solutions.ipynb) |
| [09](09_relaxation_spectra.ipynb) | Discrete Relaxation Spectra: Ill-Posed Inversion and Robust Moments | Part II | 60–75 min | Chs. 05, 07–08 | [Solutions](../solutions/09_solutions.ipynb) |
| [10](10_nonlinear_viscoelasticity.ipynb) | Nonlinear Viscoelasticity: Start-Up Overshoot, Normal Stresses, and Giesekus/PTT | Part III | 75 min | Chs. 07–09 | [Solutions](../solutions/10_solutions.ipynb) |
| [11](11_laos.ipynb) | Large-Amplitude Oscillatory Shear (LAOS): Lissajous Loops and Chebyshev Measures | Part III | 60–75 min | Chs. 08, 10 | [Solutions](../solutions/11_solutions.ipynb) |
| [12](12_polymer_melts.ipynb) | Polymer Melts and Solutions: Molar-Mass Scaling and Melt Flow Index Limits | Part III | 60 min | Chs. 03, 05, 08 | [Solutions](../solutions/12_solutions.ipynb) |
| [13](13_suspensions_and_emulsions.ipynb) | Suspensions and Emulsions: Maximum Packing, Farris Design, and Shear Thickening | Part III | 60 min | Chs. 03–04 | [Solutions](../solutions/13_solutions.ipynb) |
| [14](14_extensional_rheology.ipynb) | Extensional Rheology: Trouton Ratio, Strain Hardening, and CaBER Thinning | Part III | 60–75 min | Chs. 07, 10 | [Solutions](../solutions/14_solutions.ipynb) |
| [15](15_pipe_flow_of_non_newtonian_fluids.ipynb) | Pipe Flow of Non-Newtonian Fluids: Plug Profiles, Turbulence, and Restart | Part IV | 60–75 min | Chs. 03–04 | [Solutions](../solutions/15_solutions.ipynb) |
| [16](16_mixing_and_processing.ipynb) | Mixing and Polymer Processing: Metzner–Otto Power, Yield Caverns, Slit Dies, and Swell | Part IV | 60–75 min | Chs. 03–04, 10, 15 | [Solutions](../solutions/16_solutions.ipynb) |
| [17](17_rheometer_file_to_report.ipynb) | Capstone — From a Raw Multi-Test Rheometer Export to an Auditable Engineering Report | Part IV | 75–90 min | Chs. 00, 02–04, 06, 08 | [Solutions](../solutions/17_solutions.ipynb) |

## Rebuilding and Verifying

All notebooks are generated deterministically from `lessons/ch00.py`–`lessons/ch17.py` and `solution_lessons/sol00.py`–`solution_lessons/sol17.py`:

```bash
python tools/build_all_notebooks.py          # build and execute all 36 notebooks
python tools/build_all_notebooks.py --check  # check 100% source sync
python tools/check_notebooks.py              # audit structure, tone, outputs, and CommonMark math
```
