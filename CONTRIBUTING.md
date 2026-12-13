# Contributing to `engrheo`

Contributions are welcome — bug reports, new analytical or quadrature validation benchmarks, experimental diagnostic cases, worked exercises, and constitutive or process-design methods.

## Architecture & Source of Truth

- **Core scientific package (`src/engrheo/`):** Strictly depends only on `numpy` and `scipy`. Any Matplotlib helpers live inside `src/engrheo/plotting.py` and are lazy-loaded via `engrheo.__getattr__` so minimal wheel installations (`pip install .`) never import `matplotlib` or `pandas`.
- **Canonical notebook generators (`lessons/` & `solution_lessons/`):** The 18 course chapters (`notebooks/00_*.ipynb`–`17_*.ipynb`) and 18 worked-solution manuals (`solutions/00_solutions.ipynb`–`17_solutions.ipynb`) are generated and executed deterministically from `lessons/ch00.py`–`ch17.py` and `solution_lessons/sol00.py`–`sol17.py`. **Never hand-edit `.ipynb` files directly** — edit the Python lesson module and rebuild via `python tools/build_all_notebooks.py`.
- **Companion book (`myst.yml`, `docs/`):** Built with Jupyter Book 2 (`mystmd`) from stored notebook outputs without re-execution during deployment.

## Adding or Modifying Methods

1. Use **coherent SI units** (`Pa`, `Pa·s`, `s⁻¹`, `rad/s`, `N·m`, `m`, `m³/s`, `K`, `kg/m³`, `J/mol`) at module boundaries and document every argument's units and primary literature citation in the docstring.
2. Enforce input-domain and finiteness (`NaN` / `Inf`) validation, odd/even signed-rate parity where applicable, and scale-relative root-finding tolerances.
3. Add unit/regression tests under `tests/` and at least one independent analytical, quadrature, or convergence check in `docs/validate.py` (then run `python docs/validate.py` to update `docs/VALIDATION.md`).

## Pre-Submission Verification Checklist

Run the full local verification suite from the repository root before opening a pull request:

```bash
pip install -e ".[dev,book]"

# 1. Rebuild any modified chapter or solution notebooks (or pass --check to verify sync)
python tools/build_all_notebooks.py --check

# 2. Lint source, tests, docs, tools, and lesson generators
ruff check src tests docs tools lessons solution_lessons

# 3. Run unit tests, doctests, and scientific regression tests
pytest -q

# 4. Verify all 130 deterministic validation checks match docs/VALIDATION.md
python docs/validate.py --check

# 5. Audit all 36 notebooks for 6-part structure, academic tone, stored outputs, and CommonMark math
python tools/check_notebooks.py

# 6. Verify zero warnings/errors in the MyST HTML book build
npx --yes mystmd build --html
```
