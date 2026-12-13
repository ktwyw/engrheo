# Worked Solutions (`solutions/`)

Eighteen executed, self-verifying worked-solution notebooks (`00_solutions.ipynb`–`17_solutions.ipynb`), paired 1-to-1 with the 54 graded `Verify`, `Diagnose`, and `Extend` exercises across [`../notebooks/`](../notebooks/).

Every solution notebook states the **Engineering & Mathematical Strategy** before computing, verifies its results with quantitative `assert` checks, and includes at least one publication-quality diagnostic figure.

Rebuilt deterministically from `solution_lessons/sol00.py`–`solution_lessons/sol17.py` via:

```bash
python tools/build_all_notebooks.py
```
