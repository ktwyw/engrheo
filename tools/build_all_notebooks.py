"""Build (and optionally execute or sync-check) engrheo chapter and solution notebooks from lessons/ and solution_lessons/.

Usage:
    python tools/build_all_notebooks.py                # build and execute all 36 notebooks
    python tools/build_all_notebooks.py 00 01 02       # build and execute chapters + solutions 00, 01, 02
    python tools/build_all_notebooks.py --no-run 00    # build unexecuted .ipynb shells for chapter + solution 00
    python tools/build_all_notebooks.py --check        # verify stored .ipynb cell sources match lesson generators
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_notebook

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lessons._shared import CHAPTER_BY_NUM, CHAPTERS  # noqa: E402
from tools.execute_inprocess import execute_notebook_file  # noqa: E402


def _normalize_sources(cells) -> list[tuple[str, str]]:
    out = []
    for c in cells:
        ctype = c["cell_type"] if isinstance(c, dict) else c.cell_type
        src = c["source"] if isinstance(c, dict) else c.source
        if isinstance(src, list):
            src = "".join(src)
        out.append((str(ctype), str(src).replace("\r\n", "\n").strip()))
    return out


def _make_nb(cells):
    return new_notebook(
        cells=list(cells),
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapters", nargs="*", help="Two-digit chapter numbers (e.g. 00 01 15); omit for all 00..17.")
    parser.add_argument("--no-run", action="store_true", help="Write .ipynb shells without executing code cells.")
    parser.add_argument("--check", action="store_true", help="Check that stored .ipynb cell sources match generators.")
    args = parser.parse_args()

    if args.chapters:
        nums = [int(x) for x in args.chapters]
    else:
        nums = [c.num for c in CHAPTERS]

    mismatches: list[str] = []
    to_execute: list[Path] = []

    for num in nums:
        meta = CHAPTER_BY_NUM[num]
        ch_mod = importlib.import_module(f"lessons.ch{num:02d}")
        sol_mod = importlib.import_module(f"solution_lessons.sol{num:02d}")
        ch_cells = ch_mod.CELLS
        sol_cells = sol_mod.CELLS

        ch_path = ROOT / "notebooks" / f"{meta.stem}.ipynb"
        sol_path = ROOT / "solutions" / f"{num:02d}_solutions.ipynb"

        if args.check:
            for label, target_path, gen_cells in (
                (f"notebooks/{meta.stem}.ipynb", ch_path, ch_cells),
                (f"solutions/{num:02d}_solutions.ipynb", sol_path, sol_cells),
            ):
                if not target_path.is_file():
                    mismatches.append(f"Missing generated notebook: {label}")
                    continue
                stored = nbformat.read(target_path, as_version=4)
                if _normalize_sources(stored.cells) != _normalize_sources(gen_cells):
                    mismatches.append(f"Out-of-sync cell sources in {label}")
        else:
            nbformat.write(_make_nb(ch_cells), ch_path)
            nbformat.write(_make_nb(sol_cells), sol_path)
            print(f"Built {ch_path.relative_to(ROOT)} ({len(ch_cells)} cells) and {sol_path.relative_to(ROOT)} ({len(sol_cells)} cells)")
            to_execute.extend([ch_path, sol_path])

    if args.check:
        if mismatches:
            for m in mismatches:
                print(f"[SYNC FAIL] {m}", file=sys.stderr)
            return 1
        print(f"All {2 * len(nums)} notebooks are 100% in sync with lesson generators.")
        return 0

    if not args.no_run:
        for nb_path in to_execute:
            execute_notebook_file(nb_path, nb_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
