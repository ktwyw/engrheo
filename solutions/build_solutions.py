"""Build and execute engrheo worked-solution notebooks from canonical solution_lessons/ modules.

Thin CLI wrapper around ``tools/build_all_notebooks.py`` for backward-compatible invocation:
    python solutions/build_solutions.py
    python solutions/build_solutions.py 05 12
    python solutions/build_solutions.py --check
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build_all_notebooks import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
