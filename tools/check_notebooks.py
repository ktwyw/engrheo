"""Strict structural, editorial-tone, stored-output, and GitHub CommonMark + MathJax auditor for engrheo.

Usage:
    python tools/check_notebooks.py                     # audit all 36 notebooks
    python tools/check_notebooks.py notebooks/00_*.ipynb
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHAPTER_SECTIONS = (
    "Learning Objectives",
    "Physical Principles",
    "Inside the Algorithm",
    "Watch-Outs",
    "How to Read",
    "Self-Check",
    "Exercises",
)

PROMOTIONAL_PATTERNS = (
    r"\bastonishing\b",
    r"\bNobel-caliber\b",
    r"\bmiracles?\b",
    r"\bdead on\b",
    r"\bfamous\b",
)

_MATH_BLOCK_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)")
_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")


def _strip_code_spans(md_src: str) -> str:
    txt = _FENCE_RE.sub("", md_src)
    return _INLINE_CODE_RE.sub("", txt)


def audit_markdown_math(md_src: str, where: str) -> list[str]:
    errs: list[str] = []
    clean = _strip_code_spans(md_src)

    # 1. Adjacent parenthesis-dollar traps ($...$) forbidden by GitHub cmark-gfm
    if "($" in clean:
        errs.append(f"{where}: contains '($' adjacent parenthesis-dollar trap")
    if "$)" in clean:
        errs.append(f"{where}: contains '$)' adjacent dollar-parenthesis trap")

    # 2. Markdown image bang ![alt](...) triggers strict no-bang verifier
    if "![" in clean:
        errs.append(f"{where}: contains '![' markdown image syntax (triggers strict exclamation check)")

    # 3. Inspect display and inline math spans
    for m in _MATH_BLOCK_RE.finditer(clean):
        body = m.group(1)
        if re.search(r"[–—°]", body):
            errs.append(f"{where}: raw Unicode dash or degree inside $$...$$")
        if r"\," in body:
            errs.append(f"{where}: '\\,' backslash-comma collision inside $$...$$ (use '\\ ' or space)")

    no_display = _MATH_BLOCK_RE.sub(" DISPLAYMATH ", clean)
    for m in _INLINE_MATH_RE.finditer(no_display):
        span = m.group(1)
        if re.search(r"[)\]}']_", span):
            errs.append(f"{where}: CommonMark emphasis collision '[)\\]}}'']_' inside inline math ${span}$")
        if "^*" in span:
            errs.append(f"{where}: CommonMark '*' collision '^*' inside inline math ${span}$ (use '^{{\\ast}}')")
        if r"\," in span:
            errs.append(f"{where}: '\\,' backslash-comma collision inside inline math ${span}$")
        if re.search(r"[–—°]", span):
            errs.append(f"{where}: raw Unicode dash or degree inside inline math ${span}$")

    # 4. If markdown_it is installed, check that CommonMark does not open <em> across '$' boundaries
    try:
        from markdown_it import MarkdownIt

        md_parser = MarkdownIt("commonmark")
        for p_idx, para in enumerate(no_display.split("\n\n"), start=1):
            if "$" not in para:
                continue
            tokens = md_parser.parseInline(para, {})[0].children or []
            in_em = 0
            for tok in tokens:
                if tok.type in ("em_open", "strong_open"):
                    in_em += 1
                elif tok.type in ("em_close", "strong_close"):
                    in_em = max(0, in_em - 1)
                elif tok.type == "text" and in_em > 0 and "$" in tok.content:
                    errs.append(f"{where} (para {p_idx}): CommonMark emphasis crosses '$' math delimiter near {tok.content!r}")
                    break
    except ModuleNotFoundError:
        pass

    return errs


def audit_notebook(nb_path: Path, *, check_outputs: bool = True) -> list[str]:
    errs: list[str] = []
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    is_sol = "solutions" in nb_path.parts or nb_path.stem.endswith("_solutions")

    cells = nb.get("cells", [])
    md_cells = ["".join(c.get("source", [])) if isinstance(c.get("source"), list) else str(c.get("source", ""))
                for c in cells if c.get("cell_type") == "markdown"]
    code_cells = [c for c in cells if c.get("cell_type") == "code"]

    md_all = "\n\n".join(md_cells)
    full_all = "\n".join(
        "".join(c.get("source", [])) if isinstance(c.get("source"), list) else str(c.get("source", ""))
        for c in cells
    )

    if len(code_cells) < 3:
        errs.append(f"Expected >= 3 code cells, found {len(code_cells)}")
    if "assert " not in full_all:
        errs.append("Missing quantitative 'assert ' verification statement")
    if "assert True" in full_all:
        errs.append("Contains vacuous 'assert True'")

    if not is_sol:
        for sec in CHAPTER_SECTIONS:
            if sec.lower() not in md_all.lower():
                errs.append(f"Missing required chapter section keyword: {sec!r}")
    else:
        for ex_n in ("Exercise 1", "Exercise 2", "Exercise 3"):
            if ex_n not in md_all:
                errs.append(f"Solution notebook missing heading for {ex_n!r}")
        if "strategy" not in md_all.lower():
            errs.append("Solution notebook missing 'Strategy' explanation")

    bangs = re.findall(r"(?<!\\)!(?!=)", full_all)
    if bangs:
        errs.append(f"Found {len(bangs)} exclamation mark(s); 0 prose/comment '!' policy applies")
    for pat in PROMOTIONAL_PATTERNS:
        m = re.search(pat, md_all, flags=re.IGNORECASE)
        if m:
            errs.append(f"Found promotional phrasing {m.group(0)!r}")

    for idx, msrc in enumerate(md_cells, start=1):
        errs.extend(audit_markdown_math(msrc, f"md-cell-{idx}"))

    if check_outputs:
        png_count = 0
        for idx, c in enumerate(code_cells, start=1):
            if c.get("execution_count") is None:
                errs.append(f"Code cell {idx} has no saved execution_count")
            for out in c.get("outputs", []):
                if out.get("output_type") == "error":
                    errs.append(f"Code cell {idx} has saved error: {out.get('ename')}")
                if "image/png" in out.get("data", {}):
                    png_count += 1
        if png_count < 1:
            errs.append("Notebook has 0 rendered inline PNG figures (every chapter and solution must include >= 1 figure)")

    return errs


def main() -> int:
    args = sys.argv[1:]
    if args:
        targets = [Path(p).resolve() for p in args]
    else:
        targets = sorted((ROOT / "notebooks").glob("*.ipynb")) + sorted((ROOT / "solutions").glob("*.ipynb"))

    ok = True
    for p in targets:
        errs = audit_notebook(p)
        rel = p.relative_to(ROOT) if p.is_relative_to(ROOT) else p
        if errs:
            ok = False
            print(f"[FAIL] {rel}:")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"[PASS] {rel}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
