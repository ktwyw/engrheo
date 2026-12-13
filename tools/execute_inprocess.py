"""Deterministic in-process Jupyter notebook executor for engrheo (zero ZMQ subprocess hang risk).

Executes every code cell sequentially in a fresh isolated namespace under Matplotlib's Agg backend,
capturing stdout, expression results (including pandas HTML tables), and display() / plt.show() PNG
images, while failing on any cell exception or unexpected stderr warning.

Usage:
    python tools/execute_inprocess.py                           # execute all 36 notebooks in place
    python tools/execute_inprocess.py notebooks/00_*.ipynb      # execute specific notebooks
    python tools/execute_inprocess.py --output-dir /tmp/fresh   # execute into a disposable directory
"""

from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import io
import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"

import matplotlib
import matplotlib.pyplot as plt
import nbformat
from nbformat.v4 import new_output

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _encode_png_bytes(raw: bytes) -> dict:
    b64 = base64.b64encode(raw).decode("ascii")
    return new_output("display_data", data={"image/png": b64, "text/plain": "<Figure>"})


def _format_value_output(val, exec_count: int):
    data = {"text/plain": repr(val)}
    if hasattr(val, "_repr_html_"):
        html = val._repr_html_()
        if html:
            data["text/html"] = html
    return new_output("execute_result", data=data, execution_count=exec_count)


def execute_notebook_file(nb_path: Path, out_path: Path) -> None:
    nb = nbformat.read(nb_path, as_version=4)
    plt.close("all")

    captured_displays: list = []

    def _capture_display(*objs, **_kwargs):
        for obj in objs:
            captured_displays.append(obj)

    import IPython.display as ipd

    orig_display = ipd.display
    orig_show = plt.show

    def _capture_show(*_a, **_kw):
        for fnum in list(plt.get_fignums()):
            fig = plt.figure(fnum)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
            captured_displays.append(("__raw_png__", buf.getvalue()))
            plt.close(fig)

    ipd.display = _capture_display
    plt.show = _capture_show

    ns: dict = {"__name__": "__main__", "display": _capture_display}
    prev_cwd = Path.cwd()
    exec_counter = 0

    try:
        os.chdir(nb_path.parent)
        for idx, cell in enumerate(nb.cells, start=1):
            if cell.cell_type != "code":
                continue
            src = cell.source.strip()
            if not src:
                cell.execution_count = None
                cell.outputs = []
                continue
            exec_counter += 1
            captured_displays.clear()
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()

            tree = ast.parse(src, filename=f"{nb_path.name}#cell-{idx}")
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_node = tree.body.pop()
                last_expr = ast.Expression(last_node.value)

            val = None
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                if tree.body:
                    exec(compile(tree, f"{nb_path.name}#cell-{idx}", "exec"), ns)
                # Ensure engrheo.plotting.display rebound if imported inside bootstrap cell
                ns["display"] = _capture_display
                if last_expr is not None:
                    val = eval(compile(last_expr, f"{nb_path.name}#cell-{idx}", "eval"), ns)
                # Flush any unclosed matplotlib figures at end of cell
                if plt.get_fignums():
                    _capture_show()

            err_txt = stderr_buf.getvalue().strip()
            if err_txt:
                raise RuntimeError(f"Unexpected stderr warning in {nb_path.name} cell {idx}:\n{err_txt}")

            outputs = []
            out_txt = stdout_buf.getvalue()
            if out_txt:
                outputs.append(new_output("stream", name="stdout", text=out_txt))
            for obj in captured_displays:
                if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "__raw_png__":
                    outputs.append(_encode_png_bytes(obj[1]))
                elif hasattr(obj, "data") and isinstance(obj.data, bytes):
                    outputs.append(_encode_png_bytes(obj.data))
                elif hasattr(obj, "_repr_png_"):
                    png_data = obj._repr_png_()
                    if isinstance(png_data, bytes):
                        outputs.append(_encode_png_bytes(png_data))
                    elif isinstance(png_data, str):
                        outputs.append(new_output("display_data", data={"image/png": png_data, "text/plain": "<Image>"}))
                else:
                    d = {"text/plain": repr(obj)}
                    if hasattr(obj, "_repr_html_") and obj._repr_html_():
                        d["text/html"] = obj._repr_html_()
                    outputs.append(new_output("display_data", data=d))
            if val is not None:
                outputs.append(_format_value_output(val, exec_counter))

            cell.execution_count = exec_counter
            cell.outputs = outputs
    finally:
        ipd.display = orig_display
        plt.show = orig_show
        plt.close("all")
        os.chdir(prev_cwd)

    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out_path)
    print(f"Executed {nb_path.relative_to(ROOT)} cleanly (0 errors, 0 stderr warnings).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", help="Notebook paths to execute (defaults to all 36 notebooks).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Write executed notebooks to this directory instead of in place.")
    args = parser.parse_args()

    if args.notebooks:
        targets = [Path(p).resolve() for p in args.notebooks]
    else:
        targets = sorted((ROOT / "notebooks").glob("*.ipynb")) + sorted((ROOT / "solutions").glob("*.ipynb"))

    if not targets:
        print("No notebooks found to execute.", file=sys.stderr)
        return 1

    for nb_path in targets:
        if args.output_dir is not None:
            rel = nb_path.relative_to(ROOT)
            dest = args.output_dir.resolve() / rel
        else:
            dest = nb_path
        execute_notebook_file(nb_path, dest)

    print(f"Successfully executed all {len(targets)} notebooks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
