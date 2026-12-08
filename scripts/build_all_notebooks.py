"""Generate and execute all 12 chapter notebooks and 12 solution notebooks."""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from pathlib import Path
import nbformat

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nb_specs_part1 import PART1_CHAPTERS
from nb_specs_part2 import PART2_CHAPTERS
from nb_specs_part3 import PART3_CHAPTERS
from nb_specs_part4 import PART4_CHAPTERS

ALL_CHAPTERS = PART1_CHAPTERS + PART2_CHAPTERS + PART3_CHAPTERS + PART4_CHAPTERS


def _rawify_tex_strings(code: str) -> str:
    """Ensure Matplotlib label/title strings containing single LaTeX backslashes are raw strings."""
    code = re.sub(r'(?<![rRfF])f"([^"\n]*\$[^"\n]*(?<!\\)\\(?!\\)[^"\n]*)"', r'rf"\1"', code)
    code = re.sub(r'(?<![rRfF])"([^"\n]*\$[^"\n]*(?<!\\)\\(?!\\)[^"\n]*)"', r'r"\1"', code)
    return code


def make_notebook(cells: list[tuple[str, str]]) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.10"}
    for kind, src in cells:
        if kind == "md":
            nb.cells.append(nbformat.v4.new_markdown_cell(src.strip()))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(_rawify_tex_strings(src.strip())))
    return nb


def execute_and_save(nb: nbformat.NotebookNode, out_path: Path, work_dir: Path | None = None) -> None:
    from nbclient import NotebookClient

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cur_pp = os.environ.get("PYTHONPATH", "")
    if str(ROOT) not in cur_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = str(ROOT) + (os.pathsep + cur_pp if cur_pp else "")
    exec_cwd = str(work_dir if work_dir is not None else out_path.parent)
    client = NotebookClient(
        nb,
        timeout=240,
        kernel_name="python3",
        resources={"metadata": {"path": exec_cwd}},
    )
    client.execute()
    nbformat.write(nb, out_path)


def build_range(start_num: int = 1, end_num: int = 12, out_root: Path = ROOT) -> None:
    for ch in ALL_CHAPTERS:
        if not (start_num <= int(ch["num"]) <= end_num):
            continue
        ch_path = out_root / "notebooks" / ch["part_dir"] / f"{ch['slug']}.ipynb"
        sol_path = out_root / "solutions" / ch["part_dir"] / f"{ch['num']}_solutions.ipynb"

        print(f"Building & executing Chapter {ch['num']}: {ch_path.name} ...", flush=True)
        nb_ch = make_notebook(ch["cells"])
        execute_and_save(nb_ch, ch_path)

        print(f"Building & executing Solutions {ch['num']}: {sol_path.name} ...", flush=True)
        nb_sol = make_notebook(ch["solutions"])
        execute_and_save(nb_sol, sol_path)

    print(f"\nBuilt and executed notebooks from Chapter {start_num:02d} to {end_num:02d}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start_num", nargs="?", type=int, default=1)
    parser.add_argument("end_num", nargs="?", type=int, default=12)
    parser.add_argument("--out-root", type=Path, default=ROOT, help="Target root directory for output notebooks.")
    args = parser.parse_args()
    build_range(args.start_num, args.end_num, out_root=args.out_root.resolve())


if __name__ == "__main__":
    main()
