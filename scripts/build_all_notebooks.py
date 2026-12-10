"""Generate and execute all 12 chapter notebooks and 12 solution notebooks."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
from pathlib import Path
import re
import sys

import nbformat

if (
    sys.platform == "win32"
    and sys.version_info < (3, 14)
    and hasattr(asyncio, "WindowsSelectorEventLoopPolicy")
):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nb_specs_part1 import PART1_CHAPTERS  # noqa: E402
from nb_specs_part2 import PART2_CHAPTERS  # noqa: E402
from nb_specs_part3 import PART3_CHAPTERS  # noqa: E402
from nb_specs_part4 import PART4_CHAPTERS  # noqa: E402

ALL_CHAPTERS = PART1_CHAPTERS + PART2_CHAPTERS + PART3_CHAPTERS + PART4_CHAPTERS


def _rawify_tex_strings(code: str) -> str:
    """Ensure Matplotlib label/title strings containing single LaTeX backslashes are raw strings."""
    code = re.sub(r'(?<![rRfF])f"([^"\n]*\$[^"\n]*(?<!\\)\\(?!\\)[^"\n]*)"', r'rf"\1"', code)
    code = re.sub(r'(?<![rRfF])"([^"\n]*\$[^"\n]*(?<!\\)\\(?!\\)[^"\n]*)"', r'r"\1"', code)
    return code


def _deterministic_cell_id(nb_key: str, idx: int, kind: str, src: str) -> str:
    """Return a deterministic 12-character hex cell ID unique across all notebooks."""
    payload = f"{nb_key}:{idx}:{kind}:{src}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def make_notebook(cells: list[tuple[str, str]], nb_key: str = "") -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}
    for idx, (kind, src) in enumerate(cells):
        text = src.strip() if kind == "md" else _rawify_tex_strings(src.strip())
        cell = nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text)
        cell["id"] = _deterministic_cell_id(nb_key, idx, kind, text)
        nb.cells.append(cell)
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
    # Keep notebook metadata machine-neutral (strip local Python patch version written by ipykernel)
    nb.metadata["language_info"] = {"name": "python"}
    nbformat.write(nb, out_path)


def build_range(start_num: int = 1, end_num: int = 12, out_root: Path = ROOT) -> None:
    for ch in ALL_CHAPTERS:
        if not (start_num <= int(ch["num"]) <= end_num):
            continue
        ch_path = out_root / "notebooks" / ch["part_dir"] / f"{ch['slug']}.ipynb"
        sol_path = out_root / "solutions" / ch["part_dir"] / f"{ch['num']}_solutions.ipynb"

        print(f"Building & executing Chapter {ch['num']}: {ch_path.name} ...", flush=True)
        nb_ch = make_notebook(ch["cells"], nb_key=ch["slug"])
        execute_and_save(nb_ch, ch_path)

        print(f"Building & executing Solutions {ch['num']}: {sol_path.name} ...", flush=True)
        nb_sol = make_notebook(ch["solutions"], nb_key=f"{ch['num']}_solutions")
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
