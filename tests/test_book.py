"""Structural, source-sync, and pedagogical tests for all 12 chapters and 12 solution notebooks."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_all_notebooks import ALL_CHAPTERS, make_notebook

REQUIRED_CHAPTER_HEADERS = (
    "Learning Objectives",
    "Physical Principles",
    "Inside the Algorithm",
    "Exercises",
)


def _cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def test_all_notebooks_present_executed_and_pedagogically_complete() -> None:
    chapter_nbs = sorted((ROOT / "notebooks").rglob("*.ipynb"))
    solution_nbs = sorted((ROOT / "solutions").rglob("*.ipynb"))
    gallery_pngs = sorted((ROOT / "docs" / "images").glob("gallery_ch*.png"))
    assert len(chapter_nbs) == 12, f"Expected 12 chapter notebooks, found {len(chapter_nbs)}"
    assert len(solution_nbs) == 12, f"Expected 12 solution notebooks, found {len(solution_nbs)}"
    assert len(gallery_pngs) == 12, f"Expected 12 gallery PNGs, found {len(gallery_pngs)}"

    for nb_path in chapter_nbs + solution_nbs:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb["cells"]
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        assert len(code_cells) >= 2, f"{nb_path.name} has too few code cells"

        full_text = "\n".join(_cell_source(c) for c in cells)
        assert "assert " in full_text, f"{nb_path.name} has no quantitative assert check"
        assert "assert True" not in full_text, f"{nb_path.name} contains a vacuous assert True"
        assert "@v0.4.0" in full_text, f"{nb_path.name} does not pin @v0.4.0 in its Colab install URL"
        assert r"\operatorname" not in full_text, (
            f"{nb_path.name} contains \\operatorname (unsupported by GitHub MathJax)"
        )
        assert re.search(r"(?<!\\)!(?!=)", full_text) is None, (
            f"{nb_path.name} contains exclamation-mark prose"
        )
        math_re = re.compile(r"\$\$(.+?)\$\$|\$([^$\n]+?)\$", re.S)
        for cell in cells:
            if cell.get("cell_type") == "markdown":
                md_src = _cell_source(cell)
                no_code = re.sub(r"```.*?```", "", md_src, flags=re.S)
                no_inline = re.sub(r"`[^`]*`", "", no_code)
                for m in math_re.finditer(no_inline):
                    body = m.group(1) if m.group(1) is not None else m.group(2)
                    assert "%" not in body, f"{nb_path.name} has '%' inside math: {m.group(0)}"
                    assert "\\tag{" not in body, f"{nb_path.name} has manual \\tag{{}}: {m.group(0)}"
                    if m.group(2) is not None:
                        s, e = m.start(), m.end()
                        prev_ch = no_inline[s - 1] if s > 0 else " "
                        next_ch = no_inline[e] if e < len(no_inline) else " "
                        assert prev_ch not in '/>"', f"{nb_path.name} has opening '$' preceded by {prev_ch!r}: {m.group(0)}"
                        assert not next_ch.isalnum(), f"{nb_path.name} has closing '$' followed by {next_ch!r}: {m.group(0)}"
                for line in md_src.splitlines():
                    if line.lstrip().startswith("|"):
                        for m in re.finditer(r"\$([^$]+)\$", line):
                            assert re.search(r"(?<!\\)\|", m.group(1)) is None, (
                                f"{nb_path.name} has unescaped '|' inside table math: ${m.group(1)}$"
                            )

        has_png = False
        for idx, cell in enumerate(code_cells):
            assert cell.get("execution_count") is not None, (
                f"{nb_path.relative_to(ROOT)} cell {idx} was not executed"
            )
            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", (
                    f"{nb_path.relative_to(ROOT)} cell {idx} raised an error: {out.get('ename')}"
                )
                if "image/png" in out.get("data", {}):
                    has_png = True

        if nb_path in chapter_nbs:
            for header in REQUIRED_CHAPTER_HEADERS:
                assert header in full_text, f"{nb_path.name} missing required section '{header}'"
            assert has_png, f"{nb_path.name} missing rendered inline figure output"


def test_stored_notebooks_match_generator_specifications() -> None:
    """Ensure stored executed notebooks never drift from scripts/nb_specs_part*.py."""
    for ch in ALL_CHAPTERS:
        pairs = [
            (ROOT / "notebooks" / ch["part_dir"] / f"{ch['slug']}.ipynb", make_notebook(ch["cells"])),
            (ROOT / "solutions" / ch["part_dir"] / f"{ch['num']}_solutions.ipynb", make_notebook(ch["solutions"])),
        ]
        for path, expected_nb in pairs:
            stored = json.loads(path.read_text(encoding="utf-8"))
            assert len(stored["cells"]) == len(expected_nb.cells), f"Cell count mismatch in {path.name}"
            for idx, (sc, ec) in enumerate(zip(stored["cells"], expected_nb.cells)):
                assert sc["cell_type"] == ec.cell_type, f"Cell {idx} type mismatch in {path.name}"
                stored_src = _cell_source(sc).replace("\r\n", "\n").strip()
                expected_src = str(ec.source).replace("\r\n", "\n").strip()
                assert stored_src == expected_src, (
                    f"Cell {idx} source in {path.name} is stale relative to generator spec"
                )


def test_markdown_docs_and_readme_github_mathjax_and_table_rendering() -> None:
    """Prevent GitHub MathJax \\operatorname errors and GFM table-pipe splits in Markdown files."""
    md_paths = [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "DATA_LICENSE.md",
        ROOT / "docs" / "intro.md",
        ROOT / "docs" / "notation.md",
        ROOT / "docs" / "references.md",
    ]
    math_re = re.compile(r"\$\$(.+?)\$\$|\$([^$\n]+?)\$", re.S)
    for md_p in md_paths:
        text = md_p.read_text(encoding="utf-8")
        assert r"\operatorname" not in text, f"{md_p.name} contains \\operatorname"
        no_code = re.sub(r"```.*?```", "", text, flags=re.S)
        no_inline = re.sub(r"`[^`]*`", "", no_code)
        for m in math_re.finditer(no_inline):
            body = m.group(1) if m.group(1) is not None else m.group(2)
            assert "%" not in body, f"{md_p.name} has '%' inside math: {m.group(0)}"
            assert "\\tag{" not in body, f"{md_p.name} has manual \\tag{{}}: {m.group(0)}"
            if m.group(2) is not None:
                s, e = m.start(), m.end()
                prev_ch = no_inline[s - 1] if s > 0 else " "
                next_ch = no_inline[e] if e < len(no_inline) else " "
                assert prev_ch not in '/>"', f"{md_p.name} has opening '$' preceded by {prev_ch!r}: {m.group(0)}"
                assert not next_ch.isalnum(), f"{md_p.name} has closing '$' followed by {next_ch!r}: {m.group(0)}"
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("|"):
                for m in re.finditer(r"\$([^$]+)\$", line):
                    assert "|" not in m.group(1), (
                        f"{md_p.name}:{lineno} has '|' inside GFM table math (use \\lvert/\\rvert or \\lVert/\\rVert): ${m.group(1)}$"
                    )

    legacy_tokens = [
        "op" + "_computational_rheology",
        "op" + "-computational-rheology",
        "eng" + "sim",
        "eng" + "materials",
    ]
    for path in sorted(ROOT.rglob("*")):
        if (
            path.is_file()
            and ".git" not in path.parts
            and "__pycache__" not in path.parts
            and "_build" not in path.parts
            and path.name != "CHANGELOG.md"
            and path != Path(__file__).resolve()
            and path.suffix in {".py", ".md", ".toml", ".yml", ".cff", ".ipynb"}
        ):
            txt_low = path.read_text(encoding="utf-8", errors="ignore").lower()
            for tok in legacy_tokens:
                assert tok not in txt_low, f"Stale legacy token {tok!r} found in {path.relative_to(ROOT)}"
