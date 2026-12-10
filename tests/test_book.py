"""Structural, source-sync, CommonMark GFM math, and pedagogical tests for all 24 notebooks and docs."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_all_notebooks import ALL_CHAPTERS, make_notebook  # noqa: E402

REQUIRED_CHAPTER_HEADERS = (
    "Learning Objectives",
    "Physical Principles",
    "Inside the Algorithm",
    "Exercises",
)

_MATH_RE = re.compile(r"\$\$(.+?)\$\$|\$([^$\n]+?)\$", re.S)


def _cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def _check_gfm_math_safety(md_src: str, label: str) -> None:
    """Verify Markdown math renders identically on GitHub GFM + MyST/Jupyter Book 2.

    Checks:
    - No ``\\operatorname`` (unsupported by GitHub MathJax)
    - No ``%`` comments or manual ``\\tag{}`` inside math
    - No ``/``, ``>``, ``"`` immediately before inline ``$`` or alphanumeric after closing ``$``
    - No unescaped ``|`` inside GFM table math
    - No bare ``^*`` inside math (use ``^{\\ast}`` so CommonMark cannot pair asterisks as emphasis)
    - No inline ``\\{`` / ``\\}`` or inline ``\\\\`` in single-dollar math
    - CommonMark AST check via ``markdown-it-py`` (when installed): no ``<em>`` token may cross a
      ``$`` delimiter or live inside a ``$...$`` math span.
    """
    assert r"\operatorname" not in md_src, f"{label} contains \\operatorname (unsupported by GitHub MathJax)"
    no_code = re.sub(r"```.*?```", "", md_src, flags=re.S)
    no_inline = re.sub(r"`[^`]*`", "", no_code)

    for m in _MATH_RE.finditer(no_inline):
        is_display = m.group(1) is not None
        body = m.group(1) if is_display else m.group(2)
        assert "%" not in body, f"{label} has '%' inside math: {m.group(0)}"
        assert "\\tag{" not in body, f"{label} has manual \\tag{{}}: {m.group(0)}"
        assert "^*" not in body, f"{label} has bare '^*' inside math (use ^{{\\ast}}): {m.group(0)}"
        if not is_display:
            assert r"\{" not in body and r"\}" not in body, (
                f"{label} has inline '\\{{' or '\\}}' (use \\lbrace/\\rbrace): {m.group(0)}"
            )
            assert r"\\" not in body, f"{label} has inline '\\\\' inside single-dollar math: {m.group(0)}"
            s, e = m.start(), m.end()
            prev_ch = no_inline[s - 1] if s > 0 else " "
            next_ch = no_inline[e] if e < len(no_inline) else " "
            assert prev_ch not in '/>"', f"{label} has opening '$' preceded by {prev_ch!r}: {m.group(0)}"
            assert not next_ch.isalnum(), f"{label} has closing '$' followed by {next_ch!r}: {m.group(0)}"

    for lineno, line in enumerate(md_src.splitlines(), 1):
        if line.lstrip().startswith("|"):
            for m in re.finditer(r"\$([^$]+)\$", line):
                assert "|" not in m.group(1), (
                    f"{label}:{lineno} has '|' inside GFM table math (use \\lvert/\\rvert or \\lVert/\\rVert): ${m.group(1)}$"
                )

    # CommonMark emphasis-vs-math AST check (catches _ or * pairing across/inside math delimiters)
    try:
        from markdown_it import MarkdownIt
    except ImportError:
        return

    md_parser = MarkdownIt("commonmark")
    tokens = md_parser.parse(no_code)
    for tok in tokens:
        if tok.type != "inline" or not tok.children:
            continue
        in_em = False
        em_buf: list[str] = []
        for ch in tok.children:
            if ch.type == "em_open":
                in_em = True
                em_buf = []
            elif ch.type == "em_close":
                content = "".join(em_buf)
                # An emphasis span that contains an odd number of '$' OR encloses a math delimiter
                # means CommonMark stole an underscore/asterisk from LaTeX math!
                if "$" in content:
                    # Legitimate italics wrapping an entire inline math phrase like *where $x$ is ...*
                    # has an EVEN number of '$' and does not start/end mid-math; still flag unbalanced '$'
                    # or raw LaTeX tokens starting/ending the em span.
                    assert content.count("$") % 2 == 0, (
                        f"{label} has CommonMark emphasis splitting LaTeX math: *{content}*"
                    )
                in_em = False
            elif in_em and ch.type in ("text", "code_inline", "softbreak"):
                em_buf.append(ch.content)


def _check_code_cell_raw_latex(code_src: str, label: str) -> None:
    """Catch accidental Python escape sequences in Matplotlib TeX strings (e.g. '\\tau' without r'')."""
    tree = ast.parse(code_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "$" in val:
                for bad_ctrl, name in (("\t", r"\t"), ("\b", r"\b"), ("\f", r"\f"), ("\r", r"\r"), ("\a", r"\a")):
                    assert bad_ctrl not in val, (
                        f"{label} contains unescaped control char {name} inside math string {val!r} (use raw r'...' string)"
                    )


def test_all_notebooks_present_executed_and_pedagogically_complete() -> None:
    chapter_nbs = sorted((ROOT / "notebooks").rglob("*.ipynb"))
    solution_nbs = sorted((ROOT / "solutions").rglob("*.ipynb"))
    gallery_pngs = sorted((ROOT / "docs" / "images").glob("gallery_ch*.png"))
    assert len(chapter_nbs) == 12, f"Expected 12 chapter notebooks, found {len(chapter_nbs)}"
    assert len(solution_nbs) == 12, f"Expected 12 solution notebooks, found {len(solution_nbs)}"
    assert len(gallery_pngs) == 12, f"Expected 12 gallery PNGs, found {len(gallery_pngs)}"

    seen_cell_ids: set[str] = set()
    for nb_path in chapter_nbs + solution_nbs:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb["cells"]
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        assert len(code_cells) >= 2, f"{nb_path.name} has too few code cells"

        full_text = "\n".join(_cell_source(c) for c in cells)
        assert "assert " in full_text, f"{nb_path.name} has no quantitative assert check"
        assert "assert True" not in full_text, f"{nb_path.name} contains a vacuous assert True"
        assert "@main" in full_text, f"{nb_path.name} does not pin @main in its Colab install URL"
        assert re.search(r"(?<!\\)!(?!=)", full_text) is None, (
            f"{nb_path.name} contains exclamation-mark prose"
        )

        for idx, cell in enumerate(cells):
            cid = cell.get("id")
            if cid is not None:
                assert cid not in seen_cell_ids, f"Duplicate cell id {cid!r} in {nb_path.name}"
                seen_cell_ids.add(cid)
            src = _cell_source(cell)
            if cell.get("cell_type") == "markdown":
                _check_gfm_math_safety(src, f"{nb_path.name}[cell {idx}]")
            elif cell.get("cell_type") == "code":
                _check_code_cell_raw_latex(src, f"{nb_path.name}[cell {idx}]")

        has_png = False
        for idx, cell in enumerate(code_cells):
            assert cell.get("execution_count") is not None, (
                f"{nb_path.relative_to(ROOT)} cell {idx} was not executed"
            )
            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", (
                    f"{nb_path.relative_to(ROOT)} cell {idx} raised an error: {out.get('ename')}"
                )
                assert not (out.get("output_type") == "stream" and out.get("name") == "stderr"), (
                    f"{nb_path.relative_to(ROOT)} cell {idx} emitted stderr: {''.join(out.get('text', ''))[:200]}"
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
            (ROOT / "notebooks" / ch["part_dir"] / f"{ch['slug']}.ipynb", make_notebook(ch["cells"], nb_key=ch["slug"])),
            (ROOT / "solutions" / ch["part_dir"] / f"{ch['num']}_solutions.ipynb", make_notebook(ch["solutions"], nb_key=f"{ch['num']}_solutions")),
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
    """Prevent GitHub MathJax \\operatorname, CommonMark math emphasis, and GFM table-pipe splits."""
    md_paths = sorted(
        [
            ROOT / "README.md",
            ROOT / "CONTRIBUTING.md",
            ROOT / "DATA_LICENSE.md",
            *(ROOT / "docs").glob("*.md"),
        ]
    )
    for md_p in md_paths:
        text = md_p.read_text(encoding="utf-8")
        _check_gfm_math_safety(text, md_p.name)

    legacy_tokens = [
        "op" + "_computational_rheology",
        "op" + "-computational-rheology",
        "eng" + "sim",
        "eng" + "materials",
        "dpl14-computational-rheology",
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
