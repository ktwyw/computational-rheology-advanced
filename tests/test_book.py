"""Structural and pedagogical tests verifying all 12 chapters and 12 solution notebooks."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_CHAPTER_HEADERS = (
    "Learning Objectives",
    "Physical Principles",
    "Inside the Algorithm",
    "Exercises",
)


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

        full_text = "\n".join(
            "".join(c.get("source", [])) if isinstance(c.get("source"), list) else c.get("source", "")
            for c in cells
        )
        assert "assert " in full_text, f"{nb_path.name} has no quantitative assert check"
        assert "assert True" not in full_text, f"{nb_path.name} contains a vacuous assert True"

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

