"""Extract gallery PNG figures from the 12 executed chapter notebooks into docs/images/."""

from __future__ import annotations

import base64
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "images"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nbs = sorted((ROOT / "notebooks").rglob("*.ipynb"))
    for idx, nb_path in enumerate(nbs, start=1):
        nb = nbformat.read(nb_path, as_version=4)
        png_b64 = None
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            for out in cell.get("outputs", []):
                data = out.get("data", {})
                if "image/png" in data:
                    png_b64 = data["image/png"]
        if png_b64 is None:
            raise RuntimeError(f"No PNG image found in {nb_path}")
        if isinstance(png_b64, list):
            png_b64 = "".join(png_b64)
        out_file = OUT_DIR / f"gallery_ch{idx:02d}.png"
        out_file.write_bytes(base64.b64decode(png_b64))
        print(f"Saved {out_file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
