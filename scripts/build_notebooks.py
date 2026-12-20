"""Build Kaggle-ready .ipynb files from percent-format sources in notebooks/src/.

Sources are plain Python so they diff well and pass lint:
    # %% [markdown]
    # # Title
    # %%
    print("code cell")
    # %% [include] _bootstrap
      -> inlines the cells of notebooks/src/_bootstrap.py (files starting with "_" are
         shared fragments and are not built on their own)

    python scripts/build_notebooks.py           # write notebooks/*.ipynb
    python scripts/build_notebooks.py --check   # fail if any .ipynb is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "src"
OUT = ROOT / "notebooks"


def parse_cells(source: str, src_dir: Path = SRC) -> list[dict]:
    cells: list[dict] = []
    kind, lines = None, []

    def flush() -> None:
        if kind is None or kind == "include":
            return
        body = lines[:]
        while body and not body[-1].strip():
            body.pop()
        while body and not body[0].strip():
            body.pop(0)
        if kind == "markdown":
            body = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in body]
        if body:
            cells.append({"type": kind, "lines": body})

    for line in source.splitlines():
        if line.startswith("# %%"):
            flush()
            if "[include]" in line:
                name = line.split("[include]", 1)[1].strip()
                cells.extend(parse_cells((src_dir / f"{name}.py").read_text(encoding="utf-8"), src_dir))
                kind, lines = "include", []
                continue
            kind = "markdown" if "[markdown]" in line else "code"
            lines = []
        elif kind is not None:
            lines.append(line)
    flush()
    return cells


def to_ipynb(cells: list[dict]) -> dict:
    nb_cells = []
    for c in cells:
        src = [ln + "\n" for ln in c["lines"]]
        src[-1] = src[-1].rstrip("\n")
        if c["type"] == "markdown":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": src})
        else:
            nb_cells.append(
                {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
            )
    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render(path: Path) -> str:
    nb = to_ipynb(parse_cells(path.read_text(encoding="utf-8")))
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    stale = []
    for src in sorted(f for f in SRC.glob("*.py") if not f.name.startswith("_")):
        out = OUT / (src.stem + ".ipynb")
        text = render(src)
        if a.check:
            if not out.exists() or out.read_text(encoding="utf-8") != text:
                stale.append(out.name)
        else:
            out.write_text(text, encoding="utf-8", newline="\n")
            print(f"built {out.relative_to(ROOT)}")
    if stale:
        print("stale notebooks (run `make notebooks`):", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
