"""Repo hygiene: notebooks are fresh and well-formed, configs parse, rules are in place."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_notebooks  # noqa: E402


def test_notebooks_built_and_fresh():
    assert build_notebooks.main(["--check"]) == 0


def test_notebook_structure():
    nbs = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert nbs, "no notebooks built"
    for nb_path in nbs:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert "CONFIG" in "".join(code[0]["source"]), f"{nb_path.name}: first code cell must be CONFIG"
        src = "".join("".join(c["source"]) for c in code)
        assert "git clone" in src and "get_secret" in src
        for c in code:
            compile("".join(c["source"]), nb_path.name, "exec")  # valid python


def test_parse_cells_roundtrip():
    src = "# %% [markdown]\n# # Title\n# text\n\n# %%\nx = 1\n\n\n# %%\ny = 2\n"
    cells = build_notebooks.parse_cells(src)
    assert cells == [
        {"type": "markdown", "lines": ["# Title", "text"]},
        {"type": "code", "lines": ["x = 1"]},
        {"type": "code", "lines": ["y = 2"]},
    ]


def test_sources_config():
    cfg = json.loads((ROOT / "configs" / "sources.json").read_text(encoding="utf-8"))
    names = [s["name"] for s in cfg["sources"]]
    assert len(names) == len(set(names))
    for s in cfg["sources"]:
        assert {"name", "type", "enabled", "verified", "license"} <= set(s)
        if s.get("gated"):
            assert not s["enabled"], f"{s['name']}: gated sources are off by default"


def test_gitignore_blocks_large_files():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("/data/", "*.safetensors", "*.gguf", "checkpoints/", ".env"):
        assert pattern in gi


def test_required_files_exist():
    for f in (
        "README.md",
        "DECISIONS.md",
        "CLAUDE.md",
        "LICENSE",
        "requirements.txt",
        "Makefile",
        "docs/RUNBOOK.md",
        "docs/DATA_SOURCES.md",
        "docs/ARCHITECTURE.md",
        "research/report.md",
    ):
        assert (ROOT / f).is_file(), f


def test_smoke_runs():
    r = subprocess.run([sys.executable, "-m", "sfm.smoke"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert "all stages passed" in r.stdout


def test_include_fragment(tmp_path):
    (tmp_path / "_frag.py").write_text("# %%\nshared = 1\n", encoding="utf-8")
    src = "# %%\nCONFIG = 1\n# %% [include] _frag\n\n# %%\nafter = 2\n"
    cells = build_notebooks.parse_cells(src, tmp_path)
    assert [c["lines"] for c in cells] == [["CONFIG = 1"], ["shared = 1"], ["after = 2"]]


def test_fragments_not_built_alone():
    assert not (ROOT / "notebooks" / "_bootstrap.ipynb").exists()


def test_assembled_notebooks_lint_clean():
    """Undefined names / unused imports across the full notebook (CONFIG + bootstrap + body)."""
    for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code") + "\n"
        r = subprocess.run(
            [sys.executable, "-m", "ruff", "check", "--select", "F", "--stdin-filename", nb_path.stem + ".py", "-"],
            input=code,
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=ROOT,
        )
        assert r.returncode == 0, f"{nb_path.name}:\n{r.stdout}"
