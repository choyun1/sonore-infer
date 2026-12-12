"""tools/pages.py: results pages built from code (design model-library K14)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("pages", REPO / "tools" / "pages.py")
assert spec and spec.loader
pages = importlib.util.module_from_spec(spec)
sys.modules["pages"] = pages
spec.loader.exec_module(pages)

SCRIPT = """\
# %% [markdown]
# # Title
#
# A [link](README.md#seed) and ![a plot](plots/x.svg).

# %% [setup]
print("installing")

# %%
x = 2
x + 1

# %% [slow]
y = x * 10
"""


def test_cells_are_read_with_their_kinds(tmp_path: Path) -> None:
    path = tmp_path / "page.py"
    path.write_text(SCRIPT)
    cells = pages.read_cells(path)
    assert [c.kind for c in cells] == ["markdown", "setup", "code", "slow"]
    assert cells[0].source == "# Title\n\nA [link](README.md#seed) and ![a plot](plots/x.svg)."
    assert cells[2].source == "x = 2\nx + 1"


def test_page_shows_outputs_then_folded_code_and_skips_setup(tmp_path: Path) -> None:
    pytest.importorskip("IPython")  # the notebooks extra
    pytest.importorskip("matplotlib")
    path = tmp_path / "page.py"
    path.write_text(SCRIPT)
    text = pages.page_text("page", pages.read_cells(path), tmp_path)
    assert "installing" not in text  # setup cells are for the notebook only
    assert "```text\n3\n```\n\n<details" in text  # the last expression, shown before its code
    assert "y = x * 10" in text and "Not run when the page is built" in text


def test_notebook_links_point_at_github(tmp_path: Path) -> None:
    path = tmp_path / "page.py"
    path.write_text(SCRIPT)
    notebook = json.loads(pages.notebook_text("page", pages.read_cells(path)))
    source = "".join(notebook["cells"][1]["source"])
    assert f"({pages.GITHUB}/blob/main/results/README.md#seed)" in source
    assert f"({pages.RAW}/results/plots/x.svg)" in source
    kinds = [c["cell_type"] for c in notebook["cells"]]
    assert kinds == ["markdown", "markdown", "code", "code", "code"]
    assert all(c["outputs"] == [] for c in notebook["cells"] if c["cell_type"] == "code")


def test_manual_cells_are_skipped_by_ci(tmp_path: Path) -> None:
    path = tmp_path / "page.py"
    path.write_text(SCRIPT + "\n# %% [manual]\nz = y * 10\n")
    cells = pages.read_cells(path)
    assert cells[-1].kind == "manual"
    notebook = json.loads(pages.notebook_text("page", cells))
    tagged = [c for c in notebook["cells"] if c["metadata"].get("tags") == ["skip-execution"]]
    assert [c["source"] for c in tagged] == [["z = y * 10"]]
