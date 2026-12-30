"""Build results pages from runnable scripts, as a page and as a notebook (design model-library K14).

A page's source is a script in percent format, ``notebooks/<page>.py``. Its cells are:

    # %% [markdown]   prose, written to the page and the notebook as it is
    # %%              code: run when the page is built; the page shows what it printed, displayed
    #                 (Markdown, audio) or drew (figures), then the code itself, folded under it
    # %% [slow]       code that takes minutes (a fit): not run when the page is built; the page
    #                 shows the code, unfolded, and the notebook runs it (CI runs it at the quick
    #                 budget, design K13)
    # %% [manual]     as slow, but too slow for CI (tens of minutes): the notebook tags it
    #                 skip-execution, so CI's nbmake skips it; run it by hand
    # %% [setup]      code for the notebook only (installing the package on Colab)

From it this script writes ``results/<page>.md`` (the page the website and GitHub show), its
figures (``results/plots/pages/<page>/``) and sounds (``results/sounds/pages/<page>/``), and
``notebooks/<page>.ipynb`` (outputs stripped; links rewritten to point at GitHub, and an "Open
in Colab" link). Code cells run in one namespace, in order, from the ``notebooks/`` folder, as
in Jupyter. Edit the script, never the page or the notebook.

    python tools/pages.py two-notes            # rebuild one page
    python tools/pages.py --all                # rebuild every page
    python tools/pages.py --all --check        # fail if a committed page or notebook is stale
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import os
import posixpath
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
SOURCES = REPO / "notebooks"
GITHUB = "https://github.com/choyun1/sonore-infer"
RAW = "https://raw.githubusercontent.com/choyun1/sonore-infer/main"
COLAB = "https://colab.research.google.com/github/choyun1/sonore-infer/blob/main/notebooks"
HEADER = re.compile(r"^# %%(?: \[(\w+)\])?\s*$")
LINK = re.compile(r"(!?\[[^\]]*\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))")


@dataclass
class Cell:
    kind: str  # markdown, code, slow, manual, or setup
    source: str


def read_cells(path: Path) -> list[Cell]:
    """The cells of a percent-format script; text before the first cell marker is dropped."""
    cells: list[Cell] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if found := HEADER.match(line):
            cells.append(Cell(found.group(1) or "code", ""))
        elif cells:
            cells[-1].source += line + "\n"
    for cell in cells:
        cell.source = cell.source.strip("\n")
        if cell.kind == "markdown":
            cell.source = "\n".join(re.sub(r"^# ?", "", line) for line in cell.source.splitlines())
    return [cell for cell in cells if cell.source]


# ----------------------------------------------------------------------------- running a cell
class Collector:
    """What one cell shows, in order: Markdown (kept as it is) and text (shown as a block)."""

    def __init__(self, page: str, number: int, assets: Path) -> None:
        self.page, self.number, self.assets = page, number, assets
        self.parts: list[str] = []
        self.sounds = 0

    def text(self, value: str) -> None:
        if value.strip():
            self.parts.append("```text\n" + value.rstrip("\n") + "\n```")

    def show(self, value: Any) -> None:
        from IPython.display import Audio, Markdown

        if isinstance(value, Markdown):
            self.parts.append(value.data.strip("\n"))
        elif isinstance(value, Audio):
            self.parts.append(self.sound(value))
        elif value is not None:
            self.text(repr(value))

    def sound(self, audio: Any) -> str:
        """Write a displayed sound as FLAC and link it (the website puts a player before the link)."""
        import soundfile  # type: ignore[import-untyped]

        self.sounds += 1
        data, rate = soundfile.read(io.BytesIO(audio.data))
        name = f"cell{self.number:02d}-{self.sounds}.flac"
        path = self.assets / "results" / "sounds" / "pages" / self.page / name
        path.parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(path, data, rate, format="FLAC", subtype="PCM_16")
        return f"[{name} ({len(data) / rate:.1f} s)](sounds/pages/{self.page}/{name})"

    def figures(self) -> None:
        import matplotlib.pyplot as plt

        for index, number in enumerate(plt.get_fignums(), start=1):
            figure = plt.figure(number)
            name = f"cell{self.number:02d}-{index}.svg"
            path = self.assets / "results" / "plots" / "pages" / self.page / name
            path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(path, metadata={"Date": None}, bbox_inches="tight")
            titles = [ax.get_title() for ax in figure.axes if ax.get_title()]
            alt = "; ".join(titles) or f"Figure {index}"
            self.parts.append(f"![{alt}](plots/pages/{self.page}/{name})")
        plt.close("all")


_now: dict[str, Any] = {}  # the running cell's collector and the text it has printed so far


def _display(*values: Any, **_: Any) -> None:
    """Stands in for IPython's ``display`` while a page is built."""
    collector, out = _now["collector"], _now["out"]
    collector.text(out.getvalue())
    out.seek(0)
    out.truncate()
    for value in values:
        collector.show(value)


def run(source: str, namespace: dict, collector: Collector) -> None:
    """Run a cell's code as Jupyter would: its last expression, if any, is displayed."""
    import IPython.display

    IPython.display.display = _display  # a cell's `from IPython.display import display` gets this
    tree = ast.parse(source)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    assert last is None or isinstance(last, ast.Expr)
    out = io.StringIO()
    _now.update(collector=collector, out=out)
    with contextlib.redirect_stdout(out):
        exec(compile(tree, "<cell>", "exec"), namespace)
        value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), namespace) if last else None
    collector.text(out.getvalue())
    collector.show(value)
    collector.figures()


# ----------------------------------------------------------------------------- the page
def fold(code: str) -> str:
    opening = '<details class="code" markdown="1"><summary>Code</summary>'
    return f"{opening}\n\n```python\n{code}\n```\n\n</details>"


def page_text(page: str, cells: list[Cell], assets: Path) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["svg.hashsalt"] = page  # fixed element ids, so a redrawn figure is the same file
    namespace: dict = {"__name__": "__main__"}
    blocks = [
        f"<!-- Built by tools/pages.py from notebooks/{page}.py: edit that file, then run "
        f"`python tools/pages.py {page}`. -->"
    ]
    here = Path.cwd()
    os.chdir(SOURCES)
    try:
        for number, cell in enumerate(cells, start=1):
            if cell.kind == "markdown":
                blocks.append(cell.source)
            elif cell.kind == "slow":
                blocks.append(
                    "*Not run when the page is built (it takes minutes): run it in the notebook.*"
                    "\n\n```python\n" + cell.source + "\n```"
                )
            elif cell.kind == "manual":
                blocks.append(
                    "*Not run when the page is built or by CI (it takes tens of minutes): run it in "
                    "the notebook.*\n\n```python\n" + cell.source + "\n```"
                )
            elif cell.kind == "code":
                collector = Collector(page, number, assets)
                run(cell.source, namespace, collector)
                blocks += [*collector.parts, fold(cell.source)]
    finally:
        os.chdir(here)
    return "\n\n".join(blocks) + "\n"


# ----------------------------------------------------------------------------- the notebook
def absolute(target: str, image: bool) -> str:
    """A link written in ``results/<page>.md``, as a notebook (anywhere) must write it."""
    if re.match(r"^[a-z][a-z0-9+.-]*:", target):
        return target
    path, _, anchor = target.partition("#")
    resolved = posixpath.normpath(posixpath.join("results", path)) if path else None
    if resolved is None:
        return target  # an anchor on the page itself: the notebook has the same headings
    if image:
        return f"{RAW}/{resolved}"
    kind = "tree" if (REPO / resolved).is_dir() else "blob"
    return f"{GITHUB}/{kind}/main/{resolved}" + (f"#{anchor}" if anchor else "")


def notebook_text(page: str, cells: list[Cell]) -> str:
    def links(text: str) -> str:
        return LINK.sub(
            lambda m: m.group(1) + absolute(m.group(2), m.group(1).startswith("!")) + m.group(3), text
        )

    opening = (
        f"This notebook is the results page [{page}]({GITHUB}/blob/main/results/{page}.md) "
        f"([open in Colab]({COLAB}/{page}.ipynb)), built from `notebooks/{page}.py`. Run it from "
        "the top; cells that fit a model take a few minutes each."
    )
    out: list[tuple[str, str, dict]] = [("markdown", opening, {})]
    for cell in cells:
        if cell.kind == "markdown":
            out.append(("markdown", links(cell.source), {}))
        else:
            out.append(("code", cell.source, {"tags": ["skip-execution"]} if cell.kind == "manual" else {}))
    notebook = {
        "cells": [
            {
                "cell_type": kind,
                "id": f"cell-{index}",
                "metadata": metadata,
                "source": source.splitlines(keepends=True),
            }
            | ({"execution_count": None, "outputs": []} if kind == "code" else {})
            for index, (kind, source, metadata) in enumerate(out)
        ],
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


# ----------------------------------------------------------------------------- command line
def build(page: str, check: bool) -> bool:
    """Build one page; with ``check``, write nothing and say whether the committed files are current."""
    cells = read_cells(SOURCES / f"{page}.py")
    targets = {REPO / "results" / f"{page}.md": None, SOURCES / f"{page}.ipynb": notebook_text(page, cells)}
    with tempfile.TemporaryDirectory() as scratch:
        assets = Path(scratch) if check else REPO
        targets[REPO / "results" / f"{page}.md"] = page_text(page, cells, assets)
    current = True
    for path, text in targets.items():
        assert text is not None
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                print(f"stale: {path.relative_to(REPO)} (run python tools/pages.py {page})", file=sys.stderr)
                current = False
        else:
            path.write_text(text, encoding="utf-8")
            print(f"wrote {path.relative_to(REPO)}")
    return current


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", nargs="*", help="page names, e.g. two-notes (notebooks/<page>.py)")
    parser.add_argument("--all", action="store_true", help="every script in notebooks/")
    parser.add_argument("--check", action="store_true", help="only check the committed files are current")
    args = parser.parse_args()
    pages = sorted(p.stem for p in SOURCES.glob("*.py")) if args.all else args.pages
    if not pages:
        parser.error("name a page or pass --all")
    results = [build(page, args.check) for page in pages]
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
