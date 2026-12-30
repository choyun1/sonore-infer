"""Build the project website from the repository's Markdown.

The site is made of the files already in the repository, not copies kept by
hand: ``docs/overview.md`` is the home page, then ``docs/methods.md``, the
results pages (``results/``), the design documents (``docs/``), and the main
README as the code page. This script gathers them into a staging folder at
the same relative paths, rewrites each relative link so it still points at
its target (on the site if the target is part of it, on GitHub otherwise),
writes the MkDocs configuration with a navigation built from the files
found, and runs ``mkdocs build``. A new results page or design document
therefore appears on the site with no change here.

    pip install -r website/requirements.txt
    python website/build.py            # builds website/_build/site
    python website/build.py --serve    # the same, served at localhost:8000
"""

from __future__ import annotations

import argparse
import html.parser
import os
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HERE = REPO / "website"
STAGE = HERE / "_build" / "pages"
SITE = HERE / "_build" / "site"
GITHUB = "https://github.com/choyun1/sonore-infer"

# repository path -> path on the site; every other file of the site keeps its path
RENAMED = {"docs/overview.md": "index.md", "README.md": "code.md"}

# a Markdown link or image target: ](target) or ](target "title"), not a URL
LINK = re.compile(r"(\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))")
FENCE = re.compile(r"^\s*(```|~~~)")


def site_files() -> list[str]:
    """Repository paths (POSIX, relative) of every file the site holds."""
    paths = ["README.md"]
    paths += [p.relative_to(REPO).as_posix() for p in sorted((REPO / "docs").rglob("*")) if p.is_file()]
    paths += [p.relative_to(REPO).as_posix() for p in sorted((REPO / "results").rglob("*")) if p.is_file()]
    return paths


def site_path(repo_path: str) -> str:
    return RENAMED.get(repo_path, repo_path)


def rewrite_target(target: str, source: str, on_site: set[str]) -> str:
    """The link ``target``, written in repository file ``source``, as it must be written on the site."""
    if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith(("#", "/")):
        return target
    path, _, anchor = target.partition("#")
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(source), path))
    suffix = f"#{anchor}" if anchor else ""
    if resolved in on_site:
        new = posixpath.relpath(site_path(resolved), posixpath.dirname(site_path(source)) or ".")
        return new + suffix
    if (REPO / resolved).is_dir():
        # a folder of the site links to its README (MkDocs makes it the folder's page)
        readme = posixpath.join(resolved, "README.md")
        if readme in on_site:
            return posixpath.relpath(site_path(readme), posixpath.dirname(site_path(source)) or ".") + suffix
        return f"{GITHUB}/tree/main/{resolved}{suffix}"
    return f"{GITHUB}/blob/main/{resolved}{suffix}"


def rewrite(text: str, source: str, on_site: set[str]) -> str:
    """``text`` with every relative link outside code blocks rewritten by :func:`rewrite_target`."""
    out, in_fence = [], False
    for line in text.splitlines(keepends=True):
        if FENCE.match(line):
            in_fence = not in_fence
        if not in_fence:
            line = LINK.sub(
                lambda m: m.group(1) + rewrite_target(m.group(2), source, on_site) + m.group(3), line
            )
        out.append(line)
    return "".join(out)


def title(path: Path) -> str:
    """The page's first level-1 heading, or its file name."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem


# a line <!-- nav: Short name --> or <!-- nav: Short name; group: Group --> in a page
NAV_COMMENT = re.compile(r"^<!--\s*nav:\s*(.*?)\s*-->\s*$", re.MULTILINE)

# a results page whose experiment moved into a page for its phenomenon: <!-- moved: page.md#id -->
MOVED = re.compile(r"^<!--\s*moved:", re.MULTILINE)

# results groups, by the letter of the experiment ID, in menu order
RESULT_GROUPS = {
    "A": "Mistuned harmonic",
    "B": "Two notes",
    "C": "Scene grammar and ABA",
    "O": "Online and order effects",
    "P": "Relative pitch",
    "R": "Source and room",
    "T": "Timing in the likelihood",
    "N": "Other species",
}

# design groups, in menu order; a document names its group in its nav line
DESIGN_GROUPS = [
    "Model and testing",
    "Reproducing the paper",
    "Scene grammar",
    "Online and order effects",
    "Relative pitch",
    "Source and room",
    "Timing in the likelihood",
    "Other species",
]

OTHER = "Other"


def nav_line(path: Path) -> tuple[str | None, str | None]:
    """The short name and the group from the page's ``<!-- nav: ... -->`` line, if it has one.

    The line is an HTML comment, so GitHub and the site do not show it."""
    match = NAV_COMMENT.search(path.read_text(encoding="utf-8"))
    if not match:
        return None, None
    name, _, rest = match.group(1).partition(";")
    group = rest.split(":", 1)[1].strip() if rest.strip().startswith("group:") else None
    return name.strip() or None, group


def menu_title(path: Path) -> str:
    """The page's title in the menu: its ID and short name for a results page
    (``A01 Gammatone cochleagram``), its short name for a design document, or
    its first heading when it has no nav line."""
    name, _ = nav_line(path)
    if name is None:
        return title(path)
    experiment = re.match(r"^([A-Z]\d+)-", path.name)
    return f"{experiment.group(1)} {name}" if experiment else name


def natural_key(path: str) -> list:
    """Sort key that orders numbers by value, so P2 comes before P10."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path)]


def design_key(path: str) -> tuple[int, str]:
    """Sort key for design documents: the order in which docs/README.md's table lists them
    (by direction, earliest first), then any it does not list, by name."""
    index = (REPO / "docs" / "README.md").read_text(encoding="utf-8")
    name = posixpath.basename(path)
    position = index.find(f"](design/{name})")
    return (position if position >= 0 else len(index), name)


def grouped(pages: list[str], group_of, order: list[str]) -> list[dict]:
    """``pages`` as menu sections, one per group in ``order``, then any other group, then "Other"."""
    groups: dict[str, list[dict[str, str]]] = {}
    for page in pages:
        groups.setdefault(group_of(page), []).append({menu_title(REPO / page): site_path(page)})
    names = [g for g in order if g in groups] + sorted(g for g in groups if g not in order and g != OTHER)
    names += [OTHER] if OTHER in groups else []
    return [{name: groups[name]} for name in names]


def nav(on_site: set[str]) -> list:
    """The navigation: home, methods, results, and design (each grouped by direction), code."""

    def pages(folder: str, key) -> list[str]:
        found = (
            p
            for p in on_site
            if posixpath.dirname(p) == folder and p.endswith(".md") and not p.endswith("README.md")
        )
        return sorted(found, key=key)

    def result_group(page: str) -> str:
        return RESULT_GROUPS.get(posixpath.basename(page)[:1], OTHER)

    def design_group(page: str) -> str:
        return nav_line(REPO / page)[1] or OTHER

    # a page for one phenomenon (no ID in its name) is listed on its own, before the groups; a page
    # that moved into one (a line <!-- moved: ... -->) stays on the site for old links, off the menu
    on_menu = [
        page for page in pages("results", natural_key) if not MOVED.search((REPO / page).read_text("utf-8"))
    ]
    merged = [page for page in on_menu if not re.match(r"^[A-Z]\d+-", posixpath.basename(page))]
    # in the order of the first experiment each holds: by ID letter as in RESULT_GROUPS, then number
    first: dict[str, tuple[int, int]] = {}
    held: dict[str, list[str]] = {}
    for page in pages("results", natural_key):
        moved = re.search(r"^<!--\s*moved:\s*([^#\s]+)", (REPO / page).read_text("utf-8"), re.MULTILINE)
        found = re.match(r"^([A-Z])(\d+)-", posixpath.basename(page))
        if moved and found:
            target = posixpath.join(posixpath.dirname(page), moved.group(1))
            letter = list(RESULT_GROUPS).index(found.group(1)) if found.group(1) in RESULT_GROUPS else 99
            key = (letter, int(found.group(2)))
            first[target] = min(first.get(target, key), key)
            held.setdefault(target, []).append(found.group(1) + found.group(2))
    merged.sort(key=lambda page: first.get(page, (100, 0)))
    by_id = [page for page in on_menu if page not in merged]
    # each gathered page's menu title names the experiments it holds, e.g. "Two notes (B01–B04, C01)"
    results = [
        {
            f"{menu_title(REPO / page)} ({id_ranges(held[page])})"
            if page in held
            else menu_title(REPO / page): site_path(page)
        }
        for page in merged
    ]
    results += grouped(by_id, result_group, list(RESULT_GROUPS.values()))
    design = grouped(pages("docs/design", design_key), design_group, DESIGN_GROUPS)
    return [
        {"Overview": "index.md"},
        {"Methods": "docs/methods.md"},
        {"Results": [{"All experiments": "results/README.md"}, *results]},
        {"Design": [{"All design documents": "docs/README.md"}, *design]},
        {"Code": "code.md"},
    ]


def write_config(on_site: set[str]) -> Path:
    import yaml  # PyYAML comes with MkDocs

    config = yaml.safe_load((HERE / "mkdocs.yml").read_text(encoding="utf-8"))
    config |= {"docs_dir": str(STAGE), "site_dir": str(SITE), "nav": nav(on_site)}
    path = HERE / "_build" / "mkdocs.yml"
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def stage() -> set[str]:
    """Copy the site's files into ``STAGE``, links rewritten; return their repository paths."""
    paths = site_files()
    on_site = set(paths)
    if STAGE.exists():
        shutil.rmtree(STAGE)
    for path in paths:
        target = STAGE / site_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.endswith(".md"):
            text = (REPO / path).read_text(encoding="utf-8")
            target.write_text(rewrite(text, path, on_site), encoding="utf-8")
        else:
            shutil.copyfile(REPO / path, target)
    for extra in (HERE / "assets").iterdir():
        target = STAGE / "assets" / extra.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(extra, target)
    return on_site


class _MathLeftovers(html.parser.HTMLParser):
    """Text of a page that MathJax will not see but that looks like TeX.

    arithmatex wraps every formula it recognizes in an element of class
    ``arithmatex``, the only elements MathJax typesets here (see
    assets/mathjax-config.js). A ``$`` or ``\\(`` left in the text outside
    those elements and outside code is a formula that did not parse and
    shows on the page as raw TeX.
    """

    SKIP = {"code", "pre", "script", "style"}
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input"}
    VOID |= {"link", "meta", "source", "track", "wbr"}

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[bool] = []  # for each open element: is its text skipped?
        self.found: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.VOID:
            return
        classes = (dict(attrs).get("class") or "").split()
        skipped = bool(self.stack and self.stack[-1]) or tag in self.SKIP or "arithmatex" in classes
        self.stack.append(skipped)

    def handle_endtag(self, tag):
        if tag not in self.VOID and self.stack:
            self.stack.pop()

    def handle_data(self, data):
        if not (self.stack and self.stack[-1]) and re.search(r"\$|\\\(|\\\[", data):
            self.found.append(" ".join(data.split())[:120])


def id_ranges(ids: list[str]) -> str:
    """IDs, runs of three or more consecutive numbers joined: A01, A02, A03, T01 -> "A01–A03, T01"."""
    runs: list[list[str]] = []
    for experiment in sorted(ids, key=lambda i: (i[0], int(i[1:]))):
        last = runs[-1][-1] if runs else ""
        if last and last[0] == experiment[0] and int(last[1:]) + 1 == int(experiment[1:]):
            runs[-1].append(experiment)
        else:
            runs.append([experiment])
    return ", ".join(", ".join(run) if len(run) < 3 else f"{run[0]}–{run[-1]}" for run in runs)


def check_headings() -> list[str]:
    """``page`` for every built page with more than one top-level heading, such as a line that
    starts with "#64" after a line break (Markdown reads it as a heading and the menu loses the
    sections after it)."""
    return [
        page.relative_to(SITE).as_posix()
        for page in sorted(SITE.rglob("*.html"))
        if page.read_text(encoding="utf-8").count("<h1") > 1
    ]


def check_math() -> list[str]:
    """``page: text`` for every piece of raw TeX left on a built page of the site."""
    problems = []
    for page in sorted(SITE.rglob("*.html")):
        finder = _MathLeftovers()
        finder.feed(page.read_text(encoding="utf-8"))
        problems += [f"{page.relative_to(SITE).as_posix()}: {text}" for text in finder.found]
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--serve", action="store_true", help="serve the site at localhost:8000 instead")
    args = parser.parse_args()
    config = write_config(stage())
    command = ["serve"] if args.serve else ["build", "--strict"]
    # website/indented_math.py is a Markdown extension named in mkdocs.yml
    python_path = os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH")]))
    env = os.environ | {"PYTHONPATH": python_path}
    status = subprocess.call([sys.executable, "-m", "mkdocs", *command, "-f", str(config)], env=env)
    if status == 0 and not args.serve:
        problems = check_math()
        for problem in problems:
            print(f"ERROR   -  math not typeset: {problem}", file=sys.stderr)
        headings = check_headings()
        for page in headings:
            print(f"ERROR   -  more than one top-level heading: {page}", file=sys.stderr)
        status = 1 if problems or headings else 0
    sys.exit(status)


if __name__ == "__main__":
    main()
